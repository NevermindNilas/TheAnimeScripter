"""The `-kernel` backend: models run on the tas-kernels package's hand-written CUDA kernels.

tas-kernels (PyPI, compiled wheels for Windows and Linux) covers four architectures:
SRVGG Compact (24 or 64 features), SPAN, Real-CUGAN 2x / ShuffleCUGAN and RealPLKSR,
plus, since 0.9.0, the families of `src/upscale/kernelFamilies.py`.
A `-kernel` method reads the same `.pth`/`.safetensors` weights as its CUDA method and
hands the state dict to the matching tas_kernels class (adore has no `.pth`: its weights
are read from the fp32 ONNX export). It needs an NVIDIA RTX 30
series GPU or newer; `kernelUnavailableReason()` says why it cannot run, and the
factories then build the CUDA method instead.

`loadKernelModel` is shared with `src/unifiedRestore.py:UnifiedRestoreKernel`.
"""

import importlib
import logging
import os

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap

if ADOBE:
    from src.server.aeComms import progressState

KERNEL_SUFFIX = "-kernel"

# Keys a checkpoint may nest its state dict under.
_STATE_DICT_KEYS = ("params_ema", "params", "state_dict", "model")


def kernelUnavailableReason() -> str | None:
    """Why the `-kernel` backend cannot run on this machine, or None when it can."""
    try:
        # Imported by name: the wheel holds compiled modules only, with no stubs.
        tas_kernels = importlib.import_module("tas_kernels")
    except ImportError as error:
        return (
            f"the tas-kernels package is not installed ({error}); it comes with the "
            "windows-cuda, linux-cuda, windows-rocm and linux-rocm dependency profiles"
        )
    return tas_kernels.unsupportedReason()


def familyUnavailableReason(module: str) -> str | None:
    """Why ``tas_kernels.<module>``'s kernels cannot run on this machine, or None.

    For the families tas-kernels has since 0.9.0: an older package runs the other
    ``-kernel`` methods but lacks these, and its AMD library does not have them.
    Nothing is built or loaded onto the GPU here.
    """
    reason = kernelUnavailableReason()
    if reason is not None:
        return reason
    try:
        importlib.import_module(f"tas_kernels.{module}")
    except ImportError as error:
        version = getattr(importlib.import_module("tas_kernels"), "__version__", "?")
        return f"the installed tas-kernels {version} has no kernels for it, 0.9.0 does ({error})"
    if getattr(torch.version, "hip", None):
        return "tas-kernels has no AMD kernels for it yet"
    return None


def finishStream(stream) -> None:
    """Block until the work queued on ``stream`` so far has finished.

    By default this is exactly ``stream.synchronize()``, which spins a CPU core
    for the whole wait. Under ``--low_cpu`` (``hostWait.enableLowCpuWait``,
    which marks the ``torch.cuda.Stream.synchronize`` it installs) it waits
    asleep on a blocking event instead: the event is new on every call,
    recorded on ``stream`` and waited right here, so no event is shared between
    calls, drivers or threads. A CUDA error then surfaces from the event's
    record or wait, where the hybrid wait would hand it to the stream's own
    synchronize: the same sticky error at the same call site.
    """
    if getattr(torch.cuda.Stream.synchronize, "_tasHybridWait", False):
        stream.record_event(torch.cuda.Event(blocking=True)).synchronize()
    else:
        stream.synchronize()


# Every weight in adore's ONNX export is named after its state dict key, behind this.
_ADORE_ONNX_PREFIX = "Adore.renarchi."


def _adoreStateDict(modelPath: str) -> dict:
    """adore's ShuffleCUGAN state dict, out of its fp32 ONNX export."""
    import onnx
    from onnx import numpy_helper

    stateDict = {
        tensor.name.removeprefix(_ADORE_ONNX_PREFIX): torch.from_numpy(
            numpy_helper.to_array(tensor).copy()
        )
        for tensor in onnx.load(modelPath).graph.initializer
        if tensor.name.startswith(_ADORE_ONNX_PREFIX)
    }
    if not stateDict:
        raise ValueError(f"{modelPath} holds no adore weights")
    return stateDict


class _AdoreRange:
    """A kernel model fed the 0.15-0.85 range adore was trained on.

    The ONNX export has this scaling in its graph; the weights alone do not, and
    tas_kernels ignores spandrel's ``pro`` marker for it. Without it the output
    is visibly off (up to 0.14 on a 0-1 scale).
    """

    def __init__(self, model):
        self.model = model

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        return (self.model(frames.clamp(0, 1) * 0.7 + 0.15) - 0.15) / 0.7


def readStateDict(modelPath: str, trusted: bool) -> dict:
    """The state dict stored at ``modelPath``.

    ``trusted`` is for TAS's own weights, some of which are pickled modules; a
    custom model is only ever read as tensors.
    """
    if modelPath.lower().endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(modelPath)

    try:
        loaded = torch.load(modelPath, map_location="cpu", weights_only=True)
    except Exception as error:
        if not trusted:
            raise ValueError(
                f"The -kernel backend cannot read {os.path.basename(modelPath)} as "
                "plain weights (a pickled or TorchScript model is not accepted for "
                "a custom file); use the CUDA method for it."
            ) from error
        loaded = torch.load(modelPath, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        return loaded.state_dict()
    for key in _STATE_DICT_KEYS:
        if isinstance(loaded.get(key), dict):
            return loaded[key]
    return loaded


def requiredMultiple(stateDict: dict) -> int:
    """The multiple both input dimensions must have for ``stateDict``'s architecture.

    Only the Real-CUGAN family has one (ShuffleCUGAN 4, CUGAN 2); the other
    kernel architectures take any size.
    """
    cugan = importlib.import_module("tas_kernels.cugan")
    try:
        return 4 if cugan.archOf(stateDict) == "ShuffleCUGAN" else 2
    except Exception:
        return 1


def loadKernelModel(
    stateDict: dict, height: int, width: int, half: bool, batch: int = 1
):
    """The tas_kernels model for ``stateDict`` at ``height`` x ``width``.

    Each class refuses a state dict of another architecture with ValueError, so
    they are tried in turn. Raises ValueError when none takes it. ``batch``
    above 1 allocates the buffers for that many frames a call up front (the
    models take any batch, but grow their buffers on the first larger call).
    """
    tas_kernels = importlib.import_module("tas_kernels")
    keywords: dict[str, object] = {"half": half}
    if batch > 1:
        keywords["batch"] = batch
    refusals = []
    for className in ("CuganModel", "SpanModel", "PlksrModel", "CompactModel"):
        try:
            return getattr(tas_kernels, className)(stateDict, height, width, **keywords)
        except ValueError as error:
            refusals.append(str(error))
    # "not a <arch> state dict" is every class's answer to a foreign file; anything
    # else is the matching class saying which variant it has no kernels for.
    specific = [text for text in refusals if not text.startswith("not a ")]
    detail = (
        "; ".join(specific)
        if specific
        else ("it is not a Compact, SPAN, Real-CUGAN or RealPLKSR model")
    )
    raise ValueError(f"The -kernel backend cannot run this model: {detail}.")


class UniversalKernel:
    # Frames one processBatch call takes (the executor reads it; see
    # src/pipeline/executor.py:_upscaleBatch).
    maxBatch = 1

    def __init__(
        self,
        upscaleMethod: str = "shufflecugan-kernel",
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
        customModel: str | None = None,
        *,
        batch: int = 1,
    ):
        """
        Upscale with the tas-kernels CUDA kernels.

        Args:
            upscaleMethod (str): The `-kernel` method to run
            upscaleFactor (int): The factor the stage upscales by
            half (bool): fp16 frames when true, fp32 otherwise
            width (int): The width of the input frame
            height (int): The height of the input frame
            customModel (str): The path to a custom model file
            batch (int): Frames per call for processBatch. The kernels give the
                same bits for a frame whether it runs alone or in a batch
                (tas-kernels 0.4.0+), so unlike UniversalPytorch there is no
                startup check and no smaller fallback batch.
        """
        self.upscaleMethod = upscaleMethod
        self.upscaleFactor = upscaleFactor
        self.half = half
        self.width = width
        self.height = height
        self.customModel = customModel
        self.batch = max(1, int(batch))

        self.handleModel()

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading upscale model: {self.upscaleMethod}..."}
            )

        from src.upscale import kernelFamilies

        baseMethod = self.upscaleMethod.removesuffix(KERNEL_SUFFIX)
        family = kernelFamilies.familyModule(baseMethod) is not None
        if self.customModel:
            if not os.path.isfile(self.customModel):
                raise FileNotFoundError(
                    f"Custom model file {self.customModel} not found"
                )
            modelPath = self.customModel
        elif family:
            modelPath = kernelFamilies.familyWeightPath(baseMethod, self.upscaleFactor)
        else:
            self.filename = modelsMap(baseMethod, self.upscaleFactor, modelType="pth")
            modelPath = resolveWeightPath(
                baseMethod, self.filename, upscaleFactor=self.upscaleFactor
            )

        adore = baseMethod == "adore" and not self.customModel
        if family:
            stateDict = kernelFamilies.readFamilyWeights(
                baseMethod, modelPath, custom=bool(self.customModel)
            )
        elif adore:
            stateDict = _adoreStateDict(modelPath)
        else:
            stateDict = readStateDict(modelPath, trusted=not self.customModel)

        from src.upscale._shared import calculatePadding, customScaleRefusal

        # The Real-CUGAN family needs both dimensions divisible by 4 (or 2): the
        # frame is reflect-padded to it and the surplus cropped off the output,
        # as UniversalPytorch does.
        self.requiredMultiple = requiredMultiple(stateDict)
        self.padding = calculatePadding(self.width, self.height, self.requiredMultiple)
        self.paddedWidth = self.width + self.padding[1]
        self.paddedHeight = self.height + self.padding[3]

        size = (self.paddedHeight, self.paddedWidth, self.half, self.batch)
        if family:
            self.model = kernelFamilies.loadFamilyModel(
                baseMethod, stateDict, *size, custom=bool(self.customModel)
            )
        else:
            self.model = loadKernelModel(stateDict, *size)
        kernelName = type(self.model).__name__
        if adore:
            self.model = _AdoreRange(self.model)
        del stateDict

        dtype = torch.float16 if self.half else torch.float32
        self.dummyInput = torch.zeros(
            (1, 3, self.paddedHeight, self.paddedWidth), device="cuda", dtype=dtype
        )
        if self.batch > 1:
            self.batchInput = torch.zeros(
                (self.batch, 3, self.paddedHeight, self.paddedWidth),
                device="cuda",
                dtype=dtype,
            )
            self.maxBatch = self.batch

        self.stream = torch.cuda.Stream()
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            warmup = self.model(self.dummyInput)
        finishStream(self.stream)

        modelScale = warmup.shape[-1] // self.paddedWidth
        if self.customModel:
            # A 1x model passes, as on the PyTorch backend: its frame is resized
            # to the stage's size downstream.
            problem = (
                None
                if modelScale == 1
                else customScaleRefusal(modelPath, modelScale, self.upscaleFactor)
            )
            if problem is not None:
                raise ValueError(problem)
        self.modelScale = modelScale
        logging.info(
            f"{self.upscaleMethod}: {kernelName} at "
            f"{self.paddedWidth}x{self.paddedHeight}, {modelScale}x"
        )

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor, nextFrame=None) -> torch.Tensor:
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            if self.padding[1] or self.padding[3]:
                frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
            self.dummyInput.copy_(frame, non_blocking=True)
            # The model returns its own output buffer, rewritten by the next call.
            output = self.model(self.dummyInput).clone()
            # Crop before the sync: the writer never waits on this stream.
            if self.padding[1] or self.padding[3]:
                output = output[
                    :,
                    :,
                    : self.height * self.modelScale,
                    : self.width * self.modelScale,
                ].contiguous()
        finishStream(self.stream)

        return output

    @torch.inference_mode()
    def processBatch(self, frames: list) -> list:
        """Upscale ``frames`` (each ``[1, 3, H, W]``, as ``__call__`` takes them)
        in one call of the kernels. Returns one finished output per frame, in
        order, shaped as ``__call__`` returns them and with the same values."""
        count = len(frames)
        if not 1 <= count <= self.maxBatch:
            raise ValueError(
                f"processBatch takes 1 to {self.maxBatch} frames, got {count}"
            )
        if self.maxBatch == 1:
            return [self(frames[0])]
        padded = self.padding[1] or self.padding[3]
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            for index, frame in enumerate(frames):
                if padded:
                    frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
                self.batchInput[index : index + 1].copy_(frame, non_blocking=True)
            # The model returns its own output buffer, rewritten by the next call.
            result = self.model(self.batchInput[:count])
            if padded:
                outputs = [
                    result[
                        index : index + 1,
                        :,
                        : self.height * self.modelScale,
                        : self.width * self.modelScale,
                    ].contiguous()
                    for index in range(count)
                ]
            else:
                outputs = list(result.clone().split(1))
        # Before handing on: the writer copies on its own stream and never waits
        # on this one.
        finishStream(self.stream)
        return outputs
