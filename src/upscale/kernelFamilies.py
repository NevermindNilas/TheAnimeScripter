"""The upscalers tas-kernels has since 0.9.0: RTMoSR, SMoSR, FIGSR, Gauss, ArtCNN, AnimeSR, SMoVSR.

The first five look at one frame alone and run in ``src/upscale/kernel.py:UniversalKernel``,
which asks this module for their weights and their model. They pad odd sizes themselves
(or need no padding), as the PyTorch networks do. AnimeSR and SMoVSR carry state from
frame to frame and have their own drivers here.

Weights, where they are not simply the CUDA method's file:

- ``rtmosr``: the fp32 ONNX export, as on CUDA; the hosted ``.pth`` is a broken checkpoint.
- ``artcnn_*``: the fp32 ONNX export of the TensorRT/DirectML methods, for fp16 frames too.
  The kernels split off the BT.709 luma, upscale the chroma bicubically and recombine
  inside, as ``src/upscale/artcnn.py`` does around its engines.
"""

import importlib
import os

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.upscale.kernel import (
    KERNEL_SUFFIX,
    finishStream,
    loadKernelModel,
    readStateDict,
)
from src.upscale.smovsr import SCALE, SMoVSRStream

if ADOBE:
    from src.server.aeComms import progressState

ARTCNN_PREFIX = "artcnn_"

# The class of each tas_kernels module that upscales a frame from a PyTorch state dict.
_RGB_FAMILIES = {
    "rtmosr": "RtmosrModel",
    "gauss": "GaussModel",
    "smosr": "SmosrModel",
    "figsr": "FigsrModel",
}


def familyModule(upscaleMethod: str) -> str | None:
    """The tas_kernels module behind a method of this file, or None for any other."""
    base = upscaleMethod.removesuffix(KERNEL_SUFFIX)
    if base.startswith(ARTCNN_PREFIX):
        return "artcnn"
    if base == "saryn":  # the RTMoSR network at full resolution
        return "rtmosr"
    if base in _RGB_FAMILIES or base in ("animesr", "smovsr"):
        return base
    return None


def familyWeightPath(baseMethod: str, upscaleFactor: int) -> str:
    """The file with ``baseMethod``'s own weights, downloaded if missing."""
    if familyModule(baseMethod) != "artcnn":
        filename = modelsMap(baseMethod, upscaleFactor, modelType="pth")
        return resolveWeightPath(baseMethod, filename, upscaleFactor=upscaleFactor)
    # ONNX only, and registered under the names of the methods that read it.
    method = f"{baseMethod}-tensorrt"
    filename = modelsMap(method, upscaleFactor, modelType="onnx", half=False)
    return resolveWeightPath(
        f"{baseMethod}-onnx",
        filename,
        downloadModel=method,
        upscaleFactor=upscaleFactor,
        half=False,
        modelType="onnx",
    )


def readFamilyWeights(baseMethod: str, modelPath: str, custom: bool) -> dict:
    """The state dict ``loadFamilyModel`` takes, out of the file at ``modelPath``."""
    module = familyModule(baseMethod)
    if module == "artcnn":
        artcnn = importlib.import_module("tas_kernels.artcnn")
        try:
            return artcnn.readOnnx(modelPath)
        except Exception as error:
            if not custom:
                raise
            raise ValueError(
                f"{baseMethod}{KERNEL_SUFFIX} cannot run "
                f"{os.path.basename(modelPath)}: it takes the ONNX file of an "
                f"ArtCNN luma model ({error})."
            ) from error
    if baseMethod == "rtmosr" and not custom:
        return importlib.import_module("tas_kernels.rtmosr").fromOnnx(modelPath)
    return readStateDict(modelPath, trusted=not custom)


def loadFamilyModel(
    baseMethod: str,
    stateDict: dict,
    height: int,
    width: int,
    half: bool,
    batch: int = 1,
    custom: bool = False,
):
    """The tas_kernels model of ``baseMethod`` at ``height`` x ``width``.

    A custom file may hold any architecture the kernels cover, as on the other
    ``-kernel`` methods: the method's own is tried first. ValueError when the
    weights fit none, or are a variant without kernels.
    """
    module = familyModule(baseMethod)
    keywords = {"half": half, "batch": batch}
    if module == "artcnn":
        artcnn = importlib.import_module("tas_kernels.artcnn")
        return artcnn.ArtcnnModel(stateDict, height, width, **keywords)

    others = [name for name in _RGB_FAMILIES if name != module] if custom else []
    for name in (module, *others):
        modelClass = getattr(
            importlib.import_module(f"tas_kernels.{name}"), _RGB_FAMILIES[name]
        )
        try:
            return modelClass(stateDict, height, width, **keywords)
        except ValueError as error:
            # "not a <arch> state dict" is every class's answer to a foreign file.
            if not custom or not str(error).startswith("not a "):
                raise
    try:
        return loadKernelModel(stateDict, height, width, half, batch)
    except ValueError as error:
        raise ValueError(
            f"{error} It is not an RTMoSR, SMoSR, FIGSR or Gauss model either."
        ) from error


class _TemporalKernel:
    """What the two recurrent drivers share: weights on the GPU and a private stream."""

    def _begin(self, baseMethod: str, half: bool, width: int, height: int) -> None:
        self.upscaleMethod = f"{baseMethod}{KERNEL_SUFFIX}"
        self.half = half
        self.width = width
        self.height = height
        self.dtype = torch.float16 if half else torch.float32
        self.device = torch.device("cuda")
        if ADOBE:
            progressState.update(
                {"status": f"Loading upscale model: {self.upscaleMethod}..."}
            )

    def _load(self, modelClass, modelPath: str):
        """Build the model on the stream every call of it will use."""
        stateDict = readStateDict(modelPath, trusted=True)
        self.stream = torch.cuda.Stream()
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            model = modelClass(stateDict, self.height, self.width, half=self.half)
        finishStream(self.stream)
        return model


class AnimeSRKernel(_TemporalKernel):
    """AnimeSR on the tas-kernels CUDA kernels, with ``AnimeSR``'s contract.

    The model keeps the previous frame, its own last 4x picture and the hidden
    state, so frames come in order, one call each. As in the CUDA driver nothing
    is reset at a scene cut; there (and at the end) ``nextFrame`` is None and the
    frame stands in for it.
    """

    temporalWindow = (0, 1)

    def __init__(
        self,
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
    ):
        self.upscaleFactor = upscaleFactor
        self._begin("animesr", half, width, height)
        self.handleModel()

    def handleModel(self):
        AnimeSrModel = importlib.import_module("tas_kernels.animesr").AnimeSrModel
        self.model = self._load(
            AnimeSrModel, familyWeightPath("animesr", self.upscaleFactor)
        )
        shape = (1, 3, self.height, self.width)
        self.frame = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.nextFrame = torch.zeros_like(self.frame)

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor, nextFrame=None) -> torch.Tensor:
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            # A stage before this one may hand on fp32 or CPU frames.
            self.frame.copy_(frame, non_blocking=True)
            following = None
            if nextFrame is not None:
                following = self.nextFrame
                following.copy_(nextFrame, non_blocking=True)
            # The model returns its own output buffer, rewritten by the next call.
            output = self.model(self.frame, following).clone()
        finishStream(self.stream)
        return output


class SMoVSRKernel(_TemporalKernel, SMoVSRStream):
    """SMoVSR on the tas-kernels CUDA kernels, in ``SMoVSRStream``'s windows.

    The model has the same window (12 frames in, 8 out) and keeps the forward
    state itself, plus what it computed of the 4 frames two windows share.
    """

    def __init__(self, half: bool, width: int, height: int):
        self._begin("smovsr", half, width, height)
        self.handleModel()
        self._initStream()

    def handleModel(self):
        SmovsrModel = importlib.import_module("tas_kernels.smovsr").SmovsrModel
        self.model = self._load(SmovsrModel, familyWeightPath("smovsr", SCALE))

    @torch.inference_mode()
    def _runWindow(self, frames, gates, count):
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            clip = [
                frame.to(device=self.device, dtype=self.dtype).contiguous()
                for frame in frames
            ]
            # gates[0] is all the model needs: the others say how many frames are
            # real, and it takes a short window as it is. Each output is a tensor
            # of its own, so none is cloned.
            outputs = self.model.window(clip, continues=bool(gates[0]))
        finishStream(self.stream)
        return outputs
