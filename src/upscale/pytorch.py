import contextlib
import logging
import os

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.infra.isCudaInit import CudaChecker
from src.infra.logAndPrint import logAndPrint
from src.model.download import resolveWeightPath
from src.model.modelOptimizer import ModelOptimizer
from src.model.registry import modelsMap

if ADOBE:
    from src.server.aeComms import progressState

checker = CudaChecker()

torch.set_float32_matmul_precision("medium")


def _rtmosrFromOnnx(modelPath):
    """rtmosr's RTMoSR arch with the weights of its ONNX export (eval path only)."""
    import onnx
    from onnx import numpy_helper

    from src.extraArches.RTMoSR import RTMoSR

    model = RTMoSR(
        scale=2,
        dim=32,
        ffn_expansion=2.0,
        n_blocks=2,
        unshuffle_mod=True,
        dccm=True,
        se=True,
    )
    expected = model.state_dict()
    graph = onnx.load(modelPath).graph
    tensors = {
        t.name: torch.from_numpy(numpy_helper.to_array(t).copy()).float()
        for t in graph.initializer
    }
    stateDict = {name: t for name, t in tensors.items() if name in expected}
    # The RMSNorm scale/offset are exported as anonymous constants: map them
    # by the node that consumes them (/body/body.N/norm/Mul_1 and /Add_1).
    for node in graph.node:
        parts = node.name.split("/")
        if len(parts) == 5 and parts[3] == "norm" and parts[4] in ("Mul_1", "Add_1"):
            consts = [i for i in node.input if i in tensors]
            if len(consts) == 1:
                kind = "scale" if parts[4] == "Mul_1" else "offset"
                stateDict[f"{parts[2]}.norm.{kind}"] = tensors[consts[0]]
    # Everything the eval forward reads; the training-only branches are not
    # in the export and never run.
    needed = {
        k
        for k in expected
        if k.split(".")[-2] in ("conv_3x3_rep", "conv5x5_reparam", "norm")
        or ".squeezing." in k
    }
    missing = sorted(needed - stateDict.keys())
    if missing:
        raise ValueError(f"{modelPath} has no rtmosr weight for {', '.join(missing)}")
    model.load_state_dict(stateDict, strict=False)
    return model


def _loadUpscaleArch(method, upscaleFactor, modelPath, customModel):
    """Build ``method``'s arch from ``modelPath`` and return it in eval mode."""
    from src.spandrelCompat import ImageModelDescriptor, loadSpandrelModel

    if method == "saryn":
        from src.extraArches.RTMoSR import RTMoSR

        model = RTMoSR()
        stateDict = torch.load(modelPath, map_location="cpu")
        model.load_state_dict(stateDict)
        del stateDict
    elif method == "rtmosr" and not customModel:
        model = _rtmosrFromOnnx(modelPath)
    elif method == "figsr":
        from src.extraArches.figsr import FIGSR

        stateDict = torch.load(modelPath, map_location="cpu", weights_only=False)
        model = FIGSR(scale=upscaleFactor, dim=32)
        model.load_state_dict(stateDict, strict=False)
        del stateDict
    elif method == "smosr":
        # SMoSR is a registered spandrel arch; spandrel reads the
        # .safetensors, auto-detects dim/depth/rep, and reparameterizes
        # (fuses) the rep branches when .eval() runs below.
        model = loadSpandrelModel(modelPath)
        if not isinstance(model, ImageModelDescriptor):
            raise TypeError(
                f"SMoSR model {modelPath} did not resolve to an image model descriptor"
            )
        model = model.model
    elif method == "gauss":
        from safetensors.torch import load_file

        from src.extraArches.DIS import DIS

        model = DIS(scale=2, num_features=32, num_blocks=12)
        stateDict = load_file(modelPath)
        model.load_state_dict(stateDict)
        del stateDict
    else:
        if customModel:
            model = loadSpandrelModel(modelPath)
            if not isinstance(model, ImageModelDescriptor):
                raise TypeError(
                    f"Custom upscale model {modelPath} did not resolve to an image model descriptor"
                )
            from src.upscale._shared import customScaleRefusal

            # A 1x model passes, as it always has: its frame is resized to the
            # stage's size downstream (the writer's fallback when it is last).
            problem = (
                None
                if model.scale == 1
                else customScaleRefusal(modelPath, model.scale, upscaleFactor)
            )
            if problem is not None:
                raise ValueError(problem)
        else:
            model = torch.load(modelPath, map_location="cpu", weights_only=False)
            if isinstance(model, dict):
                model = loadSpandrelModel(modelPath, model)

        try:
            # SPANDREL HAXX
            model = model.model
        except Exception:
            pass

    return model.eval()


def _torchProbe(model, device, dtype, channelsLast):
    """``smallestValidMultiple``'s runOK: one tiny forward of ``model``."""

    def runOK(h, w):
        try:
            probe = torch.zeros((1, 3, h, w), device=device, dtype=dtype)
            if channelsLast:
                probe = probe.contiguous().to(memory_format=torch.channels_last)
            # no_grad, not inference_mode: archs that lazily reparameterize on
            # first forward (SPAN's eval_conv) would otherwise cache an
            # inference-mode tensor that the grad-tracked warmup cannot reuse.
            with torch.no_grad():
                model(probe)
            return True
        except Exception:
            return False

    return runOK


def _dropTracebacks(error: BaseException) -> None:
    """Clear the traceback of ``error`` and of every exception chained to it, so
    no frame (and no tensor it holds) outlives the handler."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        current.__traceback__ = None
        pending += [current.__cause__, current.__context__]


# How far a batch graph's output may be from the per-frame graph's on the startup
# TEST FRAMES (it bounds the check, not every output). cuDNN picks its kernels per
# batch size, so a batch-N forward rounds some values differently: on the test
# frames at most 9.77e-4 in fp16 (1 ulp near 1.0; saryn, fallin_soft,
# shufflecugan). 2e-3 is about half an 8-bit level (1/255 = 3.9e-3); a frame
# mixing with the others of its batch, or a broken kernel, lands far above it and
# that batch size is refused. Real output of a kept batch can still differ more
# on content the test frames lack: up to 5.37e-3 (about 2 8-bit levels) on a
# high-frequency pattern with fallin_strong 720p batch 4, while staying as close
# to an fp32 reference as batch 1 is. fp32 runs refuse more often: cuDNN uses
# TF32 on Ampere and newer (cudnn.allow_tf32 defaults to True), so batch kernels
# round at TF32 precision, e.g. saryn 640x360 fp32 batch 3 at 4.86e-3.
BATCH_TOLERANCE = 2e-3


def _buildFailure(error: BaseException) -> str:
    """A short reason for a batch graph that failed to build."""
    if isinstance(error, torch.OutOfMemoryError):
        return "out of GPU memory"
    lines = str(error).strip().splitlines()
    detail = f": {lines[0][:120]}" if lines else ""
    return f"failed to build ({type(error).__name__}{detail})"


def _sizeRuns(tried) -> list:
    """``batch N: reason`` per tried size, consecutive sizes with the same reason
    on one entry (``batch 16 to 10: out of GPU memory``)."""
    runs = []
    for size, problem in tried:
        if runs and runs[-1][2] == problem and runs[-1][1] == size + 1:
            runs[-1][1] = size
        else:
            runs.append([size, size, problem])
    return [
        f"batch {first}: {problem}"
        if first == last
        else f"batch {first} to {last}: {problem}"
        for first, last, problem in runs
    ]


class UniversalPytorch:
    # Frames one processBatch call takes; set by __init__ when batch > 1 holds.
    maxBatch = 1
    # The batch asked for (__init__'s ``batch``); class default for drivers
    # built without __init__.
    batch = 1

    def __init__(
        self,
        upscaleMethod: str = "shufflecugan",
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
        customModel: str = None,
        compileMode: str = "default",
        *,
        batch: int = 1,
    ):
        """
        Initialize the upscaler with the desired model

        Args:
            upscaleMethod (str): The method to use for upscaling
            upscaleFactor (int): The factor to upscale by
            half (bool): Whether to use half precision
            width (int): The width of the input frame
            height (int): The height of the input frame
            customModel (str): The path to a custom model file
            compileMode: (str): The compile mode to use for the model
            batch (int): Frames per forward for processBatch; above 1 the driver
                switches to a [batch, 3, H, W] graph (or a smaller one) when,
                checked at startup on test frames, it stays within
                BATCH_TOLERANCE of the per-frame graph (else it stays at 1)
        """
        self.upscaleMethod = upscaleMethod
        self.upscaleFactor = upscaleFactor
        self.half = half
        self.width = width
        self.height = height
        self.customModel = customModel
        self.compileMode: str = compileMode
        self.batch = batch

        self.handleModel()

    def handleModel(self):
        """
        Load the desired model
        """
        if ADOBE:
            progressState.update(
                {"status": f"Loading upscale model: {self.upscaleMethod}..."}
            )

        from src.spandrelCompat import UnsupportedDtypeError

        if not self.customModel:
            self.filename = modelsMap(
                self.upscaleMethod, self.upscaleFactor, modelType="pth"
            )
            modelPath = resolveWeightPath(
                self.upscaleMethod,
                self.filename,
                upscaleFactor=self.upscaleFactor,
            )
        else:
            if os.path.isfile(self.customModel):
                modelPath = self.customModel
            else:
                raise FileNotFoundError(
                    f"Custom model file {self.customModel} not found"
                )

        self.model = _loadUpscaleArch(
            self.upscaleMethod, self.upscaleFactor, modelPath, self.customModel
        )

        if self.half and checker.cudaAvailable:
            try:
                self.model = self.model.half()
            except UnsupportedDtypeError as e:
                logging.error(f"Model does not support half precision: {e}")
                self.model = self.model.float()
                self.half = False
            except Exception as e:
                logging.error(f"Error converting model to half precision: {e}")
                self.model = self.model.float()
                self.half = False

        if checker.cudaAvailable:
            self.model = self.model.cuda()
            torch.cuda.empty_cache()

        self.model = ModelOptimizer(
            self.model,
            torch.float16 if self.half else torch.float32,
            memoryFormat=torch.channels_last,
        ).optimizeModel()

        if checker.cudaAvailable and self.compileMode == "default":
            # Bias/activation epilogues in one kernel (bit-identical; see the
            # module). Not under torch.compile, which would graph-break on them.
            from src.model.fusedEpilogues import fuseEpilogues

            fuseEpilogues(self.model)

        # Resolve the arch's required input multiple BEFORE compiling: for
        # unknown archs the fallback probe runs 1-3 tiny forwards, and doing
        # that after model.compile() would trigger a needless (and at
        # max-autotune, very slow) compilation per probe shape.
        # RealCUGAN-family archs (fallin_*, shufflecugan) need both
        # input dims divisible by 4; feeding an odd dim raises a skip-Add size
        # mismatch, so the input is reflect-padded to the multiple and the
        # surplus cropped off the output. Fully-convolutional archs resolve to
        # 1, so padding stays zero and the output is bit-identical.
        from src.upscale._shared import calculatePadding, resolveRequiredMultiple

        self.requiredMultiple = resolveRequiredMultiple(
            self.upscaleMethod,
            self.customModel,
            lambda: _torchProbe(
                self.model,
                checker.device,
                torch.float16 if self.half else torch.float32,
                channelsLast=True,
            ),
        )

        self.padding = calculatePadding(self.width, self.height, self.requiredMultiple)
        self.paddedWidth = self.width + self.padding[1]
        self.paddedHeight = self.height + self.padding[3]

        self.dummyInput = (
            torch.zeros(
                (1, 3, self.paddedHeight, self.paddedWidth),
                device=checker.device,
                dtype=torch.float16 if self.half else torch.float32,
            )
            .contiguous()
            .to(memory_format=torch.channels_last)
        )

        self.dummyOutput = (
            torch.zeros(
                (
                    1,
                    3,
                    self.paddedHeight * self.upscaleFactor,
                    self.paddedWidth * self.upscaleFactor,
                ),
                device=checker.device,
                dtype=torch.float16 if self.half else torch.float32,
            )
            .contiguous()
            .to(memory_format=torch.channels_last)
        )

        self.stream = torch.cuda.Stream()

        waitForCaller(self.stream)
        scripted = any(
            isinstance(m, torch.jit.ScriptModule) for m in self.model.modules()
        )
        compiled = False
        if self.compileMode != "default":
            # One eager forward before compiling: archs that reparameterize on
            # their first forward (SPAN's eval_conv) must do it before Dynamo
            # traces them (nn.Module.compile is lazy). On self.stream, so its freed
            # activations stay in the pool the warmup and capture allocate from.
            preMode = contextlib.nullcontext() if scripted else torch.no_grad()
            with torch.cuda.stream(self.stream), preMode:
                self.model(self.dummyInput)
            self.stream.synchronize()
            try:
                if self.compileMode == "max":
                    # no inductor cudagraphs: the outer graph is captured over
                    # this model (as misc.py / rife.py / depth)
                    self.model.compile(mode="max-autotune-no-cudagraphs")
                elif self.compileMode == "max-graphs":
                    self.model.compile(
                        mode="max-autotune-no-cudagraphs", fullgraph=True
                    )
                compiled = True
            except Exception as e:
                logging.error(
                    f"Error compiling model {self.upscaleMethod} with mode {self.compileMode}: {e}"
                )
                logAndPrint(
                    f"Error compiling model {self.upscaleMethod} with mode {self.compileMode}: {e}",
                    "red",
                )

            self.compileMode = "default"

        # no_grad, not inference_mode (see _torchProbe): with grad
        # on, every warmup forward recorded an autograd graph holding all of
        # its activations (span at 714p fp16: 4.6 GiB peak instead of 1.7).
        # A compiled model warms up under inference_mode instead, the mode
        # initTorchCudaGraph captures in: Dynamo guards on it, and a no_grad
        # warmup made the capture recompile inside torch.cuda.graph.
        # TorchScript models keep the caller's grad mode, as before:
        # the profiling executor specializes on grad mode, and a no_grad
        # warmup lets the fuser pick different kernels, changing the output.
        gradMode = (
            contextlib.nullcontext()
            if scripted
            else (torch.inference_mode() if compiled else torch.no_grad())
        )
        with torch.cuda.stream(self.stream), gradMode:
            # 3 warmup iters before CUDA-graph capture: cudnn.benchmark is False
            # (no algo autotune), so 3 is sufficient to JIT cudnn kernels +
            # allocate workspace before capture (PyTorch-documented minimum).
            for _ in range(3):
                self.model(self.dummyInput)
                self.stream.synchronize()

        self.normStream = torch.cuda.Stream()
        self.outputStream = torch.cuda.Stream()

        # NOTE: the unconditional `self.compileMode = "default"` reset above
        # means a successful --compile still lands here with "default", so the
        # outer CUDA graph is always captured over the compiled model (both
        # compile modes compile without inductor cudagraphs, so nothing nests
        # inside it). Resetting only on compile failure would flip __call__
        # onto the compiled-eager branch; that ownership change needs a
        # warm-GPU before/after FPS/VRAM/parity comparison first, so it is
        # deliberately not done here.
        if self.compileMode == "default":
            self.cudaGraph = torch.cuda.CUDAGraph()
            self.initTorchCudaGraph()
            if self.batch > 1:
                self._initBatch(self.batch)

    @torch.inference_mode()
    def initTorchCudaGraph(self):
        with torch.cuda.graph(self.cudaGraph, stream=self.stream):
            self.dummyOutput = self.model(self.dummyInput)
        self.stream.synchronize()

    @torch.inference_mode()
    def processFrame(self, frame):
        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            if self.padding[1] or self.padding[3]:
                frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
            self.dummyInput.copy_(
                frame.to(dtype=self.dummyInput.dtype),
                non_blocking=True,
            )
        self.normStream.synchronize()

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor, nextFrame: None) -> torch.tensor:
        if self.maxBatch > 1:
            return self.processBatch([frame])[0]
        self.processFrame(frame)
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            if self.compileMode == "default":
                self.cudaGraph.replay()
            else:
                self.dummyOutput.copy_(
                    self.model(self.dummyInput),
                    non_blocking=True,
                )
            output = self.dummyOutput.clone()
            # Crop before the sync: the writer copies on its own stream and
            # never waits on ours, so a crop queued after it could be read
            # before it ran.
            if self.padding[1] or self.padding[3]:
                output = output[
                    :,
                    :,
                    : self.height * self.upscaleFactor,
                    : self.width * self.upscaleFactor,
                ].contiguous()
        self.stream.synchronize()

        return output

    def _initBatch(self, batch: int) -> bool:
        """Capture a ``[N, 3, H, W]`` CUDA graph of ``self.model`` for
        ``processBatch``, after the per-frame graph, with N = ``batch`` or, failing
        that, the largest smaller size that works.

        cuDNN picks its kernels per batch size, so a batch-N forward may round
        some values differently from the per-frame one: its output is not
        promised bit for bit. A batch graph is kept when, checked at startup on a
        set of test frames, every slot stays within ``BATCH_TOLERANCE`` of the
        per-frame graph (and finite where it is); the per-frame graph is then
        freed and one info line says so. A size that differs by more (or fails to
        build: out of VRAM, a shape cuDNN or the capture refuses) is dropped and
        the next smaller one tried, down to 2; one warning lists them. With none
        left (or on ROCm), the driver stays on the per-frame graph.
        """
        if torch.version.hip:
            return self._warnBatch(
                f"batch={batch} is unavailable on ROCm (not measured there); "
                "upscaling one frame at a time"
            )
        tried = []
        built = None
        size = batch
        for size in range(batch, 1, -1):
            # The asked-for size runs the whole check, for the warning's max
            # diff; the fallbacks stop at their first difference.
            built, problem, seen = self._buildBatch(size, stopEarly=size != batch)
            if built is not None:
                break
            tried.append((size, problem))
        if tried:
            where = f"at {self.width}x{self.height}"
            details = "; ".join(_sizeRuns(tried))
            if built is None:
                self._warnBatch(
                    f"no batch size from {batch} down to 2 runs within the "
                    f"tolerance of batch 1 {where} ({details}); upscaling one "
                    "frame at a time"
                )
            else:
                self._warnBatch(
                    f"batch={batch} does not run or differs from batch 1 by more "
                    f"than the tolerance {where} ({details}). Using batch={size}, "
                    "the largest size within it"
                )
        if built is None:
            return False
        note = f" (max abs diff {seen:.2e} on the startup test frames)" if seen else ""
        logAndPrint(
            f"{self.upscaleMethod}: batch {size} output may differ from batch 1 "
            f"slightly (rounding){note}"
        )
        # __call__ goes through the batch graph from here on.
        del self.cudaGraph, self.dummyOutput
        self.batchGraph, self.batchInput, self.batchOutput = built
        self.batchDone = torch.cuda.Event(blocking=True)
        self.maxBatch = size
        torch.cuda.empty_cache()
        return True

    def _buildBatch(self, size: int, stopEarly: bool):
        """``((graph, input, output), None, max abs diff)`` for a ``size``-frame
        graph that passes the check, else ``(None, why not, None)``."""
        scripted = any(
            isinstance(m, torch.jit.ScriptModule) for m in self.model.modules()
        )
        # As the per-frame warmup: TorchScript keeps the caller's grad mode (its
        # profiling executor specializes on it), every other model runs no_grad.
        gradMode = contextlib.nullcontext() if scripted else torch.no_grad()
        batchInput = batchOutput = batchGraph = None
        failure = None
        problem, seen = None, 0.0
        try:
            batchInput = (
                torch.zeros(
                    (size, 3, self.paddedHeight, self.paddedWidth),
                    device=checker.device,
                    dtype=self.dummyInput.dtype,
                )
                .contiguous()
                .to(memory_format=torch.channels_last)
            )
            # Eager passes load the batch shape's kernels and workspace before
            # capture (the per-frame graph above already did the lazy init); a
            # TorchScript model gets the per-frame warmup's three, so its
            # profiling executor has optimized the new shape before capture.
            waitForCaller(self.stream)
            with torch.cuda.stream(self.stream), gradMode:
                for _ in range(3 if scripted else 1):
                    self.model(batchInput)
                    self.stream.synchronize()
            batchGraph = torch.cuda.CUDAGraph()
            with (
                torch.inference_mode(),
                torch.cuda.graph(batchGraph, stream=self.stream),
            ):
                batchOutput = self.model(batchInput)
            self.stream.synchronize()
            problem, seen = self._batchCheck(
                batchGraph, batchInput, batchOutput, stopEarly
            )
        except Exception as error:
            # Only noted here: the live traceback holds the failed frames'
            # tensors, so the memory is released after the handler, with every
            # traceback in the exception chain dropped.
            with contextlib.suppress(Exception):
                self.stream.synchronize()
            failure = error
        if failure is not None:
            problem = _buildFailure(failure)
            _dropTracebacks(failure)
            failure = batchGraph = batchInput = batchOutput = None
            torch.cuda.empty_cache()
            return None, problem, None
        if problem is not None:
            batchGraph = batchInput = batchOutput = None
            torch.cuda.empty_cache()
            measured = "differs by" if stopEarly else "max abs diff"
            return None, f"output {measured} {seen:.2e}, first on the {problem}", None
        return (batchGraph, batchInput, batchOutput), None, seen

    def _warnBatch(self, message: str) -> bool:
        logAndPrint(f"{self.upscaleMethod}: {message}", "yellow")
        return False

    # The batch check's test frames, in the order they fill batches. A kernel that
    # rounds differently does not show on every content: flat and saturated
    # frames, and a third random seed, caught cases that one random frame passed.
    # Textured and flat frames alternate, so the frames of a batch differ in mean
    # and spread at every size: a model whose output depends on its batch's
    # statistics (frames mixing) then differs from batch 1.
    _TEST_FRAMES = (
        "random",
        "black",
        "third random",
        "white",
        "8-bit random",
        "grey",
        "horizontal gradient",
        "dark random",
        "smooth noise",
        "bright random",
        "vertical gradient",
    )
    # Tops up a short last group: flat frames, against the textured ones there.
    _FILLER_FRAMES = ("black", "white", "grey")

    def _testFrame(self, name: str):
        """Test frame ``name`` as ``[1, 3, H, W]`` at the padded input size."""
        height, width = self.paddedHeight, self.paddedWidth
        device = checker.device
        shape = (1, 3, height, width)

        def noise(seed, size=shape):
            generator = torch.Generator(device=device).manual_seed(seed)
            return torch.rand(size, generator=generator, device=device)

        match name:
            case "random":
                return noise(1)
            case "bright random":
                return noise(2) * 0.5 + 0.5
            case "third random":
                return noise(3)
            case "8-bit random":
                return (noise(4) * 255).floor() / 255
            case "dark random":
                return noise(5) * 0.05
            case "black":
                return torch.zeros(shape, device=device)
            case "white":
                return torch.ones(shape, device=device)
            case "grey":
                return torch.full(shape, 0.5, device=device)
            case "horizontal gradient":
                return torch.linspace(0, 1, width, device=device).expand(shape)
            case "vertical gradient":
                return (
                    torch.linspace(0, 1, height, device=device)
                    .view(1, 1, height, 1)
                    .expand(shape)
                )
            case "smooth noise":
                coarse = noise(6, (1, 3, max(height // 16, 1), max(width // 16, 1)))
                return torch.nn.functional.interpolate(
                    coarse, size=(height, width), mode="bilinear", align_corners=False
                )
        raise ValueError(f"unknown test frame {name!r}")

    @torch.inference_mode()
    def _batchCheck(self, batchGraph, batchInput, batchOutput, stopEarly=False):
        """``(where, max abs diff)``: the first test frame and slot whose output
        from the batch graph is more than ``BATCH_TOLERANCE`` from the per-frame
        graph's, or non-finite where that one is finite (or the reverse), else
        None; and the largest finite difference seen.

        The test frames go through the batch graph ``batch`` at a time, against
        their per-frame outputs (the last group topped up with flat frames); the
        first group runs a second time shifted by one slot; one more batch puts
        black next to white. Then one partial batch: slot 1 alone gets a new
        frame over stale slots. The comparisons stay on the GPU and are read once (after
        every batch with ``stopEarly``, which returns at the first failure), so
        the check costs about two forwards per test frame.
        """
        batch = batchInput.shape[0]
        tests = self._TEST_FRAMES
        inputs = torch.empty_like(batchInput)
        references = torch.empty_like(batchOutput)
        fails, diffs, labels = [], [], []

        def reference(frame, into):
            self.dummyInput.copy_(frame)
            self.cudaGraph.replay()
            into.copy_(self.dummyOutput)

        def check(slot, expected, label):
            got = batchOutput[slot : slot + 1].float()
            want = expected.float()
            finite = got.isfinite() & want.isfinite()
            diff = torch.where(finite, (got - want).abs(), 0).amax()
            # NaN where both are NaN, or the same inf, is the per-frame result.
            stray = ~finite & (got != want) & ~(got.isnan() & want.isnan())
            fails.append((diff > BATCH_TOLERANCE) | stray.any())
            diffs.append(diff)
            labels.append(label)

        def result(upTo):
            flags = torch.stack(fails[:upTo])
            amounts = torch.stack(diffs[:upTo])
            # One blocking wait (no spin), then a host read.
            done = torch.cuda.Event(blocking=True)
            done.record(self.stream)
            done.synchronize()
            flags, amounts = flags.cpu(), amounts.cpu()
            seen = float(amounts.max())
            if not flags.any():
                return None, seen
            first = int(flags.nonzero()[0])
            label = labels[first]
            if float(amounts[first]) <= BATCH_TOLERANCE:
                label += ", not finite where batch 1 is (or the reverse)"
            return label, seen

        groups = [list(tests[i : i + batch]) for i in range(0, len(tests), batch)]
        # A short last group is topped up with flat frames, and one more batch
        # puts black and white side by side (then the rest), so the widest
        # contrast in mean is checked at every size.
        filler = self._FILLER_FRAMES
        groups[-1] += [filler[i % len(filler)] for i in range(batch - len(groups[-1]))]
        contrast = ["black", "white"] + [
            n for n in tests if n not in ("black", "white")
        ]
        groups.append([contrast[i % len(contrast)] for i in range(batch)])

        with torch.cuda.stream(self.stream):
            for index, names in enumerate(groups):
                for slot, name in enumerate(names):
                    inputs[slot : slot + 1].copy_(self._testFrame(name))
                    reference(inputs[slot : slot + 1], references[slot : slot + 1])
                # The first group also runs shifted by one slot: the same frames
                # in other slot positions, next to other frames.
                shifts = (0, 1) if index == 0 and batch > 1 else (0,)
                for shift in shifts:
                    for slot in range(batch):
                        source = (slot + shift) % batch
                        batchInput[slot : slot + 1].copy_(inputs[source : source + 1])
                    batchGraph.replay()
                    for slot in range(batch):
                        source = (slot + shift) % batch
                        check(
                            slot,
                            references[source : source + 1],
                            f"{names[source]} test frame (slot {slot + 1})",
                        )
                    if stopEarly:
                        found = result(len(fails))
                        if found[0] is not None:
                            return found
            # A partial batch: slot 1 changes, the others keep stale frames.
            batchInput[0:1].copy_(self._testFrame(tests[0]).flip(-1))
            reference(batchInput[0:1], references[0:1])
            batchGraph.replay()
            check(
                0,
                references[0:1],
                f"flipped {tests[0]} test frame (partial batch)",
            )
            return result(len(fails))

    @torch.inference_mode()
    def processBatch(self, frames: list) -> list:
        """Upscale ``frames`` (each ``[1, 3, H, W]``, as ``__call__`` takes them)
        in one forward. Returns one finished output per frame, in order, shaped
        and strided as the per-frame path returns them; the values may differ
        from it slightly (rounding; checked at startup to stay within
        ``BATCH_TOLERANCE`` on test frames). Fewer frames than ``maxBatch`` run
        the same graph; the spare slots hold stale frames whose outputs are
        dropped (the check refuses a model that mixes the frames of a batch)."""
        count = len(frames)
        if not 1 <= count <= self.maxBatch:
            raise ValueError(
                f"processBatch takes 1 to {self.maxBatch} frames, got {count}"
            )
        if self.maxBatch == 1:
            return [self(frames[0], None)]
        padded = self.padding[1] or self.padding[3]
        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            for index, frame in enumerate(frames):
                if padded:
                    frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
                self.batchInput[index : index + 1].copy_(
                    frame.to(dtype=self.batchInput.dtype), non_blocking=True
                )
        self.normStream.synchronize()
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.batchGraph.replay()
            if padded:
                # As __call__: crop, then one fresh contiguous copy per frame.
                outputs = [
                    self.batchOutput[
                        index : index + 1,
                        :,
                        : self.height * self.upscaleFactor,
                        : self.width * self.upscaleFactor,
                    ].contiguous()
                    for index in range(count)
                ]
            else:
                # One fresh copy (the graph rewrites batchOutput next call); the
                # frames are views of it, strided as __call__'s clone is.
                outputs = list(self.batchOutput[:count].clone().split(1))
        # Before handing on (the writer copies on its own stream), and as a
        # blocking wait: stream.synchronize() spin-waits a CPU core through the
        # whole N-frame forward (cyte 720p batch 4: +8% process cpu-s; with the
        # blocking event, 31% below batch 1, at -0.4% fps).
        self.batchDone.record(self.stream)
        self.batchDone.synchronize()
        return outputs


class UniversalPytorchMPS:
    """
    Apple Silicon (MPS) PyTorch upscaler. Mirrors UniversalPytorch but without
    CUDA streams / CUDA graphs, since MPS does not support them. Shares .pth
    weights with the CUDA path — the "-mps" suffix on upscaleMethod is stripped
    before resolving model filenames.
    """

    def __init__(
        self,
        upscaleMethod: str = "shufflecugan-mps",
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
        customModel: str = None,
        compileMode: str = "default",
    ):
        self.upscaleMethod = upscaleMethod
        self.baseMethod = upscaleMethod.replace("-mps", "")
        self.upscaleFactor = upscaleFactor
        self.half = half
        self.width = width
        self.height = height
        self.customModel = customModel
        self.compileMode = compileMode
        self.device = torch.device("mps")
        self.dtype = torch.float16 if self.half else torch.float32

        self.handleModel()

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading MPS upscale model: {self.upscaleMethod}..."}
            )

        from src.spandrelCompat import UnsupportedDtypeError

        if not self.customModel:
            self.filename = modelsMap(
                self.baseMethod, self.upscaleFactor, modelType="pth"
            )
            modelPath = resolveWeightPath(
                self.baseMethod,
                self.filename,
                upscaleFactor=self.upscaleFactor,
            )
        else:
            if not os.path.isfile(self.customModel):
                raise FileNotFoundError(
                    f"Custom model file {self.customModel} not found"
                )
            modelPath = self.customModel

        self.model = _loadUpscaleArch(
            self.baseMethod, self.upscaleFactor, modelPath, self.customModel
        )

        if self.half:
            try:
                self.model = self.model.half()
            except UnsupportedDtypeError as e:
                logging.error(f"Model does not support half precision on MPS: {e}")
                self.model = self.model.float()
                self.half = False
                self.dtype = torch.float32
            except Exception as e:
                logging.error(f"Error converting model to half precision on MPS: {e}")
                self.model = self.model.float()
                self.half = False
                self.dtype = torch.float32

        self.model = self.model.to(self.device)

        if self.compileMode != "default":
            # torch.compile on MPS is unstable as of torch 2.11 — warn and skip.
            logAndPrint(
                f"compileMode '{self.compileMode}' ignored on MPS backend (unsupported).",
                "yellow",
            )
            self.compileMode = "default"

        # RealCUGAN-family archs (fallin_*, shufflecugan, aniscale2) need both
        # input dims divisible by 4; detect the requirement and reflect-pad to it,
        # cropping the surplus off the output. Fully-conv archs report 1 (no pad).
        from src.upscale._shared import calculatePadding, resolveRequiredMultiple

        self.requiredMultiple = resolveRequiredMultiple(
            self.baseMethod,
            self.customModel,
            lambda: _torchProbe(
                self.model, self.device, self.dtype, channelsLast=False
            ),
        )

        self.padding = calculatePadding(self.width, self.height, self.requiredMultiple)
        self.paddedWidth = self.width + self.padding[1]
        self.paddedHeight = self.height + self.padding[3]

        # Warm-up to force MPS kernel compilation before the first real frame.
        with torch.inference_mode():
            dummy = torch.zeros(
                (1, 3, self.paddedHeight, self.paddedWidth),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(2):
                _ = self.model(dummy)
            torch.mps.synchronize()

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor, nextFrame=None) -> torch.Tensor:
        if frame.device != self.device or frame.dtype != self.dtype:
            frame = frame.to(device=self.device, dtype=self.dtype)
        if self.padding[1] or self.padding[3]:
            frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
        output = self.model(frame)
        torch.mps.synchronize()
        if self.padding[1] or self.padding[3]:
            output = output[
                :,
                :,
                : self.height * self.upscaleFactor,
                : self.width * self.upscaleFactor,
            ]
        return output.cpu()


class UniversalPytorchROCm:
    """
    AMD ROCm (HIP) PyTorch upscaler. Eager, no CUDA graphs or custom streams:
    HIP graphs are less mature than CUDA graphs across the RDNA/CDNA range,
    so this mirrors UniversalPytorchMPS's eager path but stays on the
    torch.cuda (HIP) device and returns GPU tensors like the CUDA path.

    Shares .pth weights with the CUDA path — the "-rocm" suffix is stripped
    before resolving model filenames.
    """

    def __init__(
        self,
        upscaleMethod: str = "shufflecugan-rocm",
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
        customModel: str = None,
        compileMode: str = "default",
    ):
        self.upscaleMethod = upscaleMethod
        self.baseMethod = upscaleMethod.replace("-rocm", "")
        self.upscaleFactor = upscaleFactor
        self.half = half
        self.width = width
        self.height = height
        self.customModel = customModel
        self.compileMode = compileMode
        self.device = checker.device
        self.dtype = torch.float16 if self.half else torch.float32

        self.handleModel()

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading ROCm upscale model: {self.upscaleMethod}..."}
            )

        from src.spandrelCompat import UnsupportedDtypeError

        if not self.customModel:
            self.filename = modelsMap(
                self.baseMethod, self.upscaleFactor, modelType="pth"
            )
            modelPath = resolveWeightPath(
                self.baseMethod,
                self.filename,
                upscaleFactor=self.upscaleFactor,
            )
        else:
            if not os.path.isfile(self.customModel):
                raise FileNotFoundError(
                    f"Custom model file {self.customModel} not found"
                )
            modelPath = self.customModel

        self.model = _loadUpscaleArch(
            self.baseMethod, self.upscaleFactor, modelPath, self.customModel
        )

        if self.half:
            try:
                self.model = self.model.half()
            except UnsupportedDtypeError as e:
                logging.error(f"Model does not support half precision on ROCm: {e}")
                self.model = self.model.float()
                self.half = False
                self.dtype = torch.float32
            except Exception as e:
                logging.error(f"Error converting model to half precision on ROCm: {e}")
                self.model = self.model.float()
                self.half = False
                self.dtype = torch.float32

        self.model = self.model.to(self.device)

        self.model = ModelOptimizer(
            self.model,
            torch.float16 if self.half else torch.float32,
            memoryFormat=torch.channels_last,
        ).optimizeModel()

        if self.compileMode != "default":
            logAndPrint(
                f"compileMode '{self.compileMode}' ignored on ROCm backend (unsupported).",
                "yellow",
            )
            self.compileMode = "default"

        from src.upscale._shared import calculatePadding, resolveRequiredMultiple

        self.requiredMultiple = resolveRequiredMultiple(
            self.baseMethod,
            self.customModel,
            lambda: _torchProbe(self.model, self.device, self.dtype, channelsLast=True),
        )

        self.padding = calculatePadding(self.width, self.height, self.requiredMultiple)

        with torch.inference_mode():
            dummy = (
                torch.zeros(
                    (
                        1,
                        3,
                        self.height + self.padding[3],
                        self.width + self.padding[1],
                    ),
                    device=self.device,
                    dtype=self.dtype,
                )
                .contiguous()
                .to(memory_format=torch.channels_last)
            )
            for _ in range(2):
                _ = self.model(dummy)
            if self.device.type == "cuda":
                torch.cuda.synchronize()

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor, nextFrame=None) -> torch.Tensor:
        if frame.device != self.device or frame.dtype != self.dtype:
            frame = frame.to(device=self.device, dtype=self.dtype)
            frame = frame.to(memory_format=torch.channels_last)
        if self.padding[1] or self.padding[3]:
            frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
        output = self.model(frame)
        if self.padding[1] or self.padding[3]:
            output = output[
                :,
                :,
                : self.height * self.upscaleFactor,
                : self.width * self.upscaleFactor,
            ].contiguous()
        # Sync after the crop: the writer copies on its own stream and never
        # waits on ours.
        if self.device.type == "cuda":
            torch.cuda.current_stream().synchronize()
        return output
