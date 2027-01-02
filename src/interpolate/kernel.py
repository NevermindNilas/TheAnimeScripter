"""The `-kernel` interpolate backend: RIFE, DistilDRBA and GMFSS on the tas-kernels package's CUDA kernels.

    driver = RifeKernel(half, width, height, "rife4.25-kernel", interpolateFactor=2)   # RifeCuda's contract
    driver(frame, sink, framesToInsert, timesteps); driver.cacheFrameReset(frame)
    driver = DrbaKernel(half, width, height, "distildrba-kernel", interpolateFactor=2) # DistilDRBACuda's contract
    driver(frame, nextFrame, sink, framesToInsert, timesteps); driver.cacheFrameReset(frame)
    driver = buildGmfss(half, width, height, "gmfss-kernel", interpolateFactor=2)      # RifeKernel's contract

A `-kernel` method reads the CUDA method's weights and runs TAS's fast RIFE path (per-pair encode,
per-timestep flow, flow caching) as hand-written kernels; tas_kernels.rife pads, rolls the frame
slots and allocates fresh outputs itself. Warp coordinates, accumulated flow and the final blend are
fp32 in both precisions (TAS's own fp16 paths build an fp16 sampling grid, which flickers on slow
pans), so the output differs from RifeCuda's fp16 output by design and is closer to its fp32 output.

What the drivers rely on (tas_kernels.rife):
  * reset() / pair() ENQUEUE kernels on the current stream that read the caller's frame: the driver's
    stream waits for the caller's first, and is synchronized before the call returns (every path
    below does), so the frame is no longer read afterwards.
  * flows(ts) returns new [1, 3, H, W] tensors (each bit-identical to flow(t)), the pair's steps
    running concurrently on streams joined back into the current one; the sink may keep them.
  * rife4.26-ultra shares rife4.26-heavy's weights: the variant name is always passed.
  * RIFE frames above 1920x1080 (both dimensions) run at scale 0.5 in fp32, TAS's rule (_uhdScale);
    RIFE 4.17 to 4.26 (not ultra) instead run the network on half-size frames in the chosen precision and
    warp the full-size ones (tas_kernels.rife.shrinksAt, tas-kernels 0.9.2+; not on AMD);
    DistilDRBA above 1920x1080 (either dimension) at scale 0.5 with /128 replicate padding (TAS pads
    /64 there, which misaligns v1 and makes lite raise).
  * DrbaModel.pair(frame, next) takes I1 from the previous call's next frame (cached image and
    features) unless fresh=True; DrbaKernel passes fresh=True whenever `frame` is not the tensor it
    was handed as the previous nextFrame.

GMFSS (Fortuna union) exists only here: TAS has no PyTorch method for it, so where the kernels cannot
run buildGmfss() raises instead of picking another model. tas_kernels.gmfss (0.6.0+) has RifeModel's
reset() / pair() / flows() contract, except that flows() runs the timesteps one after another.
--ensemble, --dynamic_scale and --static_step do not apply to it. gmfss_int8-kernel is the same
weights with the fusion network (GridNet) in int8: 17-33% less time, ~52 dB from gmfss-kernel's output.
Above 1920x1080 both compute the optical flow at half resolution (the model's default).
neuflow-kernel and neuflow_int8-kernel are the same GMFSS with NeuFlow v2 in place of GMFlow, its optical
flow network (tas-kernels 0.9.0+), and a fusion network fine-tuned on NeuFlow's motion with a GAN. Both are in
one file; the other three networks come from GMFSS's weights.
neuflow-ultra-kernel and neuflow-ultra_int8-kernel (tas-kernels 0.9.0+) are its quality mode: the flow network
runs on four flips of the pair, whose flows are averaged, and RIFE's frame comes from rife4.26-ultra instead of
RIFE 4.6, on rife4.26-heavy's weights. About 1.7x the time of neuflow-kernel at 1080p 2x.

rife4.26_int8-kernel is rife4.26-kernel with the residual convs of its fine blocks in int8 (about 9% less
model time at 1080p 2x). tas_kernels runs a pair in int8 only when one frame is inserted in it; several at
once stay on the fp16 kernels, which are faster there. It needs fp16 frames and a tas-kernels that has it;
otherwise RifeKernel warns and builds rife4.26-kernel.

Settings the kernels do not implement (--ensemble, --dynamic_scale, --static_step) make buildRife()
(the interpolate factory and motion blur) build the CUDA method instead: kernelFallbackReason() says why.
"""

import importlib
import os

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.interpolate._timesteps import interpolateTimestep
from src.model.download import resolveWeightDir, resolveWeightPath
from src.model.registry import modelsMap
from src.upscale.kernel import KERNEL_SUFFIX, finishStream, readStateDict

if ADOBE:
    from src.server.aeComms import progressState

INT8_SUFFIX = "_int8"  # rife4.26_int8-kernel: rife4.26's weights, partly in int8
# At most this many outputs are computed before they go to the sink: flows() runs them concurrently,
# and a long smooth-dedup gap goes out in chunks instead of all at once.
CHUNK = 8
# src/interpolate/rife.py: the only methods --static_step applies to
_STATIC_STEP_METHODS = ("rife4.6", "rife4.15", "rife4.15-lite")
# The files of gmfss-fortuna-union.zip that GmfssModel reads (the zip's *_base.pkl are unused)
GMFSS_WEIGHTS = (
    "flownet.pkl",
    "feat_union.pkl",
    "metric_union.pkl",
    "fusionnet_union.pkl",
    "rife.pkl",
)
# What neuflow-kernel still takes from it: its own file has the optical flow and the fusion network
NEUFLOW_GMFSS_WEIGHTS = ("feat_union.pkl", "metric_union.pkl", "rife.pkl")
# neuflow-ultra-kernel runs RIFE 4.26 heavy in place of the zip's RIFE 4.6
ULTRA_GMFSS_WEIGHTS = ("feat_union.pkl", "metric_union.pkl")


def baseMethod(interpolateMethod: str) -> str:
    """'rife4.25-kernel' -> 'rife4.25', 'rife4.26_int8-kernel' -> 'rife4.26' (TAS's tables key on
    the base name). Only RIFE methods drop `_int8` here."""
    base = interpolateMethod.removesuffix(KERNEL_SUFFIX)
    return base.removesuffix(INT8_SUFFIX) if base.startswith("rife") else base


def kernelFallbackReason(
    interpolateMethod: str,
    ensemble: bool = False,
    dynamicScale: bool = False,
    staticStep: bool = False,
) -> str | None:
    """Why a `-kernel` interpolate method must run TAS's CUDA driver instead (None: the kernels cover it).

    Called with the stage's settings after the validator resolved them.
    """
    base = baseMethod(interpolateMethod)
    if base.startswith(("gmfss", "neuflow", "distildrba")):
        return None  # they have none of these options
    if ensemble:
        return "--ensemble (a second, swapped evaluation of every block) is not implemented by the kernels"
    if dynamicScale:
        return "--dynamic_scale (a per-pair pyramid scale) is not implemented by the kernels"
    if staticStep and base in _STATIC_STEP_METHODS:
        return "--static_step (TAS's reference arch) is not implemented by the kernels"
    return None


def buildRife(
    half,
    width,
    height,
    interpolateMethod,
    interpolateFactor=2,
    ensemble=False,
    dynamicScale=False,
    staticStep=False,
    compileMode="default",
):
    """A RifeKernel for a RIFE `-kernel` method, or the CUDA method's RifeCuda (with a warning) when
    the kernels cannot run here or the settings need TAS's CUDA path. Shared by the interpolate
    factory and motion blur."""
    # looked up at call time: the fallback tests patch these
    from src.upscale.kernel import kernelUnavailableReason

    reason = kernelUnavailableReason() or kernelFallbackReason(
        interpolateMethod, ensemble, dynamicScale, staticStep
    )
    if reason is None:
        try:
            return RifeKernel(half, width, height, interpolateMethod, interpolateFactor)
        except (ValueError, RuntimeError) as error:
            reason = str(error)
    from src.infra.logAndPrint import logWarning
    from src.interpolate.rife import RifeCuda

    base = baseMethod(interpolateMethod)
    logWarning(f"{interpolateMethod} cannot run here: {reason}. Using {base} instead.")
    return RifeCuda(
        half,
        width,
        height,
        base,
        ensemble,
        interpolateFactor,
        dynamicScale,
        staticStep,
        compileMode=compileMode,
    )


def _requireNeuflow():
    """RuntimeError when the installed tas-kernels predates GmfssModel(flow="neuflow")."""
    version = importlib.import_module("tas_kernels").__version__
    if tuple(int(part) for part in version.split(".")[:2]) < (0, 9):
        raise RuntimeError(
            f"the installed tas-kernels {version} is older than 0.9.0 and has no NeuFlow"
        )


def _loadNeuflowGmfss(members=NEUFLOW_GMFSS_WEIGHTS) -> dict:
    """neuflow*'s state dicts: "neuflow" and "fusionnet_union" from its own file, ``members`` from GMFSS's."""
    folder = resolveWeightDir("gmfss", members)
    weights = {
        name.removesuffix(".pkl"): readStateDict(
            os.path.join(folder, name), trusted=True
        )
        for name in members
    }
    path = resolveWeightPath("neuflow", modelsMap("neuflow"))
    weights.update(readStateDict(path, trusted=True))
    return weights


def buildGmfss(half, width, height, interpolateMethod, interpolateFactor=2):
    """A GmfssKernel, or a RuntimeError saying why GMFSS cannot run here (it has no other backend)."""
    from src.upscale.kernel import kernelUnavailableReason

    reason = kernelUnavailableReason()
    if reason is None:
        try:
            return GmfssKernel(
                half, width, height, interpolateMethod, interpolateFactor
            )
        except ImportError:
            reason = "the installed tas-kernels is older than 0.6.0 and has no GMFSS"
        except (ValueError, RuntimeError) as error:
            reason = str(error)
    raise RuntimeError(
        f"{interpolateMethod} cannot run here: {reason}. GMFSS has no other backend; use a RIFE "
        "method instead, e.g. --interpolate rife4.26."
    )


def _loadStateDict(interpolateMethod: str) -> dict:
    """The CUDA method's weight file, read the way its CUDA class reads it."""
    base = baseMethod(interpolateMethod)
    filename = modelsMap(base)  # rife4.26-ultra -> rife4.26-heavy's file
    if base.startswith("distildrba"):
        path = resolveWeightPath(base, filename)
    else:
        path = resolveWeightPath("rife", filename, downloadModel=base)
    return readStateDict(path, trusted=True)


class _KernelDriver:
    """What the kernel drivers share: model loading, frame conversion, emitting a gap."""

    interpolateMethod: str
    model: object
    stream: torch.cuda.Stream

    def _status(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading interpolation model: {self.interpolateMethod}..."}
            )

    def _frame(self, frame):
        """The frame on the model's device and dtype, contiguous NCHW (usually the same tensor)."""
        frame = frame.to(
            device=self.model.device, dtype=self.model.dtype, non_blocking=True
        )
        return frame.contiguous()

    def _emit(self, interpQueue, framesToInsert, timesteps):
        """flows() over the gap's timesteps in chunks of CHUNK; each chunk is finished before its
        frames go to the sink, in ascending time order, outside the private stream context."""
        ts = [
            interpolateTimestep(i, framesToInsert, timesteps)
            for i in range(framesToInsert)
        ]
        for k in range(0, len(ts), CHUNK):
            with torch.cuda.stream(self.stream):
                outputs = self.model.flows(ts[k : k + CHUNK])
            finishStream(self.stream)
            for output in outputs:
                interpQueue.put(output)


class _PairDriver(_KernelDriver):
    """RifeCuda's contract on a model with reset() / pair() / flows(): the previous frame is frame 0."""

    firstRun: bool

    @torch.inference_mode()
    def cacheFrameReset(self, frame):
        """Scene cut: `frame` becomes the anchor; nothing is emitted."""
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.model.reset(self._frame(frame))
        finishStream(self.stream)
        self.firstRun = False

    @torch.inference_mode()
    def __call__(self, frame, interpQueue, framesToInsert: int = 2, timesteps=None):
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            paired = self.model.pair(
                self._frame(frame)
            )  # False: the first frame only seeds
        if self.firstRun or not paired:
            self.firstRun = False
            finishStream(self.stream)
            return
        if framesToInsert:
            self._emit(interpQueue, framesToInsert, timesteps)
        else:
            # the read of `frame` queued by pair() must finish
            finishStream(self.stream)


def loadInt8Rife(stateDict, height, width, half, variant):
    """The int8 RifeModel, or why there is none: ``(model, None)`` or ``(None, reason)``."""
    if not half:
        return None, (
            "it needs fp16 frames (--precision fp32, or frames above 1920x1080 with a tas-kernels older than 0.9.2, run in fp32)"
        )
    try:
        importlib.import_module("tas_kernels.rife_int8")
    except ImportError:
        return None, "the installed tas-kernels has no int8 RIFE kernels"
    RifeModel = importlib.import_module("tas_kernels.rife").RifeModel
    try:
        return RifeModel(
            stateDict, height, width, half=True, variant=variant, int8=True
        ), None
    except ValueError as error:
        return None, str(error)


class RifeKernel(_PairDriver):
    """RIFE 4.x / rife_elexor / rife4.26-ultra with RifeCuda's contract. Raises ValueError (a
    checkpoint or size the kernels do not cover) or RuntimeError (no usable GPU / library)."""

    temporalWindow = (0, 0)

    def __init__(self, half, width, height, interpolateMethod, interpolateFactor=2):
        # imported by name: the wheel holds compiled modules only, with no stubs
        kernels = importlib.import_module("tas_kernels.rife")
        RifeModel = kernels.RifeModel

        self.interpolateMethod = interpolateMethod
        self.interpolateFactor = interpolateFactor
        self.width, self.height = width, height
        self._status()
        base = baseMethod(interpolateMethod)
        shrinksAt = getattr(kernels, "shrinksAt", None)
        # RifeCuda's _uhdScale: scale 0.5 in fp32. Not for the methods whose network the kernels run on
        # half-size frames there (RifeModel's default, tas-kernels 0.9.2+): it then sees 1080p at 4K
        if (
            width > 1920
            and height > 1080
            and not (shrinksAt and shrinksAt(base, height, width))
        ):
            half = False
        self.half = half
        stateDict = _loadStateDict(interpolateMethod)
        self.model = None
        if interpolateMethod.endswith(INT8_SUFFIX + KERNEL_SUFFIX):
            from src.infra.logAndPrint import logWarning

            self.model, reason = loadInt8Rife(stateDict, height, width, half, base)
            if self.model is None:
                logWarning(
                    f"{interpolateMethod} cannot run in int8: {reason}. Using the "
                    f"{base}{KERNEL_SUFFIX} kernels instead."
                )
            elif interpolateFactor > 2:
                logWarning(
                    f"{interpolateMethod} uses int8 only where one frame is inserted between "
                    f"two (2x); at {interpolateFactor}x the other pairs run like {base}{KERNEL_SUFFIX}."
                )
        if self.model is None:
            self.model = RifeModel(stateDict, height, width, half=half, variant=base)
        del stateDict
        self.dType = self.model.dtype
        self.stream = torch.cuda.Stream()
        self.firstRun = True
        # RifeCuda's flag; src/motionBlur.py windows RifeKernel by its class instead (any timesteps)
        self.useGraph = False


class GmfssKernel(_PairDriver):
    """GMFSS Fortuna union, with GMFlow or NeuFlow v2 (neuflow*), with RifeKernel's contract. Build it
    with buildGmfss()."""

    temporalWindow = (0, 0)

    def __init__(self, half, width, height, interpolateMethod, interpolateFactor=2):
        GmfssModel = importlib.import_module("tas_kernels.gmfss").GmfssModel

        self.interpolateMethod = interpolateMethod
        self.interpolateFactor = interpolateFactor
        self.width, self.height, self.half = width, height, half
        self._status()
        base = baseMethod(interpolateMethod)
        if base.startswith("neuflow"):
            _requireNeuflow()
            if base.startswith("neuflow-ultra"):
                weights = _loadNeuflowGmfss(ULTRA_GMFSS_WEIGHTS)
                flow = {
                    "flow": "neuflow",
                    "ultra": True,
                    "rifeWeights": _loadStateDict("rife4.26-heavy-kernel"),
                }
            else:
                weights, flow = _loadNeuflowGmfss(), {"flow": "neuflow"}
        else:
            weights, flow = resolveWeightDir("gmfss", GMFSS_WEIGHTS), {}
        # the flow runs at scale 0.5 above 1920x1080 (either dimension), the model's own rule
        self.model = GmfssModel(
            weights,
            height,
            width,
            half=half,
            gridInt8=base.endswith(INT8_SUFFIX),
            **flow,
        )
        self.dType = self.model.dtype
        self.stream = torch.cuda.Stream()
        self.firstRun = True


class DrbaKernel(_KernelDriver):
    """DistilDRBA / DistilDRBA-lite with DistilDRBACuda's contract (frame + next frame)."""

    temporalWindow = (0, 1)

    def __init__(self, half, width, height, interpolateMethod, interpolateFactor=2):
        DrbaModel = importlib.import_module("tas_kernels.rife").DrbaModel

        self.interpolateMethod = interpolateMethod
        self.interpolateFactor = interpolateFactor
        self.width, self.height, self.half = width, height, half
        self._status()
        # earlySteps (a 4th frame slot for t < 0.5) stays on: smooth dedup and fractional factors ask
        # for early timesteps.
        self.model = DrbaModel(
            _loadStateDict(interpolateMethod),
            height,
            width,
            half=half,
            variant=baseMethod(interpolateMethod),
        )
        self.dType = self.model.dtype
        self.stream = torch.cuda.Stream()
        self.firstRun = True
        self._lastNext = (
            None  # the previous call's nextFrame: the model cached it as the next I1
        )

    @torch.inference_mode()
    def cacheFrameReset(self, frame):
        """Scene cut: I0 = Iprev = frame, every cached frame dropped; nothing is emitted."""
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.model.reset(self._frame(frame))
        finishStream(self.stream)
        self.firstRun = False
        self._lastNext = None

    @torch.inference_mode()
    def cacheFrame(self, frame):
        """DistilDRBACuda.cacheFrame: advance to `frame` without output."""
        self(frame, None, None, 0, None)

    @torch.inference_mode()
    def __call__(
        self, frame, nextFrame, interpQueue, framesToInsert: int = 2, timesteps=None
    ):
        if nextFrame is not None and nextFrame.shape[-2:] != frame.shape[-2:]:
            raise RuntimeError(
                f"DistilDRBA got a next frame of {tuple(nextFrame.shape[-2:])} against a current "
                f"frame of {tuple(frame.shape[-2:])}; the caller must supply the neighbour in the "
                "same domain."
            )
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            x = self._frame(frame)
            if self.firstRun:
                self.model.reset(x)  # TAS: I0 = Iprev = I1, nothing emitted
                paired = False
            else:
                # I2 = nextFrame (None at the end of the stream or before a cut: I2 = I1)
                fresh = frame is not self._lastNext
                paired = self.model.pair(
                    x,
                    None if nextFrame is None else self._frame(nextFrame),
                    fresh=fresh,
                )
        self._lastNext = nextFrame
        if not paired:
            self.firstRun = False
            finishStream(self.stream)
            return
        if framesToInsert:
            # t >= 0.5: (I0, I1, I2) at t; t < 0.5: (Iprev, I0, I1) at 1 + t (TAS's _drbaStep)
            self._emit(interpQueue, framesToInsert, timesteps)
        else:
            finishStream(self.stream)
