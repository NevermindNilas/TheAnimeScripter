"""TemporalFix restore drivers (``--restore temporalfix``).

TemporalFix (pifroggi, https://github.com/pifroggi/vs_temporalfix) removes the
frame-to-frame flicker a single-image model leaves behind (wiggling lines,
fizzling texture) by aligning the three frames on either side of each frame to
it and averaging what agrees. ``arch.py`` is the network; this module feeds it.

Window. The stage declares ``temporalWindow = (3, 3)`` and ``takesWindow``, so
the pipeline hands each frame with up to three frames before it and three after
it in the same shot (``src/io/frameWindow.py``: neither side crosses a scene cut
or the stream ends). The missing offsets are reflected about the shot's ends,
the rule upstream's ``gen_shifts`` applies at the clip ends: offset -k at the
first frame is frame +k. For a shot of four or more frames that is exactly
upstream's padding; a shorter shot keeps reflecting inside itself (a one-frame
shot is seven copies of itself).

Encode once. The network's encoder (``Head``) is a function of one frame, so
each frame is encoded once, when it first enters a window, and its features are
reused by the six other windows it is part of (the idea of herlegon's
py_temporalfix, MIT). Entries are matched by the identity of the frame tensor
the pipeline handed in: the ring keeps that object alive while it is in a
window, and the cache keeps a reference too, so an identity is never recycled.
Encoding is always one frame per call, so the result does not depend on where
a shot starts.

Strength. ``strength`` (0-3, default 2) picks between four checkpoints;
a fractional strength is a linear blend of the two around it, as upstream does.
Strength 0 is the input unchanged (``TemporalFixIdentity``).
"""

import importlib
import logging
import math
import os
from collections import OrderedDict

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.infra.isCudaInit import CudaChecker
from src.infra.logAndPrint import logAndPrint
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap

if ADOBE:
    from src.server.aeComms import progressState

checker = CudaChecker()

DEFAULT_STRENGTH = 2.0
MAX_STRENGTH = 3.0
RADIUS = 3
WINDOW = 2 * RADIUS + 1
# The checkpoint for each whole strength, by its registry name (modelsMap).
CHECKPOINTS = {level: f"temporalfix_s{level}" for level in range(4)}
# Bump when the exported TensorRT graphs change: it is in the engine names.
EXPORT_TAG = "tf2"


def roundStrength(strength) -> float:
    """Upstream's rounding: two decimals."""
    return round(float(strength), 2)


def strengthLabel(strength) -> str:
    """``1.5`` / ``2`` for names and messages."""
    from src.pipeline.stages import formatStrength

    return formatStrength(strength)


def _reflect(offset: int, low: int, high: int) -> int:
    """``offset`` reflected into ``[low, high]`` (``low <= 0 <= high``) about
    its ends, repeatedly, without repeating an end frame."""
    if low == high:
        return low
    period = 2 * (high - low)
    step = (offset - low) % period
    return low + (step if step <= high - low else period - step)


def windowOffsets(pastCount: int, aheadCount: int) -> list[int]:
    """The frame each of the seven window slots reads, as an offset from the
    centre, given how many frames exist before (``pastCount``) and after
    (``aheadCount``) it in its shot. Chronological, centre at index 3."""
    return [
        _reflect(offset, -pastCount, aheadCount)
        for offset in range(-RADIUS, RADIUS + 1)
    ]


def _loadCheckpoint(level: int) -> dict:
    name = CHECKPOINTS[level]
    path = resolveWeightPath(name, modelsMap(name))
    return torch.load(path, map_location="cpu", weights_only=True)


def loadStrengthState(strength: float) -> OrderedDict:
    """The state dict for ``strength``: one checkpoint for a whole strength, a
    linear blend of the two around it otherwise (float tensors only, in fp32
    on the CPU, before any cast)."""
    strength = roundStrength(strength)
    lower, upper = math.floor(strength), math.ceil(strength)
    lowerState = _loadCheckpoint(lower)
    if lower == upper:
        return OrderedDict(lowerState)
    upperState = _loadCheckpoint(upper)
    weight = strength - lower
    return OrderedDict(
        (
            key,
            torch.lerp(value, upperState[key], weight)
            if torch.is_floating_point(value)
            else value,
        )
        for key, value in lowerState.items()
    )


def buildModel(strength: float, height: int, width: int, fixedSize: bool = True):
    """The fp32 CPU network at ``strength``, sized for ``height`` x ``width``.

    ``fixedSize=False`` precomputes no sampling grids (they are built in the
    graph from the input size, with the same values): the TensorRT export,
    whose engine would otherwise carry them as constants.
    """
    from src.extraArches.temporalfix.arch import temporalfix_arch

    model = temporalfix_arch(
        fixed_hw=(height, width) if fixedSize else None,
        conf_thresh=0.6,
        min_support=1,
        gate_slope=12.0,
        count_slope=4.0,
    )
    model.load_state_dict(loadStrengthState(strength), strict=True)
    return model.eval()


class _Entry:
    __slots__ = ("source", "frame", "feat")

    def __init__(self, source, frame, feat):
        self.source = source  # the tensor the pipeline handed in
        self.frame = frame  # on the device, in the model dtype, clamped to [0, 1]
        self.feat = feat  # the encoder's output for it


class TemporalFixIdentity:
    """Strength 0: the frame, unchanged (upstream returns the clip as it is)."""

    temporalWindow = (0, 0)

    def __init__(self):
        logAndPrint("temporalfix strength 0 leaves the frames unchanged.", "yellow")

    def __call__(self, frame):
        return frame


class _TemporalFixBase:
    """Window assembly and the encode-once cache; subclasses run the network."""

    temporalWindow = (RADIUS, RADIUS)
    takesWindow = True

    def __init__(self, strength: float, half: bool, width: int, height: int):
        self.strength = roundStrength(strength)
        self.half = half
        self.width = width
        self.height = height
        self.dtype = torch.float16 if half else torch.float32
        self.device = checker.device
        self._cache: list[_Entry] = []
        if ADOBE:
            progressState.update(
                {
                    "status": f"Loading temporalfix (strength {strengthLabel(strength)})..."
                }
            )

    def _encode(self, frame):
        raise NotImplementedError

    def _infer(self, x, feats):
        raise NotImplementedError

    def _entry(self, source, cache):
        for entry in cache:
            if entry.source is source:
                return entry
        frame = source.to(device=self.device, dtype=self.dtype).clamp(0, 1)
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
        return _Entry(source, frame, self._encode(frame))

    def _slots(self, frame, past, ahead) -> list[_Entry]:
        """The cache entry each of the 7 window slots reads, encoding new frames."""
        sources = (*past, frame, *ahead)
        cache = self._cache
        entries = [self._entry(source, cache) for source in sources]
        # Only this window's frames stay cached; a frame that left it (or is
        # across a cut) is never handed in again.
        self._cache = entries
        offsets = windowOffsets(len(past), len(ahead))
        return [entries[len(past) + offset] for offset in offsets]

    def _window(self, frame, past, ahead):
        """The 7 x frames and features for one centre, stacked."""
        slots = self._slots(frame, past, ahead)
        x = torch.stack([entry.frame for entry in slots], dim=1)
        feats = torch.stack([entry.feat for entry in slots], dim=1)
        return x, feats


class TemporalFixCuda(_TemporalFixBase):
    """PyTorch on CUDA (NVIDIA)."""

    # Run on a private stream (NVIDIA); False runs on the caller's.
    privateStream = True

    def __init__(self, strength: float, half: bool, width: int, height: int):
        super().__init__(strength, half, width, height)
        model = buildModel(self.strength, height, width)
        if half:
            model = model.half()
        self.model = model.to(self.device)
        cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream() if cuda and self.privateStream else None
        logging.info(
            f"temporalfix: strength {strengthLabel(self.strength)}, "
            f"{width}x{height}, {'fp16' if half else 'fp32'}"
        )

    def _encode(self, frame):
        return self.model.encode(frame)

    def _infer(self, x, feats):
        return self.model(x, feats)

    @torch.inference_mode()
    def __call__(self, frame, past=(), ahead=()):
        if self.stream is None:
            x, feats = self._window(frame, past, ahead)
            out = self._infer(x, feats).clamp(0, 1)
            if out.is_cuda:
                # The writer copies on its own stream and never waits on ours.
                torch.cuda.current_stream().synchronize()
            return out
        # The frames were made on the caller's stream.
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            x, feats = self._window(frame, past, ahead)
            out = self._infer(x, feats).clamp(0, 1)
        # The writer never waits on this stream.
        self.stream.synchronize()
        return out


class TemporalFixROCm(TemporalFixCuda):
    """PyTorch on AMD ROCm (HIP is ``cuda`` to torch). Runs on the caller's
    stream and synchronizes it, like the other ROCm drivers."""

    privateStream = False


class TemporalFixKernel(_TemporalFixBase):
    """The tas-kernels CUDA kernels (0.9.0+): the same blended state dict.

    ``TemporalFixModel.window`` reflects the missing offsets by the rule of
    ``windowOffsets`` and encodes a frame once, knowing it by the identity of
    its tensor, so a frame that has to be converted keeps its converted tensor
    for as long as it is in a window.
    """

    def __init__(self, strength: float, half: bool, width: int, height: int):
        super().__init__(strength, half, width, height)
        from src.upscale.kernel import finishStream

        # Imported by name: the wheel holds compiled modules only, with no stubs.
        kernels = importlib.import_module("tas_kernels.temporalfix")
        self.model = kernels.TemporalFixModel(
            loadStrengthState(self.strength), height, width, half=half
        )
        # Bound once so __call__ does no per-frame import.
        self.finishStream = finishStream
        # The last window's frames: (the pipeline's tensor, the model's).
        self._frames: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.stream = torch.cuda.Stream()
        blank = torch.zeros(
            (1, 3, height, width), device=self.model.device, dtype=self.dtype
        )
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.model.window(blank)
        finishStream(self.stream)
        self.model.reset()
        logging.info(
            f"temporalfix-kernel: strength {strengthLabel(self.strength)}, "
            f"{width}x{height}, {'fp16' if half else 'fp32'}"
        )

    def _converted(self, source):
        for known, frame in self._frames:
            if known is source:
                return frame
        frame = source.to(device=self.model.device, dtype=self.dtype)
        return frame.unsqueeze(0) if frame.dim() == 3 else frame

    @torch.inference_mode()
    def __call__(self, frame, past=(), ahead=()):
        sources = (*past, frame, *ahead)
        # The frames were made on the caller's stream.
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            frames = [self._converted(source) for source in sources]
            self._frames = list(zip(sources, frames, strict=True))
            centre = len(past)
            # Clamped by the kernels, in the model's buffer: the next call rewrites it.
            out = self.model.window(
                frames[centre], frames[:centre], frames[centre + 1 :]
            ).clone()
        # The writer never waits on this stream.
        self.finishStream(self.stream)
        return out


class TemporalFixTensorRT(_TemporalFixBase):
    """TensorRT: an encoder engine (frame -> features) and a main engine
    (7 frames, 7 features -> frame), exported from the PyTorch model at the
    stage's frame size and precision the first time they are needed."""

    def __init__(self, strength: float, half: bool, width: int, height: int):
        super().__init__(strength, half, width, height)
        from src.model.registry import weightsDir
        from src.utils.tensorrt_import import trt

        self.trt = trt
        folder = os.path.join(weightsDir, "temporalfix-onnx")
        os.makedirs(folder, exist_ok=True)
        lower = math.floor(self.strength)
        upper = math.ceil(self.strength)
        checkpoints = "+".join(
            os.path.splitext(modelsMap(CHECKPOINTS[level]))[0].removeprefix(
                "temporalfix_"
            )
            for level in sorted({lower, upper})
        )
        stem = os.path.join(
            folder,
            f"temporalfix_strength{strengthLabel(self.strength)}_{checkpoints}_"
            f"{EXPORT_TAG}",
        )
        frame = (1, 3, height, width)
        feat = (1, 4, height, width)
        window = (1, WINDOW, 3, height, width)
        windowFeats = (1, WINDOW, 4, height, width)
        self._model = None
        self.encoderEngine, self.encoderContext = self._engine(
            f"{stem}_encoder.onnx",
            lambda model: model.encode,
            [frame],
            ["frame"],
            ["feat"],
        )
        self.mainEngine, self.mainContext = self._engine(
            f"{stem}_main.onnx",
            lambda model: model,
            [window, windowFeats],
            ["x", "feats"],
            ["output"],
        )
        self._model = None
        torch.cuda.empty_cache()

        device = checker.device
        self.frameIn = torch.zeros(frame, device=device, dtype=self.dtype)
        self.featOut = torch.zeros(feat, device=device, dtype=self.dtype)
        self.xIn = torch.zeros(window, device=device, dtype=self.dtype)
        self.featsIn = torch.zeros(windowFeats, device=device, dtype=self.dtype)
        self.output = torch.zeros(frame, device=device, dtype=self.dtype)
        self.stream = torch.cuda.Stream()
        self._bind(
            self.encoderEngine,
            self.encoderContext,
            {"frame": self.frameIn, "feat": self.featOut},
        )
        self._bind(
            self.mainEngine,
            self.mainContext,
            {"x": self.xIn, "feats": self.featsIn, "output": self.output},
        )
        self.encoderGraph = self._capture(self.encoderContext)
        self.mainGraph = self._capture(self.mainContext)
        logging.info(
            f"temporalfix-tensorrt: strength {strengthLabel(self.strength)}, "
            f"{width}x{height}, {'fp16' if half else 'fp32'}"
        )

    def _torchModel(self):
        """The model to export, built once and only when an engine is missing."""
        if self._model is None:
            model = buildModel(self.strength, self.height, self.width, False)
            if self.half:
                model = model.half()
            self._model = model.to(checker.device)
        return self._model

    def _engine(self, modelName, module, shapes, inputNames, outputNames):
        from src.model.trtHandler import (
            tensorRTEngineCreator,
            tensorRTEngineLoader,
            tensorRTEngineNameHandler,
        )

        enginePath = tensorRTEngineNameHandler(
            modelPath=modelName,
            fp16=self.half,
            optInputShape=list(shapes[0]),
            # The ONNX is exported here and deleted after the build; the name
            # carries the strength, checkpoints and export tag.
            checkStale=False,
        )
        # Named after the engine (precision and size), so two builds never
        # share an ONNX file.
        onnxPath = enginePath.removesuffix(".engine") + ".onnx"
        engine, context = tensorRTEngineLoader(enginePath)
        if engine is not None and context is not None and os.path.exists(enginePath):
            return engine, context

        if ADOBE:
            progressState.update({"status": "Exporting temporalfix to TensorRT..."})
        logAndPrint(
            "Building a TensorRT engine for temporalfix at "
            f"{self.width}x{self.height} (strength {strengthLabel(self.strength)}); "
            "this may take a few minutes.",
            "yellow",
        )
        from src.extraArches.temporalfix import arch

        dummies = tuple(
            torch.rand(shape, device=checker.device, dtype=self.dtype)
            for shape in shapes
        )
        multi = len(shapes) > 1
        # The engine is valid at the export size only: the trace bakes some
        # size-derived values (float(w), size comparisons) in as constants, so
        # inputs are always bound at exactly ``shapes``. The profile's minimum
        # is 8 pixels narrower only so that TensorRT cannot fold the
        # size-dependent grids into constants (upstream's trick: a 1 GB engine
        # at 1080p becomes 3 MB). Do not widen it to serve other sizes.
        narrow = 8 if self.width > 24 else 0
        minimum = [(*shape[:-1], shape[-1] - narrow) for shape in shapes]
        exact = [tuple(shape) for shape in shapes]
        # One input takes its shape, several take a list of shapes.
        lowest = minimum if multi else minimum[0]
        profile = exact if multi else exact[0]
        try:
            with torch.inference_mode():
                torch.onnx.export(
                    module(self._torchModel()),
                    dummies,
                    onnxPath,
                    input_names=inputNames,
                    output_names=outputNames,
                    # Symbolic height and width keep the grids computed in the
                    # graph instead of stored as constants.
                    dynamic_axes={
                        name: {rank - 2: "height", rank - 1: "width"}
                        for name, rank in zip(
                            inputNames + outputNames,
                            [len(shape) for shape in shapes] + [4] * len(outputNames),
                            strict=True,
                        )
                    },
                    opset_version=22,
                    optimize=False,
                    dynamo=False,
                )
            # Tracing leaves grid-cache entries keyed by traced shapes behind
            # (cleared below); it also ran a full forward, whose memory goes
            # back before TensorRT, which allocates outside torch's pool,
            # times its tactics.
            del dummies
            torch.cuda.empty_cache()
            engine, context = tensorRTEngineCreator(
                modelPath=onnxPath,
                enginePath=enginePath,
                fp16=self.half,
                inputsMin=lowest,
                inputsOpt=profile,
                inputsMax=profile,
                inputName=inputNames,
                isMultiInput=multi,
            )
        finally:
            arch._BACKWARP_GRID_CACHE.clear()
            # Also after a failed export, which can leave a partial file.
            try:
                os.remove(onnxPath)
            except FileNotFoundError:
                pass
            except OSError as error:
                logging.warning(f"Could not remove {onnxPath}: {error}")
        if engine is None or context is None:
            raise RuntimeError(
                f"Building the temporalfix TensorRT engine {enginePath} failed; see "
                "the log for the TensorRT messages."
            )
        return engine, context

    def _bind(self, engine, context, tensors):
        trt = self.trt
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            tensor = tensors[name]
            context.set_tensor_address(name, tensor.data_ptr())
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                context.set_input_shape(name, tensor.shape)

    @torch.inference_mode()
    def _capture(self, context):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        return graph

    def _encode(self, frame):
        self.frameIn.copy_(frame)
        self.encoderGraph.replay()
        return self.featOut.clone()

    @torch.inference_mode()
    def __call__(self, frame, past=(), ahead=()):
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            for index, entry in enumerate(self._slots(frame, past, ahead)):
                self.xIn[:, index].copy_(entry.frame)
                self.featsIn[:, index].copy_(entry.feat)
            self.mainGraph.replay()
            out = self.output.clamp(0, 1)
        # A fresh tensor (clamp is out of place), finished before it leaves.
        self.stream.synchronize()
        return out
