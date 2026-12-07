import logging
import math
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from time import time

import torch

from src.constants import ADOBE
from src.infra.progressBarLogic import ProgressBarLogic
from src.io.ffmpegSettings import BuildBuffer, createWriteBuffer
from src.io.runOutcome import truncatedDecodeError
from src.masking import ProtectionMask

if ADOBE:
    from src.server.aeComms import progressState, reportTerminalStatus


def generateWeights(numSamples, scheme="gaussian_sym"):
    if numSamples <= 0:
        return []
    if numSamples == 1:
        return [1.0]

    if scheme == "equal":
        weights = [1.0] * numSamples
    elif scheme == "gaussian_sym":
        center = (numSamples - 1) / 2.0
        sigma = max(numSamples / 4.0, 0.5)
        weights = [
            math.exp(-((i - center) ** 2) / (2.0 * sigma * sigma))
            for i in range(numSamples)
        ]
    elif scheme == "pyramid":
        center = (numSamples - 1) / 2.0
        weights = [
            max(0.0, 1.0 - abs(i - center) / (center + 1.0)) for i in range(numSamples)
        ]
    elif scheme == "ascending":
        weights = [float(i + 1) for i in range(numSamples)]
    elif scheme == "descending":
        weights = [float(numSamples - i) for i in range(numSamples)]
    else:
        weights = [1.0] * numSamples

    total = sum(weights)
    return [w / total for w in weights]


class FrameCollector:
    __slots__ = ("frames",)

    def __init__(self):
        self.frames = []

    def put(self, frame):
        self.frames.append(frame)

    def clear(self):
        self.frames.clear()


class GammaCorrectBlender:
    """Weighted frame blend in linear-light space.

    Converts sRGB-encoded [0,1] input to linear via gamma 2.2, sums, then
    re-encodes. Gamma 2.2 is a close approximation to the sRGB piecewise EOTF
    and runs ~2x faster than the exact form. Blending in the encoded space
    (what the old pipeline did) crushes highlights and lifts shadows during
    averaging, producing the muddy, plastic look.
    """

    GAMMA = 2.2
    INV_GAMMA = 1.0 / 2.2

    def __init__(self, weights, dtype, device, gamma=True):
        self.weightTensor = torch.tensor(weights, dtype=dtype, device=device).view(
            -1, 1, 1, 1
        )
        self.gamma = gamma
        self.isEqual = len(weights) > 0 and all(
            abs(w - weights[0]) < 1e-9 for w in weights
        )
        # The default blend (gamma on, unequal weights) as one fused kernel;
        # None keeps the op-by-op path below.
        self.fused = None
        if gamma and not self.isEqual:
            self.fused = _fusedGammaBlend(self.weightTensor, self._torchBlend)

    @torch.inference_mode()
    def __call__(self, frames):
        fused = self.fused
        if fused is not None and _fusable(frames, self.weightTensor):
            return fused(frames)
        return self._torchBlend(frames)

    def _torchBlend(self, frames):
        stacked = torch.cat(frames, dim=0)
        if self.gamma:
            stacked = stacked.clamp_(0.0, 1.0).pow_(self.GAMMA)

        if self.isEqual:
            blended = stacked.mean(dim=0, keepdim=True)
        elif (
            (self.gamma or not stacked.is_cuda)
            and stacked.dtype == self.weightTensor.dtype
            and stacked.device == self.weightTensor.device
            and stacked.ndim == self.weightTensor.ndim
            and stacked.shape[0] == self.weightTensor.shape[0]
        ):
            # cat owns this storage; multiplying it cannot touch input frames.
            # Keep the allocating path when the original math would promote.
            # CUDA without gamma is quicker with a separate multiply output.
            blended = stacked.mul_(self.weightTensor).sum(dim=0, keepdim=True)
        else:
            blended = (stacked * self.weightTensor).sum(dim=0, keepdim=True)

        if self.gamma:
            blended = blended.clamp_(0.0, 1.0).pow_(self.INV_GAMMA)
        return blended.clamp_(0.0, 1.0)


# -----------------------------------------------------------------------------
# Fused gamma blend (CUDA). GammaCorrectBlender's default path is cat, clamp_,
# pow_, mul_, sum, clamp_, pow_, clamp_: eight passes over the n frames, ~1 ms
# per output frame at 1080p for n=5, about 12% of a -kernel motion-blur frame.
# Per pixel it is one expression, so one jiterator kernel (NVRTC, as for
# rife_fast's fused epilogues) reads the n frames once. It rounds to the tensor
# dtype wherever the torch ops store a tensor, and matches two torch details:
# fp16 pow with a Python exponent rounds the EXPONENT to fp16 first (2.2 ->
# 2.19921875), and sum(dim=0) over a few rows accumulates in fp32 with four
# interleaved accumulators. Products use __fmul_rn: NVRTC would otherwise
# contract `a += p * w` into an FMA, skipping the rounding of the stored fp32
# product. A probe checks it bit for bit on this device first.
# -----------------------------------------------------------------------------

_BLEND_KERNELS: dict = {}


def _blendKernel(n: int, dtype):
    key = (n, dtype)
    kernel = _BLEND_KERNELS.get(key)
    if kernel is None:
        if dtype == torch.float16:
            tag = "Half"

            def rnd(e):
                return f"static_cast<float>(at::Half({e}))"
        else:
            tag = "Float"

            def rnd(e):
                return f"({e})"

        def lit(v):
            # The exponent torch actually uses: the Python float in the dtype.
            return float(torch.tensor(v, dtype=dtype)).hex() + "f"

        def clamp(v):
            # torch.clamp lets NaN through.
            return f"{v} = {v} < 0.f ? 0.f : ({v} > 1.f ? 1.f : {v});"

        gamma = lit(GammaCorrectBlender.GAMMA)
        inverse = lit(GammaCorrectBlender.INV_GAMMA)
        body = ["float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;"]
        for i in range(n):
            body.append(
                f"{{ float c = static_cast<float>(x{i}); {clamp('c')} "
                f"float p = {rnd(f'powf(c, {gamma})')}; "
                f"a{i % 4} += {rnd(f'__fmul_rn(p, w{i})')}; }}"
            )
        body.append(f"float b = {rnd('((a0 + a1) + a2) + a3')}; {clamp('b')}")
        body.append(f"b = {rnd(f'powf(b, {inverse})')}; {clamp('b')}")
        body.append("return T(b);")
        args = ", ".join(f"T x{i}" for i in range(n))
        scalars = ", ".join(f"float w{i}" for i in range(n))
        code = (
            f"template <typename T> T tasGammaBlend{n}{tag}({args}, {scalars}) "
            f"{{ {' '.join(body)} }}"
        )
        kernel = torch.cuda.jiterator._create_jit_fn(
            code, **{f"w{i}": 0.0 for i in range(n)}
        )
        _BLEND_KERNELS[key] = kernel
    return kernel


def _fusable(frames, weightTensor) -> bool:
    if len(frames) != weightTensor.shape[0]:
        return False
    first = frames[0]
    return all(
        f.dtype == weightTensor.dtype
        and f.device == weightTensor.device
        and f.shape == first.shape
        and f.dim() == 4
        and f.shape[0] == 1
        for f in frames
    )


def _fusedGammaBlend(weightTensor, reference):
    """A callable doing ``reference``'s weighted gamma blend in one kernel, or
    None where it cannot run here or does not match ``reference`` exactly."""
    n = weightTensor.shape[0]
    dtype = weightTensor.dtype
    if (
        not weightTensor.is_cuda
        or torch.version.hip is not None
        or dtype not in (torch.float16, torch.float32)
        or not 1 <= n <= 8
        or not hasattr(torch.cuda, "jiterator")
    ):
        return None
    weights = {f"w{i}": float(w) for i, w in enumerate(weightTensor.view(-1).tolist())}

    def blend(frames):
        return _blendKernel(n, dtype)(*frames, **weights)

    try:
        if not _blendMatches(blend, reference, n, dtype, weightTensor.device):
            logging.info("Motion blur: the fused blend differs here; using torch ops")
            return None
    except Exception as e:  # no NVRTC, or a kernel that does not compile
        logging.info(f"Motion blur: fused blend unavailable ({e}); using torch ops")
        return None
    return blend


@torch.inference_mode()
def _blendMatches(blend, reference, n, dtype, device) -> bool:
    """Bit-for-bit check on values spanning the whole range (0 and -0, 1, out
    of range, NaN, inf, magnitudes down to fp16 subnormals), with the frames as
    the loop passes them: contiguous interpolated samples and the decoder's
    permuted HWC frame, alone and mixed (each mix compiles its own variant).

    The data is made and compared on the CPU: CUDA random/compare kernels the
    run never uses would cost ~150 MiB of host memory to load."""
    g = torch.Generator().manual_seed(0)
    h, w = 67, 129
    special = torch.tensor(
        [0.0, -0.0, 1.0, 1.5, -0.25, float("nan"), float("inf"), -1.0]
    ).to(dtype)
    hwc = []
    for _ in range(n):
        mantissa = torch.rand((h, w, 3), generator=g) + 1
        exponent = torch.randint(-26, 1, (h, w, 3), generator=g).float()
        f = (mantissa * torch.exp2(exponent)).to(dtype)
        f.view(-1)[: special.numel()] = special
        hwc.append(f.to(device))

    def decoder(i):
        # BuildBuffer.processFrameToTorch's layout: strides (3, 1, 3W, 3).
        return hwc[i].permute(2, 0, 1).unsqueeze(0)

    def contiguous(i):
        return decoder(i).contiguous()

    bits = torch.int16 if dtype == torch.float16 else torch.int32
    middle = n // 2
    for frames in (
        [contiguous(i) for i in range(n)],
        [decoder(i) for i in range(n)],
        [decoder(i) if i == middle else contiguous(i) for i in range(n)],
    ):
        a, b = blend(frames).cpu(), reference(frames).cpu()
        if a.shape != b.shape:
            return False
        # Bits, so -0.0 and +0.0 differ; any NaN matches any NaN.
        nan = a.isnan()
        if not torch.equal(nan, b.isnan()) or not torch.equal(
            a.masked_fill(nan, 0).contiguous().view(bits),
            b.masked_fill(nan, 0).contiguous().view(bits),
        ):
            return False
    return True


class MotionBlurPipeline:
    def __init__(
        self,
        input,
        output,
        width,
        height,
        fps,
        half=True,
        inpoint=0,
        outpoint=0,
        encode_method="x264",
        benchmark=False,
        totalFrames=0,
        bitDepth="8bit",
        interpolate_method="rife4.25",
        interpolate_factor=8,
        moblur_strength="gaussian_sym",
        moblur_shutter_angle=180.0,
        moblur_gamma=True,
        mask="",
        ensemble=False,
        dynamic_scale=False,
        static_step=False,
        compile_mode="default",
        decode_method="cpu",
        decode_resize=False,
        scene_change=None,
    ):
        self.input = input
        self.output = output
        self.width = width
        self.height = height
        self.fps = fps
        self.half = half
        self.inpoint = inpoint
        self.outpoint = outpoint
        self.encode_method = encode_method
        self.benchmark = benchmark
        self.totalFrames = totalFrames
        self.bitDepth = bitDepth
        self.interpolateMethod = interpolate_method
        self.interpolateFactor = max(2, int(interpolate_factor))
        self.moblurStrength = moblur_strength
        self.shutterAngle = max(0.0, min(360.0, float(moblur_shutter_angle)))
        self.moblurGamma = bool(moblur_gamma)
        self.mask = ProtectionMask.forRun(mask, fps, inpoint, outpoint)
        self.ensemble = ensemble
        self.dynamicScale = dynamic_scale
        self.staticStep = static_step
        self.compileMode = compile_mode
        self.decodeMethod = decode_method
        # width/height are a --resize target: the interpolator is built at that
        # size, so the decoder has to deliver frames at it too.
        self.decodeResize = decode_resize
        # A --scenechange detector (src/factories/sceneChange.py), or None. It
        # is asked about every decoded frame, in order, and says whether that
        # frame opens a new shot.
        self.sceneChange = scene_change
        self.cutCount = 0
        self.useCuda = torch.cuda.is_available()

        # When True, only the timesteps inside the shutter window are
        # interpolated instead of the full interpolateFactor-1 set (the rest
        # are discarded by _computeWindow anyway). Enabled per-backend in
        # _initInterpolationModel for interpolators verified to honour it.
        self.windowed = False

        self.interpolateProcess = None

        logging.info(
            f"Motion blur: factor={self.interpolateFactor}, "
            f"shutter={self.shutterAngle}°, weights={self.moblurStrength}, "
            f"linear_blend={self.moblurGamma}, method={self.interpolateMethod}"
        )

        # Read back by the standalone factory so main.py can count a failed run
        # as failed; this path never reaches start()'s own bookkeeping.
        self.processingError: Exception | None = None

        try:
            self._initInterpolationModel()
            self._run()
        except Exception as e:
            self.processingError = e
            logging.exception(f"Motion blur pipeline failed: {e}")
            # No setFailed here: the re-raise reaches main()'s per-video
            # handler, which reports it. Doing both would emit the terminal
            # status twice.
            #
            # Re-raise so a bad config surfaces as a real error instead of a
            # silently empty/corrupt output file.
            raise

    def _initInterpolationModel(self):
        if ADOBE:
            progressState.update(
                {
                    "status": f"Initializing interpolation model: {self.interpolateMethod}..."
                }
            )

        match self.interpolateMethod:
            case (
                "rife4.6"
                | "rife4.15-lite"
                | "rife4.16-lite"
                | "rife4.17"
                | "rife4.18"
                | "rife4.20"
                | "rife4.21"
                | "rife4.22"
                | "rife4.22-lite"
                | "rife4.25"
                | "rife4.25-lite"
                | "rife_elexor"
                | "rife4.25-heavy"
            ):
                from src.interpolate.rife import RifeCuda

                self.interpolateProcess = RifeCuda(
                    self.half,
                    self.width,
                    self.height,
                    self.interpolateMethod,
                    self.ensemble,
                    self.interpolateFactor,
                    self.dynamicScale,
                    self.staticStep,
                    compileMode=self.compileMode,
                )
                # Only the CUDA-graph path is windowed: graph replay reads the
                # per-call timestep buffer and is independent of the encode
                # counter, so emitting fewer samples per pair is safe and stays
                # within the path's inherent run-to-run variance (verified on
                # rife4.25, equivalent to a baseline re-run). The eager path
                # (dynamic_scale / static_step) re-encodes features via that
                # counter, which a short sample list would desync, so it keeps
                # the full set.
                self.windowed = self.interpolateProcess.useGraph

            case (
                "rife4.6-kernel"
                | "rife4.15-lite-kernel"
                | "rife4.16-lite-kernel"
                | "rife4.17-kernel"
                | "rife4.18-kernel"
                | "rife4.20-kernel"
                | "rife4.21-kernel"
                | "rife4.22-kernel"
                | "rife4.22-lite-kernel"
                | "rife4.25-kernel"
                | "rife4.25-lite-kernel"
                | "rife_elexor-kernel"
                | "rife4.25-heavy-kernel"
            ):
                from src.interpolate.kernel import RifeKernel, buildRife

                # The CUDA method (with a warning) when the kernels cannot run here.
                self.interpolateProcess = buildRife(
                    self.half,
                    self.width,
                    self.height,
                    self.interpolateMethod,
                    self.interpolateFactor,
                    self.ensemble,
                    self.dynamicScale,
                    self.staticStep,
                    compileMode=self.compileMode,
                )
                # RifeKernel computes each timestep on its own (flows(ts) is
                # bit-identical to flow(t) per t), with no encode counter to
                # desync, so the shutter-window subset is always safe.
                self.windowed = (
                    isinstance(self.interpolateProcess, RifeKernel)
                    or self.interpolateProcess.useGraph
                )

            case (
                "rife4.6-mps"
                | "rife4.15-lite-mps"
                | "rife4.16-lite-mps"
                | "rife4.17-mps"
                | "rife4.18-mps"
                | "rife4.20-mps"
                | "rife4.21-mps"
                | "rife4.22-mps"
                | "rife4.22-lite-mps"
                | "rife4.25-mps"
                | "rife4.25-lite-mps"
                | "rife_elexor-mps"
                | "rife4.25-heavy-mps"
            ):
                from src.interpolate.rife import RifeMPS

                self.interpolateProcess = RifeMPS(
                    self.half,
                    self.width,
                    self.height,
                    self.interpolateMethod,
                    self.ensemble,
                    self.interpolateFactor,
                    self.dynamicScale,
                    self.staticStep,
                    compileMode=self.compileMode,
                )
                # No CUDA graph on MPS, so keep the full uniform sample set
                # (self.windowed stays False) -- identical output, just no
                # windowing shortcut.

            case "rife4.6-rocm" | "rife4.25-rocm":
                from src.interpolate.rife import RifeROCm

                self.interpolateProcess = RifeROCm(
                    self.half,
                    self.width,
                    self.height,
                    self.interpolateMethod,
                    self.ensemble,
                    self.interpolateFactor,
                    self.dynamicScale,
                    self.staticStep,
                    compileMode=self.compileMode,
                )
                # Eager ROCm has no graph windowing either; keep full samples.

            case (
                "rife4.6-ncnn"
                | "rife4.15-lite-ncnn"
                | "rife4.16-lite-ncnn"
                | "rife4.17-ncnn"
                | "rife4.18-ncnn"
                | "rife4.20-ncnn"
                | "rife4.21-ncnn"
                | "rife4.22-ncnn"
                | "rife4.22-lite-ncnn"
            ):
                from src.interpolate.rife_ncnn import RifeNCNN

                self.interpolateProcess = RifeNCNN(
                    self.interpolateMethod,
                    self.ensemble,
                    self.width,
                    self.height,
                    self.half,
                    self.interpolateFactor,
                )

            case (
                "rife4.6-tensorrt"
                | "rife4.15-tensorrt"
                | "rife4.17-tensorrt"
                | "rife4.18-tensorrt"
                | "rife4.20-tensorrt"
                | "rife4.21-tensorrt"
                | "rife4.22-tensorrt"
                | "rife4.22-lite-tensorrt"
                | "rife4.25-tensorrt"
                | "rife4.25-lite-tensorrt"
                | "rife_elexor-tensorrt"
                | "rife4.25-heavy-tensorrt"
            ):
                from src.interpolate.rife_tensorrt import RifeTensorRT

                self.interpolateProcess = RifeTensorRT(
                    self.interpolateMethod,
                    self.interpolateFactor,
                    self.width,
                    self.height,
                    self.half,
                    self.ensemble,
                )

            case (
                "rife4.6-directml"
                | "rife4.6-openvino"
                | "rife4.15-directml"
                | "rife4.17-directml"
                | "rife4.18-directml"
                | "rife4.20-directml"
                | "rife4.21-directml"
                | "rife4.22-directml"
                | "rife4.22-lite-directml"
                | "rife4.25-directml"
                | "rife4.25-lite-directml"
                | "rife4.25-heavy-directml"
                | "rife4.15-openvino"
                | "rife4.17-openvino"
                | "rife4.18-openvino"
                | "rife4.20-openvino"
                | "rife4.21-openvino"
                | "rife4.22-openvino"
                | "rife4.22-lite-openvino"
                | "rife4.25-openvino"
                | "rife4.25-lite-openvino"
                | "rife4.25-heavy-openvino"
            ):
                from src.interpolate.rife_directml import RifeDirectML

                self.interpolateProcess = RifeDirectML(
                    self.interpolateMethod,
                    self.interpolateFactor,
                    self.width,
                    self.height,
                    self.half,
                    self.ensemble,
                )

            case _:
                raise ValueError(
                    f"Motion blur does not support interpolate_method "
                    f"'{self.interpolateMethod}'. Supported methods are the "
                    f"rife (cuda/kernel/rocm/mps/ncnn/tensorrt/directml/openvino) variants."
                )

    def _run(self):
        if ADOBE:
            progressState.update({"status": "Processing motion blur..."})

        startTime = time()

        self.readBuffer = BuildBuffer(
            videoInput=self.input,
            inpoint=self.inpoint,
            outpoint=self.outpoint,
            half=self.half,
            resize=self.decodeResize,
            width=self.width,
            height=self.height,
            bitDepth=self.bitDepth,
            decode_method=self.decodeMethod,
        )

        self.writeBuffer = createWriteBuffer(
            input=self.input,
            output=self.output,
            encode_method=self.encode_method,
            width=self.width,
            height=self.height,
            fps=self.fps,
            grayscale=False,
            benchmark=self.benchmark,
            bitDepth=self.bitDepth,
            inpoint=self.inpoint,
            outpoint=self.outpoint,
        )

        with ThreadPoolExecutor(max_workers=3) as executor:
            executor.submit(self.readBuffer)
            executor.submit(self.writeBuffer)
            processFuture = executor.submit(self._guardedProcessFrames)

        # .result(): _processFrames deliberately does not catch, so without this
        # its exception stayed in the discarded future, execution fell through
        # to setCompleted, and the panel was told a truncated render succeeded.
        processFuture.result()

        decodeError = truncatedDecodeError(
            self.readBuffer, self.totalFrames, self.writeBuffer
        )
        if decodeError is not None:
            raise decodeError

        elapsed = time() - startTime
        fps = self.totalFrames / elapsed if elapsed > 0 else 0
        logging.info(f"Motion blur done: {elapsed:.2f}s, {fps:.2f} fps")
        if self.sceneChange is not None:
            logging.info(f"Motion blur: not blurred across {self.cutCount} scene cuts")

        if ADOBE:
            # Not setCompleted: nothing raises when the ENCODER dies, so
            # `--moblur --encode_method prores --output x.mp4` left a 0-byte
            # file, exited 1 to the shell, and still told the panel the render
            # had succeeded -- exactly the lie reportTerminalStatus exists for.
            reportTerminalStatus(self.processingError, self.output, self.benchmark)

    def _guardedProcessFrames(self):
        """Run the frame loop so a raise in its prologue cannot hang the run.

        `_processFrames` only enters its own try/finally after building the
        blender and the sample plan; a CUDA OOM in that prologue left the
        writer spinning for a sentinel it would never get, and the executor
        join never returned. `.result()` is after that join, so it never even
        got the chance to re-raise.
        """
        from src.io.ffmpegSettings import closeWriterAndDrainReader

        try:
            self._processFrames()
        except Exception:
            closeWriterAndDrainReader(self.writeBuffer, self.readBuffer)
            raise

    def _opensShot(self, frame, sourcePos) -> bool:
        """True when ``frame`` (1-based ``sourcePos`` in decode order) is the
        first frame of a new shot. Called once per decoded frame, in order:
        the streaming detectors keep the previous frame themselves."""
        detector = self.sceneChange
        if detector is None:
            return False
        if getattr(detector, "takesSourcePos", False):
            return bool(detector(frame, sourcePos))
        return bool(detector(frame))

    @staticmethod
    def _shutterWindow(currFrame, prevSegs, segs, prevKs, nextKs, kPos):
        """The frames one output blends, in time order.

        ``prevSegs`` (the interpolated samples between the previous frame and
        ``currFrame``) supply the trailing edge, ``segs`` (``currFrame`` to the
        next frame) the leading edge. A side that crosses a scene cut is None:
        its samples would morph into another shot, so ``currFrame`` stands in
        for each of them. The count stays fixed, so the weights do not change.
        """
        window = []
        if prevSegs is None:
            window.extend(currFrame for _ in prevKs)
        else:
            window.extend(prevSegs[kPos[k]] for k in prevKs)
        window.append(currFrame)
        if segs is None:
            window.extend(currFrame for _ in nextKs)
        else:
            window.extend(segs[kPos[k]] for k in nextKs)
        return window

    def _computeWindow(self):
        """Resolve shutter window → sample counts from prev/next segments.

        Timeline around curr frame at offset 0:
            prevSeg samples at offset -1 + k/factor for k in [1..factor-1]
            curr at 0
            nextSeg samples at offset  k/factor for k in [1..factor-1]

        Shutter window [-halfWindow, +halfWindow] with halfWindow = angle/720.
        """
        factor = self.interpolateFactor
        framesToInsert = factor - 1
        halfWindow = self.shutterAngle / 720.0

        # Samples per side that fall inside the half window, rounded before
        # the floor/ceil so both sides agree: 15 * (1 - 240/720) is
        # 10.000000000000002 in floats, whose ceil dropped the trailing edge
        # sample and left the window lopsided (240 degrees at factor 9, 15, ...).
        edge = round(factor * halfWindow, 9)

        # prev segment: keep samples with k ≥ ceil(factor*(1-halfWindow))
        kStart = max(1, math.ceil(factor - edge))
        prevSegStart = min(framesToInsert, kStart - 1)
        leftCount = framesToInsert - prevSegStart

        # next segment: keep samples with k ≤ floor(factor*halfWindow)
        nextSegCount = min(framesToInsert, math.floor(edge))

        totalSamples = leftCount + 1 + nextSegCount
        noBlur = leftCount == 0 and nextSegCount == 0
        return (
            framesToInsert,
            prevSegStart,
            leftCount,
            nextSegCount,
            totalSamples,
            noBlur,
        )

    def _processFrames(self):
        (
            framesToInsert,
            prevSegStart,
            leftCount,
            nextSegCount,
            totalSamples,
            noBlur,
        ) = self._computeWindow()

        dtype = torch.float16 if self.half else torch.float32
        device = torch.device("cuda" if self.useCuda else "cpu")

        weights = generateWeights(totalSamples, self.moblurStrength)
        blender = GammaCorrectBlender(weights, dtype, device, gamma=self.moblurGamma)

        # Each interpolated segment is reused as both neighbours of a blurred
        # frame: its low-t samples (smallKs, near the segment start) supply the
        # trailing edge of the *current* output, and its high-t samples
        # (largeKs, near the segment end) supply the leading edge of the *next*
        # output. _computeWindow already discards everything outside the shutter
        # window, so when self.windowed is set we ask the interpolator for only
        # the union of those k's instead of the full interpolateFactor-1 set.
        smallKs = list(range(1, nextSegCount + 1))
        largeKs = list(range(prevSegStart + 1, framesToInsert + 1))
        if self.windowed:
            neededKs = sorted(set(smallKs) | set(largeKs))
            sampleTs = [k / self.interpolateFactor for k in neededKs]
        else:
            # Full fallback: interpolate the whole uniform set (sampleTs=None ->
            # the interpolator's own k/factor schedule) and slice it below. This
            # path is byte-for-byte identical to the pre-windowing behaviour.
            neededKs = list(range(1, framesToInsert + 1))
            sampleTs = None
        kPos = {k: i for i, k in enumerate(neededKs)}
        nSamples = len(neededKs)

        logging.info(
            f"Motion blur window: {totalSamples} samples "
            f"({leftCount} prev + 1 curr + {nextSegCount} next)"
            + (
                f" [windowed: {nSamples}/{framesToInsert} interpolated]"
                if self.windowed
                else ""
            )
            + (" [no-blur pass-through]" if noBlur else "")
            + (" [masked]" if self.mask.enabled else "")
        )

        collector = FrameCollector()

        prevFrame = None
        framesRead = 0
        currFrame = None
        # Hold the whole previous segment (not just its large-t slice) so each
        # interpolated clone lives two iterations, matching the original
        # prevSeg/newSeg retention. Releasing clones a frame earlier lets the
        # CUDA caching allocator recycle their memory while the blend that reads
        # them is still in flight -> a cross-stream race that makes output
        # non-deterministic run-to-run.
        prevSegs = None

        with ProgressBarLogic(self.totalFrames, title="Motion blur") as bar:
            try:
                # Read to the sentinel, not to the frame-count estimate: that
                # count is an estimate on VFR sources and on containers with no
                # nb_frames header, and using it as a hard bound silently
                # truncated the tail. Loop header only -- the body's prevSegs
                # retention is deliberate (cross-stream CUDA races).
                while True:
                    nextFrame = self.readBuffer.read()
                    if nextFrame is None:
                        break
                    framesRead += 1
                    # Asked before RIFE sees the frame; the first frame is
                    # never a cut, but the detector still has to see it.
                    cut = self._opensShot(nextFrame, framesRead)

                    if prevFrame is None:
                        # Prime interp state (firstRun stores I0, returns nothing).
                        collector.clear()
                        self.interpolateProcess(
                            nextFrame, collector, nSamples, sampleTs
                        )
                        prevFrame = nextFrame
                        self.writeBuffer.write(nextFrame)
                        bar(1)
                        continue

                    collector.clear()
                    if cut:
                        # Nothing between the two shots is worth blending: make
                        # the new frame RIFE's anchor (the interpolate path's
                        # scene-cut contract) and blur neither side across it.
                        self.interpolateProcess.cacheFrameReset(nextFrame)
                        self.cutCount += 1
                        segs = None
                    else:
                        self.interpolateProcess(
                            nextFrame, collector, nSamples, sampleTs
                        )
                        # segs[i] is the interpolated sample at neededKs[i]; kPos
                        # maps a k back to its position. Keep the whole list alive
                        # (see prevSegs). Move to the blend device: CPU-output
                        # backends (directml / openvino) return CPU tensors, but
                        # currFrame and the blender weights live on `device`;
                        # mixing them blows up torch.cat. For the CUDA backends the
                        # tensors are already on `device`, so .to() is a no-op.
                        segs = [s.to(device) for s in collector.frames]

                    if currFrame is None:
                        # Bootstrap: need both neighboring segments before first blur.
                        prevSegs = segs
                        currFrame = nextFrame
                        continue

                    if noBlur or (prevSegs is None and segs is None):
                        # No shutter, or a one-frame shot (a cut on both
                        # sides): nothing to blend it with, so write it as
                        # decoded rather than a gamma round trip of itself.
                        self.writeBuffer.write(currFrame)
                    else:
                        # Trailing edge: large-t samples of the PREVIOUS segment;
                        # leading edge: small-t samples of the CURRENT one.
                        window = self._shutterWindow(
                            currFrame, prevSegs, segs, largeKs, smallKs, kPos
                        )

                        # The frame being blurred is the one before the frame
                        # just read, and its window reaches both neighbours.
                        blurred = framesRead - 2
                        blended = self.mask.apply(
                            blender(window),
                            currFrame,
                            (blurred - 1, blurred, blurred + 1),
                        )

                        if self.useCuda:
                            torch.cuda.current_stream().synchronize()

                        self.writeBuffer.write(blended)

                    bar(1)

                    prevFrame = currFrame
                    currFrame = nextFrame
                    prevSegs = segs

                    if (
                        self.readBuffer.isReadFinished()
                        and self.readBuffer.isQueueEmpty()
                    ):
                        break

                # Final frame: no nextSeg available, emit pristine.
                if currFrame is not None:
                    self.writeBuffer.write(currFrame)
                    bar(1)
            finally:
                self.writeBuffer.close()
                # Drain the decode buffer so the producer's blocking put() returns
                # and the reader thread can reach its sentinel-enqueue finally.
                # Without this, an exception in _processFrames leaves the read
                # thread blocked on put() to a full queue -> the ThreadPoolExecutor
                # __exit__ in the caller hangs.
                while not self.readBuffer.isReadFinished():
                    try:
                        self.readBuffer.decodeBuffer.get(timeout=0.1)
                    except Empty:
                        continue
