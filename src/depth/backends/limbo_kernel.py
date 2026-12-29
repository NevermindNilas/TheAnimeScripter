"""The `-kernel` depth backend: Limbo on the tas-kernels package's CUDA kernels.

    limbo-kernel / limbo_v2-kernel / limbo_v3-kernel                 -> LimboKernel (LimboCuda's contract)
    video_limbo-kernel / video_limbo_v2-kernel / video_limbo_v3-kernel -> LimboStreamingKernel (LimboStreamingCuda's)

A `-kernel` method reads the CUDA method's checkpoint and runs the whole forward (DINOv2 ViT-S/14 backbone and the
DualDPT depth head) as hand-written kernels in tas_kernels.limbo, at the input size limboResolution picks and with
--depth_batch frames per forward. The kernels multiply fp16 operands into fp32 accumulators and keep the residual
stream, softmax and LayerNorms in fp32; the CUDA path autocasts the model to bf16, so the depth differs from its
output by design and is closer to the fp32 model's (disparity PSNR against fp32 of about 72-78 dB at 504x280,
against 56 dB for the CUDA path).

What the drivers rely on (tas_kernels.limbo.LimboModel):
  * frames are [n, 3, H, W] RGB, the ImageNet normalization runs inside the kernels: the image driver feeds the
    decoder's fp32 frames in [0, 1], the streaming driver the decoded uint8 frames as they are (dtype=torch.uint8,
    divided by 255 in the kernels, bit-identical to fp32 frames of u / 255). Never fp16 frames: rounding the decoded
    values first costs about 6 dB disparity PSNR at 504x280, for no measurable speed.
  * the call launches on the current CUDA stream and returns a view of the model's own output buffer, overwritten by
    the next call: the image driver finishes its post-process before the next batch, the streaming driver clones.
  * video: keep=k saves the last k views' backbone state after block 3 and the next call's reuse=k takes its first
    k views (the same frames) from there. Blocks 0-3 never mix views, so the overlap of DA3 streaming's sliding
    window (chunk_stream.streamDepthBlocks: each window starts with the previous window's last half) is not
    recomputed. Bit-exact for windows of 32, 16 and 4 views; within rounding for 8 and for the final short chunk.

When the kernels cannot run (tas-kernels missing or too old to have tas_kernels.limbo, no RTX 30 or newer GPU, the
model refusing the checkpoint or size), the driver warns and runs the CUDA method's PyTorch path instead.
"""

import importlib
import logging

import torch

from src.constants import ADOBE
from src.depth.backends._shared import limboResolution, stackFrames
from src.depth.backends.cuda import LimboCuda
from src.depth.backends.da3_streaming import LimboStreamingCuda
from src.infra.cudaStreams import waitForCaller
from src.infra.logAndPrint import logWarning
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.upscale.kernel import (
    KERNEL_SUFFIX,
    finishStream,
    kernelUnavailableReason,
    readStateDict,
)

if ADOBE:
    from src.server.aeComms import progressState

IMAGE_METHODS = ("limbo-kernel", "limbo_v2-kernel", "limbo_v3-kernel")
VIDEO_METHODS = ("video_limbo-kernel", "video_limbo_v2-kernel", "video_limbo_v3-kernel")

# What a LimboModel constructor or a library mismatch raises when the kernels cannot take the run.
_KERNEL_ERRORS = (ValueError, RuntimeError, OSError, AttributeError, ImportError)


def baseMethod(depthMethod: str) -> str:
    """'video_limbo_v3-kernel' -> 'limbo_v3' (the checkpoint's registry name)."""
    return depthMethod.removeprefix("video_").removesuffix(KERNEL_SUFFIX)


def limboKernelUnavailableReason() -> str | None:
    """Why the Limbo kernels cannot run on this machine, or None when they can."""
    reason = kernelUnavailableReason()
    if reason is not None:
        return reason
    try:
        # imported by name: the wheel holds compiled modules only, with no stubs
        importlib.import_module("tas_kernels.limbo")
    except ImportError as error:
        return f"the installed tas-kernels has no Limbo kernels ({error})"
    return None


def _buildModel(driver, views: int, batch: int, uint8: bool):
    """The LimboModel for ``driver``'s checkpoint at its input size (newHeight x newWidth), taking uint8 or fp32
    frames."""
    LimboModel = importlib.import_module("tas_kernels.limbo").LimboModel
    base = baseMethod(driver.depth_method)
    path = resolveWeightPath(
        base,
        modelsMap(model=base, modelType="pth", half=driver.half),
        half=driver.half,
        modelType="pth",
    )
    return LimboModel(
        readStateDict(path, trusted=True),
        driver.newHeight,
        driver.newWidth,
        batch=batch,
        views=views,
        dtype=torch.uint8 if uint8 else torch.float32,
    )


def _tryKernel(driver, views: int, batch: int, uint8: bool = False):
    """(the LimboModel, None) or (None, why not); sets driver.newHeight / newWidth."""
    if ADOBE:
        progressState.update(
            {"status": f"Loading depth model: {driver.depth_method}..."}
        )
    driver.newHeight, driver.newWidth = limboResolution(
        driver.width, driver.height, driver.depthQuality
    )
    reason = limboKernelUnavailableReason()
    if reason is None:
        try:
            return _buildModel(driver, views, batch, uint8), None
        except _KERNEL_ERRORS as error:
            reason = str(error)
    return None, reason


def _warnFallback(depthMethod: str, reason: str) -> None:
    fallback = depthMethod.removesuffix(KERNEL_SUFFIX)
    logWarning(f"{depthMethod} cannot run here: {reason}. Using {fallback} instead.")


def inferOverlappingChunk(driver, frames):
    """One DA3 streaming chunk's raw depth [N, H, W] from ``driver.kernel``, a model of ``driver.depthWindow`` views.
    ``driver._kept`` holds the frames the previous chunk kept (its last half), to reuse when this one starts with them.
    """
    count = len(frames)
    if not 1 <= count <= driver.depthWindow:
        raise ValueError("Chunk is larger than the depth window")
    # streamDepthBlocks starts each window after a full one with that window's last half, the same frame
    # objects; anything else (the first chunk) is computed in full
    kept = driver._kept
    reuse = (
        len(kept)
        if kept
        and len(kept) < count
        and all(a is b for a, b in zip(kept, frames, strict=False))
        else 0
    )
    keep = driver.depthWindow // 2 if count == driver.depthWindow else 0
    # the decoder's uint8 [H, W, 3] frames as [n, 3, H, W]
    images = stackFrames(frames, driver.kernel.device).permute(0, 3, 1, 2)
    images = images.contiguous()
    depth = driver.kernel(images, views=count, reuse=reuse, keep=keep)
    driver._kept = tuple(frames[count - keep :]) if keep else ()
    # the stream edits and keeps the chunk's maps: a fresh tensor, not the model's reused buffer
    return depth.clone()


class LimboKernel(LimboCuda):
    """limbo-kernel / limbo_v2-kernel / limbo_v3-kernel: LimboCuda's tensor path (decode at the model size, one
    batched forward of --depth_batch frames, limboDisparity, write) with the forward on the kernels."""

    def handleModels(self):
        self.kernel, reason = _tryKernel(self, views=1, batch=self.depthBatch)
        if self.kernel is None:
            _warnFallback(self.depth_method, reason)
            super().handleModels()
            return
        # the decoder hands over fp32 frames (module docstring); the writer does not read self.half
        self.half = False
        self.outputNormStream = torch.cuda.Stream()
        self.stream = torch.cuda.Stream()
        logging.info(
            "Limbo kernels: %s, input=%dx%d, batch=%d",
            self.depth_method,
            self.newWidth,
            self.newHeight,
            self.depthBatch,
        )

    @torch.inference_mode()
    def processBatch(self, frames):
        if self.kernel is None:
            return super().processBatch(frames)
        try:
            waitForCaller(self.stream)
            with torch.cuda.stream(self.stream):
                batch = frames[0] if len(frames) == 1 else torch.cat(frames, dim=0)
                batch = batch.to(self.kernel.device, torch.float32).contiguous()
                # raw depth [n, H, W] in the model's output buffer, reused by the next call
                depth = self.kernel(batch).unsqueeze(1)
            finishStream(self.stream)
            # _toGray finishes (synchronizes) each map before the next batch overwrites the buffer
            for i in range(depth.shape[0]):
                self.writeBuffer.write(self._toGray(depth[i : i + 1]))
        except Exception as e:
            self.recordFailure(e)
            logging.exception(f"Something went wrong while processing the frame, {e}")


class LimboStreamingKernel(LimboStreamingCuda):
    """video_limbo-kernel / video_limbo_v2-kernel / video_limbo_v3-kernel: DA3 streaming's chunks (one scene of
    --depth_window views, half of them repeated from the previous chunk) on the kernels, with the repeated views'
    first four blocks reused from the previous call."""

    def handleModels(self):
        if self.depth_method not in VIDEO_METHODS:
            raise ValueError(
                f"Unsupported Limbo kernel streaming model: {self.depth_method}"
            )
        self.kernel, reason = _tryKernel(
            self, views=self.depthWindow, batch=1, uint8=True
        )
        if self.kernel is None:
            _warnFallback(self.depth_method, reason)
            LimboCuda.handleModels(self)
        self._decodeWidth = self.newWidth
        self._decodeHeight = self.newHeight
        self._decodeResize = True
        # the frames the previous chunk kept (its last half), to reuse when the next window starts with them
        self._kept = ()
        logging.info(
            "Limbo depth streaming%s: %s, chunk=%d, overlap=%d, input=%dx%d",
            " on the kernels" if self.kernel is not None else "",
            self.depth_method,
            self.depthWindow,
            self.depthWindow // 2,
            self.newWidth,
            self.newHeight,
        )

    def _modelDevice(self):
        if self.kernel is None:
            return super()._modelDevice()
        return self.kernel.device

    @torch.inference_mode()
    def _inferChunk(self, frames):
        if self.kernel is None:
            return super()._inferChunk(frames)
        return inferOverlappingChunk(self, frames)
