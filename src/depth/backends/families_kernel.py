"""The `-kernel` depth methods beside Limbo's, on the tas-kernels package's CUDA kernels.

    small_v2-kernel                              -> DepthKernel (DepthCuda's contract)
    small_v3-kernel, base_v3-kernel, large_v3-kernel -> DepthV3Kernel (DepthV3Cuda's)
    video_small_v3-kernel, video_base_v3-kernel  -> DA3StreamingKernel (DA3StreamingCuda's)
    video_small_v2-kernel                        -> VideoDepthKernel (VideoDepthAnythingTorch's)
    moge3-kernel                                 -> MoGe3Kernel (MoGe3Cuda's)

Each reads the CUDA method's checkpoint and runs it at the CUDA method's input size, with
the same windows, stretch and output size. What the drivers rely on:

  * a model takes RGB frames in 0..1 (or uint8, divided by 255 in the kernels) and
    normalizes them itself. Never fp16 frames: rounding the decoded values first costs
    more accuracy than the kernels do. The kernels do not follow ``--precision``.
  * a call launches on the current CUDA stream and returns its own buffer, which the
    next call writes again: every map is cloned on that stream before it is handed on.

When the kernels cannot run (tas-kernels missing or older than 0.9.0, no RTX 30 or newer
GPU, not enough memory), the driver warns and becomes the CUDA method. A checkpoint the
kernels refuse (ValueError) is an error.
"""

import importlib
import logging

import torch

from src.constants import ADOBE
from src.depth.backends._shared import (
    aspectKeepingInputSize,
    calculateAspectRatio,
    longestSideShape,
    stackFrames,
)
from src.depth.backends.cuda import DepthCuda, DepthV3Cuda
from src.depth.backends.da3_streaming import DA3StreamingCuda
from src.depth.backends.limbo_kernel import inferOverlappingChunk
from src.depth.backends.moge3 import MoGe3Cuda, _checkpointPath, _fitFrame, _setSizes
from src.depth.backends.video import VideoDepthAnythingTorch
from src.infra.cudaStreams import waitForCaller
from src.infra.logAndPrint import logWarning
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.upscale.kernel import (
    KERNEL_SUFFIX,
    familyUnavailableReason,
    finishStream,
    readStateDict,
)

if ADOBE:
    from src.server.aeComms import progressState

# What a missing kernel, a library mismatch or a full GPU raises. Not ValueError: that is
# the model refusing the checkpoint.
_KERNEL_ERRORS = (RuntimeError, OSError, AttributeError, ImportError)


def _startKernel(driver, module: str, build) -> bool:
    """Sets ``driver.kernel`` to ``build(tas_kernels.<module>)`` and gives the driver its
    stream. Where that cannot run, warns, turns ``driver.depth_method`` into the CUDA
    method and returns False: the caller then loads that one."""
    method = driver.depth_method
    if ADOBE:
        progressState.update({"status": f"Loading depth model: {method}..."})
    driver.kernel = None
    reason = familyUnavailableReason(module)
    if reason is None:
        try:
            driver.kernel = build(importlib.import_module(f"tas_kernels.{module}"))
        except _KERNEL_ERRORS as error:
            reason = str(error)
    if driver.kernel is None:
        driver.depth_method = method.removesuffix(KERNEL_SUFFIX)
        logWarning(
            f"{method} cannot run here: {reason}. Using {driver.depth_method} instead."
        )
        return False
    if driver.compileMode != "default":
        logging.info(f"compileMode {driver.compileMode} ignored for {method}")
        driver.compileMode = "default"
    driver.stream = torch.cuda.Stream()
    return True


def _weights(model: str, half: bool) -> dict:
    path = resolveWeightPath(
        model,
        modelsMap(model=model, modelType="pth", half=half),
        half=half,
        modelType="pth",
    )
    return readStateDict(path, trusted=True)


class DepthKernel(DepthCuda):
    """small_v2-kernel: frames decoded at the model size, one forward of --depth_batch
    frames, then DepthCuda's resize and per-frame min-max in the kernels."""

    def handleModels(self):
        self.newHeight, self.newWidth = aspectKeepingInputSize(
            self.width, self.height, self.depthQuality
        )

        def build(depth):
            return depth.DepthAnythingV2Model(
                _weights(self.depth_method.removesuffix(KERNEL_SUFFIX), self.half),
                self.newHeight,
                self.newWidth,
                batch=self.depthBatch,
                dtype=torch.float32,
            )

        if not _startKernel(self, "depth", build):
            super().handleModels()
            return
        # The decoder hands over fp32 frames then; nothing else reads it.
        self.half = False
        logging.info(
            f"Depth Anything V2 kernels: {self.newWidth}x{self.newHeight}, "
            f"batch={self.depthBatch}"
        )

    @torch.inference_mode()
    def processBatch(self, frames):
        if self.kernel is None:
            super().processBatch(frames)
            return
        try:
            waitForCaller(self.stream)
            with torch.cuda.stream(self.stream):
                batch = frames[0] if len(frames) == 1 else torch.cat(frames, dim=0)
                batch = batch.to(self.kernel.device, torch.float32).contiguous()
                grays = self.kernel.gray(self.kernel(batch), self.height, self.width)
                grays = grays.clone().unsqueeze(1)
            # The writer copies on its own stream and never waits on ours.
            finishStream(self.stream)
            for i in range(grays.shape[0]):
                self.writeBuffer.write(grays[i : i + 1])
        except Exception as e:
            self.recordFailure(e)
            logging.exception(f"Something went wrong while processing the frame, {e}")


def _startDA3(driver, views: int, batch: int) -> bool:
    """DepthV3Cuda's input size and the DepthAnything3Model for it, taking the decoder's
    uint8 frames."""
    processRes = calculateAspectRatio(
        driver.width, driver.height, driver.depthQuality, True
    )
    height, width = longestSideShape(driver.width, driver.height, processRes)
    name = driver.depth_method.removeprefix("video_").removesuffix(KERNEL_SUFFIX)

    def build(depth):
        return depth.DepthAnything3Model(
            _weights(name, driver.half),
            height,
            width,
            batch=batch,
            views=views,
            dtype=torch.uint8,
        )

    if not _startKernel(driver, "depth", build):
        return False
    driver._decodeHeight, driver._decodeWidth = height, width
    driver._decodeResize = True
    logging.info(
        f"Depth Anything 3 kernels: {name}, {width}x{height}, "
        f"batch={batch}, views={views}"
    )
    return True


class DepthV3Kernel(DepthV3Cuda):
    """small_v3-kernel / base_v3-kernel / large_v3-kernel: DepthV3Cuda's loop. A batch's
    maps are written once the next batch is queued, at the model's size: the writer
    resizes them."""

    def handleModels(self):
        if not _startDA3(self, views=1, batch=self.depthBatch):
            super().handleModels()

    @torch.inference_mode()
    def _submitBatch(self, frames, sink):
        if self.kernel is None:
            super()._submitBatch(frames, sink)
            return
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            try:
                images = stackFrames(frames, self.kernel.device)
                images = images.permute(0, 3, 1, 2).contiguous()
                grays = self.kernel.gray(self.kernel(images)).clone()
            except Exception as e:
                sink.fail(e, len(frames))
                return
            # Here, not outside: the sink's event belongs on the stream of the work.
            sink.submit(list(grays))


class DA3StreamingKernel(DA3StreamingCuda):
    """video_small_v3-kernel / video_base_v3-kernel: DA3 streaming's chunks as one scene of
    --depth_window views, with the repeated half's first blocks reused from the chunk
    before."""

    def handleModels(self):
        # The frames the previous chunk kept, for inferOverlappingChunk.
        self._kept = ()
        if not _startDA3(self, views=self.depthWindow, batch=1):
            super().handleModels()

    @torch.inference_mode()
    def _inferChunk(self, frames):
        if self.kernel is None:
            return super()._inferChunk(frames)
        return inferOverlappingChunk(self, frames)

    def _depthGray(self, depth):
        if self.kernel is None:
            return super()._depthGray(depth)
        return self.kernel.gray(depth, video=True).clone()

    def process(self):
        if self.kernel is None:
            super().process()
            return
        # The chunks' alignment, the stretch and the sink's events all follow the
        # forward on its stream.
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            super().process()


class VideoDepthKernel(VideoDepthAnythingTorch):
    """video_small_v2-kernel: Video Depth Anything's stream, frame by frame. The kernels
    resize the source frames to the network's size themselves, as OpenCV does."""

    def handleModels(self):
        def build(depth):
            self._stateDict = _weights(
                self.depth_method.removesuffix(KERNEL_SUFFIX).replace(
                    "video_", "og_video_"
                ),
                self.half,
            )
            return self._build(depth, self.height, self.width)

        if not _startKernel(self, "depth", build):
            self._stateDict = None
            super().handleModels()

    def _build(self, depth, height: int, width: int):
        return depth.VideoDepthAnythingModel(
            self._stateDict,
            height,
            width,
            size=self.inputSize,
            window=self.depthWindow,
            dtype=torch.uint8,
        )

    def _resetVideoDepthState(self):
        if self.kernel is None:
            super()._resetVideoDepthState()
            return
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.kernel.reset()

    @torch.inference_mode()
    def processFrame(self, frame):
        if self.kernel is None:
            super().processFrame(frame)
            return
        try:
            size = tuple(frame.shape[:2])
            if size != tuple(self.kernel.source):
                # Frames come at the source's size, which --resize does not change. The
                # new model starts a new stream, and so do the frames of a new size.
                finishStream(self.stream)
                self.kernel = self._build(
                    importlib.import_module("tas_kernels.depth"), *size
                )
            waitForCaller(self.stream)
            with torch.cuda.stream(self.stream):
                image = stackFrames([frame], self.kernel.device)
                gray = self.kernel.gray(self.kernel(image)).clone().unsqueeze(1)
            # The writer copies on its own stream and never waits on ours.
            finishStream(self.stream)
            self.writeBuffer.write(gray)
        except Exception as e:
            self.recordFailure(e)
            logging.exception(f"Something went wrong while processing the frame, {e}")
            self._resetVideoDepthState()


class MoGe3Kernel(MoGe3Cuda):
    """moge3-kernel: encoder, voxel refiner and post-process in the kernels, one frame at
    a time as MoGe3Cuda."""

    def handleModels(self):
        def build(moge3):
            return moge3.MoGe3Model(
                readStateDict(
                    _checkpointPath(self.depth_method, self.half), trusted=True
                ),
                self.height,
                self.width,
                quality=self.depthQuality,
                half=False,
            )

        if not _startKernel(self, "moge3", build):
            super().handleModels()
            return
        _setSizes(self)
        # The decoder hands over fp32 frames then; nothing else reads it.
        self.half = False

    @torch.inference_mode()
    def processBatch(self, frames):
        if self.kernel is None:
            super().processBatch(frames)
            return
        for frame in frames:
            try:
                waitForCaller(self.stream)
                with torch.cuda.stream(self.stream):
                    image = _fitFrame(frame, self.newHeight, self.newWidth)
                    gray = self.kernel(image.contiguous()).clone()
                # The writer copies on its own stream and never waits on ours.
                finishStream(self.stream)
                self.writeBuffer.write(gray)
            except Exception as e:
                self.recordFailure(e)
                logging.exception(
                    f"Something went wrong while processing the frame, {e}"
                )
