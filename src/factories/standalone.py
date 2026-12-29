"""Drivers for the capabilities that do not go through the main frame loop.

Each function is given the VideoProcessor and runs its own decode, process and
encode to the end.
"""


def _decodeResize(self) -> bool:
    """Whether the decoder must scale to ``self.width``/``self.height``.

    VideoProcessor already shrank those to a standalone run's one ``--resize``;
    a driver that decodes at the source size and builds or writes at these
    dimensions crops the picture (stabilize), feeds a model frames of a size
    it was not built for (motion blur) or hands the encoder frames it refuses
    (object detection).
    """
    return any(spec.kind == "resize" for spec in getattr(self, "chain", ()))


def objectDetection(self):
    from src.factories.kernelFallback import runnableMethod

    # A -kernel method becomes an ONNX one where the kernels cannot run.
    objDetectMethod = runnableMethod(self.objDetectMethod)

    if "directml" in objDetectMethod or "openvino" in objDetectMethod:
        from src.objectDetection.objectDetection import ObjectDetectionDML

        driver = ObjectDetectionDML(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.half,
            objDetectMethod,
            self.totalFrames,
            self.objDetectDisableAnnotations,
            decodeResize=_decodeResize(self),
        )
    elif "tensorrt" in objDetectMethod or objDetectMethod.endswith("-kernel"):
        if "tensorrt" in objDetectMethod:
            from src.objectDetection.objectDetection import (
                ObjectDetectionTensorRT as ObjectDetection,
            )
        else:
            from src.objectDetection.kernel import (
                ObjectDetectionKernel as ObjectDetection,
            )

        driver = ObjectDetection(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.half,
            objDetectMethod,
            self.totalFrames,
            self.objDetectDisableAnnotations,
            decodeResize=_decodeResize(self),
        )
    else:
        raise ValueError(
            f"No object detection backend is wired up for method '{self.objDetectMethod}'."
        )

    # These drivers swallow their own pipeline exception, and this path never
    # reaches start(), so this is what lets main.py count the video as failed
    # instead of trusting the size of a half-written output file.
    self.processingError = driver.processingError


def autoClip(self):
    from src.factories.kernelFallback import runnableMethod

    # A -kernel method becomes the one with its weights where the kernels cannot run.
    autoclipMethod = runnableMethod(self.autoclipMethod)

    if autoclipMethod == "pyscenedetect":
        from src.autoclip.autoclip import AutoClip

        AutoClip(
            self.input,
            self.output,
            self.autoclipSens,
            self.inpoint,
            self.outpoint,
        )
    elif autoclipMethod in (
        "maxxvit-directml",
        "maxxvit-tensorrt",
        "maxxvit-kernel",
    ):
        from src.autoclip.autoclipMaxxvit import AutoClipMaxxvit

        AutoClipMaxxvit(
            self.input,
            self.output,
            autoclipMethod,
            self.autoclipSens,
            self.inpoint,
            self.outpoint,
            self.half,
        )
    elif autoclipMethod == "transnetv2":
        from src.autoclip.autoclipTransnetv2 import AutoClipTransnetv2

        AutoClipTransnetv2(
            self.input,
            self.output,
            self.autoclipSens,
            self.inpoint,
            self.outpoint,
            self.half,
        )
    elif autoclipMethod == "transnetv2-rocm":
        # Same TransNetV2 weights/arch as CUDA; torch.cuda (HIP) is selected
        # inside AutoClipTransnetv2 via torch.cuda.is_available().
        from src.autoclip.autoclipTransnetv2 import AutoClipTransnetv2

        AutoClipTransnetv2(
            self.input,
            self.output,
            self.autoclipSens,
            self.inpoint,
            self.outpoint,
            self.half,
        )
    elif autoclipMethod in ("omnishotcut", "omnishotcut-rocm"):
        # One class: torch.cuda (HIP on ROCm) is picked inside, else the CPU.
        # The model takes no threshold, so autoclipSens is not passed.
        from src.autoclip.autoclipOmniShotCut import AutoClipOmniShotCut

        AutoClipOmniShotCut(
            self.input,
            self.output,
            self.inpoint,
            self.outpoint,
        )
    elif autoclipMethod == "transnetv2-kernel":
        from src.autoclip.kernel import AutoClipTransnetv2Kernel

        AutoClipTransnetv2Kernel(
            self.input,
            self.output,
            self.autoclipSens,
            self.inpoint,
            self.outpoint,
            self.half,
        )
    elif autoclipMethod == "omnishotcut-kernel":
        from src.autoclip.kernel import AutoClipOmniShotCutKernel

        AutoClipOmniShotCutKernel(
            self.input,
            self.output,
            self.inpoint,
            self.outpoint,
        )
    else:
        raise ValueError(f"Unknown autoclip_method: {self.autoclipMethod}")


def segment(self):
    # self.fps, not self.outputFPS: segment bypasses the interpolating frame
    # loop and emits exactly one frame per decoded frame, so the interpolated
    # rate would stamp the container with 2x (or interpolateFactor x) the rate
    # it actually wrote -- a matte that plays fast and drifts off its audio.
    # Every other standalone driver already passes self.fps.
    if getattr(self, "segmentMask", ""):
        # Rotoscoping: mattes tracked ahead of time stand in for the model.
        from src.segment.trackedMatte import TrackedMatteSegment

        driver = TrackedMatteSegment(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            segment_batch=self.segmentBatch,
            matteFolder=self.segmentMask,
        )
    elif self.segmentMethod == "anime":
        from src.segment.animeSegment import AnimeSegment

        driver = AnimeSegment(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            segment_batch=self.segmentBatch,
        )
    elif self.segmentMethod in ("anime-kernel", "birefnet-kernel"):
        # falls back to the CUDA method's PyTorch path when the kernels cannot run
        from src.segment.segmentKernel import AnimeSegmentKernel, BiRefNetSegmentKernel

        segmentClass = (
            AnimeSegmentKernel
            if self.segmentMethod == "anime-kernel"
            else BiRefNetSegmentKernel
        )
        driver = segmentClass(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            segment_batch=self.segmentBatch,
        )
    elif self.segmentMethod == "anime-tensorrt":
        from src.segment.animeSegment import AnimeSegmentTensorRT

        driver = AnimeSegmentTensorRT(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            segment_batch=self.segmentBatch,
            decodeResize=_decodeResize(self),
        )
    elif self.segmentMethod == "anime-directml":
        from src.segment.animeSegment import AnimeSegmentDirectML

        driver = AnimeSegmentDirectML(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            decodeResize=_decodeResize(self),
        )
    elif self.segmentMethod == "anime-rocm":
        from src.segment.animeSegment import AnimeSegmentROCm

        driver = AnimeSegmentROCm(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            segment_batch=self.segmentBatch,
        )
    elif self.segmentMethod in ("birefnet", "birefnet-rocm"):
        from src.segment.birefnetSegment import BiRefNetSegment

        driver = BiRefNetSegment(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            segment_batch=self.segmentBatch,
        )
    else:
        raise ValueError(
            f"No segmentation backend is wired up for method '{self.segmentMethod}'."
        )

    # These drivers swallow their own pipeline exception, and this path never
    # reaches start(), so this is what lets main.py count the video as failed
    # instead of trusting the size of a half-written output file.
    self.processingError = driver.processingError


def depth(self):
    from src.depth.backends._shared import expandableSegments

    with expandableSegments():
        _depth(self)


def _depth(self):
    match self.depthMethod:
        case "small_v2":
            from src.depth.backends.cuda import DepthCuda

            driver = DepthCuda(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "small_v2-mps":
            from src.depth.backends.mps import DepthMPS

            driver = DepthMPS(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "small_v2-tensorrt":
            from src.depth.backends.tensorrt import DepthTensorRTV2

            driver = DepthTensorRTV2(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                depth_batch=self.depthBatch,
            )

        case "small_v2-directml" | "small_v2-openvino":
            from src.depth.backends.directml import DepthDirectMLV2

            driver = DepthDirectMLV2(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
            )

        case "video_small_v2":
            from src.depth.backends.video import VideoDepthAnythingTorch

            driver = VideoDepthAnythingTorch(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_window=self.depthWindow,
            )

        case (
            "video_small_v3"
            | "video_base_v3"
            | "video_limbo"
            | "video_limbo_v2"
            | "video_limbo_v3"
            | "video_limbo-tensorrt"
            | "video_limbo_v2-tensorrt"
            | "video_limbo_v3-tensorrt"
            | "video_limbo-kernel"
            | "video_limbo_v2-kernel"
            | "video_limbo_v3-kernel"
            | "video_small_v3-kernel"
            | "video_base_v3-kernel"
        ):
            from src.depth.backends.da3_streaming import (
                DA3StreamingCuda,
                LimboStreamingCuda,
            )

            streamingClass = (
                LimboStreamingCuda
                if self.depthMethod.startswith("video_limbo")
                else DA3StreamingCuda
            )
            if self.depthMethod.endswith("-tensorrt"):
                from src.depth.backends.limbo_streaming_trt import (
                    LimboStreamingTensorRT,
                )

                streamingClass = LimboStreamingTensorRT
            elif self.depthMethod in ("video_small_v3-kernel", "video_base_v3-kernel"):
                # falls back to DA3StreamingCuda's PyTorch path when the kernels cannot run
                from src.depth.backends.families_kernel import DA3StreamingKernel

                streamingClass = DA3StreamingKernel
            elif self.depthMethod.endswith("-kernel"):
                # falls back to LimboStreamingCuda's PyTorch path when the kernels cannot run
                from src.depth.backends.limbo_kernel import LimboStreamingKernel

                streamingClass = LimboStreamingKernel
            driver = streamingClass(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_window=self.depthWindow,
            )

        case "video_small_v2-tensorrt":
            from src.depth.backends.tensorrt import VideoDepthTensorRT

            driver = VideoDepthTensorRT(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
            )

        case "small_v3" | "base_v3" | "large_v3":
            from src.depth.backends.cuda import DepthV3Cuda

            driver = DepthV3Cuda(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "small_v3-mps" | "base_v3-mps" | "large_v3-mps":
            from src.depth.backends.mps import DepthV3MPS

            driver = DepthV3MPS(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "limbo":
            from src.depth.backends.cuda import LimboCuda

            driver = LimboCuda(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "limbo_v2" | "limbo_v3":
            from src.depth.backends.cuda import LimboCuda

            driver = LimboCuda(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "limbo-kernel" | "limbo_v2-kernel" | "limbo_v3-kernel":
            # falls back to LimboCuda's PyTorch path when the kernels cannot run
            from src.depth.backends.limbo_kernel import LimboKernel

            driver = LimboKernel(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case (
            "small_v2-kernel"
            | "small_v3-kernel"
            | "base_v3-kernel"
            | "large_v3-kernel"
            | "moge3-kernel"
        ):
            # each falls back to its CUDA method when the kernels cannot run
            from src.depth.backends.families_kernel import (
                DepthKernel,
                DepthV3Kernel,
                MoGe3Kernel,
            )

            if self.depthMethod == "small_v2-kernel":
                kernelClass = DepthKernel
            elif self.depthMethod == "moge3-kernel":
                kernelClass = MoGe3Kernel
            else:
                kernelClass = DepthV3Kernel
            driver = kernelClass(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "video_small_v2-kernel":
            # falls back to VideoDepthAnythingTorch when the kernels cannot run
            from src.depth.backends.families_kernel import VideoDepthKernel

            driver = VideoDepthKernel(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_window=self.depthWindow,
            )

        case "limbo-mps":
            from src.depth.backends.mps import LimboMPS

            driver = LimboMPS(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "limbo_v2-mps" | "limbo_v3-mps":
            from src.depth.backends.mps import LimboMPS

            driver = LimboMPS(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "limbo-tensorrt":
            from src.depth.backends.tensorrt import LimboTensorRT

            driver = LimboTensorRT(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                depth_batch=self.depthBatch,
            )

        case "limbo_v2-tensorrt" | "limbo_v3-tensorrt":
            from src.depth.backends.tensorrt import LimboTensorRT

            driver = LimboTensorRT(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                depth_batch=self.depthBatch,
            )

        case "limbo-directml" | "limbo_v2-directml" | "limbo_v3-directml":
            from src.depth.backends.directml import LimboDirectML

            driver = LimboDirectML(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
            )

        case "limbo-openvino":
            from src.depth.backends.directml import LimboOpenVino

            driver = LimboOpenVino(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
            )

        case "limbo_v2-openvino" | "limbo_v3-openvino":
            from src.depth.backends.directml import LimboOpenVino

            driver = LimboOpenVino(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
            )

        case "small_v2-rocm":
            from src.depth.backends.rocm import DepthROCm

            driver = DepthROCm(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "video_small_v2-rocm":
            from src.depth.backends.rocm import VideoDepthTorchROCm

            driver = VideoDepthTorchROCm(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_window=self.depthWindow,
            )

        case "video_small_v3-rocm" | "video_base_v3-rocm":
            from src.depth.backends.rocm import DA3StreamingROCm

            driver = DA3StreamingROCm(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_window=self.depthWindow,
            )

        case "video_limbo-rocm" | "video_limbo_v2-rocm" | "video_limbo_v3-rocm":
            from src.depth.backends.rocm import LimboStreamingROCm

            driver = LimboStreamingROCm(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_window=self.depthWindow,
            )

        case "small_v3-rocm" | "base_v3-rocm" | "large_v3-rocm":
            from src.depth.backends.rocm import DepthV3ROCm

            driver = DepthV3ROCm(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "limbo-rocm" | "limbo_v2-rocm" | "limbo_v3-rocm":
            from src.depth.backends.rocm import LimboROCm

            driver = LimboROCm(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "moge3":
            from src.depth.backends.moge3 import MoGe3Cuda

            driver = MoGe3Cuda(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "moge3-mps":
            from src.depth.backends.moge3 import MoGe3MPS

            driver = MoGe3MPS(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "moge3-rocm":
            from src.depth.backends.rocm import MoGe3ROCm

            driver = MoGe3ROCm(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                compileMode=self.compileMode,
                depth_batch=self.depthBatch,
            )

        case "moge3-tensorrt":
            from src.depth.backends.moge3 import MoGe3TensorRT

            driver = MoGe3TensorRT(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
                depth_batch=self.depthBatch,
            )

        case "moge3-directml" | "moge3-openvino":
            from src.depth.backends.moge3 import MoGe3DirectML

            driver = MoGe3DirectML(
                self.input,
                self.output,
                self.width,
                self.height,
                self.fps,
                self.half,
                self.inpoint,
                self.outpoint,
                self.encodeMethod,
                self.depthMethod,
                self.benchmark,
                self.totalFrames,
                self.bitDepth,
                self.depthQuality,
            )

        case _:
            raise ValueError(
                f"Unsupported depth_method: {self.depthMethod}. "
                f"This value is accepted by the CLI but has no model wired up "
                f"in initializeModels.depth()."
            )

    # Same contract as segment()/objectDetection()/stabilize(): without it
    # main.py decides a depth run's outcome purely from the size of a possibly
    # half-written file, so a failed inference reported success and exited 0.
    self.processingError = driver.processingError


def motionBlur(self):
    from src.motionBlur import MotionBlurPipeline

    sceneChange = None
    if getattr(self, "sceneChange", False):
        # Built before RIFE: a transnetv2/omnishotcut prepass scans the input
        # now and frees its model, so the blur run has the GPU to itself.
        from src.factories.sceneChange import buildSceneChangeProcess
        from src.initializeModels import _announce

        _announce(f"Initializing scene-cut detector: {self.sceneChangeMethod}...")
        sceneChange = buildSceneChangeProcess(self)

    MotionBlurPipeline(
        self.input,
        self.output,
        self.width,
        self.height,
        self.fps,
        half=self.half,
        inpoint=self.inpoint,
        outpoint=self.outpoint,
        encode_method=self.encodeMethod,
        benchmark=self.benchmark,
        totalFrames=self.totalFrames,
        bitDepth=self.bitDepth,
        interpolate_method=self.moblurMethod,
        interpolate_factor=self.moblurFactor,
        moblur_strength=self.moblurStrength,
        moblur_shutter_angle=self.moblurShutterAngle,
        moblur_gamma=self.moblurLinearBlend,
        mask=self.maskPath,
        ensemble=self.ensemble,
        dynamic_scale=self.dynamicScale,
        static_step=self.staticStep,
        compile_mode=self.compileMode,
        decode_method=self.decodeMethod,
        decode_resize=_decodeResize(self),
        scene_change=sceneChange,
    )
    # No processingError read-back: MotionBlurPipeline re-raises, so this line
    # would be unreachable on failure and always None on success. main()'s
    # per-video handler catches the raise and counts the run as failed.


def stabilize(self):
    from src.factories.kernelFallback import runnableMethod

    stabilizeMethod = runnableMethod(self.stabilizeMethod)

    if stabilizeMethod in ("dut", "dut-rocm"):
        from src.stabilize.dutStabilizer import VideoStabilizeDUT as VideoStabilize
    elif stabilizeMethod == "dut-kernel":
        from src.stabilize.dutKernel import VideoStabilizeDUTKernel as VideoStabilize
    else:
        from src.stabilize.stabilize import VideoStabilize

    stabilizer = VideoStabilize(
        self.input,
        self.output,
        self.width,
        self.height,
        self.fps,
        self.inpoint,
        self.outpoint,
        self.encodeMethod,
        self.benchmark,
        self.totalFrames,
        self.bitDepth,
        decodeResize=_decodeResize(self),
    )
    # VideoStabilize swallows its own pipeline exception, and this path never
    # reaches start(), so this is what lets main.py count the video as failed.
    self.processingError = stabilizer.processingError


def dedup(self):
    from src.dedup.standalone import DedupVideo
    from src.factories.dedup import buildDedupProcess
    from src.infra.cudaAllocator import TORCH_CUDA_DETECTORS, expandableSegments

    # Expandable segments only where torch holds a model's memory (FlowNetS'
    # CUDA graph), as the frame loop does.
    with expandableSegments(enabled=self.dedupMethod in TORCH_CUDA_DETECTORS):
        # Built at self.width/self.height: VideoProcessor already set those to
        # the run's one --resize, the size the decoder hands the detector.
        driver = DedupVideo(
            self.input,
            self.output,
            self.width,
            self.height,
            self.fps,
            buildDedupProcess(self),
            self.inpoint,
            self.outpoint,
            self.encodeMethod,
            self.benchmark,
            self.totalFrames,
            self.bitDepth,
            half=self.half,
            decodeMethod=self.decodeMethod,
            decodeResize=_decodeResize(self),
            framesOnly=getattr(self, "dedupFrames", False),
        )
    # DedupVideo swallows its own pipeline exception, and this path never
    # reaches start(), so this is what lets main.py count the video as failed.
    self.processingError = driver.processingError
