import logging
import math
import os

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller

from .infra.isCudaInit import CudaChecker
from .infra.logAndPrint import logAndPrint, logWarning
from .infra.providerCheck import warnCpuFallback, warnIfProviderMissing
from .model.download import resolveWeightPath
from .model.registry import modelsMap

if ADOBE:
    from src.server.aeComms import progressState

checker = CudaChecker()

# SCUNet's windowed attention needs both dims divisible by 64. The vendored
# arch's check_image_size is a no-op (keeps the graph ONNX-exportable), so the
# eager paths pad around the model instead.
_PAD_MULTIPLES = {"scunet": 64}

# Restore models that must run in fp32 whatever --precision says. NAFNet's
# LayerNorm squares activations of ~4e3 on ordinary frames and overflows fp16
# (output is noise); spandrel marks it supports_half=False, but that check sits
# on the descriptor, which handleModel unwraps before casting.
_FP32_ONLY = ("deepdeband-f", "nafnet")


def _padMultipleFor(method: str, loaded) -> int:
    """The multiple both frame dims are padded to for ``method``.

    The table's own entry, combined with the size requirement spandrel reports
    for the loaded arch (DRUNet/dpir: 8; it downsamples three times and adds
    the skips back unpadded, so 854x480 crashed). ``loaded`` is the spandrel
    descriptor, or a custom-loaded module that has none.
    """
    multiple = getattr(getattr(loaded, "size_requirements", None), "multiple_of", 1)
    return math.lcm(_PAD_MULTIPLES.get(method, 1), int(multiple or 1))


def _padRightBottom(frame: torch.Tensor, multiple: int) -> torch.Tensor:
    """Pad ``frame`` on the right/bottom up to ``multiple``; unchanged if aligned.

    Reflect is upstream SCUNet's mode; it needs the pad smaller than the
    dimension, so only frames under ~64px fall back to replicate.
    """
    height, width = frame.shape[-2:]
    padH = -height % multiple
    padW = -width % multiple
    if not (padH or padW):
        return frame
    mode = "reflect" if padW < width and padH < height else "replicate"
    return torch.nn.functional.pad(frame, (0, padW, 0, padH), mode=mode)


def _cropTo(
    output: torch.Tensor, height: int, width: int, channelsLast: bool
) -> torch.Tensor:
    """Crop a padded model output back to ``height`` x ``width``."""
    if tuple(output.shape[-2:]) == (height, width):
        return output
    memoryFormat = torch.channels_last if channelsLast else torch.contiguous_format
    return output[:, :, :height, :width].contiguous(memory_format=memoryFormat)


class UnifiedRestoreCuda:
    # NVIDIA CUDA only: the ROCm subclass keeps the plain ops.
    fuseEpilogues = True

    def __init__(
        self,
        model: str = "scunet",
        half: bool = True,
    ):
        """
        Initialize the denoiser with the desired model

        Args:
            model (str): The model to use for denoising
            width (int): The width of the input frame
            height (int): The height of the input frame
            half (bool): Whether to use half precision
            customModel (str): The path to a custom model file
        """

        self.model = model
        self.half = half
        self.CHANNELSLAST = True
        self.handleModel()

    def handleModel(self):
        """
        Load the Model
        """
        if ADOBE:
            progressState.update({"status": f"Loading restore model: {self.model}..."})

        method = self.model

        from src.spandrelCompat import loadSpandrelModel

        if self.model in _FP32_ONLY:
            self.half = False
            print(
                f"{self.model} does not support half precision, using float32 instead"
            )

        self.filename = modelsMap(self.model)
        modelPath = resolveWeightPath(self.model, self.filename)

        customLoaders = ("gater3", "deepdeband-f")
        if self.model not in customLoaders:
            try:
                self.model = loadSpandrelModel(modelPath)
                if isinstance(self.model, dict):
                    self.model = loadSpandrelModel(modelPath, self.model)
            except Exception as e:
                logging.error(f"Error loading model: {e}")
        else:
            if self.model == "gater3":
                from safetensors.torch import load_file

                from src.extraArches.gaterv3 import GateRV3

                self.CHANNELSLAST = False

                self.model = GateRV3()

                stateDict = load_file(modelPath)
                self.model.load_state_dict(stateDict)
                del stateDict
            elif self.model == "deepdeband-f":
                from src.extraArches.deepdeband import DeepDebandF

                self.CHANNELSLAST = False

                wrapper = DeepDebandF()
                stateDict = torch.load(modelPath, map_location="cpu")
                wrapper.net.load_state_dict(stateDict)
                self.model = wrapper
                del stateDict

        self.padMultiple = _padMultipleFor(method, self.model)

        try:
            # Weird spandrel hack to bypass ModelDecriptor
            self.model = self.model.model
        except Exception:
            pass

        self.model = self.model.eval()

        from src.spandrelCompat import UnsupportedDtypeError

        if self.half:
            try:
                self.model = self.model.half()
                self.dType = torch.float16
            except UnsupportedDtypeError as e:
                logging.error(f"Model does not support half precision: {e}")
                self.model = self.model.float()
                self.half = False
                self.dType = torch.float32
            except Exception as e:
                logging.error(f"Error converting model to half precision: {e}")
                self.model = self.model.float()
                self.half = False
                self.dType = torch.float32
        else:
            self.model = self.model.float()  # Sanity check, should not be needed
            self.dType = torch.float32

        if checker.cudaAvailable:
            self.model = self.model.cuda()
            torch.cuda.empty_cache()

        self.stream = torch.cuda.Stream()

        if self.CHANNELSLAST:
            self.model.to(memory_format=torch.channels_last)
        else:
            self.model.to(memory_format=torch.contiguous_format)

        if self.fuseEpilogues and checker.cudaAvailable:
            # Bias/activation epilogues in one kernel (bit-identical).
            from src.model.fusedEpilogues import fuseEpilogues

            fuseEpilogues(self.model)

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor) -> torch.tensor:
        height, width = frame.shape[-2:]
        # The frame was made on the caller's stream; this stream must not read it first.
        if frame.is_cuda:
            self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            frame = _padRightBottom(frame, self.padMultiple)
            if self.CHANNELSLAST:
                frame = frame.to(
                    checker.device,
                    non_blocking=True,
                    dtype=self.dType,
                    memory_format=torch.channels_last,
                )
            else:
                frame = frame.to(checker.device, non_blocking=True, dtype=self.dType)
            frame = self.model(frame)
            # Crop before the sync: the writer never waits on this stream.
            if self.padMultiple > 1:
                frame = _cropTo(frame, height, width, self.CHANNELSLAST)
        self.stream.synchronize()
        return frame


class UnifiedRestoreROCm(UnifiedRestoreCuda):
    """ROCm (HIP) restore. Eager, no custom streams.

    Strips "-rocm" before weight resolution, then runs on the default HIP
    stream. Same weights and device placement (torch.cuda/HIP) as CUDA.
    """

    fuseEpilogues = False

    def __init__(
        self,
        model: str = "scunet-rocm",
        half: bool = True,
    ):
        base = model.replace("-rocm", "")
        super().__init__(model=base, half=half)
        self.stream = None

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor) -> torch.tensor:
        height, width = frame.shape[-2:]
        frame = _padRightBottom(frame, self.padMultiple)
        if self.CHANNELSLAST:
            frame = frame.to(
                checker.device,
                non_blocking=True,
                dtype=self.dType,
                memory_format=torch.channels_last,
            )
        else:
            frame = frame.to(checker.device, non_blocking=True, dtype=self.dType)
        frame = self.model(frame)
        if self.padMultiple > 1:
            frame = _cropTo(frame, height, width, self.CHANNELSLAST)
        if frame.device.type == "cuda":
            torch.cuda.current_stream().synchronize()
        return frame


class AutoCAS:
    """
    AutoCAS — AMD FidelityFX Contrast Adaptive Sharpening (PyTorch port) with
    automatic strength detection. Deterministic signal-processing filter: no
    weights, nothing to download. Replaces the old FFmpeg `cas` --sharpen path
    with a frame-tensor restore stage that auto-tunes its sharpening amount per
    frame from the image's own blur statistics.

    Runs on the input frame's own device (CUDA / CPU / MPS). The blur/contrast
    statistics are computed in fp32 internally, so fp16 input is safe.
    """

    def __init__(self, half: bool = True):
        if ADOBE:
            progressState.update({"status": "Loading restore model: autocas..."})

        from src.extraArches.cas import contrast_adaptive_sharpening

        self._cas = contrast_adaptive_sharpening
        self.half = half
        self.dType = torch.float16 if half else torch.float32
        self.stream = torch.cuda.Stream() if checker.cudaAvailable else None

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        # amount=None -> per-frame auto-tune from the frame's own blur signal.
        # Cast + filter run inside the restore stream (mirrors UnifiedRestoreCuda)
        # so the dtype cast is visible to the filter without a cross-stream race.
        if frame.is_cuda and self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                frame = self._cas(frame.to(dtype=self.dType), amount=None)
            self.stream.synchronize()
            return frame
        return self._cas(frame.to(dtype=self.dType), amount=None)


# NVIDIA Works Notice (required by NVIDIA Software License Agreement
# AI Product-Specific Terms §1.7.1 for distributed source files using
# the NVIDIA Video Effects SDK / Maxine):
#
#   This software contains source code provided by NVIDIA Corporation.
#
class MaxineRestore:
    """
    NVIDIA Maxine Video Effects same-size enhancement (DENOISE / DEBLUR).

    Quality parsed from method name:
      maxine-denoise_{low,medium,high,ultra}  -> DENOISE_*
      maxine-deblur_{low,medium,high,ultra}   -> DEBLUR_*

    API hard limits (Maxine 1.2.0):
      - Input dtype must be float32 (no fp16/bf16)
      - Input shape must be (3, H, W) (no batch, no channels_last)

    """

    _VALID_QUALITIES = {
        "DENOISE_LOW",
        "DENOISE_MEDIUM",
        "DENOISE_HIGH",
        "DENOISE_ULTRA",
        "DEBLUR_LOW",
        "DEBLUR_MEDIUM",
        "DEBLUR_HIGH",
        "DEBLUR_ULTRA",
    }

    def __init__(
        self,
        method: str = "maxine-denoise_high",
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
    ):
        self.method = method
        self.half = half
        self.width = width
        self.height = height

        if not checker.cudaAvailable:
            raise RuntimeError("MaxineRestore requires a CUDA-capable NVIDIA GPU")

        if self.half:
            logAndPrint(
                "NVIDIA Maxine API requires float32 input; forcing half=False.",
                "yellow",
            )
            self.half = False

        self.qualityName = self._parseQuality(self.method)

        self.handleModel()

    @classmethod
    def _parseQuality(cls, method: str) -> str:
        suffix = method.lower().replace("maxine", "", 1).lstrip("-")
        name = suffix.upper()
        if name not in cls._VALID_QUALITIES:
            raise ValueError(
                f"Unknown Maxine restore quality '{name}' in method "
                f"'{method}'. Valid: {sorted(cls._VALID_QUALITIES)}"
            )
        return name

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading Maxine restore ({self.qualityName})..."}
            )

        import nvvfx
        from nvvfx import VideoSuperRes

        self.nvvfx = nvvfx

        quality = VideoSuperRes.QualityLevel[self.qualityName]
        deviceIdx = checker.device.index if checker.device.index is not None else 0

        self.sdkModel = VideoSuperRes(quality=quality, device=deviceIdx)
        self.sdkModel.output_width = self.width
        self.sdkModel.output_height = self.height

        try:
            self.sdkModel.load()
        except Exception as e:
            logging.error(f"Maxine restore load failed: {e}")
            raise

        self.dummyInput = torch.zeros(
            (3, self.height, self.width),
            device=checker.device,
            dtype=torch.float32,
        ).contiguous()

        self.dummyOutput = torch.zeros(
            (1, 3, self.height, self.width),
            device=checker.device,
            dtype=torch.float32,
        ).contiguous()

        # No custom streams — default stream throughout. See NvidiaVSR for
        # rationale: multi-stream gave no measurable gain and added
        # cross-stream visibility risk against upstream/downstream stages.

        for _ in range(5):
            _out = self.sdkModel.run(self.dummyInput, stream_ptr=0)
            _ = torch.from_dlpack(_out.image).clone()
        self.dummyInput.uniform_(0.0, 1.0)
        for _ in range(5):
            _out = self.sdkModel.run(self.dummyInput, stream_ptr=0)
            _ = torch.from_dlpack(_out.image).clone()
        self.dummyInput.zero_()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        src = frame.squeeze(
            0
        )  # We are always using 4 dim throughout the process, but Maxine API expects 3 dim (C,H,W), so remove batch dim here.
        self.dummyInput.copy_(src.contiguous(), non_blocking=False)
        outCapsule = self.sdkModel.run(self.dummyInput, stream_ptr=0)
        restored = torch.from_dlpack(outCapsule.image)  # (3, H, W)
        self.dummyOutput[0].copy_(restored, non_blocking=False)
        output = self.dummyOutput.clone()
        torch.cuda.synchronize()
        return output


class UnifiedRestoreMPS:
    """
    Apple Silicon (MPS) restore. Mirrors UnifiedRestoreCuda but drops
    torch.cuda.Stream. Shares weights with the CUDA path: the "-mps" suffix
    on the method name is stripped before resolving model files.
    """

    def __init__(
        self,
        model: str = "scunet-mps",
        half: bool = True,
    ):
        self.model = model.replace("-mps", "")
        self.half = half
        self.CHANNELSLAST = True
        self.device = torch.device("mps")
        self.handleModel()

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading MPS restore model: {self.model}..."}
            )

        if self.model in _FP32_ONLY:
            self.half = False
            print(
                f"{self.model} does not support half precision, using float32 instead"
            )

        from src.spandrelCompat import loadSpandrelModel

        method = self.model
        self.filename = modelsMap(self.model)
        modelPath = resolveWeightPath(self.model, self.filename)

        if self.model not in ["gater3"]:
            try:
                self.model = loadSpandrelModel(modelPath)
                if isinstance(self.model, dict):
                    self.model = loadSpandrelModel(modelPath, self.model)
            except Exception as e:
                logging.error(f"Error loading model: {e}")
        else:
            from safetensors.torch import load_file

            if self.model == "gater3":
                from src.extraArches.gaterv3 import GateRV3

                self.CHANNELSLAST = False
                self.model = GateRV3()
                stateDict = load_file(modelPath)
                self.model.load_state_dict(stateDict)
                del stateDict

        self.padMultiple = _padMultipleFor(method, self.model)

        try:
            # Weird spandrel hack to bypass ModelDescriptor
            self.model = self.model.model
        except Exception:
            pass

        self.model = self.model.eval()

        if self.half:
            self.model = self.model.half()
            self.dType = torch.float16
        else:
            self.model = self.model.float()
            self.dType = torch.float32

        self.model = self.model.to(self.device)

        if self.CHANNELSLAST:
            self.model.to(memory_format=torch.channels_last)
        else:
            self.model.to(memory_format=torch.contiguous_format)

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor) -> torch.tensor:
        height, width = frame.shape[-2:]
        moved = _padRightBottom(
            frame.to(self.device, dtype=self.dType), self.padMultiple
        )
        if self.CHANNELSLAST:
            moved = moved.to(memory_format=torch.channels_last)
        output = self.model(moved)
        if self.padMultiple > 1:
            output = _cropTo(output, height, width, self.CHANNELSLAST)
        torch.mps.synchronize()
        return output


class UnifiedRestoreTensorRT:
    def __init__(
        self,
        restoreMethod: str = "anime1080fixer-tensorrt",
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
        forceStatic: bool = False,
    ):
        """
        Initialize the upscaler with the desired model

        Args:
            restoreMethod (str): The method to use for upscaling
            upscaleFactor (int): The factor to upscale by
            half (bool): Whether to use half precision
            width (int): The width of the input frame
            height (int): The height of the input frame
            customModel (str): The path to a custom model file
        """

        # Attempt to lazy load for faster startup

        from src.utils.tensorrt_import import trt

        from .model.trtHandler import (
            tensorRTEngineCreator,
            tensorRTEngineLoader,
            tensorRTEngineNameHandler,
        )

        self.trt = trt
        self.tensorRTEngineCreator = tensorRTEngineCreator
        self.tensorRTEngineLoader = tensorRTEngineLoader
        self.tensorRTEngineNameHandler = tensorRTEngineNameHandler

        self.restoreMethod = restoreMethod
        self.half = half
        self.width = width
        self.height = height
        self.forceStatic = forceStatic

        # Same downgrade as UnifiedRestoreDirectML: SCUNet ships no fp16 ONNX,
        # so modelsMap raises for half=True and --precision defaults to fp16. Drop
        # precision for this restore pass rather than aborting the run.
        if self.half and "scunet" in self.restoreMethod:
            logAndPrint(
                f"{self.restoreMethod} has no half precision ONNX model; "
                f"running this restore pass in full precision.",
                "yellow",
            )
            self.half = False

        self.handleModel()

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading TensorRT restore model: {self.restoreMethod}..."}
            )

        self.originalHeight = self.height
        self.originalWidth = self.width

        if self.restoreMethod in ["scunet-tensorrt"]:
            if self.forceStatic is not True:
                self.forceStatic = True
                logAndPrint(
                    "Forcing static engine due to SCUNET limitations.",
                    "yellow",
                )
            # SCUNet's windowed attention needs both dims divisible by 64. Pad
            # right/bottom up to the multiple and crop the surplus off the
            # output; resizing instead stretched the content and the crop then
            # cut off its right and bottom edges.
            self.height = (self.height + 63) // 64 * 64
            self.width = (self.width + 63) // 64 * 64

        padW = self.width - self.originalWidth
        padH = self.height - self.originalHeight
        self.padding = (0, padW, 0, padH)
        # Reflect (upstream SCUNet's mode) needs the pad smaller than the
        # dimension; only frames under ~64px fall back to replicate.
        self.padMode = (
            "reflect"
            if padW < self.originalWidth and padH < self.originalHeight
            else "replicate"
        )

        if self.width >= 1920 and self.height >= 1080:
            if self.forceStatic is not True:
                self.forceStatic = True
                logAndPrint(
                    "Forcing static engine due to resolution being equal or greater than 1080p.",
                    "yellow",
                )
            if self.restoreMethod in ["scunet-tensorrt"]:
                logAndPrint(
                    "!WARNING:! SCUNET requires more than 24GB of VRAM for 1920x1080 resolutions or higher.",
                    "red",
                )

        self.filename = modelsMap(
            self.restoreMethod,
            modelType="onnx",
            half=self.half,
        )
        folderName = self.restoreMethod.replace("-tensorrt", "-onnx")
        self.modelPath = resolveWeightPath(
            folderName,
            self.filename,
            downloadModel=self.restoreMethod,
            modelType="onnx",
            half=self.half,
        )

        self.dtype = torch.float16 if self.half else torch.float32

        enginePath = self.tensorRTEngineNameHandler(
            modelPath=self.modelPath,
            fp16=self.half,
            optInputShape=[1, 3, self.height, self.width],
        )

        self.engine, self.context = self.tensorRTEngineLoader(enginePath)
        if (
            self.engine is None
            or self.context is None
            or not os.path.exists(enginePath)
        ):
            self.engine, self.context = self.tensorRTEngineCreator(
                modelPath=self.modelPath,
                enginePath=enginePath,
                fp16=self.half,
                inputsMin=[1, 3, 8, 8],
                inputsOpt=[1, 3, self.height, self.width],
                inputsMax=[1, 3, self.height, self.width],
                forceStatic=self.forceStatic,
            )

        self.stream = torch.cuda.Stream()
        self.dummyInput = torch.zeros(
            (1, 3, self.height, self.width),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        )

        self.dummyOutput = torch.zeros(
            (1, 3, self.height, self.width),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        )

        self.bindings = [self.dummyInput.data_ptr(), self.dummyOutput.data_ptr()]

        for i in range(self.engine.num_io_tensors):
            self.context.set_tensor_address(
                self.engine.get_tensor_name(i), self.bindings[i]
            )
            tensor_name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(tensor_name) == self.trt.TensorIOMode.INPUT:
                self.context.set_input_shape(tensor_name, self.dummyInput.shape)

        self.normStream = torch.cuda.Stream()
        self.outputStream = torch.cuda.Stream()
        self.cudaGraph = torch.cuda.CUDAGraph()
        self.initTorchCudaGraph()

    @torch.inference_mode()
    def initTorchCudaGraph(self):
        with torch.cuda.graph(self.cudaGraph, stream=self.stream):
            self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()

    @torch.inference_mode()
    def processFrame(self, frame):
        # The frame was made on the caller's stream; reading it on normStream before that
        # work finishes copies a half-written frame (seen as a garbage restore).
        self.normStream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.normStream):
            if self.padding[1] or self.padding[3]:
                frame = torch.nn.functional.pad(frame, self.padding, mode=self.padMode)
            self.dummyInput.copy_(
                frame.to(dtype=self.dtype),
                non_blocking=False,
            )
        self.normStream.synchronize()

    @torch.inference_mode()
    def processOutput(self):
        waitForCaller(self.outputStream)
        with torch.cuda.stream(self.outputStream):
            output = self.dummyOutput[
                :, :, : self.originalHeight, : self.originalWidth
            ].clamp(0, 1)
        self.outputStream.synchronize()

        return output

    @torch.inference_mode()
    def __call__(self, frame):
        self.processFrame(frame)

        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.cudaGraph.replay()
        self.stream.synchronize()
        return self.processOutput()


class UnifiedRestoreDirectML:
    def __init__(
        self,
        restoreMethod: str = "anime1080fixer-tensorrt",
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
    ):
        """
        Initialize the upscaler with the desired model

        Args:
            restoreMethod (str): The method to use for upscaling
            half (bool): Whether to use half precision
            width (int): The width of the input frame
            height (int): The height of the input frame
        """
        if "openvino" in restoreMethod:
            logAndPrint(
                "OpenVINO backend is an experimental feature, please report any issues you encounter.",
                "yellow",
            )
            import openvino  # noqa: F401

        import numpy as np
        import onnxruntime as ort

        self.ort = ort
        self.np = np
        self.ort.set_default_logger_severity(3)

        self.restoreMethod = restoreMethod
        self.half = half
        self.width = width
        self.height = height

        # SCUNet ships no fp16 ONNX (modelsMap raises for half=True), and
        # --precision defaults to fp16, so `--restore_method scunet-directml` used
        # to abort the whole run. Drop precision for this one backend instead of
        # forcing the global --precision to fp32, which would also derate
        # upscale/interpolate in the same run.
        if self.half and "scunet" in self.restoreMethod:
            logAndPrint(
                f"{self.restoreMethod} has no half precision ONNX model; "
                f"running this restore pass in full precision.",
                "yellow",
            )
            self.half = False

        self.handleModel()

    def handleModel(self):
        """
        Load the desired model
        """
        if ADOBE:
            progressState.update(
                {"status": f"Loading DirectML restore model: {self.restoreMethod}..."}
            )

        method = self.restoreMethod
        if "openvino" in self.restoreMethod:
            method = method.replace("openvino", "directml")

        # half=self.half, not the modelsMap default of True: every model here
        # ships a real paired fp16/fp32 ONNX, so omitting it loaded the fp16
        # file under --precision fp32 while resolveWeightPath below downloaded per
        # the real flag -- and it made scunet (fp32 only) raise unconditionally.
        self.filename = modelsMap(method, modelType="onnx", half=self.half)
        if "-directml" in self.restoreMethod:
            folderName = self.restoreMethod.replace("-directml", "-onnx")
        elif "-openvino" in self.restoreMethod:
            folderName = self.restoreMethod.replace("-openvino", "-onnx")

        modelPath = resolveWeightPath(
            folderName,
            self.filename,
            downloadModel=method,
            modelType="onnx",
            half=self.half,
        )

        providers = self.ort.get_available_providers()
        logging.info(f"Available ONNX Runtime providers: {providers}")

        if (
            "DmlExecutionProvider" in providers
            or "OpenVINOExecutionProvider" in providers
        ):
            if "directml" in self.restoreMethod:
                logging.info("Using DirectML model")
                self.model = self.ort.InferenceSession(
                    modelPath, providers=["DmlExecutionProvider"]
                )
                warnIfProviderMissing(
                    self.model, "DmlExecutionProvider", "DirectML restore"
                )
            elif "openvino" in self.restoreMethod:
                self.model = self.ort.InferenceSession(
                    modelPath,
                    providers=[
                        ("OpenVINOExecutionProvider", {"device_type": "AUTO:GPU,CPU"})
                    ],
                )
                warnIfProviderMissing(
                    self.model, "OpenVINOExecutionProvider", "OpenVINO restore"
                )
        else:
            warnCpuFallback(
                f"{self.restoreMethod} provider not available, falling back to CPU, expect significantly worse performance, ensure that your drivers are up to date and your GPU supports DirectX 12"
            )
            self.model = self.ort.InferenceSession(
                modelPath, providers=["CPUExecutionProvider"]
            )

        self.deviceType = "cpu"
        self.device = torch.device(self.deviceType)

        # Buffers are sized to the model's input multiple (SCUNet: 64); frames
        # are padded into them and the surplus cropped off the output.
        self.padMultiple = _PAD_MULTIPLES.get(method.rsplit("-", 1)[0], 1)
        self.paddedHeight = -(-self.height // self.padMultiple) * self.padMultiple
        self.paddedWidth = -(-self.width // self.padMultiple) * self.padMultiple

        if self.half:
            self.numpyDType = self.np.float16
            self.torchDType = torch.float16
        else:
            self.numpyDType = self.np.float32
            self.torchDType = torch.float32

        self.IoBinding = self.model.io_binding()
        self.dummyInput = torch.zeros(
            (1, 3, self.paddedHeight, self.paddedWidth),
            device=self.deviceType,
            dtype=self.torchDType,
        ).contiguous()

        self.dummyOutput = torch.zeros(
            (1, 3, self.paddedHeight, self.paddedWidth),
            device=self.deviceType,
            dtype=self.torchDType,
        ).contiguous()

        self.IoBinding.bind_output(
            name="output",
            device_type=self.deviceType,
            device_id=0,
            element_type=self.numpyDType,
            shape=self.dummyOutput.shape,
            buffer_ptr=self.dummyOutput.data_ptr(),
        )

        self.usingCpuFallback = False
        self.modelPath = modelPath

    def _fallbackToCpu(self):
        """Reinitialize model with CPU provider after DirectML/OpenVINO failure."""
        logAndPrint(
            "DirectML/OpenVINO encountered an error, falling back to CPU. Performance will be slower.",
            "yellow",
        )

        self.model = self.ort.InferenceSession(
            self.modelPath, providers=["CPUExecutionProvider"]
        )

        self.IoBinding = self.model.io_binding()

        self.usingCpuFallback = True

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor) -> torch.tensor:
        """
        Run the model on the input frame
        """
        try:
            if self.half:
                frame = frame.half()
            else:
                frame = frame.float()

            # A separate name: the CPU-fallback retry below re-enters with
            # `frame`, which must still be the unpadded frame.
            padded = _padRightBottom(frame, self.padMultiple)
            self.dummyInput.copy_(padded.contiguous())

            self.IoBinding.bind_input(
                name="input",
                device_type=self.deviceType,
                device_id=0,
                element_type=self.numpyDType,
                shape=self.dummyInput.shape,
                buffer_ptr=self.dummyInput.data_ptr(),
            )

            self.IoBinding.bind_output(
                name="output",
                device_type=self.deviceType,
                device_id=0,
                element_type=self.numpyDType,
                shape=self.dummyOutput.shape,
                buffer_ptr=self.dummyOutput.data_ptr(),
            )

            self.model.run_with_iobinding(self.IoBinding)
            # clone(), not contiguous(): dummyOutput is already contiguous, so
            # contiguous() hands back the persistent ORT output binding itself.
            # Restore runs at window entry, so every FrameSlot -- and every
            # frame queued for the writer -- would alias one buffer that the
            # next inference overwrites.
            return self.dummyOutput[:, :, : self.height, : self.width].clone()

        except Exception as e:
            if not self.usingCpuFallback:
                logWarning(
                    f"DirectML/OpenVINO inference failed, falling back to CPU: {e}"
                )
                self._fallbackToCpu()
                return self.__call__(frame)
            else:
                logging.exception(
                    f"Something went wrong while processing the frame, {e}"
                )
                raise


class UnifiedRestoreKernel:
    """Restore on the tas-kernels CUDA kernels (`-kernel` methods).

    Same weights as the CUDA method, run by the hand-written kernels for its
    architecture (Compact, SPAN or RealPLKSR). The kernels are built for one
    frame size, so unlike `UnifiedRestoreCuda` this takes the stage's size.
    """

    def __init__(
        self,
        model: str = "anime1080fixer-kernel",
        half: bool = True,
        width: int = 1920,
        height: int = 1080,
    ):
        self.method = model
        self.half = half
        self.width = width
        self.height = height
        self.handleModel()

    def handleModel(self):
        if ADOBE:
            progressState.update({"status": f"Loading restore model: {self.method}..."})

        from src.upscale.kernel import (
            KERNEL_SUFFIX,
            finishStream,
            loadKernelModel,
            readStateDict,
            requiredMultiple,
        )

        baseMethod = self.method.removesuffix(KERNEL_SUFFIX)
        self.filename = modelsMap(baseMethod)
        modelPath = resolveWeightPath(baseMethod, self.filename)
        stateDict = readStateDict(modelPath, trusted=True)

        self.padMultiple = requiredMultiple(stateDict)
        self.paddedHeight = self.height + (-self.height % self.padMultiple)
        self.paddedWidth = self.width + (-self.width % self.padMultiple)
        self.model = loadKernelModel(
            stateDict, self.paddedHeight, self.paddedWidth, self.half
        )
        del stateDict
        # Bound once so __call__ does no per-frame import; it is a plain
        # function (no state): stream.synchronize() by default, a new blocking
        # event on every call under --low_cpu.
        self.finishStream = finishStream

        self.dType = torch.float16 if self.half else torch.float32
        self.inputBuffer = torch.zeros(
            (1, 3, self.paddedHeight, self.paddedWidth),
            device="cuda",
            dtype=self.dType,
        )
        self.stream = torch.cuda.Stream()
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            warmup = self.model(self.inputBuffer)
        finishStream(self.stream)
        if tuple(warmup.shape[-2:]) != (self.paddedHeight, self.paddedWidth):
            raise ValueError(
                f"{self.method} changes the frame size, so it cannot run as a restore"
            )

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor) -> torch.tensor:
        height, width = frame.shape[-2:]
        if (height, width) != (self.height, self.width):
            raise ValueError(
                f"{self.method} was built for {self.width}x{self.height} frames "
                f"and got {width}x{height}"
            )
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            frame = _padRightBottom(frame, self.padMultiple)
            self.inputBuffer.copy_(frame, non_blocking=True)
            # The model returns its own output buffer, rewritten by the next call.
            frame = self.model(self.inputBuffer).clone()
            # Crop before the sync: the writer never waits on this stream.
            if self.padMultiple > 1:
                frame = _cropTo(frame, height, width, False)
        self.finishStream(self.stream)
        return frame
