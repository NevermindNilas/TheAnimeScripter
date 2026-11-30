import logging
import os

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.infra.isCudaInit import CudaChecker
from src.infra.logAndPrint import logAndPrint
from src.infra.providerCheck import warnCpuFallback, warnIfProviderMissing
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap

if ADOBE:
    from src.server.aeComms import progressState

checker = CudaChecker()

torch.set_float32_matmul_precision("medium")


class _ArtCNNLumaMixin:
    """
    Shared BT.709 luma split / recombine for ArtCNN.

    ArtCNN upscales the luma (Y) channel only — its ONNX models take a single
    Y plane (1, 1, H, W) and emit a 2x Y plane (1, 1, 2H, 2W). To keep the
    surrounding RGB pipeline untouched, we split the incoming RGB frame into
    Y'CbCr (BT.709, full-range, gamma-encoded R'G'B' to match decoded video
    frames), run the model on Y, bicubic-upscale the two chroma planes, then
    recombine to RGB.

    Chroma planes stay centered at 0 (range ~[-0.5, 0.5]) throughout — there is
    no need for a +0.5 offset since they are never quantized to 8-bit here.
    """

    _KR = 0.2126
    _KB = 0.0722
    _KG = 1.0 - _KR - _KB  # 0.7152

    @classmethod
    def _rgbToYCbCr(cls, frame: torch.Tensor):
        r = frame[:, 0:1]
        g = frame[:, 1:2]
        b = frame[:, 2:3]
        y = cls._KR * r + cls._KG * g + cls._KB * b
        cb = (b - y) / (2.0 * (1.0 - cls._KB))
        cr = (r - y) / (2.0 * (1.0 - cls._KR))
        return y, cb, cr

    @classmethod
    def _yCbCrToRgb(
        cls, y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor
    ) -> torch.Tensor:
        r = y + (2.0 * (1.0 - cls._KR)) * cr
        b = y + (2.0 * (1.0 - cls._KB)) * cb
        g = (y - cls._KR * r - cls._KB * b) / cls._KG
        return torch.cat((r, g, b), dim=1).clamp_(0.0, 1.0)

    @staticmethod
    def _upscaleChroma(plane: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(
            plane,
            scale_factor=2,
            mode="bicubic",
            align_corners=False,
        )


class ArtCNNTensorRT(_ArtCNNLumaMixin):
    """
    ArtCNN luma-only 2x upscaler (TensorRT).

    Wraps a single-channel ArtCNN engine with BT.709 Y'CbCr split/recombine
    (see _ArtCNNLumaMixin). The engine is fed only the Y plane; chroma is
    bicubic-upscaled on the GPU and merged back.

    The fp16/fp32 ONNX is selected by `modelsMap` from `half`; the shared engine
    builder is strongly-typed, so engine precision follows the ONNX graph.

    ``batch`` > 1 builds a batch-N luma engine (``_b{N}`` in its name) from a
    load-time copy of the ONNX with a symbolic batch (the hosted exports fix it
    at 1) and serves processBatch; on any failure it warns once and runs the
    batch-1 engine.
    """

    # Frames one processBatch call takes; set by __init__ when batch > 1 holds.
    maxBatch = 1
    # The batch the engine is built for (__init__'s ``batch``).
    batch = 1

    def __init__(
        self,
        upscaleMethod: str = "artcnn_c4f16-tensorrt",
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
        customModel: str = None,
        forceStatic: bool = False,
        *,
        batch: int = 1,
    ):
        from src.model.trtHandler import (
            tensorRTEngineCreator,
            tensorRTEngineLoader,
            tensorRTEngineNameHandler,
        )
        from src.utils.tensorrt_import import trt

        self.trt = trt
        self.tensorRTEngineCreator = tensorRTEngineCreator
        self.tensorRTEngineLoader = tensorRTEngineLoader
        self.tensorRTEngineNameHandler = tensorRTEngineNameHandler

        self.upscaleMethod = upscaleMethod
        self.upscaleFactor = 2  # ArtCNN models are fixed 2x luma doublers.
        self.half = half
        self.width = width
        self.height = height
        self.customModel = customModel
        self.forceStatic = forceStatic

        if batch > 1:
            self._handleBatchModel(int(batch))
            return
        self.handleModel()

    def _handleBatchModel(self, batch: int) -> None:
        """Build the batch-``batch`` engine, or fall back to batch 1 with one warning."""
        from src.upscale.tensorrt import (
            BATCH_DIFFERS_NOTE,
            batchSelfCheck,
            checkBatchContext,
        )

        forceStatic = self.forceStatic
        try:
            self.batch = batch
            self.handleModel()
            checkBatchContext(self.engine, self.context, self.dummyInput, self.stream)
            problem = batchSelfCheck(
                self._replayBatch, self.dummyInput, self.dummyOutput
            )
            if problem is not None:
                raise RuntimeError(problem)
        except ValueError, FileNotFoundError:
            # Not about batching (a missing custom file): batch 1 would fail
            # the same way.
            raise
        except Exception as error:
            logAndPrint(
                f"{self.upscaleMethod}: batch {batch} is unavailable ({error}); "
                "upscaling one frame at a time.",
                "yellow",
            )
            for name in ("cudaGraph", "context", "engine", "dummyInput", "dummyOutput"):
                if hasattr(self, name):
                    delattr(self, name)
            torch.cuda.empty_cache()
            self.batch = 1
            self.forceStatic = forceStatic
            self.handleModel()
            return
        self.maxBatch = batch
        logAndPrint(BATCH_DIFFERS_NOTE.format(batch=batch), "yellow")

    def _replayBatch(self) -> None:
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.cudaGraph.replay()
        self.stream.synchronize()

    def _createBatchEngine(self, enginePath: str):
        from src.upscale.tensorrt import dynamicBatchOnnx

        shape = [self.batch, 1, self.height, self.width]
        modelPath = dynamicBatchOnnx(self.modelPath) or self.modelPath
        try:
            return self.tensorRTEngineCreator(
                modelPath=modelPath,
                enginePath=enginePath,
                fp16=self.half,
                inputsMin=[1, 1, 8, 8],
                inputsOpt=shape,
                inputsMax=shape,
                forceStatic=self.forceStatic,
            )
        finally:
            if modelPath != self.modelPath:
                try:
                    os.remove(modelPath)
                except OSError:
                    pass

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading TensorRT upscale model: {self.upscaleMethod}..."}
            )

        if self.width > 1920 or self.height > 1080:
            self.forceStatic = True
            logAndPrint(
                message="Forcing static engine due to resolution higher than 1920x1080p",
                colorFunc="yellow",
            )

        if not self.customModel:
            self.filename = modelsMap(
                self.upscaleMethod,
                self.upscaleFactor,
                modelType="onnx",
                half=self.half,
            )
            folderName = self.upscaleMethod.replace("-tensorrt", "-onnx")
            self.modelPath = resolveWeightPath(
                folderName,
                self.filename,
                downloadModel=self.upscaleMethod,
                upscaleFactor=self.upscaleFactor,
                half=self.half,
                modelType="onnx",
            )
        else:
            self.modelPath = self.customModel
            if not os.path.exists(self.customModel):
                raise FileNotFoundError(
                    f"Custom model file {self.customModel} not found"
                )

        self.dtype = torch.float16 if self.half else torch.float32
        enginePath = self.tensorRTEngineNameHandler(
            modelPath=self.modelPath,
            fp16=self.half,
            optInputShape=[self.batch, 1, self.height, self.width],
        )

        self.engine, self.context = self.tensorRTEngineLoader(enginePath)
        if self.batch > 1 and (
            self.engine is None
            or self.context is None
            or not os.path.exists(enginePath)
        ):
            self.engine, self.context = self._createBatchEngine(enginePath)
            if self.engine is None or self.context is None:
                raise RuntimeError(f"could not build the batch-{self.batch} engine")
        elif (
            self.engine is None
            or self.context is None
            or not os.path.exists(enginePath)
        ):
            self.engine, self.context = self.tensorRTEngineCreator(
                modelPath=self.modelPath,
                enginePath=enginePath,
                fp16=self.half,
                inputsMin=[1, 1, 8, 8],
                inputsOpt=[1, 1, self.height, self.width],
                inputsMax=[1, 1, 1080, 1920],
                forceStatic=self.forceStatic,
            )

        self.stream = torch.cuda.Stream()
        # Single-channel luma buffers fed to / read from the engine.
        self.dummyInput = torch.zeros(
            (self.batch, 1, self.height, self.width),
            device=checker.device,
            dtype=self.dtype,
        )
        self.dummyOutput = torch.zeros(
            (
                self.batch,
                1,
                self.height * self.upscaleFactor,
                self.width * self.upscaleFactor,
            ),
            device=checker.device,
            dtype=self.dtype,
        )

        self.bindings = [self.dummyInput.data_ptr(), self.dummyOutput.data_ptr()]

        for i in range(self.engine.num_io_tensors):
            self.context.set_tensor_address(
                self.engine.get_tensor_name(i), self.bindings[i]
            )
            tensor_name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(tensor_name) == self.trt.TensorIOMode.INPUT:
                self.context.set_input_shape(tensor_name, self.dummyInput.shape)

        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            for _ in range(5):
                self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
                self.stream.synchronize()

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
    def __call__(self, frame: torch.tensor, nextFrame: None) -> torch.tensor:
        if self.maxBatch > 1:
            return self.processBatch([frame])[0]
        # Split on normStream so the sync below covers y, cb and cr: the copy
        # and the chroma upscale run on streams that never wait on the caller's.
        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            frame = frame.to(dtype=self.dtype)
            y, cb, cr = self._rgbToYCbCr(frame)
            self.dummyInput.copy_(y, non_blocking=True)
        self.normStream.synchronize()

        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.cudaGraph.replay()
            yUp = self.dummyOutput.clone()
        self.stream.synchronize()

        waitForCaller(self.outputStream)
        with torch.cuda.stream(self.outputStream):
            cbUp = self._upscaleChroma(cb)
            crUp = self._upscaleChroma(cr)
            output = self._yCbCrToRgb(yUp, cbUp, crUp)
        self.outputStream.synchronize()

        return output

    @torch.inference_mode()
    def processBatch(self, frames: list) -> list:
        """``__call__`` for up to ``maxBatch`` frames in one engine execution.

        The luma split, chroma upscale and recombine run on the whole batch
        (per-frame ops, so each frame gets what ``__call__`` computes around
        the engine). A partial batch fills the spare engine slots with copies
        of its last luma plane and drops their outputs."""
        count = len(frames)
        if not 1 <= count <= self.maxBatch:
            raise ValueError(
                f"processBatch takes 1 to {self.maxBatch} frames, got {count}"
            )
        if self.maxBatch == 1:
            return [self(frames[0], None)]
        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            batch = torch.cat([frame.to(dtype=self.dtype) for frame in frames])
            y, cb, cr = self._rgbToYCbCr(batch)
            self.dummyInput[:count].copy_(y, non_blocking=True)
            if count < self.maxBatch:
                self.dummyInput[count:].copy_(
                    y[count - 1 :].expand(self.maxBatch - count, -1, -1, -1),
                    non_blocking=True,
                )
        self.normStream.synchronize()

        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.cudaGraph.replay()
            yUp = self.dummyOutput[:count].clone()
        self.stream.synchronize()

        waitForCaller(self.outputStream)
        with torch.cuda.stream(self.outputStream):
            cbUp = self._upscaleChroma(cb)
            crUp = self._upscaleChroma(cr)
            output = self._yCbCrToRgb(yUp, cbUp, crUp)
        self.outputStream.synchronize()

        return list(output.split(1))


class ArtCNNDirectML(_ArtCNNLumaMixin):
    """
    ArtCNN luma-only 2x upscaler (DirectML / OpenVINO via onnxruntime).

    DirectML / OpenVINO counterpart of ArtCNNTensorRT. Runs the single-channel
    ArtCNN ONNX through onnxruntime and wraps it with BT.709 Y'CbCr
    split/recombine. The fp16/fp32 ONNX is selected by `modelsMap` from `half`.
    """

    def __init__(
        self,
        upscaleMethod: str,
        upscaleFactor: int,
        half: bool,
        width: int,
        height: int,
        customModel: str,
    ):
        import numpy as np
        import onnxruntime as ort

        if "openvino" in upscaleMethod:
            logAndPrint(
                "OpenVINO backend is an experimental feature, please report any issues you encounter.",
                "yellow",
            )
            import openvino  # noqa: F401

        self.ort = ort
        self.np = np
        self.ort.set_default_logger_severity(3)

        self.upscaleMethod = upscaleMethod
        self.upscaleFactor = 2  # ArtCNN models are fixed 2x luma doublers.
        self.half = half
        self.width = width
        self.height = height
        self.customModel = customModel

        self.handleModel()

    def handleModel(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading DirectML upscale model: {self.upscaleMethod}..."}
            )

        if not self.customModel:
            # OpenVINO reuses the -directml ONNX (mirrors UniversalDirectML).
            method = self.upscaleMethod
            if "openvino" in self.upscaleMethod:
                method = method.replace("openvino", "directml")

            self.filename = modelsMap(
                method, self.upscaleFactor, modelType="onnx", half=self.half
            )
            folderName = self.upscaleMethod.replace("-directml", "-onnx").replace(
                "-openvino", "-onnx"
            )
            modelPath = resolveWeightPath(
                folderName,
                self.filename,
                downloadModel=method,
                upscaleFactor=self.upscaleFactor,
                modelType="onnx",
                half=self.half,
            )
        else:
            if os.path.isfile(self.customModel) and self.customModel.endswith(".onnx"):
                modelPath = self.customModel
            else:
                raise FileNotFoundError(
                    f"Custom model file {self.customModel} is not a valid ONNX file"
                )

        providers = self.ort.get_available_providers()
        if "DmlExecutionProvider" in providers and "directml" in self.upscaleMethod:
            logging.info("DirectML provider available. Defaulting to DirectML")
            self.model = self.ort.InferenceSession(
                modelPath, providers=["DmlExecutionProvider"]
            )
            warnIfProviderMissing(
                self.model, "DmlExecutionProvider", "DirectML ArtCNN upscale"
            )
        elif (
            "OpenVINOExecutionProvider" in providers
            and "openvino" in self.upscaleMethod
        ):
            logging.info("Using OpenVINO model")
            self.model = self.ort.InferenceSession(
                modelPath,
                providers=[
                    ("OpenVINOExecutionProvider", {"device_type": "AUTO:GPU,CPU"})
                ],
            )
            warnIfProviderMissing(
                self.model, "OpenVINOExecutionProvider", "OpenVINO ArtCNN upscale"
            )
        else:
            warnCpuFallback(
                "DirectML/OpenVINO provider not available, falling back to CPU, expect significantly worse performance"
            )
            self.model = self.ort.InferenceSession(
                modelPath, providers=["CPUExecutionProvider"]
            )

        self.deviceType = "cpu"
        self.device = torch.device(self.deviceType)
        # Bind by the model's own tensor names and, for a custom model, its own
        # precision: the bundled exports are named input/output and come in the
        # --precision asked for, but a user's export (often fp32) failed on the
        # first frame under the default fp16, or on any other tensor name.
        modelInput = self.model.get_inputs()[0]
        self.inputName = modelInput.name
        self.outputName = self.model.get_outputs()[0].name
        if self.customModel:
            customHalf = modelInput.type == "tensor(float16)"
            if customHalf != self.half:
                logging.info(
                    f"Custom model takes {modelInput.type}; running it "
                    f"{'fp16' if customHalf else 'fp32'} instead of --precision "
                    f"{'fp16' if self.half else 'fp32'}"
                )
            self.half = customHalf
        self.numpyDType = self.np.float16 if self.half else self.np.float32
        self.torchDType = torch.float16 if self.half else torch.float32
        # A custom export may also return another precision than it takes
        # (fp16 in, fp32 out); the output buffer is bound in its own type.
        outputHalf = self.half
        if self.customModel:
            outputHalf = self.model.get_outputs()[0].type == "tensor(float16)"
        self.outputNumpyDType = self.np.float16 if outputHalf else self.np.float32
        self.outputTorchDType = torch.float16 if outputHalf else torch.float32

        self.IoBinding = self.model.io_binding()
        self.dummyInput = torch.zeros(
            (1, 1, self.height, self.width),
            device=self.deviceType,
            dtype=self.torchDType,
        ).contiguous()
        self.dummyOutput = torch.zeros(
            (1, 1, self.height * self.upscaleFactor, self.width * self.upscaleFactor),
            device=self.deviceType,
            dtype=self.outputTorchDType,
        ).contiguous()

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor, nextFrame: None) -> torch.tensor:
        # Chroma split / bicubic / recombine run in fp32 (CPU half bicubic is
        # unsupported); only the model I/O buffers carry the requested dtype.
        srcDevice = frame.device
        fr = frame.float()
        y, cb, cr = self._rgbToYCbCr(fr)

        self.dummyInput.copy_(
            y.to(device=self.deviceType, dtype=self.torchDType).contiguous(),
            non_blocking=False,
        )

        self.IoBinding.bind_input(
            name=self.inputName,
            device_type=self.deviceType,
            device_id=0,
            element_type=self.numpyDType,
            shape=self.dummyInput.shape,
            buffer_ptr=self.dummyInput.data_ptr(),
        )
        self.IoBinding.bind_output(
            name=self.outputName,
            device_type=self.deviceType,
            device_id=0,
            element_type=self.outputNumpyDType,
            shape=self.dummyOutput.shape,
            buffer_ptr=self.dummyOutput.data_ptr(),
        )

        self.model.run_with_iobinding(self.IoBinding)

        yUp = self.dummyOutput.to(device=srcDevice, dtype=torch.float32)
        cbUp = self._upscaleChroma(cb)
        crUp = self._upscaleChroma(cr)
        return self._yCbCrToRgb(yUp, cbUp, crUp).to(dtype=self.torchDType)
