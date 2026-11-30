import logging
import os

import torch
import torch.nn.functional as F

from src.infra.cudaStreams import waitForCaller
from src.infra.isCudaInit import CudaChecker
from src.interpolate._timesteps import fillTimestepBuffer, interpolateTimestep
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap

checker = CudaChecker()


def _drbaStep(t):
    """``(centre, timestep)`` for a step at ``t`` in (0, 1) between I0 and I1.

    DRBA's timeline puts img0, img1, img2 at 0, 1, 2 and only synthesizes
    within half a frame of its centre img1 (timestep in [0.5, 1.5]). A step at
    ``t >= 0.5`` is centred on I1 (img0..img2 = I0, I1, I2) at timestep ``t``;
    an earlier one on I0 (Iprev, I0, I1) at ``1 + t``. Mapping every ``t`` onto
    I1's half as ``0.5 + t / 2`` put a 2x midpoint at 0.75 of the gap.
    """
    if t >= 0.5:
        return 1, t
    return 0, 1.0 + t


torch.set_float32_matmul_precision("medium")


class DistilDRBACuda:
    # 3-frame arch: I0 is cached internally, I2 must be handed in.
    temporalWindow = (0, 1)

    def __init__(
        self,
        half: bool,
        width: int,
        height: int,
        interpolateMethod: str,
        interpolateFactor: int = 2,
        compileMode: str = None,
    ):
        """
        Initialize the DistilDRBA model.

        Args:
            half: Use half precision (fp16)
            width: Frame width
            height: Frame height
            interpolateMethod: "distildrba" (full) or "distildrba-lite"
            interpolateFactor: Interpolation factor
            compileMode: Optional torch.compile mode
        """
        self.half = half
        self.width = width
        self.height = height
        self.interpolateMethod = interpolateMethod
        self.interpolateFactor = interpolateFactor
        self.compileMode = compileMode
        self.lite = "lite" in interpolateMethod

        if width > 1920 or height > 1080:
            self.scale = 0.5
        else:
            self.scale = 1.0

        self.dType = torch.float16 if self.half else torch.float32
        self.device = checker.device

        self.padSize = 64
        ph = ((self.height - 1) // self.padSize + 1) * self.padSize
        pw = ((self.width - 1) // self.padSize + 1) * self.padSize
        self.padding = (0, pw - self.width, 0, ph - self.height)
        self.paddedHeight = ph
        self.paddedWidth = pw

        self.f0 = None
        self.f1 = None
        self.f2 = None
        # Frame before I0 and its features: the img0 of steps centred on I0.
        self.fPrev = None
        self.Iprev = None

        self.I0 = None

        self.firstRun = True
        self.stream = torch.cuda.Stream() if checker.cudaAvailable else None
        self.normStream = torch.cuda.Stream() if checker.cudaAvailable else None

        self.loadModel()

    def loadModel(self):
        """Load the DistilDRBA model weights."""
        from src.rifearches.IFNet_distildrba import IFNet

        self.filename = modelsMap(self.interpolateMethod)
        modelPath = resolveWeightPath(self.interpolateMethod, self.filename)

        self.model = IFNet(lite=self.lite, scale=self.scale)

        stateDict = torch.load(modelPath, map_location="cpu", weights_only=True)

        if "model" in stateDict:
            stateDict = stateDict["model"]

        self.model.load_state_dict(stateDict, strict=False)
        del stateDict

        if self.half:
            self.model = self.model.half()
        else:
            self.model = self.model.float()

        self.model = self.model.eval()
        self.model = self.model.to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)
        if checker.cudaAvailable:
            torch.cuda.empty_cache()

        logging.info(
            f"DistilDRBA {'Lite' if self.lite else 'Full'} model loaded, "
            f"scale={self.scale}, half={self.half}"
        )

    def padFrame(self, frame: torch.Tensor) -> torch.Tensor:
        """Pad frame to required dimensions using replicate padding."""
        if self.padding != (0, 0, 0, 0):
            return F.pad(frame, self.padding, mode="replicate")
        return frame

    def prepareFrame(self, frame: torch.Tensor) -> torch.Tensor:
        """Prepare a frame for inference (transfer, cast, pad)."""
        frame = frame.to(device=self.device, dtype=self.dType, non_blocking=True)
        frame = self.padFrame(frame)
        return frame.to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def cacheFrame(self, frame: torch.Tensor):
        """
        Update the frame cache without producing output.
        Used when a frame needs to be cached but not interpolated (e.g., after dedup).
        """
        self.Iprev = self.I0
        self.fPrev = self.f0
        if self.normStream:
            waitForCaller(self.normStream)
            with torch.cuda.stream(self.normStream):
                self.I0 = self.prepareFrame(frame)
            self.normStream.synchronize()
        else:
            self.I0 = self.prepareFrame(frame)
        if self.Iprev is None:
            self.Iprev = self.I0

        self.f0 = self.f1
        self.f1 = self.f2
        self.f2 = None

    @torch.inference_mode()
    def cacheFrameReset(self, frame: torch.Tensor):
        """
        Scene-cut reset: anchor I0 = frame and clear the 3-frame feature cache
        so the next interpolation starts fresh in the new scene. firstRun stays
        False: the loop already emitted the held frames, and the next __call__
        must interpolate I0(=this frame) <-> next frame (a firstRun path would
        instead swallow that frame's interpolation).
        """
        self.f0 = None
        self.f1 = None
        self.f2 = None
        self.fPrev = None
        self.I0 = self.prepareFrame(frame)
        self.Iprev = self.I0
        self.firstRun = False

    @torch.inference_mode()
    def __call__(
        self,
        frame: torch.Tensor,
        nextFrame: torch.Tensor,
        interpQueue,
        framesToInsert: int = 2,
        timesteps=None,
    ):
        """
        Interpolate frames using 3-frame DistilDRBA model.

        Args:
            frame: Current frame tensor [B, C, H, W] - this becomes I1
            nextFrame: Next frame on the pipeline's stream [B, C, H, W] - this becomes I2
            interpQueue: Queue to put interpolated frames
            framesToInsert: Number of frames to insert between consecutive frames
            timesteps: Optional list of timestep values (in TAS range 0-1)

        Frame mapping:
            - I0 = previous frame (cached from last call)
            - I1 = current frame (passed as `frame`)
            - I2 = next frame (supplied by the window this class declares via
              `temporalWindow`; None on the final frame)

        We interpolate between I0 and I1, using I2 as future context.
        """
        # Prepare current frame (I1)
        if self.normStream:
            waitForCaller(self.normStream)
            with torch.cuda.stream(self.normStream):
                I1 = self.prepareFrame(frame)
            self.normStream.synchronize()
        else:
            I1 = self.prepareFrame(frame)

        # Prepare next frame (I2). The pipeline hands us a neighbour from the
        # same domain as `frame`, so a size mismatch is a wiring bug, not
        # something to paper over: bilinearly upsampling I2 to match an upscaled
        # I1 used to feed the model a blurred future frame and silently degrade
        # the flow estimate.
        if nextFrame is not None:
            if nextFrame.shape[-2:] != frame.shape[-2:]:
                raise RuntimeError(
                    f"DistilDRBA got a next frame of {tuple(nextFrame.shape[-2:])} "
                    f"against a current frame of {tuple(frame.shape[-2:])}; the "
                    f"caller must supply the neighbour in the same domain."
                )
            if self.normStream:
                waitForCaller(self.normStream)
                with torch.cuda.stream(self.normStream):
                    I2 = self.prepareFrame(nextFrame)
                self.normStream.synchronize()
            else:
                I2 = self.prepareFrame(nextFrame)
        else:
            I2 = I1

        if self.firstRun:
            self.I0 = I1
            self.Iprev = I1
            self.firstRun = False
            return

        if self.I0.shape[-2:] != I1.shape[-2:]:
            self.I0 = F.interpolate(
                self.I0, size=I1.shape[-2:], mode="bilinear", align_corners=False
            )
            self.Iprev = self.I0
            self.fPrev = None
            self.f0 = None
            self.f1 = None
            self.f2 = None

        for i in range(framesToInsert):
            t = interpolateTimestep(i, framesToInsert, timesteps)

            centre, tDrba = _drbaStep(t)
            if centre:
                frames = (self.I0, I1, I2, self.f0, self.f1, self.f2)
            else:
                frames = (self.Iprev, self.I0, I1, self.fPrev, self.f0, self.f1)

            if self.stream:
                waitForCaller(self.stream)
                with torch.cuda.stream(self.stream):
                    output, *feats = self.model(*frames, tDrba)
                self.stream.synchronize()
            else:
                output, *feats = self.model(*frames, tDrba)
            if centre:
                self.f0, self.f1, self.f2 = feats
            else:
                self.fPrev, self.f0, self.f1 = feats

            output = output[:, :, : self.height, : self.width]
            interpQueue.put(output)

        self.fPrev = self.f0
        self.f0 = self.f1
        self.f1 = self.f2
        self.f2 = None
        self.Iprev = self.I0
        self.I0 = I1


class DistilDRBATensorRT:
    # 3-frame arch: I0 is cached internally, I2 must be handed in.
    temporalWindow = (0, 1)

    def __init__(
        self,
        half: bool,
        width: int,
        height: int,
        interpolateMethod: str,
        interpolateFactor: int = 2,
    ):
        """
        Initialize DistilDRBA TensorRT model.

        Args:
            half: Use half precision (fp16)
            width: Frame width
            height: Frame height
            interpolateMethod: "distildrba-tensorrt" or "distildrba-lite-tensorrt"
            interpolateFactor: Interpolation factor
        """
        from src.model.trtHandler import (
            tensorRTEngineCreator,
            tensorRTEngineLoader,
        )
        from src.utils.tensorrt_import import trt

        self.tensorRTEngineCreator = tensorRTEngineCreator
        self.tensorRTEngineLoader = tensorRTEngineLoader
        self.trt = trt

        self.half = half
        self.width = width
        self.height = height
        self.interpolateMethod = interpolateMethod
        self.interpolateFactor = interpolateFactor
        self.lite = "lite" in interpolateMethod

        if width > 1920 or height > 1080:
            self.scale = 0.5
        else:
            self.scale = 1.0

        self.dtype = torch.float16 if self.half else torch.float32
        self.device = checker.device

        self.padSize = 64
        self.ph = ((self.height - 1) // self.padSize + 1) * self.padSize
        self.pw = ((self.width - 1) // self.padSize + 1) * self.padSize
        self.padding = (0, self.pw - self.width, 0, self.ph - self.height)

        self.handleModel()

    def handleModel(self):
        """Initialize TensorRT engine for DistilDRBA."""
        from src.rifearches.IFNet_distildrba import IFNet

        baseMethod = self.interpolateMethod.replace("-tensorrt", "")
        self.filename = modelsMap(baseMethod)
        modelPath = resolveWeightPath(baseMethod, self.filename)

        self.model = IFNet(lite=self.lite, scale=self.scale)
        stateDict = torch.load(modelPath, map_location="cpu", weights_only=True)
        if "model" in stateDict:
            stateDict = stateDict["model"]
        self.model.load_state_dict(stateDict, strict=False)
        del stateDict

        if self.half:
            self.model = self.model.half()
        else:
            self.model = self.model.float()
        self.model = self.model.eval()
        self.model = self.model.to(self.device)
        if checker.cudaAvailable:
            torch.cuda.empty_cache()

        enginePrecision = "fp16" if self.half else "fp32"
        from src.model.trtHandler import optLevelTag

        engineName = (
            f"_{enginePrecision}_{self.height}x{self.width}{optLevelTag()}.engine"
        )
        enginePath = modelPath.replace(".pkl", "") + engineName

        self.engine, self.context = self.tensorRTEngineLoader(enginePath)

        if (
            self.engine is None
            or self.context is None
            or not os.path.exists(enginePath)
        ):
            self.createEngine(modelPath, enginePath)

        self.setupTensors()
        self.initCudaGraph()

    def createEngine(self, modelPath, enginePath):
        """Create TensorRT engine from ONNX export."""
        from src.rifearches.IFNet_distildrba_tensorrt import IFNetFullTRT, IFNetLiteTRT

        if self.lite:
            trtModel = IFNetLiteTRT(scale=self.scale)
        else:
            trtModel = IFNetFullTRT(scale=self.scale)
        srcStateDict = self.model.state_dict()
        trtModel.load_state_dict(srcStateDict, strict=False)
        del srcStateDict

        if self.half:
            trtModel.half()
        else:
            trtModel.float()
        trtModel.eval()
        trtModel = trtModel.to(self.device)
        if checker.cudaAvailable:
            torch.cuda.empty_cache()

        dummyImg0 = torch.zeros(
            1, 3, self.ph, self.pw, dtype=self.dtype, device=self.device
        )
        dummyImg1 = torch.zeros(
            1, 3, self.ph, self.pw, dtype=self.dtype, device=self.device
        )
        dummyImg2 = torch.zeros(
            1, 3, self.ph, self.pw, dtype=self.dtype, device=self.device
        )
        dummyTimestep = torch.full(
            (1, 1, self.ph, self.pw), 0.75, dtype=self.dtype, device=self.device
        )

        onnxPath = modelPath.replace(".pkl", "_trt.onnx")

        inputList = [dummyImg0, dummyImg1, dummyImg2, dummyTimestep]
        inputNames = ["img0", "img1", "img2", "timestep"]
        outputNames = ["output"]
        dynamicAxes = {
            "img0": {2: "height", 3: "width"},
            "img1": {2: "height", 3: "width"},
            "img2": {2: "height", 3: "width"},
            "timestep": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        }

        torch.onnx.export(
            trtModel,
            tuple(inputList),
            onnxPath,
            input_names=inputNames,
            output_names=outputNames,
            dynamic_axes=dynamicAxes,
            opset_version=22,
            optimize=False,
            dynamo=False,
        )

        inputs = [
            [1, 3, self.ph, self.pw],
            [1, 3, self.ph, self.pw],
            [1, 3, self.ph, self.pw],
            [1, 1, self.ph, self.pw],
        ]

        # Cleanup
        del trtModel, dummyImg0, dummyImg1, dummyImg2, dummyTimestep
        import gc

        gc.collect()
        torch.cuda.empty_cache()

        inputsMin = inputsOpt = inputsMax = inputs

        logging.info(
            f"Creating TensorRT engine for DistilDRBA-{'Lite' if self.lite else 'Full'}"
        )
        self.engine, self.context = self.tensorRTEngineCreator(
            modelPath=onnxPath,
            enginePath=enginePath,
            fp16=self.half,
            inputsMin=inputsMin,
            inputsOpt=inputsOpt,
            inputsMax=inputsMax,
            inputName=inputNames,
            isMultiInput=True,
        )

        try:
            os.remove(onnxPath)
        except Exception as e:
            logging.error(f"Error removing onnx model: {e}")

    def setupTensors(self):
        """Setup persistent tensors for TensorRT execution."""
        self.stream = torch.cuda.Stream()
        self.normStream = torch.cuda.Stream()
        self.outputStream = torch.cuda.Stream()

        self.tImg0 = torch.zeros(
            1, 3, self.ph, self.pw, dtype=self.dtype, device=self.device
        )
        self.tImg1 = torch.zeros(
            1, 3, self.ph, self.pw, dtype=self.dtype, device=self.device
        )
        self.tImg2 = torch.zeros(
            1, 3, self.ph, self.pw, dtype=self.dtype, device=self.device
        )
        self.tTimestep = torch.full(
            (1, 1, self.ph, self.pw), 0.75, dtype=self.dtype, device=self.device
        )
        self._cachedTimestepValue = 0.75

        self.tOutput = torch.zeros(
            1, 3, self.ph, self.pw, dtype=self.dtype, device=self.device
        )

        self.tensors = [
            self.tImg0,
            self.tImg1,
            self.tImg2,
            self.tTimestep,
            self.tOutput,
        ]
        self.bindings = [tensor.data_ptr() for tensor in self.tensors]

        for i in range(self.engine.num_io_tensors):
            tensorName = self.engine.get_tensor_name(i)
            self.context.set_tensor_address(tensorName, self.bindings[i])
            if self.engine.get_tensor_mode(tensorName) == self.trt.TensorIOMode.INPUT:
                self.context.set_input_shape(tensorName, self.tensors[i].shape)

        self.I0 = None
        self.Iprev = None
        self.firstRun = True

    def initCudaGraph(self):
        """Initialize CUDA graph for optimized execution."""
        self.cudaGraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cudaGraph, stream=self.stream):
            self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()

    def padFrame(self, frame: torch.Tensor) -> torch.Tensor:
        """Pad frame to required dimensions."""
        if self.padding != (0, 0, 0, 0):
            return F.pad(frame, self.padding, mode="replicate")
        return frame

    @torch.inference_mode()
    def processFrame(self, frame: torch.Tensor, name: str):
        """Copy frame data to TensorRT input tensors."""
        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            padded = self.padFrame(frame.to(dtype=self.dtype))
            match name:
                case "img0":
                    self.tImg0.copy_(padded, non_blocking=True)
                case "img1":
                    self.tImg1.copy_(padded, non_blocking=True)
                case "img2":
                    self.tImg2.copy_(padded, non_blocking=True)
                case "timestep":
                    self.tTimestep.copy_(frame, non_blocking=True)
        self.normStream.synchronize()

    @torch.inference_mode()
    def cacheFrame(self, frame: torch.Tensor):
        """Update frame cache without producing output."""
        previous = self.I0
        self.I0 = frame.to(dtype=self.dtype, device=self.device, non_blocking=True)
        self.Iprev = self.I0 if previous is None else previous
        torch.cuda.synchronize()

    @torch.inference_mode()
    def cacheFrameReset(self, frame: torch.Tensor):
        """Scene-cut reset: anchor I0 = frame (I0 python state + tImg0 binding).
        firstRun stays False so the next __call__ interpolates this frame <->
        the next frame instead of swallowing it (see DistilDRBACuda)."""
        self.I0 = frame.to(dtype=self.dtype, device=self.device, non_blocking=True)
        self.Iprev = self.I0
        self.firstRun = False

    def _loadTriple(self, img0, img1, img2):
        """Stage the three frames the engine reads (see ``_drbaStep``)."""
        self.processFrame(img0, "img0")
        self.processFrame(img1, "img1")
        self.processFrame(img2, "img2")

    @torch.inference_mode()
    def __call__(
        self,
        frame: torch.Tensor,
        nextFrame: torch.Tensor,
        interpQueue,
        framesToInsert: int = 2,
        timesteps=None,
    ):
        """
        Interpolate frames using 3-frame DistilDRBA TensorRT model.

        Args:
            frame: Current frame tensor [B, C, H, W] - this becomes I1
            nextFrame: Next frame on the pipeline's stream [B, C, H, W] - this becomes I2
            interpQueue: Queue to put interpolated frames
            framesToInsert: Number of frames to insert
            timesteps: Optional list of timestep values (in TAS range 0-1)
        """
        # See DistilDRBACuda.__call__: the neighbour arrives in the same domain as
        # `frame`, so a mismatch is a caller bug rather than something to resize away.
        if nextFrame is not None and nextFrame.shape[-2:] != frame.shape[-2:]:
            raise RuntimeError(
                f"DistilDRBA got a next frame of {tuple(nextFrame.shape[-2:])} "
                f"against a current frame of {tuple(frame.shape[-2:])}; the "
                f"caller must supply the neighbour in the same domain."
            )

        if self.firstRun:
            self.I0 = frame.to(dtype=self.dtype, device=self.device, non_blocking=True)
            self.Iprev = self.I0
            self.firstRun = False
            return

        if self.I0 is not None and self.I0.shape[-2:] != frame.shape[-2:]:
            self.I0 = F.interpolate(
                self.I0, size=frame.shape[-2:], mode="bilinear", align_corners=False
            )
            self.Iprev = self.I0

        I2 = nextFrame if nextFrame is not None else frame
        loaded = None

        for i in range(framesToInsert):
            t = interpolateTimestep(i, framesToInsert, timesteps)

            centre, tDrba = _drbaStep(t)
            if not centre:
                # The engine has only the backward branch ([0.5, 1.0)). A step
                # centred on I0 is that branch on the reversed triple (I1, I0,
                # Iprev) at 2 - tDrba; it matches the eager forward branch to
                # >70 dB.
                tDrba = 2.0 - tDrba
            if centre != loaded:
                if centre:
                    self._loadTriple(self.I0, frame, I2)
                else:
                    self._loadTriple(frame, self.I0, self.Iprev)
                loaded = centre

            waitForCaller(self.stream)
            with torch.cuda.stream(self.stream):
                # Fill the timestep on the SAME stream that replays the graph so
                # the replay is ordered after the write; filling on the default
                # stream races the replay and can read a stale timestep. Skip
                # the fill when the buffer already holds this value (shared
                # fillTimestepBuffer caching, as in RifeTensorRT).
                self._cachedTimestepValue = fillTimestepBuffer(
                    self.tTimestep, self._cachedTimestepValue, tDrba
                )
                self.cudaGraph.replay()
            self.stream.synchronize()

            waitForCaller(self.outputStream)
            with torch.cuda.stream(self.outputStream):
                output = (
                    self.tOutput[:, :, : self.height, : self.width].clone().detach()
                )
            self.outputStream.synchronize()
            interpQueue.put(output)

        self.Iprev = self.I0
        self.I0 = frame.to(dtype=self.dtype, device=self.device, non_blocking=True)
        torch.cuda.synchronize()


class DistilDRBAROCm(DistilDRBACuda):
    """ROCm (HIP) DistilDRBA. Eager, no custom streams.

    Strips "-rocm" before weight resolution, then disables the private
    streams so __call__/cacheFrame run synchronously on the default HIP
    stream. Same temporalWindow=(0, 1) contract as the CUDA parent.
    """

    temporalWindow = (0, 1)

    def __init__(
        self,
        half: bool,
        width: int,
        height: int,
        interpolateMethod: str,
        interpolateFactor: int = 2,
        compileMode: str = None,
    ):
        base = interpolateMethod.replace("-rocm", "")
        super().__init__(
            half=half,
            width=width,
            height=height,
            interpolateMethod=base,
            interpolateFactor=interpolateFactor,
            compileMode=compileMode,
        )
        self.interpolateMethod = interpolateMethod
        self.stream = None
        self.normStream = None
