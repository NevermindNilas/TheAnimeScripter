import os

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

torch.set_float32_matmul_precision("medium")


def _tensorRTBuildFailureMessage(modelPath: str) -> str:
    return (
        f"Failed to build TensorRT engine for {modelPath}. "
        "This is commonly caused by insufficient free VRAM during TensorRT engine "
        "generation or an incompatible NVIDIA driver/CUDA/TensorRT stack. "
        "Close GPU-heavy apps, update the NVIDIA driver, use --static, or choose a "
        "non-TensorRT backend such as CUDA, DirectML, or OpenVINO."
    )


BATCH_DIFFERS_NOTE = (
    "TensorRT batch {batch}: a batch-{batch} engine may pick other kernels than "
    "the batch-1 engine, so its output can differ slightly from batch 1."
)


def dynamicBatchOnnx(modelPath: str) -> str | None:
    """A temporary copy of ``modelPath`` whose batch dimension is symbolic, or
    None when the file already has one.

    Some hosted exports fix the batch at 1 (cyte's input and output, gauss's
    output, every ArtCNN), which TensorRT cannot build a batch-N profile for.
    Only the leading dimension of the graph inputs and outputs is rewritten,
    and the inferred intermediate shapes are dropped so the parser re-derives
    them; the weights are untouched. A graph that bakes the batch into an op
    either fails to build or is caught by batchSelfCheck. The caller deletes
    the returned file once the engine is built.
    """
    import tempfile

    import onnx

    model = onnx.load(modelPath)
    changed = False
    for value in list(model.graph.input) + list(model.graph.output):
        dims = value.type.tensor_type.shape.dim
        if dims and dims[0].HasField("dim_value") and dims[0].dim_value == 1:
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "batch"
            changed = True
    if not changed:
        return None
    del model.graph.value_info[:]
    stem = os.path.splitext(os.path.basename(modelPath))[0]
    handle, path = tempfile.mkstemp(suffix=".onnx", prefix=f"{stem}_batch_")
    os.close(handle)
    onnx.save(model, path)
    return path


_CHECKSUM_CHUNK = 1 << 22


def _slotChecksum(slot) -> tuple:
    """Exact, position-weighted integer sums over the bytes of one output slot.

    Each byte is weighted by its index (modulo two primes), so two values that
    move in opposite directions (a +1/-1 ulp pair, as split-K jitter gives)
    still change the result. Summed in fixed chunks so the int32 temporaries
    stay small whatever the frame size; nothing the size of the slot is copied.
    """
    raw = slot.reshape(-1).view(torch.uint8)
    sums = torch.zeros(3, dtype=torch.int64, device=raw.device)
    for start in range(0, raw.numel(), _CHECKSUM_CHUNK):
        part = raw[start : start + _CHECKSUM_CHUNK].to(torch.int32)
        index = torch.arange(
            start, start + part.numel(), dtype=torch.int64, device=raw.device
        )
        sums[0] += part.sum(dtype=torch.int64)
        for row, prime in ((1, 65521), (2, 65519)):
            weight = (index % prime + 1).to(torch.int32)
            sums[row] += (part * weight).sum(dtype=torch.int64)
    return tuple(int(value) for value in sums.tolist())


def batchSelfCheck(run, inputBuffer, outputBuffer) -> str | None:
    """Why a batch-N engine cannot be trusted, or None.

    ``run`` executes the engine once over the whole ``inputBuffer``. Four runs
    over seeded frames, compared slot by slot:

    - a second frame in slot 0 only must change slot 0's output (an engine
      that never ran, or ignores its input, fails) and leave every other slot
      bit for bit as it was (any frame mixing, whatever its form);
    - the frames rotated by one slot must come out rotated (a frame gives the
      same output in any slot, so a padded partial batch is safe);
    - the first frames again must repeat themselves exactly (determinism).

    The frames are drawn on the CPU one slot at a time and every output slot
    is reduced to an exact checksum, so the check needs no copy of the batch
    on either device.
    """
    count = inputBuffer.shape[0]

    def probe(seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.rand(
            tuple(inputBuffer.shape[1:]), generator=generator, dtype=torch.float32
        ).to(inputBuffer.dtype)

    def forward(seeds):
        for slot, seed in enumerate(seeds):
            inputBuffer[slot].copy_(probe(seed))
        run()
        return [_slotChecksum(outputBuffer[slot]) for slot in range(count)]

    seeds = [1234 + slot for slot in range(count)]
    first = forward(seeds)
    changed = forward([4321] + seeds[1:])
    if changed[0] == first[0]:
        return "the batched engine's output does not follow its input"
    if changed[1:] != first[1:]:
        return f"the batch-{count} engine mixes the frames of a batch"
    rotated = forward([seeds[(slot - 1) % count] for slot in range(count)])
    if rotated != [first[(slot - 1) % count] for slot in range(count)]:
        return f"the batch-{count} engine gives a frame other values in another slot"
    if forward(seeds) != first:
        return "the batched engine is not deterministic"
    return None


def checkBatchContext(engine, context, inputBuffer, stream) -> None:
    """Raise unless ``context`` accepted the batch shape and executes."""
    name = engine.get_tensor_name(0)
    if tuple(context.get_tensor_shape(name)) != tuple(inputBuffer.shape):
        raise RuntimeError(
            f"the engine refused the input shape {tuple(inputBuffer.shape)}"
        )
    waitForCaller(stream)
    with torch.cuda.stream(stream):
        ok = context.execute_async_v3(stream_handle=stream.cuda_stream)
    stream.synchronize()
    if not ok:
        raise RuntimeError("the batched engine failed to execute")


class UniversalTensorRT:
    # Frames one processBatch call takes; set by __init__ when batch > 1 holds.
    maxBatch = 1
    # The batch the engine is built for (__init__'s ``batch``).
    batch = 1

    def __init__(
        self,
        upscaleMethod: str = "shufflecugan-tensorrt",
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
        customModel: str = None,
        forceStatic: bool = False,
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
            batch (int): Frames per engine execution for processBatch. Above 1
                a batch-N engine (``_b{N}`` in its name) is built; if it cannot
                be built or fails batchSelfCheck, the driver warns once and
                runs the batch-1 engine.
        """
        from src.model.trtHandler import (
            bindContextMemory,
            tensorRTEngineCreator,
            tensorRTEngineLoader,
            tensorRTEngineNameHandler,
        )
        from src.utils.tensorrt_import import trt

        self.trt = trt
        self.bindContextMemory = bindContextMemory
        self.tensorRTEngineCreator = tensorRTEngineCreator
        self.tensorRTEngineLoader = tensorRTEngineLoader
        self.tensorRTEngineNameHandler = tensorRTEngineNameHandler

        self.upscaleMethod = upscaleMethod
        self.upscaleFactor = upscaleFactor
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
            # Not about batching (a custom model of another scale, a missing
            # file): batch 1 would fail the same way.
            raise
        except Exception as error:
            logAndPrint(
                f"{self.upscaleMethod}: batch {batch} is unavailable ({error}); "
                "upscaling one frame at a time.",
                "yellow",
            )
            self._releaseBatchEngine()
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

    def _releaseBatchEngine(self) -> None:
        for name in ("cudaGraph", "context", "engine", "contextMemory"):
            if hasattr(self, name):
                delattr(self, name)
        for name in ("dummyInput", "dummyOutput"):
            if hasattr(self, name):
                delattr(self, name)
        torch.cuda.empty_cache()

    def _createEngineWithStaticRetry(self, enginePath: str):
        batch = self.batch
        inputShape = [batch, 3, self.paddedHeight, self.paddedWidth]
        # A batch-N engine's profile ends at its own frame size: a 1080p
        # maximum at batch 4/8 restricted the tactics (about 27% slower).
        inputsMax = [1, 3, 1080, 1920] if batch == 1 else inputShape
        modelPath = self.modelPath
        rewritten = dynamicBatchOnnx(self.modelPath) if batch > 1 else None
        if rewritten is not None:
            modelPath = rewritten
        try:
            self._buildEngine(modelPath, enginePath, inputShape, inputsMax)
        finally:
            if rewritten is not None:
                try:
                    os.remove(rewritten)
                except OSError:
                    pass

    def _buildEngine(self, modelPath, enginePath, inputShape, inputsMax):
        self.engine, self.context = self.tensorRTEngineCreator(
            modelPath=modelPath,
            enginePath=enginePath,
            fp16=self.half,
            inputsMin=[1, 3, 8, 8],
            inputsOpt=inputShape,
            inputsMax=inputsMax,
            forceStatic=self.forceStatic,
            userManagedMemory=True,
        )
        if self.engine is not None and self.context is not None:
            return

        if self.forceStatic:
            raise RuntimeError(_tensorRTBuildFailureMessage(self.modelPath))

        logAndPrint(
            "TensorRT dynamic engine build failed; retrying with a static input "
            f"profile for {self.height}x{self.width} to reduce build VRAM usage.",
            "yellow",
        )
        self.engine, self.context = self.tensorRTEngineCreator(
            modelPath=modelPath,
            enginePath=enginePath,
            fp16=self.half,
            inputsMin=inputShape,
            inputsOpt=inputShape,
            inputsMax=inputShape,
            forceStatic=True,
            userManagedMemory=True,
        )
        if self.engine is None or self.context is None:
            raise RuntimeError(_tensorRTBuildFailureMessage(self.modelPath))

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

        # RealCUGAN-family archs (fallin_*, shufflecugan, aniscale2) need both
        # input dims divisible by 4; the engine is built for the padded shape and
        # the input is reflect-padded to it, cropping the surplus off the output.
        # Fully-conv archs report 1, so padding stays zero (bit-identical path).
        from src.upscale._shared import (
            calculatePadding,
            onnxProbe,
            resolveRequiredMultiple,
        )

        self.requiredMultiple = resolveRequiredMultiple(
            self.upscaleMethod,
            self.customModel,
            lambda: onnxProbe(self.modelPath, self.half),
        )

        self.padding = calculatePadding(self.width, self.height, self.requiredMultiple)
        self.paddedWidth = self.width + self.padding[1]
        self.paddedHeight = self.height + self.padding[3]

        enginePath = self.tensorRTEngineNameHandler(
            modelPath=self.modelPath,
            fp16=self.half,
            optInputShape=[self.batch, 3, self.paddedHeight, self.paddedWidth],
        )

        # The dynamic profile reaches 1080p; a default context would hold the
        # activation memory of that max shape whatever the input size.
        self.engine, self.context = self.tensorRTEngineLoader(
            enginePath, userManagedMemory=True
        )
        if (
            self.engine is None
            or self.context is None
            or not os.path.exists(enginePath)
        ):
            self._createEngineWithStaticRetry(enginePath)

        self.stream = torch.cuda.Stream()
        self.dummyInput = torch.zeros(
            (self.batch, 3, self.paddedHeight, self.paddedWidth),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        )

        self.dummyOutput = torch.zeros(
            (
                self.batch,
                3,
                self.paddedHeight * self.upscaleFactor,
                self.paddedWidth * self.upscaleFactor,
            ),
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
        if self.customModel:
            # The engine writes its own output size into dummyOutput: a custom
            # model of another scale would overrun it (or leave it part-filled).
            from src.upscale._shared import customScaleRefusal

            outputName = self.engine.get_tensor_name(1)
            outputWidth = self.context.get_tensor_shape(outputName)[-1]
            problem = customScaleRefusal(
                self.customModel, outputWidth // self.paddedWidth, self.upscaleFactor
            )
            if problem is not None:
                raise ValueError(problem)
        # Sized for the shape just set, not the profile's max.
        self.contextMemory = self.bindContextMemory(self.context)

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
    def processFrame(self, frame):
        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            if self.padding[1] or self.padding[3]:
                frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
            self.dummyInput.copy_(
                frame.to(dtype=self.dtype),
                non_blocking=True,
            )
        self.normStream.synchronize()

    @torch.inference_mode()
    def __call__(self, frame, nextFrame: None) -> torch.tensor:
        if self.maxBatch > 1:
            return self.processBatch([frame])[0]
        self.processFrame(frame)

        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.cudaGraph.replay()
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

    @torch.inference_mode()
    def processBatch(self, frames: list) -> list:
        """Upscale ``frames`` (each ``[1, 3, H, W]``, as ``__call__`` takes
        them) in one execution of the batch-N engine. Returns one finished
        output per frame, in order. A partial batch fills the spare slots with
        copies of its last frame (batchSelfCheck proved the slots independent)
        and drops their outputs."""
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
            for index in range(self.maxBatch):
                frame = frames[min(index, count - 1)]
                if padded:
                    frame = torch.nn.functional.pad(frame, self.padding, mode="reflect")
                self.dummyInput[index : index + 1].copy_(
                    frame.to(dtype=self.dtype), non_blocking=True
                )
        self.normStream.synchronize()

        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.cudaGraph.replay()
            # One fresh copy (the graph rewrites dummyOutput next call), cropped
            # before the sync for the same reason as __call__'s crop.
            output = self.dummyOutput[
                :count,
                :,
                : self.height * self.upscaleFactor,
                : self.width * self.upscaleFactor,
            ].clone(memory_format=torch.contiguous_format)
        self.stream.synchronize()
        return list(output.split(1))


# NVIDIA Works Notice (required by NVIDIA Software License Agreement
# AI Product-Specific Terms §1.7.1 for distributed source files using
# the NVIDIA Video Effects SDK / Maxine VSR):
#
#   This software contains source code provided by NVIDIA Corporation.
#


class AnimeSRTensorRT:
    # Recurrent arch: needs the next source frame handed to it. The previous
    # frame is cached internally (padded), so it is not requested here.
    temporalWindow = (0, 1)

    def __init__(
        self,
        upscaleFactor: int = 2,
        half: bool = False,
        width: int = 1920,
        height: int = 1080,
    ):
        """
        Initialize the upscaler with the desired model

        Args:
            upscaleFactor (int): The factor to upscale by
            half (bool): Whether to use half precision
            width (int): The width of the input frame
            height (int): The height of the input frame
        """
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

        self.upscaleFactor = upscaleFactor
        self.half = half
        self.width = width
        self.height = height

        self.handleModel()

    def handleModel(self):
        """
        Load the desired model
        """

        if self.width > 1920 or self.height > 1080:
            self.forceStatic = True
            logAndPrint(
                message="Forcing static engine due to resolution higher than 1920x1080p",
                colorFunc="yellow",
            )

        self.filename = modelsMap(
            "animesr-tensorrt",
            self.upscaleFactor,
            modelType="onnx",
            half=self.half,
        )
        self.modelPath = resolveWeightPath(
            "animesr-onnx",
            self.filename,
            downloadModel="animesr-tensorrt",
            upscaleFactor=self.upscaleFactor,
            half=self.half,
            modelType="onnx",
        )

        self.dtype = torch.float16 if self.half else torch.float32
        enginePath = self.tensorRTEngineNameHandler(
            modelPath=self.modelPath,
            fp16=self.half,
            optInputShape=[1, 3, self.height, self.width],
        )

        ph = (4 - self.height % 4) % 4
        pw = (4 - self.width % 4) % 4
        self.padding = (0, pw, 0, ph)

        # Padded dimensions for x and fb
        self.paddedHeight = self.padding[3] + self.height + self.padding[2]
        self.paddedWidth = self.padding[1] + self.width + self.padding[0]

        self.engine, self.context = self.tensorRTEngineLoader(enginePath)
        if (
            self.engine is None
            or self.context is None
            or not os.path.exists(enginePath)
        ):
            # 3 separate frame inputs instead of concatenated x (9 channels)
            # This allows TensorRT to fuse the concatenation operation
            inputs = [
                [1, 3, self.paddedHeight, self.paddedWidth],  # prev_frame
                [1, 3, self.paddedHeight, self.paddedWidth],  # curr_frame
                [1, 3, self.paddedHeight, self.paddedWidth],  # next_frame
                [1, 3, self.paddedHeight * 4, self.paddedWidth * 4],  # fb
                # Padded, like every other binding: MSRSWVSR concatenates state
                # onto the frames, so a raw-sized state is a shape mismatch at
                # any resolution that is not a multiple of 4. Identical to the
                # old profile when the input already is one, so cached engines
                # stay valid (the engine name is derived from the raw dims).
                [1, 64, self.paddedHeight, self.paddedWidth],  # state
            ]

            inputsMin = inputsOpt = inputsMax = inputs
            inputNames = ["prev_frame", "curr_frame", "next_frame", "fb", "state"]

            self.engine, self.context = self.tensorRTEngineCreator(
                modelPath=self.modelPath,
                enginePath=enginePath,
                fp16=self.half,
                inputsMin=inputsMin,
                inputsOpt=inputsOpt,
                inputsMax=inputsMax,
                inputName=inputNames,
                isMultiInput=True,
            )
            if self.engine is None or self.context is None:
                raise RuntimeError(_tensorRTBuildFailureMessage(self.modelPath))

        self.prevFrame = torch.zeros(
            (1, 3, self.paddedHeight, self.paddedWidth),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        ).contiguous()
        self.currFrame = torch.zeros(
            (1, 3, self.paddedHeight, self.paddedWidth),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        ).contiguous()
        self.nextFrame = torch.zeros(
            (1, 3, self.paddedHeight, self.paddedWidth),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        ).contiguous()

        self.dummyOutput = torch.zeros(
            (1, 3, self.paddedHeight * 4, self.paddedWidth * 4),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        ).contiguous()

        self.state = torch.zeros(
            (1, 64, self.paddedHeight, self.paddedWidth),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        )
        self.stateOutput = torch.zeros(
            (1, 64, self.paddedHeight, self.paddedWidth),
            device=checker.device,
            dtype=torch.float16 if self.half else torch.float32,
        )

        self.bindings = {
            "prev_frame": self.prevFrame.data_ptr(),
            "curr_frame": self.currFrame.data_ptr(),
            "next_frame": self.nextFrame.data_ptr(),
            "fb": self.dummyOutput.data_ptr(),
            "state": self.state.data_ptr(),
            "out_img": self.dummyOutput.data_ptr(),
            "out_state": self.stateOutput.data_ptr(),
        }

        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)

            if tensor_name == "prev_frame":
                self.context.set_tensor_address(
                    tensor_name, self.bindings["prev_frame"]
                )
                self.context.set_input_shape(tensor_name, self.prevFrame.shape)
            elif tensor_name == "curr_frame":
                self.context.set_tensor_address(
                    tensor_name, self.bindings["curr_frame"]
                )
                self.context.set_input_shape(tensor_name, self.currFrame.shape)
            elif tensor_name == "next_frame":
                self.context.set_tensor_address(
                    tensor_name, self.bindings["next_frame"]
                )
                self.context.set_input_shape(tensor_name, self.nextFrame.shape)
            elif tensor_name == "fb":
                self.context.set_tensor_address(tensor_name, self.bindings["fb"])
                self.context.set_input_shape(tensor_name, self.dummyOutput.shape)
            elif tensor_name == "state":
                self.context.set_tensor_address(tensor_name, self.bindings["state"])
                self.context.set_input_shape(tensor_name, self.state.shape)
            elif tensor_name == "out_img":
                self.context.set_tensor_address(tensor_name, self.bindings["out_img"])
            elif tensor_name == "out_state":
                self.context.set_tensor_address(tensor_name, self.bindings["out_state"])

        self.stream = torch.cuda.Stream()
        self.normStream = torch.cuda.Stream()
        self.outputStream = torch.cuda.Stream()

        self.firstRun = True

    def padFrame(self, frame: torch.tensor) -> torch.tensor:
        return torch.nn.functional.pad(frame, self.padding, mode="reflect")

    @torch.inference_mode()
    def __call__(self, frame: torch.tensor, nextFrame: torch.tensor) -> torch.tensor:
        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            paddedFrame = self.padFrame(frame)
            # Copy current frame to currFrame buffer
            self.currFrame.copy_(
                paddedFrame.to(dtype=self.dtype),
                non_blocking=False,
            )

            if self.firstRun:
                # On first run, prevFrame = currFrame
                self.prevFrame.copy_(
                    paddedFrame.to(dtype=self.dtype),
                    non_blocking=False,
                )
                self.firstRun = False

            if nextFrame is None:
                self.nextFrame.copy_(
                    paddedFrame.to(dtype=self.dtype),
                    non_blocking=False,
                )
            else:
                paddedNextFrame = self.padFrame(nextFrame)
                self.nextFrame.copy_(
                    paddedNextFrame.to(dtype=self.dtype),
                    non_blocking=False,
                )
        self.normStream.synchronize()

        # TensorRT execution - no torch.cat needed, TRT receives separate buffers
        waitForCaller(self.outputStream)
        with torch.cuda.stream(self.outputStream):
            self.context.execute_async_v3(stream_handle=self.outputStream.cuda_stream)
        self.outputStream.synchronize()

        waitForCaller(self.normStream)
        with torch.cuda.stream(self.normStream):
            self.state.copy_(self.stateOutput, non_blocking=False)
            self.prevFrame.copy_(paddedFrame, non_blocking=False)
        self.normStream.synchronize()

        waitForCaller(self.outputStream)
        with torch.cuda.stream(self.outputStream):
            # Crop the reflect-padded border before resizing; resizing the
            # padded frame whole squeezes the content and leaves a mirrored
            # edge strip. No-op at multiple-of-4 inputs.
            output = torch.nn.functional.interpolate(
                self.dummyOutput[:, :, : self.height * 4, : self.width * 4],
                size=(self.height * 2, self.width * 2),
                mode="bicubic",
                align_corners=False,
            )
        self.outputStream.synchronize()

        return output
