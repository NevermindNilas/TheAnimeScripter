import logging
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.infra.isCudaInit import CudaChecker
from src.infra.logAndPrint import logAndPrint
from src.infra.progressBarLogic import ProgressBarLogic
from src.infra.providerCheck import warnCpuFallback, warnIfProviderMissing
from src.io.ffmpegSettings import (
    BuildBuffer,
    closeWriterAndDrainReader,
    createWriteBuffer,
)
from src.io.runOutcome import recordWriterFailure, truncatedDecodeError
from src.model.download import downloadModels
from src.model.registry import modelsMap, weightsDir

from .yolov9_mit import colors, colors_rgb, draw_box, draw_detections, draw_masks

if ADOBE:
    from src.server.aeComms import progressState, reportTerminalStatus

checker = CudaChecker()

__all__ = [
    "ObjectDetectionDML",
    "ObjectDetectionTensorRT",
    "draw_detections",
]


def _rgb8(frame):
    """A decoded frame as 8-bit RGB, the range the model and the palette use.

    nelux decodes a >8-bit source (Hi10P, HEVC Main10, ProRes) to uint16, so
    the model saw x / 255 up to ~257 instead of [0, 1], and the 0-255 palette
    drew near-black boxes on a frame whose white is ~65535.
    """
    if frame.dtype == np.uint8:
        return frame
    return (frame >> 8).astype(np.uint8)


# 1/255 kept in double precision: the float32 multiply rounds it, which is
# not the same last bit as dividing by 255.
_UNIT_PER_8BIT = 1.0 / 255.0


def _writeRgbFrame(
    writeBuffer, outputImg, writeHwcUint8: bool, copyHwc: bool = False
) -> None:
    """Give one RGB HWC image to the writer in the form that writer takes.

    ``copyHwc`` is for an image whose memory the caller may reuse while the
    frame still waits in the writer's queue.
    """
    if writeHwcUint8:
        if copyHwc:
            pixels = np.array(outputImg, order="C", copy=True)
        else:
            pixels = np.ascontiguousarray(outputImg)
        writeBuffer.write(torch.from_numpy(pixels))
        return
    batched = torch.from_numpy(outputImg).permute(2, 0, 1).unsqueeze(0)
    writeBuffer.write(batched.to(torch.float32, copy=True).mul_(_UNIT_PER_8BIT))


def _rescaleBoxes(owner, boxes):
    """Boxes (x, y, x, y) from model-input pixels to frame pixels.

    float32 boxes are scaled in place; the factors are cached on ``owner``
    for the frame size they were built for.
    """
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    frameSize = (owner.imgWidth, owner.imgHeight)
    scale = getattr(owner, "_boxScale", None)
    if scale is None or getattr(owner, "_boxScaleShape", None) != frameSize:
        # One division per factor: dividing by the input size and then
        # multiplying by the frame size rounds differently.
        scaleX = owner.imgWidth / owner.inputWidth
        scaleY = owner.imgHeight / owner.inputHeight
        scale = np.array([scaleX, scaleY, scaleX, scaleY], dtype=np.float32)
        owner._boxScale = scale
        owner._boxScaleShape = frameSize
    if boxes.dtype != np.float32:
        boxes = boxes.astype(np.float32)
    boxes *= scale
    return boxes


class _ObjectDetector:
    """The run, per-frame draw and frame loop both backends share; each
    subclass loads its model in ``handleModels`` and infers in ``detect``."""

    def _runJob(self):
        self.handleModels()

        try:
            self.readBuffer = BuildBuffer(
                videoInput=self.input,
                inpoint=self.inpoint,
                outpoint=self.outpoint,
                resize=self.decodeResize,
                width=self.width,
                height=self.height,
                toTorch=False,
            )

            self.writeBuffer = createWriteBuffer(
                input=self.input,
                output=self.output,
                encode_method=self.encodeMethod,
                width=self.width,
                height=self.height,
                fps=self.fps,
                grayscale=False,
                benchmark=self.benchmark,
                # BuildBuffer above trims the video to [inpoint, outpoint];
                # without these the writer muxes the FULL-length source audio
                # and subtitles against it, desyncing the output by inpoint.
                inpoint=self.inpoint,
                outpoint=self.outpoint,
            )
            self.writeHwcUint8 = getattr(self.writeBuffer, "acceptsHwcUint8", False)

            with ThreadPoolExecutor(max_workers=3) as executor:
                executor.submit(self.writeBuffer)
                executor.submit(self.readBuffer)
                processFuture = executor.submit(self.process)
                # .result(): without it a raise inside process() is discarded
                # with the future and the run reports success on a broken output.
                processFuture.result()

        except Exception as e:
            # Recorded as well as logged: --obj_detect bypasses start(), so main.py
            # otherwise decides success purely from the output file size and
            # counts a half-written video as a successful run.
            self.processingError = e
            logging.exception(f"Something went wrong, {e}")

        # Every thread has finished: a late encoder error counts too.
        recordWriterFailure(self)
        if ADOBE:
            # This path bypasses main.py's start()/_notifyAdobe, so nothing
            # else would ever tell the panel the render finished or failed.
            reportTerminalStatus(self.processingError, self.output, self.benchmark)

    def prepareInput(self, image):
        self.imgHeight, self.imgWidth = image.shape[:2]
        # Resize while still uint8: resizing after the float conversion
        # changes the result.
        resized = cv2.resize(image, (self.inputWidth, self.inputHeight))
        tensor = resized.transpose(2, 0, 1)[np.newaxis].astype(np.float32, order="C")
        tensor *= np.float32(_UNIT_PER_8BIT)
        return tensor

    def rescaleBoxes(self, boxes):
        return _rescaleBoxes(self, boxes)

    @torch.inference_mode()
    def processFrame(self, frame):
        try:
            frame = _rgb8(frame)
            classIds, boxes, confidences = self.detect(frame)
            self._annotateAndWrite(frame, classIds, boxes, confidences)

        except Exception as e:
            self._recordFrameFailure(e)

    def _recordFrameFailure(self, e):
        # Recorded, not just logged: the loop keeps going, so without this
        # a run where every frame raised finished with a header-only file
        # and reported success -- the same hole --depth had.
        if self.processingError is None:
            self.processingError = e
        logging.exception(f"Something went wrong while processing the frame, {e}")

    def flushFrames(self):
        """Finish any frame still in flight (none here: processFrame is serial)."""

    def closeFrames(self):
        """Release what processFrame keeps between frames (nothing here)."""

    def _annotateAndWrite(self, frame, classIds, boxes, confidences):
        """Draw one frame's detections (if any) and hand it to the writer."""
        if boxes.size == 0:
            # The decoder may reuse this memory while the frame waits
            # in the writer's queue, so the writer gets its own copy.
            _writeRgbFrame(self.writeBuffer, frame, self.writeHwcUint8, copyHwc=True)
            return

        # readBuffer already delivers RGB. Draw straight onto it with the
        # channel-reversed palette instead of the old RGB->BGR->RGB round
        # trip (two full-frame cvtColors/frame, ~1.5ms at 1080p); the output
        # is byte-identical to the previous draw-in-BGR-then-swap path.
        if self.disableAnnotations:
            outputImg = frame.copy()
            outputImg = draw_masks(
                outputImg, boxes, classIds, mask_alpha=0.3, palette=colors_rgb
            )
            for classId, box in zip(classIds, boxes, strict=False):
                color = colors_rgb[classId]
                draw_box(outputImg, box, color)
        else:
            outputImg = draw_detections(
                frame, boxes, confidences, classIds, palette=colors_rgb
            )

        _writeRgbFrame(self.writeBuffer, outputImg, self.writeHwcUint8)

    def process(self):
        # try/finally, not a trailing call: if this loop raises, the writer
        # never gets its None sentinel and the enclosing ThreadPoolExecutor
        # joins forever, with the exception buried in a future nobody reads.
        frameCount = 0
        try:
            with ProgressBarLogic(self.totalFrames, title="Object detection") as bar:
                while (frame := self.readBuffer.read()) is not None:
                    self.processFrame(frame)
                    frameCount += 1
                    bar(1)
                self.flushFrames()

            logging.info(f"Processed {frameCount} frames")
        finally:
            self.closeFrames()
            # The decoder signals a mid-stream death only by putting its
            # end-of-stream sentinel, which reads like a clean EOF, so without
            # this a truncated decode wrote a short file and exited 0.
            decodeError = truncatedDecodeError(
                self.readBuffer, self.totalFrames, self.writeBuffer
            )
            if decodeError is not None and self.processingError is None:
                self.processingError = decodeError
            closeWriterAndDrainReader(self.writeBuffer, self.readBuffer)


class ObjectDetectionDML(_ObjectDetector):
    def __init__(
        self,
        input,
        output,
        width,
        height,
        fps,
        inpoint=0,
        outpoint=0,
        encodeMethod="x264",
        benchmark=False,
        half=False,
        objDetectMethod="yolov9_small-directml",
        totalFrames=0,
        disableAnnotations=False,
        decodeResize=False,
    ):
        import onnxruntime as ort

        self.ort = ort
        self.ort.set_default_logger_severity(3)

        self.input = input
        self.output = output
        self.width = width
        self.height = height
        self.fps = fps
        self.inpoint = inpoint
        self.outpoint = outpoint
        # Read back by the standalone factory so main.py can count a failed
        # run as failed; these paths never reach start()'s own bookkeeping.
        self.processingError: Exception | None = None
        self.encodeMethod = encodeMethod
        self.benchmark = benchmark
        self.half = half
        self.objDetectMethod = objDetectMethod
        self.totalFrames = totalFrames
        self.disableAnnotations = disableAnnotations
        # A --resize target the decoder scales to: frames are written to the
        # encoder as they were decoded, at width x height.
        self.decodeResize = decodeResize
        self.confThreshold = 0.25

        if "openvino" in objDetectMethod:
            logAndPrint(
                "OpenVINO backend is an experimental feature, please report any issues you encounter.",
                "yellow",
            )
            import openvino  # noqa: F401

        self._runJob()

    def handleModels(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading object detection model: {self.objDetectMethod}..."}
            )

        folderName = self.objDetectMethod.replace("-directml", "-onnx").replace(
            "-openvino", "-onnx"
        )
        filename = modelsMap(
            model=self.objDetectMethod, modelType="onnx", half=self.half
        )

        folderPath = os.path.join(weightsDir, folderName)
        os.makedirs(folderPath, exist_ok=True)
        self.modelPath = os.path.join(folderPath, filename)

        if not os.path.exists(self.modelPath):
            self.modelPath = downloadModels(
                model=self.objDetectMethod,
                modelType="onnx",
                half=self.half,
            )

        providers = self.ort.get_available_providers()

        if (
            "DmlExecutionProvider" in providers
            or "OpenVINOExecutionProvider" in providers
        ):
            if "directml" in self.objDetectMethod:
                logging.info(
                    "DirectML provider available. Using DirectML for object detection"
                )
                self.session = self.ort.InferenceSession(
                    self.modelPath, providers=["DmlExecutionProvider"]
                )
                warnIfProviderMissing(
                    self.session, "DmlExecutionProvider", "DirectML object detection"
                )
            elif "openvino" in self.objDetectMethod:
                logging.info("Using OpenVINO for object detection")
                self.session = self.ort.InferenceSession(
                    self.modelPath, providers=["OpenVINOExecutionProvider"]
                )
                warnIfProviderMissing(
                    self.session,
                    "OpenVINOExecutionProvider",
                    "OpenVINO object detection",
                )
        else:
            warnCpuFallback(
                "DirectML provider not available, falling back to CPU for object detection"
            )
            self.session = self.ort.InferenceSession(
                self.modelPath, providers=["CPUExecutionProvider"]
            )

        modelInputs = self.session.get_inputs()
        modelOutputs = self.session.get_outputs()

        self.inputName = modelInputs[0].name
        self.outputNames = [o.name for o in modelOutputs]

        inputShape = modelInputs[0].shape
        self.inputHeight = inputShape[2] if isinstance(inputShape[2], int) else 640
        self.inputWidth = inputShape[3] if isinstance(inputShape[3], int) else 640
        self._boxScale = None
        self._boxScaleShape = None

    def processOutput(self, output):
        confidences = output[:, -2]
        mask = confidences > self.confThreshold
        # Index the kept rows only; both results are copies, so the in-place
        # rescale below cannot write into `output`.
        boxes = output[mask, :-2]
        classIds = output[mask, -1].astype(int)
        confidences = confidences[mask]

        boxes = self.rescaleBoxes(boxes)
        return classIds, boxes, confidences

    def detect(self, image):
        inputTensor = self.prepareInput(image)
        outputs = self.session.run(self.outputNames, {self.inputName: inputTensor})
        return self.processOutput(outputs[0])


class ObjectDetectionTensorRT(_ObjectDetector):
    def __init__(
        self,
        input,
        output,
        width,
        height,
        fps,
        inpoint=0,
        outpoint=0,
        encodeMethod="x264",
        benchmark=False,
        half=False,
        objDetectMethod="yolov9_small-tensorrt",
        totalFrames=0,
        disableAnnotations=False,
        decodeResize=False,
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

        self.input = input
        self.output = output
        self.width = width
        self.height = height
        self.fps = fps
        self.inpoint = inpoint
        self.outpoint = outpoint
        # Read back by the standalone factory so main.py can count a failed
        # run as failed; these paths never reach start()'s own bookkeeping.
        self.processingError: Exception | None = None
        self.encodeMethod = encodeMethod
        self.benchmark = benchmark
        self.half = half
        self.objDetectMethod = objDetectMethod
        self.totalFrames = totalFrames
        self.disableAnnotations = disableAnnotations
        # A --resize target the decoder scales to: frames are written to the
        # encoder as they were decoded, at width x height.
        self.decodeResize = decodeResize
        self.confThreshold = 0.25

        self._runJob()

    def trtDtypeToTorch(self, trtDtype):
        if trtDtype == self.trt.DataType.FLOAT:
            return torch.float32
        if trtDtype == self.trt.DataType.HALF:
            return torch.float16
        if trtDtype == self.trt.DataType.INT32:
            return torch.int32
        if trtDtype == self.trt.DataType.INT8:
            return torch.int8
        raise TypeError(f"Unsupported TensorRT dtype for object detection: {trtDtype}")

    def handleModels(self):
        if ADOBE:
            progressState.update(
                {
                    "status": f"Loading TensorRT object detection model: {self.objDetectMethod}..."
                }
            )

        folderName = self.objDetectMethod.replace("-tensorrt", "-onnx")
        filename = modelsMap(
            model=self.objDetectMethod, modelType="onnx", half=self.half
        )

        folderPath = os.path.join(weightsDir, folderName)
        os.makedirs(folderPath, exist_ok=True)
        self.modelPath = os.path.join(folderPath, filename)

        if not os.path.exists(self.modelPath):
            self.modelPath = downloadModels(
                model=self.objDetectMethod,
                modelType="onnx",
                half=self.half,
            )

        logging.info("Using TensorRT for object detection")

        import onnx

        onnxModel = onnx.load(self.modelPath)
        inputName = onnxModel.graph.input[0].name
        outputName = onnxModel.graph.output[0].name
        logging.info(f"Model input name: {inputName}, output name: {outputName}")

        inputDims = list(onnxModel.graph.input[0].type.tensor_type.shape.dim)
        self.inputHeight = inputDims[2].dim_value if inputDims[2].dim_value > 0 else 640
        self.inputWidth = inputDims[3].dim_value if inputDims[3].dim_value > 0 else 640
        logging.info(f"Model input shape: 1x3x{self.inputHeight}x{self.inputWidth}")

        enginePath = self.tensorRTEngineNameHandler(
            modelPath=self.modelPath,
            fp16=self.half,
            optInputShape=[1, 3, self.inputHeight, self.inputWidth],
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
                inputsMin=[1, 3, self.inputHeight, self.inputWidth],
                inputsOpt=[1, 3, self.inputHeight, self.inputWidth],
                inputsMax=[1, 3, self.inputHeight, self.inputWidth],
                inputName=[inputName],
            )

        self.stream = torch.cuda.Stream()

        inputTensorDtype = self.engine.get_tensor_dtype(inputName)
        outputTensorDtype = self.engine.get_tensor_dtype(outputName)
        self.inputDtype = self.trtDtypeToTorch(inputTensorDtype)
        self.outputDtype = self.trtDtypeToTorch(outputTensorDtype)

        self.dtype = self.outputDtype
        self.dummyInput = torch.zeros(
            (1, 3, self.inputHeight, self.inputWidth),
            device=checker.device,
            dtype=self.inputDtype,
        )

        self.maxDetections = 8400
        self.dummyOutput = torch.zeros(
            (self.maxDetections, 6),
            device=checker.device,
            dtype=self.outputDtype,
        )

        self.inputName = inputName
        self.outputName = outputName
        self._boxScale = None
        self._boxScaleShape = None

        for i in range(self.engine.num_io_tensors):
            tensorName = self.engine.get_tensor_name(i)
            logging.info(
                f"Tensor {i}: {tensorName}, mode: {self.engine.get_tensor_mode(tensorName)}"
            )
            if self.engine.get_tensor_mode(tensorName) == self.trt.TensorIOMode.INPUT:
                self.context.set_input_shape(tensorName, self.dummyInput.shape)
                self.context.set_tensor_address(tensorName, self.dummyInput.data_ptr())
            else:
                self.context.set_tensor_address(tensorName, self.dummyOutput.data_ptr())

        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            for _ in range(5):
                self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
                self.stream.synchronize()

        # Two pinned host copies of the output, so a frame's detections can be
        # read back while the next frame's inference writes the other one.
        self._hostOutputs = [
            torch.empty(self.dummyOutput.shape, dtype=self.outputDtype).pin_memory()
            for _ in range(2)
        ]
        self._nextHostOutput = 0
        self._pending = None
        self._inference = None  # its one worker thread, made on the first frame

    @torch.inference_mode()
    def processOutput(self, output):
        if isinstance(output, torch.Tensor):
            output = output.detach().cpu().numpy()

        if output.ndim == 3:
            output = output.squeeze(0)

        confidences = output[:, -2]
        mask = confidences > self.confThreshold
        # Index the kept rows only; both results are copies, so the in-place
        # rescale below cannot write into `output`.
        boxes = output[mask, :-2]
        classIds = output[mask, -1].astype(int)
        confidences = confidences[mask]
        classIds = np.clip(classIds, 0, len(colors) - 1)

        boxes = self.rescaleBoxes(boxes)

        logging.debug(f"Detected {boxes.shape[0]} objects")
        if boxes.shape[0] > 0:
            logging.debug(
                f"First box: {boxes[0]}, confidence: {confidences[0]}, class: {classIds[0]}"
            )

        return classIds, boxes, confidences

    @torch.inference_mode()
    def processFrame(self, frame):
        """Start this frame's inference, then finish the previous frame while
        it runs: the previous frame's read-back, boxes, drawing and write are
        CPU work that used to leave the GPU idle, as the inference left the CPU
        idle. Frames are still written one by one in decode order."""
        try:
            queued = self._queueInference(_rgb8(frame))
        except Exception as e:
            queued = e
        self.flushFrames()
        if isinstance(queued, Exception):
            self._recordFrameFailure(queued)
        else:
            self._pending = queued

    def flushFrames(self):
        pending, self._pending = self._pending, None
        if pending is None:
            return
        frame, output, inference, (imgHeight, imgWidth) = pending
        try:
            inference.result()
            # The frame's own size: prepareInput has already seen the next one.
            self.imgHeight, self.imgWidth = imgHeight, imgWidth
            classIds, boxes, confidences = self.processOutput(output.numpy())
            self._annotateAndWrite(frame, classIds, boxes, confidences)
        except Exception as e:
            self._recordFrameFailure(e)

    def closeFrames(self):
        if self._inference is not None:
            self._inference.shutdown(wait=True)
            self._inference = None

    def _queueInference(self, image):
        """Prepare the frame's input here, then run its inference on the
        worker; returns what flushFrames needs to finish the frame."""
        inputTensor = self.prepareInput(image)
        imageSize = (self.imgHeight, self.imgWidth)
        output = self._hostOutputs[self._nextHostOutput]
        self._nextHostOutput ^= 1
        if self._inference is None:
            self._inference = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="obj-detect-trt"
            )
        inference = self._inference.submit(self._infer, inputTensor, output)
        return image, output, inference, imageSize

    def _infer(self, inputTensor, output):
        """One frame's input copy, inference and read-back into ``output``.

        On a worker thread, because ``execute_async_v3`` does not return until
        the engine has run: its output shape depends on the detections
        (NonZero, NMS), so TensorRT waits for them inside the call. One worker
        runs one frame at a time, so the static input and output buffers are
        never shared between two frames.
        """
        with torch.inference_mode():
            with torch.cuda.stream(self.stream):
                inputTensorTorch = torch.from_numpy(inputTensor).to(
                    checker.device,
                    dtype=self.inputDtype,
                    non_blocking=True,
                )
                self.dummyOutput.zero_()
                self.dummyInput.copy_(inputTensorTorch, non_blocking=True)
                self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
                output.copy_(self.dummyOutput, non_blocking=True)
                done = torch.cuda.Event(blocking=True)
                done.record(self.stream)
            done.synchronize()
