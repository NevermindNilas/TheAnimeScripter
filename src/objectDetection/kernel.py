"""``--obj_detect_method yolov9_*-kernel``: YOLOv9 on tas-kernels' CUDA kernels (0.9.0+).

The network and its fp32 weights are ``yolov9_*-tensorrt``'s, read out of the same ONNX
file (there is no ``.pth``). A row of the output is x1, y1, x2, y2 in pixels of the model's
640x480 input, the confidence, the class.

The kernels keep a flaw of that export, so that every backend draws the same boxes: its
non-maximum suppression is given the class index as the score, so of two overlapping boxes
the one with the higher class number survives, not the more confident one.
"""

import importlib
import logging

import cv2
import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.objectDetection.objectDetection import ObjectDetectionTensorRT
from src.upscale.kernel import finishStream

if ADOBE:
    from src.server.aeComms import progressState


class _FrameSlot:
    """The host buffers of one frame in flight, and the event that says it is done."""

    def __init__(self, height: int, width: int, rows: int):
        self.input = torch.empty((height, width, 3), dtype=torch.uint8).pin_memory()
        self.output = torch.empty((rows, 6), dtype=torch.float32).pin_memory()
        self.done = torch.cuda.Event(blocking=True)

    def result(self) -> None:
        """Wait until ``output`` holds the frame's rows (what flushFrames calls)."""
        self.done.synchronize()


class ObjectDetectionKernel(ObjectDetectionTensorRT):
    """``ObjectDetectionTensorRT``'s frame loop, one frame behind the GPU, and its reading
    of the output, with the kernels in place of the engine. They launch without waiting,
    so no worker thread is needed."""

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
        objDetectMethod="yolov9_small-kernel",
        totalFrames=0,
        disableAnnotations=False,
        decodeResize=False,
    ):
        # Not super().__init__(), which loads TensorRT.
        self.input = input
        self.output = output
        self.width = width
        self.height = height
        self.fps = fps
        self.inpoint = inpoint
        self.outpoint = outpoint
        # Read back by the standalone factory, as for the other backends.
        self.processingError: Exception | None = None
        self.encodeMethod = encodeMethod
        self.benchmark = benchmark
        self.half = half
        self.objDetectMethod = objDetectMethod
        self.totalFrames = totalFrames
        self.disableAnnotations = disableAnnotations
        self.decodeResize = decodeResize
        self.confThreshold = 0.25

        self._runJob()

    def handleModels(self):
        if ADOBE:
            progressState.update(
                {"status": f"Loading object detection model: {self.objDetectMethod}..."}
            )

        yolov9 = importlib.import_module("tas_kernels.yolov9")
        base = self.objDetectMethod.removesuffix("-kernel")
        onnxMethod = f"{base}-tensorrt"
        modelPath = resolveWeightPath(
            f"{base}-onnx",
            modelsMap(onnxMethod, modelType="onnx", half=False),
            downloadModel=onnxMethod,
            modelType="onnx",
            half=False,
        )
        self.inputHeight, self.inputWidth = (
            480,
            640,
        )  # what the weights were exported at
        self.model = yolov9.YoloModel(
            yolov9.fromOnnx(modelPath),
            height=self.inputHeight,
            width=self.inputWidth,
            half=self.half,
        )
        logging.info(f"{self.objDetectMethod}: YOLOv9 kernels, weights {modelPath}")

        self.stream = torch.cuda.Stream()
        waitForCaller(self.stream)
        size = (self.inputHeight, self.inputWidth)
        self._frame = torch.zeros(
            (*size, 3), dtype=torch.uint8, device=self.model.device
        )
        # Two: a frame's rows are read while the next frame runs.
        self._slots = [_FrameSlot(*size, rows=8400) for _ in range(2)]
        self._nextSlot = 0
        self._pending = None
        self._boxScale = None
        self._boxScaleShape = None

    def _queueInference(self, image):
        """Launch the frame's inference; returns what flushFrames needs to finish it."""
        self.imgHeight, self.imgWidth = image.shape[:2]
        # The frame that had this slot was drawn two calls ago.
        slot = self._slots[self._nextSlot]
        self._nextSlot ^= 1
        # prepareInput's resize; the kernels divide by 255 themselves.
        slot.input.copy_(
            torch.from_numpy(cv2.resize(image, (self.inputWidth, self.inputHeight)))
        )
        try:
            with torch.cuda.stream(self.stream):
                self._frame.copy_(slot.input, non_blocking=True)
                # The model returns its own buffer, rewritten by the next call: copied
                # out on the same stream, so before that call runs.
                slot.output.copy_(self.model(self._frame), non_blocking=True)
                slot.done.record(self.stream)
        except Exception:
            # The run goes on with the next frame: nothing may still use this slot.
            finishStream(self.stream)
            raise
        return image, slot.output, slot, (self.imgHeight, self.imgWidth)

    def closeFrames(self):
        """Nothing to release: there is no worker thread."""
