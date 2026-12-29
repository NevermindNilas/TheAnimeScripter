"""The ``maxxvit-kernel`` scene-cut classifier, on tas-kernels' CUDA kernels (0.9.0+).

    scorer = MaxxvitKernelScorer(half)            # --autoclip: SceneChangeScorer6ch's calls
    scorer.score(prev, curr) > threshold          # frames from scorer.preprocessHWC
    model = loadMaxxvit(half, height, width)      # --scenechange: see SceneChangeMaxxvitKernel

The network of ``maxxvit-tensorrt`` with its fp32 weights, read out of the same ONNX file.
"""

import importlib

import torch

from src.infra.cudaStreams import waitForCaller
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.upscale.kernel import finishStream

SIZE = 224  # the network's input, square


def loadMaxxvit(half: bool, height: int = SIZE, width: int = SIZE):
    """tas_kernels' model for frames of ``height`` x ``width``: it resizes them itself, as
    ``F.interpolate(mode="bilinear", align_corners=False)`` does."""
    maxxvit = importlib.import_module("tas_kernels.maxxvit")
    onnxMethod = "maxxvit-tensorrt"
    path = resolveWeightPath(
        "maxxvit-onnx",
        modelsMap(onnxMethod, half=False, modelType="onnx"),
        downloadModel=onnxMethod,
        modelType="onnx",
        half=False,
    )
    return maxxvit.MaxxVitModel(
        maxxvit.fromOnnx(path), height=height, width=width, half=half
    )


class MaxxvitKernelScorer:
    """``SceneChangeScorer6ch`` for whole-video autoclip, on the kernels.

    ``preprocessHWC`` only uploads and may run on the decode thread; the model is called
    by ``score`` alone.
    """

    def __init__(self, half: bool):
        self.model = loadMaxxvit(half)
        self.stream = torch.cuda.Stream()
        waitForCaller(self.stream)

    @torch.inference_mode()
    def preprocessHWC(self, hwcTensor):
        """A decoded HWC uint8 RGB frame -> the same on the GPU; the kernels scale it."""
        with torch.cuda.stream(self.stream):
            return hwcTensor.to(self.model.device, non_blocking=True)

    @torch.inference_mode()
    def score(self, prev, curr) -> float:
        """Probability that ``curr`` opens a new shot after ``prev``."""
        with torch.cuda.stream(self.stream):
            score = self.model(prev, curr).item()
        finishStream(self.stream)
        return score
