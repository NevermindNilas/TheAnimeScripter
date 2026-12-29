"""TransNetV2 and OmniShotCut on tas-kernels' CUDA kernels (0.9.0+).

Only the network differs from the classes they extend: decoding, windows, padding,
thresholds and the cut rules are theirs, for ``--autoclip`` and for the ``--scenechange``
prepass alike.
"""

import importlib
import logging

import torch

from src.autoclip.autoclipOmniShotCut import AutoClipOmniShotCut
from src.autoclip.autoclipTransnetv2 import AutoClipTransnetv2
from src.infra.cudaStreams import waitForCaller
from src.upscale.kernel import readStateDict


class AutoClipTransnetv2Kernel(AutoClipTransnetv2):
    label = "transnetv2-kernel"
    barTitle = "AutoClip (transnetv2-kernel)"

    def _loadModel(self):
        transnetv2 = importlib.import_module("tas_kernels.transnetv2")
        modelPath = self._resolveModelPath()
        logging.info(f"Loading TransNetV2 weights from {modelPath}")
        # reuse: the windows slide by half their length, so what two of them share
        # is computed once. The same bits, for 110 MiB more.
        self.model = transnetv2.TransNetV2Model(
            readStateDict(modelPath, trusted=True), half=self.half, reuse=True
        )
        self.stream = torch.cuda.Stream()
        waitForCaller(self.stream)

    @torch.inference_mode()
    def _runWindow(self, window):
        """window: [WINDOW, H, W, 3] uint8 CPU tensor -> [WINDOW] probabilities, on the CPU."""
        with torch.cuda.stream(self.stream):
            return self.model(window)  # waits for the answer


class AutoClipOmniShotCutKernel(AutoClipOmniShotCut):
    label = "omnishotcut-kernel"
    barTitle = "AutoClip (omnishotcut-kernel)"

    def _loadModel(self):
        omnishotcut = importlib.import_module("tas_kernels.omnishotcut")
        modelPath = self._resolveModelPath()
        logging.info(f"Loading OmniShotCut weights from {modelPath}")
        self.model = omnishotcut.OmniShotCutModel(
            readStateDict(modelPath, trusted=True)
        )
        self.stream = torch.cuda.Stream()
        waitForCaller(self.stream)

    @torch.inference_mode()
    def _runWindow(self, window):
        """window: [WINDOW, H, W, 3] uint8 CPU -> three per-query lists."""
        with torch.cuda.stream(self.stream):
            return self.model.lists(window)  # waits for the answer
