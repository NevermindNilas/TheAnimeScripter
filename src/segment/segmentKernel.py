"""The `-kernel` segmentation methods, on the tas-kernels package's CUDA kernels.

    anime-kernel    -> AnimeSegmentKernel (AnimeSegment's contract, tas_kernels.isnet)
    birefnet-kernel -> BiRefNetSegmentKernel (BiRefNetSegment's, tas_kernels.birefnet)

Both read the CUDA method's checkpoint, resize to its 1024-pixel square inside the kernels
and give the same RGB plus alpha at the frame's size. The models take fp32 frames
(half=False): fp16 ones differ from TAS's result by what rounding the frame costs.

When the kernels cannot run (tas-kernels missing or older than 0.9.0, no RTX 30 or newer
GPU, not enough memory), the driver warns and becomes the CUDA method. A checkpoint the
kernels refuse (ValueError) is an error.
"""

import importlib
import logging

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.infra.logAndPrint import logWarning
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.segment.animeSegment import (
    _ISNET_SIZE,
    AnimeSegment,
    _fromIsnetOutput,
    _isnetBox,
    _toIsnetInput,
)
from src.segment.birefnetSegment import BiRefNetSegment
from src.upscale.kernel import (
    KERNEL_SUFFIX,
    familyUnavailableReason,
    finishStream,
    readStateDict,
)

if ADOBE:
    from src.server.aeComms import progressState

# Not ValueError: that is the model refusing the checkpoint.
_KERNEL_ERRORS = (RuntimeError, OSError, AttributeError, ImportError)


class _KernelMask:
    """What both methods share; put before the CUDA class, which is the fallback."""

    method: str  # the --segment_method
    module: str  # tas_kernels.<module>
    weights: str  # the CUDA method's registry name

    def _build(self, height: int, width: int):
        """The model for frames of that size."""
        raise NotImplementedError

    def handleModel(self):
        if ADOBE:
            progressState.update({"status": "Loading background removal model..."})
        self.kernel = None
        reason = familyUnavailableReason(self.module)
        if reason is None:
            try:
                path = resolveWeightPath(self.weights, modelsMap(self.weights))
                self._stateDict = readStateDict(path, trusted=True)
                self.kernel = self._build(self.height, self.width)
            except _KERNEL_ERRORS as error:
                reason = str(error)
        if self.kernel is None:
            self._stateDict = None
            fallback = self.method.removesuffix(KERNEL_SUFFIX)
            logWarning(
                f"{self.method} cannot run here: {reason}. Using {fallback} instead."
            )
            super().handleModel()
            return
        self.frameSize = (self.height, self.width)
        self.stream = torch.cuda.Stream()
        logging.info(
            f"{self.method}: {self.width}x{self.height}, batch={self.segmentBatch}"
        )

    def _alpha(self, rgb):
        """[B, 1, H, W] of [B, 3, H, W] fp32 frames; may be the model's own buffer."""
        size = tuple(rgb.shape[-2:])
        if size != self.frameSize:
            # Frames come at the source's size, which --resize does not change.
            finishStream(self.stream)
            self.kernel = self._build(*size)
            self.frameSize = size
        return self.kernel(rgb)

    @torch.inference_mode()
    def getMask(self, frames: list) -> torch.Tensor:
        if self.kernel is None:
            return super().getMask(frames)
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            rgb = frames[0] if len(frames) == 1 else torch.cat(frames, dim=0)
            rgb = rgb.to(self.kernel.device, torch.float32).contiguous()
            # A new tensor: the next call writes the model's buffer again.
            rgba = torch.cat((rgb, self._alpha(rgb)), dim=1)
        # The writer copies on its own stream and never waits on ours.
        finishStream(self.stream)
        return rgba


class AnimeSegmentKernel(_KernelMask, AnimeSegment):
    method, module, weights = "anime-kernel", "isnet", "segment"

    def _build(self, height: int, width: int):
        # The CUDA path letterboxes every frame to the box of the output's aspect. The
        # model's own box is that of its frames, so frames of another size than the
        # output's are letterboxed here and the model gives the whole square.
        self.box = None
        options = {}
        if (height, width) != (self.height, self.width):
            self.box = _isnetBox(self.height, self.width)
            height = width = _ISNET_SIZE
            options["raw"] = True
        return importlib.import_module("tas_kernels.isnet").IsnetModel(
            self._stateDict,
            height,
            width,
            half=False,
            batch=self.segmentBatch,
            **options,
        )

    def _alpha(self, rgb):
        size = tuple(rgb.shape[-2:])
        if size == self.frameSize and self.box is None:
            return self.kernel(rgb)
        if self.box is None:
            finishStream(self.stream)
            self.kernel = self._build(*size)
        # The box fits any frame size: no other model is needed from here on.
        square = self.kernel(_toIsnetInput(rgb, self.box).contiguous())
        return _fromIsnetOutput(square, self.box, *size)


class BiRefNetSegmentKernel(_KernelMask, BiRefNetSegment):
    method, module, weights = "birefnet-kernel", "birefnet", "birefnet"

    def _build(self, height: int, width: int):
        return importlib.import_module("tas_kernels.birefnet").BiRefNetModel(
            self._stateDict, height, width, half=False, batch=self.segmentBatch
        )
