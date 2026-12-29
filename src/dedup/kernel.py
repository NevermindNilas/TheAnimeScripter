"""The ``-kernel`` duplicate detectors, on tas-kernels' CUDA kernels (0.9.0+).

    detector = DedupFlownetSKernel(half, sens, height, width)  # DedupFlownetS' contract
    detector = DedupNetKernel(half, height, width)             # DedupNet's
    detector = DedupBlockKernel(sens, half, height, width)     # DedupBlock's
    detector(frame)            # True: a duplicate of the last KEPT frame
    detector.prevFrame = None  # the next frame becomes the reference (see dedup.reseed)
    guard = buildPixelDiffGuard(detector, maxDiff)

Same weights, thresholds and reference rule as the classes in ``dedup.py``. The kernels
keep their own copy of the reference, and every call returns only once they have read the
frame, so the pipeline may rewrite its buffer.
"""

import importlib

import torch

from src.dedup.dedup import PixelDiffGuard
from src.infra.cudaStreams import waitForCaller
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.upscale.kernel import familyUnavailableReason, finishStream, readStateDict


def _weights(method: str) -> dict:
    path = resolveWeightPath(method, modelsMap(method, modelType="pth"))
    return readStateDict(path, trusted=True)


class _DedupKernel:
    """Runs ``model`` (a detector of tas_kernels) on a stream of its own."""

    # Not an SSIM/MSE score, so the scene-cut detector computes its own.
    lastReusableScore = None

    def __init__(self, model, half: bool):
        self.model = model
        self.dtype = torch.float16 if half else torch.float32
        self.stream = torch.cuda.Stream()

    @property
    def prevFrame(self):
        return self.model.prevFrame

    @prevFrame.setter
    def prevFrame(self, value):
        self.model.prevFrame = value

    @torch.inference_mode()
    def __call__(self, frame) -> bool:
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            isDuplicate = bool(self.model(frame.to(self.dtype)))
        # The answer is already here, but the call that seeds the reference
        # returns without waiting for the copy of the frame.
        finishStream(self.stream)
        return isDuplicate


class DedupFlownetSKernel(_DedupKernel):
    def __init__(self, half=True, dedupSens=0.9, height=224, width=224):
        flownets = importlib.import_module("tas_kernels.flownets")
        model = flownets.FlowNetSDedup(
            _weights("flownets"), height, width, threshold=dedupSens, half=half
        )
        super().__init__(model, half)


class DedupNetKernel(_DedupKernel):
    def __init__(self, half=True, height=1080, width=1920):
        dedupnet = importlib.import_module("tas_kernels.dedupnet")
        super().__init__(
            dedupnet.DedupNet(_weights("dedupnet"), height, width, half=half), half
        )


class DedupBlockKernel(_DedupKernel):
    def __init__(self, threshold=5.0, half=True, height=1080, width=1920):
        filters = importlib.import_module("tas_kernels.filters")
        super().__init__(
            filters.BlockDetector(height, width, threshold=threshold, half=half), half
        )


class PixelDiffGuardKernel(PixelDiffGuard):
    """``PixelDiffGuard`` with its full-resolution compare on the kernels: the same
    difference, in the frame's own dtype, against the same limit."""

    def __init__(self, detector, maxDiff):
        super().__init__(detector, maxDiff)
        self._filters = importlib.import_module("tas_kernels.filters")
        self._maxLevels = maxDiff
        self._kernel = None
        self._builtFor = None
        self.stream = torch.cuda.Stream()

    @torch.inference_mode()
    def _largestChange(self, frame) -> float:
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            change = self._kernel.largestChange(frame)
        finishStream(self.stream)
        return change

    @torch.inference_mode()
    def _keep(self, frame) -> None:
        builtFor = (tuple(frame.shape[-2:]), frame.dtype)
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            if self._builtFor != builtFor:
                (height, width), dtype = builtFor
                self._kernel = self._filters.PixelGuard(
                    height, width, maxDiff=self._maxLevels, half=dtype == torch.float16
                )
                self._builtFor = builtFor
            self._kernel.keep(frame)
        # keep() does not wait, and the pipeline reuses the frame's buffer.
        finishStream(self.stream)
        self.reference = self._kernel.reference


def buildPixelDiffGuard(detector, maxDiff) -> PixelDiffGuard:
    """The guard for ``detector``: on the kernels when the detector runs on them too
    (a ``-kernel`` method that fell back keeps the PyTorch guard)."""
    if (
        isinstance(detector, _DedupKernel)
        and familyUnavailableReason("filters") is None
    ):
        return PixelDiffGuardKernel(detector, maxDiff)
    return PixelDiffGuard(detector, maxDiff)
