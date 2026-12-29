"""``-kernel`` restore methods on the network and filter kernels tas-kernels has since 0.9.0.

    driver = buildKernelRestore("scunet-kernel", half, width, height)
    frame = driver(frame)       # [1, 3, H, W] in 0..1 -> the same size, its own tensor

Each method runs what its CUDA method runs (``cudaMethodOf``): the same checkpoint, or for
the weightless filters the same settings. Where the kernels cannot run (tas-kernels missing
or older than 0.9.0, GPU older than the RTX 30 series, AMD) the CUDA class is built instead,
with a warning. A checkpoint the kernels refuse raises.

The networks pad and crop the frame themselves, by the CUDA method's rule (scunet to 64 and
dpir to 8 by reflection, nafnet to 16 with zeros, gater3 to 16 and deepdeband-f to 256 by
reflection), and dpir's kernels have the noise level (15 / 255) built in. Like the CUDA
methods, only the filters and deepdeband-f keep their output inside 0..1.

The filters compute in fp32 whatever the frames are. linethinner's kernels therefore follow
the fp32 output of ``linethinner-*-cuda``; its fp16 mode rounds the sampling positions.

temporalfix-kernel reads a window of frames and is in ``src/extraArches/temporalfix/drivers.py``;
the older architectures (Compact, SPAN, RealPLKSR) are ``src/unifiedRestore.py:UnifiedRestoreKernel``.
"""

import importlib
import logging

import torch

from src.constants import ADOBE
from src.infra.cudaStreams import waitForCaller
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.upscale.kernel import KERNEL_SUFFIX, finishStream, readStateDict

if ADOBE:
    from src.server.aeComms import progressState

# CUDA method -> (module of tas_kernels, class). They take (stateDict, height, width).
NETWORKS = {
    "scunet": ("scunet", "ScunetModel"),
    "nafnet": ("nafnet", "NafnetModel"),
    "dpir": ("dpir", "DpirModel"),
    "gater3": ("gater3", "GateRV3Model"),
    "deepdeband-f": ("deepdeband", "DeepDebandModel"),
}
# method -> (class in tas_kernels.filters, settings). They take (height, width).
FILTERS = {
    "autocas": ("CasModel", {}),
    # FastLineDarkenWithStreams' strength; only the TensorRT method darkens by 0.8.
    "fastlinedarken": ("LineDarkenModel", {"strength": 0.7}),
    "linethinner-lite": ("LineThinModel", {"variant": "lite", "strength": 0.1}),
    "linethinner-medium": ("LineThinModel", {"variant": "medium", "strength": 0.1}),
    "linethinner-heavy": ("LineThinModel", {"variant": "heavy", "strength": 0.1}),
}


def cudaMethodOf(method: str) -> str:
    """The method that does the same as ``method`` without tas-kernels."""
    base = method.removesuffix(KERNEL_SUFFIX)
    if base.startswith("linethinner-") and torch.cuda.is_available():
        return f"{base}-cuda"  # the bare name runs on the CPU
    return base


def _buildCuda(method: str, half: bool):
    """The driver of a method named by ``cudaMethodOf``."""
    if method in NETWORKS:
        from src.unifiedRestore import UnifiedRestoreCuda

        return UnifiedRestoreCuda(method, half)
    if method == "autocas":
        from src.unifiedRestore import AutoCAS

        return AutoCAS(half)
    if method == "fastlinedarken":
        from src.extraArches.fastlinedarken import FastLineDarkenWithStreams

        return FastLineDarkenWithStreams(half)
    from src.extraArches.linethinner import LineThin

    return LineThin(
        variant=method.removeprefix("linethinner-").removesuffix("-cuda"),
        half=half,
        device="cuda" if method.endswith("-cuda") else "cpu",
    )


def buildKernelRestore(method: str, half: bool, width: int, height: int):
    """The kernel driver for ``method``, or its CUDA method's driver (with a warning) where
    the kernels cannot run."""
    # Looked up at call time: the fallback tests patch it.
    from src.upscale.kernel import familyUnavailableReason

    base = method.removesuffix(KERNEL_SUFFIX)
    if base in NETWORKS:
        reason = familyUnavailableReason(NETWORKS[base][0])
        if reason is None:
            return NetworkRestoreKernel(method, half, width, height)
    else:
        reason = familyUnavailableReason("filters")
        if reason is None:
            try:
                return FilterRestoreKernel(method, half, width, height)
            except (ValueError, RuntimeError) as error:
                # No checkpoint is involved: a frame size the kernels do not take.
                reason = str(error)

    from src.infra.logAndPrint import logWarning

    cudaMethod = cudaMethodOf(method)
    logWarning(f"{method} cannot run here: {reason}. Using {cudaMethod} instead.")
    return _buildCuda(cudaMethod, half)


class _FrameRestoreKernel:
    """One frame in, one frame of the same size out. The kernels are built for one frame
    size, so unlike the CUDA classes this takes the stage's size."""

    def __init__(self, method: str, half: bool, width: int, height: int):
        self.method = method
        self.half = half
        self.width = width
        self.height = height
        if ADOBE:
            progressState.update({"status": f"Loading restore model: {method}..."})
        self.model = self._buildModel(method.removesuffix(KERNEL_SUFFIX))
        self.dType = self.model.dtype
        self.stream = torch.cuda.Stream()
        blank = torch.zeros(
            (1, 3, height, width), device=self.model.device, dtype=self.dType
        )
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            self.model(blank)
        finishStream(self.stream)
        logging.info(
            f"{method}: {type(self.model).__name__} at {width}x{height}, "
            f"{'fp16' if self.half else 'fp32'}"
        )

    def _buildModel(self, base: str):
        raise NotImplementedError

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        height, width = frame.shape[-2:]
        if (height, width) != (self.height, self.width):
            raise ValueError(
                f"{self.method} was built for {self.width}x{self.height} frames "
                f"and got {width}x{height}"
            )
        waitForCaller(self.stream)
        with torch.cuda.stream(self.stream):
            frame = frame.to(self.model.device, self.dType, non_blocking=True)
            # The model returns its own output buffer, rewritten by the next call.
            output = self.model(frame).clone()
        # The writer never waits on this stream.
        finishStream(self.stream)
        return output


class NetworkRestoreKernel(_FrameRestoreKernel):
    """scunet, nafnet, dpir, gater3 and deepdeband-f, with UnifiedRestoreCuda's contract.

    nafnet turns many ordinary frames into noise. That is the network, in fp32 too: the
    kernels give what the CUDA method gives.
    """

    def _buildModel(self, base: str):
        from src.unifiedRestore import _FP32_ONLY

        if base in _FP32_ONLY and self.half:
            # As the CUDA method: fp32 frames in and out.
            logging.info(f"{self.method} runs on fp32 frames whatever --precision says")
            self.half = False
        module, className = NETWORKS[base]
        # Imported by name: the wheel holds compiled modules only, with no stubs.
        Model = getattr(importlib.import_module(f"tas_kernels.{module}"), className)
        path = resolveWeightPath(base, modelsMap(base))
        return Model(
            readStateDict(path, trusted=True), self.height, self.width, half=self.half
        )


class FilterRestoreKernel(_FrameRestoreKernel):
    """autocas, fastlinedarken and linethinner: no weights."""

    def _buildModel(self, base: str):
        className, settings = FILTERS[base]
        Model = getattr(importlib.import_module("tas_kernels.filters"), className)
        return Model(self.height, self.width, half=self.half, **settings)
