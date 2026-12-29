"""Builds restore backends.

RestoreChain runs several restore callables one after another as a single
callable.

buildRestoreProcess(self, width=None, height=None) -> callable
  Returns one backend for a single method and a RestoreChain when several
  methods are given.
"""

import logging

import torch

from src.pipeline.stages import isTemporalFix, temporalFixAloneMessage


def buildTemporalFix(method, strength, half, width, height):
    """A TemporalFix driver for ``method`` at ``strength`` (None = default)."""
    from src.extraArches.temporalfix.drivers import (
        DEFAULT_STRENGTH,
        TemporalFixCuda,
        TemporalFixIdentity,
        TemporalFixKernel,
        TemporalFixROCm,
        TemporalFixTensorRT,
        roundStrength,
    )

    strength = roundStrength(DEFAULT_STRENGTH if strength is None else strength)
    if strength == 0:
        return TemporalFixIdentity()
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{method} needs a GPU (temporalfix, temporalfix-kernel or "
            "temporalfix-tensorrt on NVIDIA, temporalfix-rocm on AMD ROCm); it has no CPU path."
        )
    if method == "temporalfix-tensorrt":
        return TemporalFixTensorRT(strength, half, width, height)
    if method == "temporalfix-rocm":
        return TemporalFixROCm(strength, half, width, height)
    if method == "temporalfix-kernel":
        from src.upscale.kernel import familyUnavailableReason

        reason = familyUnavailableReason("temporalfix")
        if reason is None:
            return TemporalFixKernel(strength, half, width, height)
        from src.infra.logAndPrint import logWarning

        logWarning(f"{method} cannot run here: {reason}. Using temporalfix instead.")
    return TemporalFixCuda(strength, half, width, height)


class RestoreChain:
    def __init__(self, restore_processes: list):
        self.restore_processes = restore_processes
        logging.info(f"Initialized restore chain with {len(restore_processes)} models")

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        for restore_process in self.restore_processes:
            frame = restore_process(frame)
        return frame


def buildRestoreProcess(self, width=None, height=None):
    """``width``/``height`` are the frame size the restore stage receives. The
    pipeline planner resolves it, because a restore placed after upscale runs at
    the upscaled size. They default to the source size."""
    width = self.width if width is None else width
    height = self.height if height is None else height
    restoreMethods = (
        self.restoreMethod
        if isinstance(self.restoreMethod, list)
        else [self.restoreMethod]
    )
    restoreProcesses = []

    temporal = [m for m in restoreMethods if isTemporalFix(m)]
    if temporal and len(restoreMethods) > 1:
        # RestoreChain hands each method one frame; temporalfix needs its
        # neighbours from the pipeline. The CLI refuses this (validator); kept
        # here for chains built elsewhere.
        raise ValueError(temporalFixAloneMessage(temporal[0], restoreMethods))

    for method in restoreMethods:
        match method:
            case (
                "temporalfix"
                | "temporalfix-rocm"
                | "temporalfix-tensorrt"
                | "temporalfix-kernel"
            ):
                strength = getattr(self, "restoreStrength", None)
                restoreProcesses.append(
                    buildTemporalFix(method, strength, self.half, width, height)
                )

            case (
                "scunet"
                | "dpir"
                | "nafnet"
                | "real-plksr"
                | "anime1080fixer"
                | "gater3"
                | "deepdeband-f"
                | "deh264_real"
                | "deh264_span"
                | "hurrdeblur"
                | "dehalo"
            ):
                from src.unifiedRestore import UnifiedRestoreCuda

                restoreProcesses.append(
                    UnifiedRestoreCuda(
                        method,
                        self.half,
                    )
                )

            case (
                "scunet-mps"
                | "dpir-mps"
                | "nafnet-mps"
                | "real-plksr-mps"
                | "anime1080fixer-mps"
                | "gater3-mps"
                | "deh264_real-mps"
                | "deh264_span-mps"
                | "hurrdeblur-mps"
                | "dehalo-mps"
            ):
                from src.unifiedRestore import UnifiedRestoreMPS

                restoreProcesses.append(
                    UnifiedRestoreMPS(
                        method,
                        self.half,
                    )
                )

            case (
                "scunet-rocm"
                | "dpir-rocm"
                | "nafnet-rocm"
                | "real-plksr-rocm"
                | "anime1080fixer-rocm"
                | "gater3-rocm"
                | "deepdeband-f-rocm"
                | "deh264_real-rocm"
                | "deh264_span-rocm"
                | "hurrdeblur-rocm"
                | "dehalo-rocm"
            ):
                from src.unifiedRestore import UnifiedRestoreROCm

                restoreProcesses.append(
                    UnifiedRestoreROCm(
                        method,
                        self.half,
                    )
                )

            case (
                "real-plksr-kernel"
                | "anime1080fixer-kernel"
                | "deh264_real-kernel"
                | "deh264_span-kernel"
                | "hurrdeblur-kernel"
                | "dehalo-kernel"
            ):
                from src.upscale.kernel import KERNEL_SUFFIX, kernelUnavailableReason

                reason = kernelUnavailableReason()
                if reason is not None:
                    # The same weights run on the CUDA method, so use that instead.
                    from src.infra.logAndPrint import logWarning
                    from src.unifiedRestore import UnifiedRestoreCuda

                    baseMethod = method.removesuffix(KERNEL_SUFFIX)
                    logWarning(
                        f"{method} cannot run here: {reason}. "
                        f"Using {baseMethod} instead."
                    )
                    restoreProcesses.append(UnifiedRestoreCuda(baseMethod, self.half))
                else:
                    from src.unifiedRestore import UnifiedRestoreKernel

                    restoreProcesses.append(
                        UnifiedRestoreKernel(method, self.half, width, height)
                    )

            case (
                "scunet-kernel"
                | "nafnet-kernel"
                | "dpir-kernel"
                | "gater3-kernel"
                | "deepdeband-f-kernel"
                | "autocas-kernel"
                | "fastlinedarken-kernel"
                | "linethinner-lite-kernel"
                | "linethinner-medium-kernel"
                | "linethinner-heavy-kernel"
            ):
                from src.kernelRestore import buildKernelRestore

                restoreProcesses.append(
                    buildKernelRestore(method, self.half, width, height)
                )

            case (
                "anime1080fixer-tensorrt"
                | "scunet-tensorrt"
                | "deh264_real-tensorrt"
                | "deh264_span-tensorrt"
                | "hurrdeblur-tensorrt"
                | "dehalo-tensorrt"
            ):
                from src.unifiedRestore import UnifiedRestoreTensorRT

                restoreProcesses.append(
                    UnifiedRestoreTensorRT(
                        method,
                        self.half,
                        width,
                        height,
                        self.forceStatic,
                    )
                )

            # OpenVINO is a provider branch inside UnifiedRestoreDirectML, not a
            # separate class. These used to sit in the CUDA arm above, where
            # UnifiedRestoreCuda fed the "-openvino" name straight to modelsMap
            # and died with "Model scunet-openvino not found" (dehalo-openvino
            # was worse: it resolved, then ran the CUDA path on the non-NVIDIA
            # box the user picked OpenVINO for).
            case (
                "anime1080fixer-directml"
                | "gater3-directml"
                | "scunet-directml"
                | "deh264_real-directml"
                | "deh264_span-directml"
                | "hurrdeblur-directml"
                | "dehalo-directml"
                | "anime1080fixer-openvino"
                | "gater3-openvino"
                | "scunet-openvino"
                | "deh264_real-openvino"
                | "deh264_span-openvino"
                | "hurrdeblur-openvino"
                | "dehalo-openvino"
            ):
                from src.unifiedRestore import UnifiedRestoreDirectML

                restoreProcesses.append(
                    UnifiedRestoreDirectML(
                        method,
                        self.half,
                        width,
                        height,
                    )
                )

            case "fastlinedarken":
                from src.extraArches.fastlinedarken import FastLineDarkenWithStreams

                restoreProcesses.append(
                    FastLineDarkenWithStreams(
                        self.half,
                    )
                )

            case "fastlinedarken-rocm":
                from src.extraArches.fastlinedarken import FastLineDarkenROCm

                restoreProcesses.append(
                    FastLineDarkenROCm(
                        self.half,
                    )
                )

            case "fastlinedarken-tensorrt":
                from src.extraArches.fastlinedarken import FastLineDarkenTRT

                restoreProcesses.append(
                    FastLineDarkenTRT(
                        self.half,
                        height,
                        width,
                    )
                )

            case "autocas":
                from src.unifiedRestore import AutoCAS

                restoreProcesses.append(
                    AutoCAS(
                        self.half,
                    )
                )

            case (
                "linethinner-lite"
                | "linethinner-medium"
                | "linethinner-heavy"
                | "linethinner-lite-cuda"
                | "linethinner-medium-cuda"
                | "linethinner-heavy-cuda"
            ):
                from src.extraArches.linethinner import LineThin

                device = "cuda" if "cuda" in method else "cpu"
                variant = method.replace("-cuda", "").replace("linethinner-", "")

                restoreProcesses.append(
                    LineThin(
                        variant=variant,
                        half=self.half,
                        device=device,
                    )
                )

            case (
                "linethinner-lite-rocm"
                | "linethinner-medium-rocm"
                | "linethinner-heavy-rocm"
            ):
                from src.extraArches.linethinner import LineThin

                variant = method.replace("-rocm", "").replace("linethinner-", "")

                restoreProcesses.append(
                    LineThin(
                        variant=variant,
                        half=self.half,
                        device="cuda",
                    )
                )

            case (
                "maxine-denoise_low"
                | "maxine-denoise_medium"
                | "maxine-denoise_high"
                | "maxine-denoise_ultra"
                | "maxine-deblur_low"
                | "maxine-deblur_medium"
                | "maxine-deblur_high"
                | "maxine-deblur_ultra"
            ):
                from src.unifiedRestore import MaxineRestore

                restoreProcesses.append(
                    MaxineRestore(
                        method,
                        self.half,
                        width,
                        height,
                    )
                )

    if len(restoreProcesses) == 1:
        return restoreProcesses[0]
    return RestoreChain(restoreProcesses)
