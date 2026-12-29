"""Builds upscale backends.

buildUpscaleProcess(self, width=None, height=None) -> callable
  Constructs and returns the backend matching ``self.upscaleMethod``.
  ``width``/``height`` are the frame size the backend receives (the pipeline
  planner resolves it); they default to the source size.
  Returns ``None`` when ``self.upscale`` is false, so callers check before
  calling it.
"""

import logging


def _checkUpscaleFactor(method, factor, customModel):
    """Refuse a factor the method's model cannot produce, before it is built.

    The planner sizes every later stage and the writer at ``factor``, but a
    fixed-2x model built with ``upscaleFactor=4`` still emits 2x: DirectML and
    OpenVINO failed on the first frame, TensorRT bound a 4x buffer to a 2x
    engine output, and the CUDA path's 2x frames were stretched bicubic by the
    writer or crashed the next stage. The CLI refuses this first
    (validator._finalizeChain); this is the backstop for other entrypoints.
    """
    from src.model.registry import upscaleFactorRefusal

    problem = upscaleFactorRefusal(method, factor, customModel)
    if problem is not None:
        raise ValueError(problem)


def _batchKeywords(self):
    """``batch=N`` for a backend that runs N frames per forward, else nothing.

    Only the CUDA (``UniversalPytorch``), TensorRT (``UniversalTensorRT``,
    ``ArtCNNTensorRT``) and ``-kernel`` (``UniversalKernel``) arms pass it. At
    batch 1 the backend is built exactly as before, with no new keyword. The CLI
    has already resolved the batch to 1 for every method that cannot batch
    (``src/pipeline/stages.py:upscaleBatchRefusal``).
    """
    batch = int(getattr(self, "upscaleBatch", 1) or 1)
    if batch <= 1:
        return {}
    # The CLI already refused it; this covers an entrypoint that skipped it.
    from src.pipeline.stages import upscaleBatchRefusal

    if upscaleBatchRefusal(self.upscaleMethod, self.customModel) is not None:
        return {}
    return {"batch": batch}


def _familyUnavailable(self) -> str | None:
    """Why a ``-kernel`` method of ``src/upscale/kernelFamilies.py`` cannot run here."""
    from src.upscale.kernel import familyUnavailableReason
    from src.upscale.kernelFamilies import familyModule

    return familyUnavailableReason(familyModule(self.upscaleMethod))


def _warnFamilyFallback(self, reason, instead) -> None:
    from src.infra.logAndPrint import logWarning

    logWarning(
        f"{self.upscaleMethod} cannot run here: {reason}. Using {instead} instead."
    )


def _tensorRTUsable() -> bool:
    """Whether a TensorRT engine can be built here (an NVIDIA GPU and the package)."""
    import torch

    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    try:
        import src.utils.tensorrt_import  # noqa: F401
    except Exception as error:  # a broken install raises more than ImportError
        logging.info(f"TensorRT cannot be loaded: {error}")
        return False
    return True


def buildUpscaleProcess(self, width=None, height=None):
    _checkUpscaleFactor(self.upscaleMethod, self.upscaleFactor, self.customModel)

    from src.upscale.pytorch import UniversalPytorch

    width = self.width if width is None else width
    height = self.height if height is None else height
    logging.info(
        f"Upscaling to {width * self.upscaleFactor}x{height * self.upscaleFactor}"
    )

    match self.upscaleMethod:
        case (
            "shufflecugan"
            | "cyte"
            | "span"
            | "open-proteus"
            | "aniscale2"
            | "rtmosr"
            | "saryn"
            | "fallin_soft"
            | "fallin_strong"
            | "gauss"
            | "figsr"
            | "smosr"
        ):
            return UniversalPytorch(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                self.compileMode,
                **_batchKeywords(self),
            )

        case (
            "span-directml"
            | "open-proteus-directml"
            | "aniscale2-directml"
            | "shufflecugan-directml"
            | "cyte-directml"
            | "adore-directml"
            | "rtmosr-directml"
            | "saryn-directml"
            | "fallin_soft-directml"
            | "fallin_strong-directml"
            | "span-openvino"
            | "open-proteus-openvino"
            | "aniscale2-openvino"
            | "shufflecugan-openvino"
            | "cyte-openvino"
            | "adore-openvino"
            | "rtmosr-openvino"
            | "saryn-openvino"
            | "fallin_soft-openvino"
            | "fallin_strong-openvino"
            | "gauss-openvino"
            | "gauss-directml"
            | "smosr-directml"
            | "smosr-openvino"
        ):
            from src.upscale.directml import UniversalDirectML

            return UniversalDirectML(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
            )

        case (
            "shufflecugan-mps"
            | "cyte-mps"
            | "span-mps"
            | "open-proteus-mps"
            | "aniscale2-mps"
            | "rtmosr-mps"
            | "saryn-mps"
            | "fallin_soft-mps"
            | "fallin_strong-mps"
            | "gauss-mps"
            | "figsr-mps"
            | "smosr-mps"
        ):
            from src.upscale.pytorch import UniversalPytorchMPS

            return UniversalPytorchMPS(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                self.compileMode,
            )

        case (
            "shufflecugan-rocm"
            | "cyte-rocm"
            | "span-rocm"
            | "open-proteus-rocm"
            | "aniscale2-rocm"
            | "rtmosr-rocm"
            | "saryn-rocm"
            | "fallin_soft-rocm"
            | "fallin_strong-rocm"
            | "gauss-rocm"
            | "figsr-rocm"
            | "smosr-rocm"
        ):
            from src.upscale.pytorch import UniversalPytorchROCm

            return UniversalPytorchROCm(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                self.compileMode,
            )

        case "animesr-rocm":
            from src.upscale.misc import AnimeSRROCm

            return AnimeSRROCm(
                2,
                self.half,
                width,
                height,
                self.compileMode,
            )

        case "animesr-openvino" | "animesr-directml":
            from src.upscale.directml import AnimeSRDirectML

            return AnimeSRDirectML(
                self.upscaleMethod,
                self.half,
                width,
                height,
            )

        case (
            "shufflecugan-kernel"
            | "cyte-kernel"
            | "span-kernel"
            | "open-proteus-kernel"
            | "aniscale2-kernel"
            | "fallin_soft-kernel"
            | "fallin_strong-kernel"
            | "adore-kernel"
        ):
            from src.upscale.kernel import (
                KERNEL_SUFFIX,
                UniversalKernel,
                kernelUnavailableReason,
            )

            reason = kernelUnavailableReason()
            if reason is not None:
                # The same weights run on the CUDA method, so use that instead
                # (adore has none, see below).
                from src.infra.logAndPrint import logWarning

                baseMethod = self.upscaleMethod.removesuffix(KERNEL_SUFFIX)
                if baseMethod == "adore":
                    # No CUDA method to fall back to. A custom file runs on
                    # shufflecugan's loader, adore itself on its DirectML build.
                    baseMethod = (
                        "shufflecugan" if self.customModel else "adore-directml"
                    )
                logWarning(
                    f"{self.upscaleMethod} cannot run here: {reason}. "
                    f"Using {baseMethod} instead."
                )
                if baseMethod == "adore-directml":
                    from src.upscale.directml import UniversalDirectML

                    return UniversalDirectML(
                        baseMethod,
                        self.upscaleFactor,
                        self.half,
                        width,
                        height,
                        None,
                    )
                # The CLI let the -kernel method keep its batch under any
                # --compile_mode; the CUDA method batches only uncompiled.
                return UniversalPytorch(
                    baseMethod,
                    self.upscaleFactor,
                    self.half,
                    width,
                    height,
                    self.customModel,
                    self.compileMode,
                    **(_batchKeywords(self) if self.compileMode == "default" else {}),
                )

            return UniversalKernel(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                **_batchKeywords(self),
            )

        case (
            "rtmosr-kernel"
            | "saryn-kernel"
            | "gauss-kernel"
            | "figsr-kernel"
            | "smosr-kernel"
        ):
            baseMethod = self.upscaleMethod.removesuffix("-kernel")
            reason = _familyUnavailable(self)
            if reason is not None:
                _warnFamilyFallback(self, reason, baseMethod)
                # As above: the CUDA method batches only uncompiled.
                return UniversalPytorch(
                    baseMethod,
                    self.upscaleFactor,
                    self.half,
                    width,
                    height,
                    self.customModel,
                    self.compileMode,
                    **(_batchKeywords(self) if self.compileMode == "default" else {}),
                )
            from src.upscale.kernel import UniversalKernel

            return UniversalKernel(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                **_batchKeywords(self),
            )

        case (
            "artcnn_c4f16-kernel"
            | "artcnn_c4f16_dn-kernel"
            | "artcnn_c4f16_ds-kernel"
            | "artcnn_c4f32-kernel"
            | "artcnn_c4f32_dn-kernel"
            | "artcnn_c4f32_ds-kernel"
            | "artcnn_r8f64-kernel"
            | "artcnn_r16f96-kernel"
        ):
            reason = _familyUnavailable(self)
            if reason is None:
                from src.upscale.kernel import UniversalKernel

                return UniversalKernel(
                    self.upscaleMethod,
                    self.upscaleFactor,
                    self.half,
                    width,
                    height,
                    self.customModel,
                    **_batchKeywords(self),
                )

            # No CUDA method runs ArtCNN: TensorRT is the next best on NVIDIA.
            baseMethod = self.upscaleMethod.removesuffix("-kernel")
            if _tensorRTUsable():
                from src.upscale.artcnn import ArtCNNTensorRT

                _warnFamilyFallback(self, reason, f"{baseMethod}-tensorrt")
                return ArtCNNTensorRT(
                    f"{baseMethod}-tensorrt",
                    self.upscaleFactor,
                    self.half,
                    width,
                    height,
                    self.customModel,
                    self.forceStatic,
                    **_batchKeywords(self),
                )
            from src.upscale.artcnn import ArtCNNDirectML

            _warnFamilyFallback(self, reason, f"{baseMethod}-directml")
            return ArtCNNDirectML(
                f"{baseMethod}-directml",
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
            )

        case "animesr-kernel":
            reason = _familyUnavailable(self)
            if reason is not None:
                _warnFamilyFallback(self, reason, "animesr")
                from src.upscale.misc import AnimeSR

                return AnimeSR(2, self.half, width, height, self.compileMode)
            from src.upscale.kernelFamilies import AnimeSRKernel

            return AnimeSRKernel(2, self.half, width, height)

        case "smovsr-kernel":
            reason = _familyUnavailable(self)
            if reason is not None:
                _warnFamilyFallback(self, reason, "smovsr")
                from src.upscale.smovsr import SMoVSRCuda

                return SMoVSRCuda(self.half, width, height)
            from src.upscale.kernelFamilies import SMoVSRKernel

            return SMoVSRKernel(self.half, width, height)

        case "shufflecugan-ncnn" | "span-ncnn":
            from src.upscale.ncnn import UniversalNCNN

            return UniversalNCNN(
                self.upscaleMethod,
                self.upscaleFactor,
            )

        case (
            "shufflecugan-tensorrt"
            | "cyte-tensorrt"
            | "adore-tensorrt"
            | "span-tensorrt"
            | "open-proteus-tensorrt"
            | "aniscale2-tensorrt"
            | "rtmosr-tensorrt"
            | "saryn-tensorrt"
            | "fallin_soft-tensorrt"
            | "fallin_strong-tensorrt"
            | "gauss-tensorrt"
            | "smosr-tensorrt"
        ):
            from src.upscale.tensorrt import UniversalTensorRT

            return UniversalTensorRT(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                self.forceStatic,
                **_batchKeywords(self),
            )

        case "animesr":
            from src.upscale.misc import AnimeSR

            return AnimeSR(
                2,
                self.half,
                width,
                height,
                self.compileMode,
            )

        case "smovsr":
            from src.upscale.smovsr import SMoVSRCuda

            return SMoVSRCuda(self.half, width, height)

        case "smovsr-rocm":
            from src.upscale.smovsr import SMoVSRROCm

            return SMoVSRROCm(self.half, width, height)

        case "smovsr-mps":
            from src.upscale.smovsr import SMoVSRMPS

            return SMoVSRMPS(self.half, width, height)

        case "smovsr-tensorrt":
            from src.upscale.smovsr import SMoVSRTensorRT

            return SMoVSRTensorRT(self.half, width, height)

        case "smovsr-directml" | "smovsr-openvino":
            from src.upscale.smovsr import SMoVSRDirectML

            return SMoVSRDirectML(self.upscaleMethod, self.half, width, height)

        case "animesr-tensorrt":
            from src.upscale.tensorrt import AnimeSRTensorRT

            return AnimeSRTensorRT(
                2,
                self.half,
                width,
                height,
            )

        case (
            "artcnn_c4f16-tensorrt"
            | "artcnn_c4f16_dn-tensorrt"
            | "artcnn_c4f16_ds-tensorrt"
            | "artcnn_c4f32-tensorrt"
            | "artcnn_c4f32_dn-tensorrt"
            | "artcnn_c4f32_ds-tensorrt"
            | "artcnn_r8f64-tensorrt"
            | "artcnn_r16f96-tensorrt"
        ):
            from src.upscale.artcnn import ArtCNNTensorRT

            return ArtCNNTensorRT(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                self.forceStatic,
                **_batchKeywords(self),
            )

        case (
            "artcnn_c4f16-directml"
            | "artcnn_c4f16_dn-directml"
            | "artcnn_c4f16_ds-directml"
            | "artcnn_c4f32-directml"
            | "artcnn_c4f32_dn-directml"
            | "artcnn_c4f32_ds-directml"
            | "artcnn_r8f64-directml"
            | "artcnn_r16f96-directml"
            | "artcnn_c4f16-openvino"
            | "artcnn_c4f16_dn-openvino"
            | "artcnn_c4f16_ds-openvino"
            | "artcnn_c4f32-openvino"
            | "artcnn_c4f32_dn-openvino"
            | "artcnn_c4f32_ds-openvino"
            | "artcnn_r8f64-openvino"
            | "artcnn_r16f96-openvino"
        ):
            from src.upscale.artcnn import ArtCNNDirectML

            return ArtCNNDirectML(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
            )

        case (
            "maxine-bicubic"
            | "maxine-low"
            | "maxine-medium"
            | "maxine-high"
            | "maxine-ultra"
            | "maxine-highbitrate_low"
            | "maxine-highbitrate_medium"
            | "maxine-highbitrate_high"
            | "maxine-highbitrate_ultra"
        ):
            from src.upscale.misc import NvidiaVSR

            return NvidiaVSR(
                self.upscaleMethod,
                self.upscaleFactor,
                self.half,
                width,
                height,
                self.customModel,
                self.compileMode,
            )

        case _:
            # Without this the match falls through and the caller stores None as
            # upscaleProcess, which only surfaces as "NoneType is not callable"
            # mid-run. Reached when a method is registered/selected (including by
            # applyBackendFallbacks) but has no backend class wired up.
            raise ValueError(
                f"No upscale backend is wired up for method '{self.upscaleMethod}'."
            )
