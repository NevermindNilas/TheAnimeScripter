"""Static model tables only: importing this never touches the network or runtime start-up code."""

import importlib.util
import os
import sys

from src.infra.logAndPrint import logAndPrint

# src/model/registry.py -> the directory that holds `src`
weightsBaseDir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
weightsDir = os.path.join(weightsBaseDir, "weights")

TASURL = "https://github.com/NevermindNilas/TAS-Models-Host/releases/download/main/"

# Weights that are not on TASURL: filename -> (URL, sha256).
EXTERNAL_WEIGHTS = {
    "rife-4.25-lite.gguf": (
        "https://github.com/playeriv65/rife.cpp/releases/download/models-20261222/rife-4.25-lite.gguf",
        "6c7e59accf8596cface2915f3f1f2e278f10f28d039a5d97411975c9bf734c58",
    ),
}


def modelsList() -> list[str]:
    return [
        "animesr",
        "animesr-directml",
        "animesr-tensorrt",
        "fallin_soft",
        "fallin_soft-tensorrt",
        "fallin_soft-directml",
        "fallin_strong",
        "fallin_strong-tensorrt",
        "fallin_strong-directml",
        "aniscale2",
        "aniscale2-directml",
        "aniscale2-tensorrt",
        "open-proteus",
        "rtmosr",
        "rtmosr-directml",
        "rtmosr-tensorrt",
        "saryn",
        "saryn-directml",
        "saryn-tensorrt",
        "gauss",
        "gauss-directml",
        "gauss-tensorrt",
        "figsr",
        "smosr",
        "smosr-tensorrt",
        "smosr-directml",
        "smosr-openvino",
        "smovsr",
        "smovsr-tensorrt",
        "smovsr-directml",
        "artcnn_c4f16-tensorrt",
        "artcnn_c4f16-directml",
        "artcnn_c4f16-openvino",
        "artcnn_c4f16_dn-tensorrt",
        "artcnn_c4f16_dn-directml",
        "artcnn_c4f16_dn-openvino",
        "artcnn_c4f16_ds-tensorrt",
        "artcnn_c4f16_ds-directml",
        "artcnn_c4f16_ds-openvino",
        "artcnn_c4f32-tensorrt",
        "artcnn_c4f32-directml",
        "artcnn_c4f32-openvino",
        "artcnn_c4f32_dn-tensorrt",
        "artcnn_c4f32_dn-directml",
        "artcnn_c4f32_dn-openvino",
        "artcnn_c4f32_ds-tensorrt",
        "artcnn_c4f32_ds-directml",
        "artcnn_c4f32_ds-openvino",
        "artcnn_r8f64-tensorrt",
        "artcnn_r8f64-directml",
        "artcnn_r8f64-openvino",
        "artcnn_r16f96-tensorrt",
        "artcnn_r16f96-directml",
        "artcnn_r16f96-openvino",
        "cyte",
        "cyte-tensorrt",
        "cyte-directml",
        "cyte-openvino",
        "cyte-mps",
        "span",
        "shufflecugan",
        "adore-tensorrt",
        "adore-directml",
        "adore-openvino",
        "segment",
        "segment-tensorrt",
        "segment-directml",
        "birefnet",
        "scunet",
        "scunet-tensorrt",
        "scunet-directml",
        "gater3",
        "gater3-directml",
        "deepdeband-f",
        "dpir",
        "real-plksr",
        "nafnet",
        "anime1080fixer",
        "anime1080fixer-tensorrt",
        "anime1080fixer-directml",
        "hurrdeblur",
        "hurrdeblur-tensorrt",
        "hurrdeblur-directml",
        "dehalo",
        "dehalo-tensorrt",
        "dehalo-directml",
        "dehalo-openvino",
        # TemporalFix's four strength checkpoints; --restore temporalfix
        # blends the two around its strength= (src/extraArches/temporalfix).
        "temporalfix_s0",
        "temporalfix_s1",
        "temporalfix_s2",
        "temporalfix_s3",
        "rife",
        "rife4.6",
        "rife4.15-lite",
        "rife4.16-lite",
        "rife4.17",
        "rife4.18",
        "rife4.20",
        "rife4.21",
        "rife4.22",
        "rife4.22-lite",
        "rife4.25",
        "rife4.25-lite",
        "rife4.25-heavy",
        "rife4.26",
        "rife4.26-heavy",
        "rife4.26-ultra",
        "rife_elexor",
        "distildrba",
        "distildrba-lite",
        "rife4.6-tensorrt",
        "rife4.17-tensorrt",
        "rife4.18-tensorrt",
        "rife4.20-tensorrt",
        "rife4.21-tensorrt",
        "rife4.22-tensorrt",
        "rife4.22-lite-tensorrt",
        "rife4.25-tensorrt",
        "rife4.25-lite-tensorrt",
        "rife4.25-heavy-tensorrt",
        "rife4.26-tensorrt",
        "rife4.26-heavy-tensorrt",
        "rife4.26-ultra-tensorrt",
        "rife_elexor-tensorrt",
        "rife4.6-ncnn",
        "rife4.15-lite-ncnn",
        "rife4.16-lite-ncnn",
        "rife4.17-ncnn",
        "rife4.18-ncnn",
        "rife4.20-ncnn",
        "rife4.21-ncnn",
        "rife4.22-ncnn",
        "rife4.22-lite-ncnn",
        "rife4.25-lite-vulkan",
        "open-proteus-directml",
        "span-directml",
        "open-proteus-tensorrt",
        "shufflecugan-tensorrt",
        "span-tensorrt",
        "span-ncnn",
        "shufflecugan-ncnn",
        "shufflecugan-directml",
        "shufflecugan-openvino",
        "shufflecugan-mps",
        "span-mps",
        "open-proteus-mps",
        "aniscale2-mps",
        "rtmosr-mps",
        "saryn-mps",
        "fallin_soft-mps",
        "fallin_strong-mps",
        "gauss-mps",
        "figsr-mps",
        "smosr-mps",
        "smovsr-mps",
        # No "animesr-mps": AnimeSR has CUDA/TensorRT/DirectML classes only.
        # Listing it made applyBackendFallbacks rewrite "animesr" to it on macOS,
        # and the upscale factory then matched nothing and returned None.
        "rife-mps",
        "rife4.6-mps",
        "rife4.15-lite-mps",
        "rife4.16-lite-mps",
        "rife4.17-mps",
        "rife4.18-mps",
        "rife4.20-mps",
        "rife4.21-mps",
        "rife4.22-mps",
        "rife4.22-lite-mps",
        "rife4.25-mps",
        "rife4.25-lite-mps",
        "rife4.25-heavy-mps",
        "rife4.26-mps",
        "rife4.26-heavy-mps",
        "rife4.26-ultra-mps",
        "rife_elexor-mps",
        "scunet-mps",
        "nafnet-mps",
        "dpir-mps",
        "real-plksr-mps",
        "anime1080fixer-mps",
        "gater3-mps",
        "deh264_real-mps",
        "deh264_span-mps",
        "hurrdeblur-mps",
        "dehalo-mps",
        # The -kernel methods (tas-kernels' CUDA kernels) read the CUDA .pth
        # weights; the backend strips the suffix before modelsMap, so they need
        # no modelsMap arm either.
        "shufflecugan-kernel",
        "cyte-kernel",
        "span-kernel",
        "open-proteus-kernel",
        "aniscale2-kernel",
        "fallin_soft-kernel",
        "adore-kernel",
        "fallin_strong-kernel",
        "real-plksr-kernel",
        "anime1080fixer-kernel",
        "deh264_real-kernel",
        "deh264_span-kernel",
        "hurrdeblur-kernel",
        "dehalo-kernel",
        # tas-kernels 0.9.0. The weightless filters (autocas, fastlinedarken, linethinner)
        # and temporalfix (temporalfix_s0..s3) have no entry of their own.
        "rtmosr-kernel",
        "saryn-kernel",
        "gauss-kernel",
        "figsr-kernel",
        "smosr-kernel",
        "smovsr-kernel",
        "animesr-kernel",
        "scunet-kernel",
        "nafnet-kernel",
        "dpir-kernel",
        "gater3-kernel",
        "deepdeband-f-kernel",
        # Interpolation -kernel methods: RIFE reads the CUDA .pth, DistilDRBA its .pkl.
        "rife4.6-kernel",
        "rife4.15-lite-kernel",
        "rife4.16-lite-kernel",
        "rife4.17-kernel",
        "rife4.18-kernel",
        "rife4.20-kernel",
        "rife4.21-kernel",
        "rife4.22-kernel",
        "rife4.22-lite-kernel",
        "rife4.25-kernel",
        "rife4.25-lite-kernel",
        "rife4.25-heavy-kernel",
        "rife4.26-kernel",
        "rife4.26_int8-kernel",  # rife4.26's weights, fine blocks in int8
        "rife4.26-heavy-kernel",
        "rife4.26-ultra-kernel",
        "rife_elexor-kernel",
        "distildrba-kernel",
        "distildrba-lite-kernel",
        # GMFSS Fortuna union: kernel-only, TAS has no PyTorch method for it.
        # gmfss_int8 is the same weights with an int8 fusion network.
        "gmfss-kernel",
        "gmfss_int8-kernel",
        # GMFSS with NeuFlow v2 as its optical flow: one file (NeuFlow and the fusion network
        # trained for it) plus gmfss's zip.
        "neuflow-kernel",
        "neuflow_int8-kernel",
        # The same weights, four flips of a pair averaged, with RIFE 4.26 heavy's frame.
        "neuflow-ultra-kernel",
        "neuflow-ultra_int8-kernel",
        # Depth -kernel methods: Limbo reads the CUDA method's .safetensors.
        "limbo-kernel",
        "limbo_v2-kernel",
        "limbo_v3-kernel",
        "video_limbo-kernel",
        "video_limbo_v2-kernel",
        "video_limbo_v3-kernel",
        "small_v2-kernel",
        "small_v3-kernel",
        "base_v3-kernel",
        "large_v3-kernel",
        "moge3-kernel",
        "video_small_v2-kernel",
        "video_small_v3-kernel",
        "video_base_v3-kernel",
        "birefnet-kernel",
        # ROCm (-rocm) mirrors the CUDA .pth weights; the runtime strips the
        # suffix before modelsMap like it does for -mps, so no modelsMap arm
        # is needed. TensorRT/Maxine/NVENC have no ROCm counterpart (NVIDIA-only).
        "shufflecugan-rocm",
        "cyte-rocm",
        "span-rocm",
        "open-proteus-rocm",
        "aniscale2-rocm",
        "rtmosr-rocm",
        "saryn-rocm",
        "fallin_soft-rocm",
        "fallin_strong-rocm",
        "gauss-rocm",
        "figsr-rocm",
        "smosr-rocm",
        "smovsr-rocm",
        "animesr-rocm",
        "rife-rocm",
        "rife4.6-rocm",
        "rife4.15-lite-rocm",
        "rife4.16-lite-rocm",
        "rife4.17-rocm",
        "rife4.18-rocm",
        "rife4.20-rocm",
        "rife4.21-rocm",
        "rife4.22-rocm",
        "rife4.22-lite-rocm",
        "rife4.25-rocm",
        "rife4.25-lite-rocm",
        "rife4.25-heavy-rocm",
        "rife4.26-ultra-rocm",
        "rife_elexor-rocm",
        "scunet-rocm",
        "nafnet-rocm",
        "dpir-rocm",
        "real-plksr-rocm",
        "anime1080fixer-rocm",
        "gater3-rocm",
        "deepdeband-f-rocm",
        "deh264_real-rocm",
        "deh264_span-rocm",
        "hurrdeblur-rocm",
        "dehalo-rocm",
        "small_v2",
        "small_v2-mps",
        "small_v2-directml",
        "small_v2-tensorrt",
        "maxxvit-tensorrt",
        "maxxvit-directml",
        "transnetv2",
        "omnishotcut",
        "flownets",
        "dedupnet",
        "dut",
        "video_small_v2-tensorrt",
        "video_small_v2",
        "video_small_v3",
        "video_base_v3",
        "video_limbo",
        "video_limbo_v2",
        "video_limbo_v3",
        "video_limbo-tensorrt",
        "video_limbo_v2-tensorrt",
        "video_limbo_v3-tensorrt",
        "yolov9_small_mit",
        "yolov9_medium_mit",
        "yolov9_large_mit",
        "yolov9_small-tensorrt",
        "yolov9_medium-tensorrt",
        "yolov9_large-tensorrt",
        "small_v3",
        "base_v3",
        "large_v3",
        "small_v3-mps",
        "base_v3-mps",
        "large_v3-mps",
        "limbo",
        "limbo-mps",
        "limbo-tensorrt",
        "limbo_v2",
        "limbo_v2-mps",
        "limbo_v2-tensorrt",
        "limbo_v3",
        "limbo_v3-mps",
        "limbo_v3-tensorrt",
        "small_v2-rocm",
        "video_small_v2-rocm",
        "video_small_v3-rocm",
        "video_base_v3-rocm",
        "video_limbo-rocm",
        "video_limbo_v2-rocm",
        "video_limbo_v3-rocm",
        "small_v3-rocm",
        "base_v3-rocm",
        "large_v3-rocm",
        "limbo-rocm",
        "limbo_v2-rocm",
        "limbo_v3-rocm",
        "moge3",
        "moge3-mps",
    ]


def supportedUpscaleFactors(method: str) -> tuple[int, ...]:
    """The ``--upscale_factor`` values a bundled upscale method can produce.

    Every bundled upscale method produces exactly 2x on every backend suffix:
    its weights, ONNX exports, NCNN zips and TensorRT engines are 2x networks,
    except AnimeSR, a native 4x network that TAS runs at 2x (its drivers are
    built at 2 and shrink the output). Only NVIDIA Maxine VSR takes the scale
    as a parameter. A custom model is not covered here; its scale is the
    file's own.
    """
    if method.startswith("maxine-"):
        return (2, 3, 4)
    return (2,)


def upscaleFactorRefusal(method: str, factor, customModel=None) -> str | None:
    """Why ``method`` cannot upscale ``factor``x, or None when it can.

    The remedy names the factor on the stage itself (``--upscale span 2x``), so it
    holds however the 4x reached the stage: typed on it, a long flag before every
    stage, or inherited from an earlier 4x stage. Only an ``--upscale_factor``
    bound to the stage would still override it, so the message says to drop it.
    """
    if customModel:
        return None
    factor = int(factor)
    supported = supportedUpscaleFactors(method)
    if factor in supported:
        return None
    shown = "/".join(f"{value}x" for value in supported)
    message = (
        f"{method} is a {shown} upscale model and cannot upscale {factor}x. "
        f"Give the stage 2x (--upscale {method} 2x, dropping any "
        f"--upscale_factor {factor} that follows it)"
    )
    if factor == 4:
        message += f"; for 4x, type it twice: --upscale {method} 2x --upscale"
    else:
        message += f"; only the maxine-* methods or a custom model take {factor}x"
    return message + "."


NCNN_UPSCALE_PACKAGE = "ncnn"

# Same-model siblings worth suggesting in place of -ncnn, per platform.
_NCNN_UPSCALE_ALTERNATIVES = {
    "win32": ("", "-tensorrt", "-directml"),
    "cygwin": ("", "-tensorrt", "-directml"),
    "darwin": ("-mps",),
}
_NCNN_UPSCALE_ALTERNATIVES_DEFAULT = ("", "-tensorrt", "-rocm")


def ncnnUpscaleRefusal(method: str) -> str | None:
    """Why the NCNN upscale ``method`` cannot run here, or None when it can.

    Every requirements profile installs the package, so it is missing only from
    an install made before it was added.
    """
    if not method.endswith("-ncnn"):
        return None
    if importlib.util.find_spec(NCNN_UPSCALE_PACKAGE) is not None:
        return None
    base = method.removesuffix("-ncnn")
    known = set(modelsList())
    suffixes = _NCNN_UPSCALE_ALTERNATIVES.get(
        sys.platform, _NCNN_UPSCALE_ALTERNATIVES_DEFAULT
    )
    alternatives = [base + s for s in suffixes if base + s in known]
    return (
        f"{method} needs the Python package '{NCNN_UPSCALE_PACKAGE}', which is not "
        "installed; run TAS with --download_requirements to add it. "
        f"Use {' or '.join(alternatives)} instead."
    )


def modelsMap(
    model: str = "shufflecugan",
    upscaleFactor: int = 2,
    modelType="pth",
    half: bool = True,
    ensemble: bool = False,
) -> str:
    """
    Maps the model to the corresponding filename.

    Args:
        model: The model to map.
        upscaleFactor: The upscale factor.
        modelType: The model type.
        half: Whether to use half precision or not.
    """

    match model:
        case "cyte" | "cyte-tensorrt" | "cyte-directml" | "cyte-openvino":
            if upscaleFactor != 2:
                raise ValueError("Cyte supports only 2x upscaling")
            if modelType == "pth":
                return "2x-Cyte-V1-SuperUltraCompact.pth"
            precision = "fp16" if half else "fp32"
            return f"Cyte-V1_2x_{precision}_op17_slim.onnx"

        case "flownets":
            return "flownets.pth"

        case "dedupnet":
            return "dedupnet_v2.pth"

        # DUT stabilization is four small nets; "dut" (the CLI method) aliases
        # the keypoint detector so registry drift checks resolve, and the
        # driver downloads each component by its own name.
        case "dut" | "dut_rfdet":
            return "dut_rfdet.pth"
        case "dut_pwcnet":
            return "dut_pwcnet.pth"
        case "dut_motionpro":
            return "dut_motionpro.pth"
        case "dut_smoother":
            return "dut_smoother.pth"

        case "aniscale2" | "aniscale2-directml" | "aniscale2-tensorrt":
            if modelType == "pth":
                return "2x_AniScale2S_Compact_i8_60K.pth"
            else:
                if half:
                    return "2x_AniScale2S_Compact_i8_60K-fp16.onnx"
                else:
                    return "2x_AniScale2S_Compact_i8_60K-fp32.onnx"

        case "open-proteus" | "open-proteus-directml" | "open-proteus-tensorrt":
            if modelType == "pth":
                return "2x_OpenProteus_Compact_i2_70K.pth"
            else:
                if half:
                    return "2x_OpenProteus_Compact_i2_70K-fp16.onnx"
                else:
                    return "2x_OpenProteus_Compact_i2_70K-fp32.onnx"

        case "rtmosr" | "rtmosr-directml" | "rtmosr-tensorrt":
            if modelType == "pth":
                # The hosted 2x_umzi_anime_rtmosr.pth (and _net.pth) is a
                # different, broken checkpoint (checkerboard, lifted blacks).
                # The PyTorch backends read the v2 weights the ONNX backends run.
                return "2x_umzi_anime_rtmosr_fp32_op18.onnx"
            else:
                if half:
                    return "2x_umzi_anime_rtmosr_fp16_op18.onnx"
                else:
                    return "2x_umzi_anime_rtmosr_fp32_op18.onnx"

        case "saryn" | "saryn-directml" | "saryn-tensorrt":
            if modelType == "pth":
                return "Saryn-V1-Lite.pth"
            else:
                if half:
                    return "Saryn-V1-Lite-FP16.onnx"
                else:
                    return "Saryn-V1-Lite-FP32.onnx"

        case "gauss" | "gauss-directml" | "gauss-tensorrt":
            if modelType == "pth":
                return "2x_Gauss.safetensors"
            else:
                if half:
                    return "2x_Gauss_fp16.onnx"
                else:
                    return "2x_Gauss_fp32.onnx"

        case "animesr" | "animesr-directml" | "animesr-tensorrt":
            if modelType == "pth":
                return "AnimeSR_v2.pth"
            else:
                if half:
                    return "AnimeSR_v2_fp16_op20.onnx"
                else:
                    return "AnimeSR_v2_fp32_op20.onnx"

        case "figsr":
            return "2x_enhancr_da_figsr.pth"

        case "smovsr" | "smovsr-directml" | "smovsr-tensorrt" | "smovsr-openvino":
            # The ONNX is TAS's streaming window (src/extraArches/smovsr.py:
            # 12 frames in, 8 out, forward state in/out), not the release's
            # whole-clip opset-28 export, which ONNX Runtime refuses to load.
            if modelType == "pth":
                return "2x_umzi_anime_smovsr.pth"
            precision = "fp16" if half else "fp32"
            return f"2x_umzi_anime_smovsr_w12s8_{precision}_op20.onnx"

        case "smosr" | "smosr-directml" | "smosr-tensorrt":
            if modelType == "pth":
                return "2x_enhancr_da_smosr_v1.safetensors"
            else:
                if half:
                    return "2x_enhancr_da_smosr_v1_fp16_op25.onnx"
                else:
                    return "2x_enhancr_da_smosr_v1_fp32_op25.onnx"

        # ArtCNN luma-only 2x SR. Single-channel (1,1,H,W) -> (1,1,2H,2W).
        # OpenVINO reuses the -directml filename (mapped upstream in the loader).
        case (
            "artcnn_c4f16-tensorrt" | "artcnn_c4f16-directml" | "artcnn_c4f16-openvino"
        ):
            return "ArtCNN_C4F16_fp16.onnx" if half else "ArtCNN_C4F16_fp32.onnx"

        case (
            "artcnn_c4f16_dn-tensorrt"
            | "artcnn_c4f16_dn-directml"
            | "artcnn_c4f16_dn-openvino"
        ):
            return "ArtCNN_C4F16_DN_fp16.onnx" if half else "ArtCNN_C4F16_DN_fp32.onnx"

        case (
            "artcnn_c4f16_ds-tensorrt"
            | "artcnn_c4f16_ds-directml"
            | "artcnn_c4f16_ds-openvino"
        ):
            return "ArtCNN_C4F16_DS_fp16.onnx" if half else "ArtCNN_C4F16_DS_fp32.onnx"

        case (
            "artcnn_c4f32-tensorrt" | "artcnn_c4f32-directml" | "artcnn_c4f32-openvino"
        ):
            return "ArtCNN_C4F32_fp16.onnx" if half else "ArtCNN_C4F32_fp32.onnx"

        case (
            "artcnn_c4f32_dn-tensorrt"
            | "artcnn_c4f32_dn-directml"
            | "artcnn_c4f32_dn-openvino"
        ):
            return "ArtCNN_C4F32_DN_fp16.onnx" if half else "ArtCNN_C4F32_DN_fp32.onnx"

        case (
            "artcnn_c4f32_ds-tensorrt"
            | "artcnn_c4f32_ds-directml"
            | "artcnn_c4f32_ds-openvino"
        ):
            return "ArtCNN_C4F32_DS_fp16.onnx" if half else "ArtCNN_C4F32_DS_fp32.onnx"

        case (
            "artcnn_r8f64-tensorrt" | "artcnn_r8f64-directml" | "artcnn_r8f64-openvino"
        ):
            return "ArtCNN_R8F64_fp16.onnx" if half else "ArtCNN_R8F64_fp32.onnx"

        case (
            "artcnn_r16f96-tensorrt"
            | "artcnn_r16f96-directml"
            | "artcnn_r16f96-openvino"
        ):
            return "ArtCNN_R16F96_fp16.onnx" if half else "ArtCNN_R16F96_fp32.onnx"

        case "span" | "span-directml" | "span-tensorrt" | "span-ncnn":
            if modelType == "pth":
                return "2x_ModernSpanimationV2.pth"
            elif modelType == "onnx":
                if half:
                    return "2x_ModernSpanimationV2_fp16_op21_slim.onnx"
                else:
                    return "2x_ModernSpanimationV2_fp32_op21_slim.onnx"
            elif modelType == "ncnn":
                return "2x_modernspanimationv1.5-ncnn.zip"

        case (
            "shufflecugan"
            | "shufflecugan-tensorrt"
            | "shufflecugan-ncnn"
            | "shufflecugan-directml"
            | "shufflecugan-openvino"
        ):
            if modelType == "pth":
                return "sudo_shuffle_cugan_9.584.969.pth"
            elif modelType == "onnx":
                if "-directml" in model or "-openvino" in model:
                    if half:
                        return "sudo_shuffle_cugan_9.584.969_fp16-directml.onnx"
                    else:
                        return "sudo_shuffle_cugan_9.584.969_fp32-directml.onnx"
                else:
                    if half:
                        return "sudo_shuffle_cugan_fp16_op18_clamped.onnx"
                    else:
                        return "sudo_shuffle_cugan_op18_clamped.onnx"
            elif modelType == "ncnn":
                return "2xsudo_shuffle_cugan-ncnn.zip"

        case "adore" | "adore-tensorrt" | "adore-directml" | "adore-openvino":
            if modelType == "pth":
                # adore-kernel reads its weights from the fp32 export; there is
                # no .pth and no plain adore method.
                return "2x_Adore_renarchi_fp32.onnx"
            elif modelType == "onnx":
                if half:
                    return "2x_Adore_renarchi_fp16.onnx"
                else:
                    return "2x_Adore_renarchi_fp32.onnx"

        case (
            "fallin_soft"
            | "fallin_soft-tensorrt"
            | "fallin_soft-directml"
            | "fallin_soft-openvino"
        ):
            if modelType == "pth":
                return "Fallin_soft.pth"
            else:
                if "-directml" in model or "-openvino" in model:
                    if half:
                        return "Fallin_soft_fp16-directml.onnx"
                    else:
                        return "Fallin_soft_fp32-directml.onnx"
                else:
                    if half:
                        return "2x_Fallin_soft_renarchi_fp16_op17_slim.onnx"
                    else:
                        return "2x_Fallin_soft_renarchi_fp32_op17_slim.onnx"

        case (
            "fallin_strong"
            | "fallin_strong-tensorrt"
            | "fallin_strong-directml"
            | "fallin_strong-openvino"
        ):
            if modelType == "pth":
                return "Fallin_strong.pth"
            else:
                if "-directml" in model or "-openvino" in model:
                    if half:
                        return "Fallin_strong_fp16-directml.onnx"
                    else:
                        return "Fallin_strong_fp32-directml.onnx"
                else:
                    if half:
                        return "2x_Fallin_strong_renarchi_fp16_op17_slim.onnx"
                    else:
                        return "2x_Fallin_strong_renarchi_fp32_op17_slim.onnx"
        case "segment":
            return "isnetis.ckpt"

        case "birefnet":
            return "BiRefNet-Real_Anime_lite_v1.pth"

        case "scunet" | "scunet-tensorrt" | "scunet-directml":
            if modelType == "pth":
                return "scunet_color_real_psnr.pth"
            elif modelType == "onnx":
                if half:
                    # return "scunet_color_real_psnr_fp16_op17_slim.onnx"
                    raise ValueError(
                        "SCUNET is not compatible with half precision ONNX models yet."
                    )
                else:
                    return "scunet_color_real_psnr_fp32_op17_slim.onnx"

        case "dpir":
            return "drunet_deblocking_color.pth"

        case "real-plksr":
            return "1xDeJPG_realplksr_otf.pth"

        case "nafnet":
            return "NAFNet-GoPro-width64.pth"

        case "hurrdeblur" | "hurrdeblur-tensorrt" | "hurrdeblur-directml":
            if modelType == "pth":
                return "1x_HurrDeblur_SuperUltraCompact.pth"
            elif modelType == "onnx":
                if half:
                    return "1x_HurrDeblur_SuperUltraCompact_fp16_op20.onnx"
                else:
                    return "1x_HurrDeblur_SuperUltraCompact_fp32_op20.onnx"

        case "temporalfix_s0":
            return "temporalfix_s0_v1.pth"

        case "temporalfix_s1":
            return "temporalfix_s1_v1.1.pth"

        case "temporalfix_s2":
            return "temporalfix_s2_v1.pth"

        case "temporalfix_s3":
            return "temporalfix_s3_v1.pth"

        case "dehalo" | "dehalo-tensorrt" | "dehalo-directml" | "dehalo-openvino":
            if modelType == "pth":
                return "1x_DeHalo_v1_Compact.pth"
            elif modelType == "onnx":
                if half:
                    return "1x_DeHalo_v1_Compact_fp16_op20.onnx"
                else:
                    return "1x_DeHalo_v1_Compact_fp32_op20.onnx"

        case "anime1080fixer" | "anime1080fixer-tensorrt" | "anime1080fixer-directml":
            if modelType == "pth":
                return "1x_Anime1080Fixer_SuperUltraCompact.pth"
            elif modelType == "onnx":
                if half:
                    return "1x_Anime1080Fixer_SuperUltraCompact_op20_fp16_clamp.onnx"
                else:
                    return "1x_Anime1080Fixer_SuperUltraCompact_op20_clamp.onnx"

        case "deh264_real" | "deh264_real-tensorrt" | "deh264_real-directml":
            if modelType == "pth":
                return "1xDeH264_realplksr.pth"
            elif modelType == "onnx":
                if half:
                    return "1xDeH264_realplksr_fp16_op22_slim.onnx"
                else:
                    return "1xDeH264_realplksr_fp32_op22_slim.onnx"

        case "deh264_span" | "deh264_span-tensorrt" | "deh264_span-directml":
            if modelType == "pth":
                return "1x_DeH264_SPAN.safetensors"
            elif modelType == "onnx":
                if half:
                    return "1x_DeH264_SPAN_fp16_op20_slim.onnx"
                else:
                    return "1x_DeH264_SPAN_fp32_op20_slim.onnx"

        case "gater3" | "gater3-directml":
            if modelType == "pth":
                return "1x_umzi_adc_gater3_v1.safetensors"
            elif modelType == "onnx":
                if half:
                    return "1x_umzi_adc_gater3_v1_fp16_op17.onnx"
                else:
                    return "1x_umzi_adc_gater3_v1_fp32_op17.onnx"

        case "deepdeband-f":
            return "deepdeband_f.pth"

        case (
            "rife4.25-heavy"
            | "rife4.25-heavy-tensorrt"
            | "rife4.25-heavy-directml"
            | "rife4.25-heavy-openvino"
        ):
            if modelType in ("pth", "onnx"):
                return "rife425_heavy.pth"
            elif modelType == "ncnn":
                raise ValueError("NCNN model not found.")

        case (
            "rife4.26"
            | "rife4.26_int8"
            | "rife4.26-tensorrt"
            | "rife4.26-directml"
            | "rife4.26-openvino"
        ):
            # TensorRT, DirectML and OpenVINO export their ONNX from this .pth.
            if modelType in ("pth", "onnx"):
                return "rife426.pth"

        case (
            "rife4.26-heavy"
            | "rife4.26-heavy-tensorrt"
            | "rife4.26-heavy-directml"
            | "rife4.26-heavy-openvino"
            | "rife4.26-ultra"
            | "rife4.26-ultra-tensorrt"
            | "rife4.26-ultra-directml"
            | "rife4.26-ultra-openvino"
        ):
            # rife4.26-ultra is 4.26-heavy's network and weights run as four flip
            # views with a Catmull-Rom final warp, so it shares this file.
            if modelType in ("pth", "onnx"):
                return "rife426_heavy.pth"

        case "rife_elexor" | "rife_elexor-tensorrt":
            if modelType in ("pth", "onnx"):
                return "rife_elexor.pth"
            elif modelType == "ncnn":
                raise ValueError("NCNN model not found.")

        case (
            "rife4.25-lite"
            | "rife4.25-lite-tensorrt"
            | "rife4.25-lite-directml"
            | "rife4.25-lite-openvino"
        ):
            if modelType == "pth":
                return "rife425_lite.pth"
            elif modelType == "onnx":
                pass
            elif modelType == "ncnn":
                raise ValueError("NCNN model not found.")

        case "rife4.25-lite-vulkan":
            return "rife-4.25-lite.gguf"

        case "distildrba":
            return "v1.pkl"

        case "distildrba-lite":
            return "v2_lite.pkl"

        case "gmfss" | "gmfss_int8":
            return "gmfss-fortuna-union.zip"

        case "neuflow" | "neuflow_int8" | "neuflow-ultra" | "neuflow-ultra_int8":
            return "neuflow_v2_gmfss_gan.pth"

        case (
            "rife4.25" | "rife4.25-tensorrt" | "rife4.25-directml" | "rife4.25-openvino"
        ):
            if modelType == "pth":
                return "rife425.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                    else:
                        return "rife425_fp16_op21_slim.onnx"
                else:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                    else:
                        return "rife425_fp32_op21_slim.onnx"

        case (
            "rife4.22-lite"
            | "rife4.22-lite-tensorrt"
            | "rife4.22-lite-ncnn"
            | "rife4.22-lite-directml"
            | "rife4.22-lite-openvino"
        ):
            if modelType == "pth":
                return "rife422_lite.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                        return "rife4.22_lite_fp16_op21_slim.onnx"
                    else:
                        return "rife4.22_lite_fp16_op21_slim.onnx"
                else:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                        return "rife4.22_lite_fp32_op21_slim.onnx"
                    else:
                        return "rife4.22_lite_fp32_op21_slim.onnx"
            elif modelType == "ncnn":
                if ensemble:
                    # rife-v4.22-lite-ensemble-ncnn.zip was never published, so
                    # this returned a name that 404s three times and kills the
                    # run. Fall back to the non-ensemble zip exactly like the
                    # rife4.22 and rife4.21 ncnn arms, and like this model's own
                    # ONNX arm above -- ensemble is unsupported past 4.21, which
                    # is what the warning already says.
                    logAndPrint(
                        "Ensemble is no longer supported past rife 4.21; "
                        "running rife4.22-lite without it.",
                        colorFunc="yellow",
                    )
                    return "rife-v4.22-lite-ncnn.zip"
                else:
                    return "rife-v4.22-lite-ncnn.zip"

        case (
            "rife4.20"
            | "rife4.20-tensorrt"
            | "rife4.20-ncnn"
            | "rife4.20-directml"
            | "rife4.20-openvino"
        ):
            if modelType == "pth":
                return "rife420.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        return "rife420_v2_ensembleTrue_op20_fp16_clamp_onnxslim.onnx"
                    else:
                        return "rife420_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                else:
                    if ensemble:
                        return "rife420_v2_ensembleTrue_op20_clamp_onnxslim.onnx"
                    else:
                        return "rife420_v2_ensembleFalse_op20_clamp_onnxslim.onnx"
            elif modelType == "ncnn":
                if ensemble:
                    return "rife-v4.20-ensemble-ncnn.zip"
                else:
                    return "rife-v4.20-ncnn.zip"

        case (
            "rife"
            | "rife-ncnn"
            | "rife4.22"
            | "rife4.22-tensorrt"
            | "rife4.22-ncnn"
            | "rife4.22-directml"
            | "rife4.22-openvino"
        ):
            if modelType == "pth":
                return "rife422.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                        return "rife422_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                    else:
                        return "rife422_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                else:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                        return "rife422_v2_ensembleFalse_op20_clamp_onnxslim.onnx"
                    else:
                        return "rife422_v2_ensembleFalse_op20_clamp_onnxslim.onnx"
            elif modelType == "ncnn":
                if ensemble:
                    logAndPrint(
                        "Starting rife 4.21 Ensemble is no longer going to be supported.",
                        colorFunc="yellow",
                    )
                    return "rife-v4.22-ncnn.zip"
                else:
                    return "rife-v4.22-ncnn.zip"

        case (
            "rife4.21"
            | "rife4.21-tensorrt"
            | "rife4.21-ncnn"
            | "rife4.21-directml"
            | "rife4.21-openvino"
        ):
            if modelType == "pth":
                return "rife421.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                        return "rife421_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                    else:
                        return "rife421_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                else:
                    if ensemble:
                        logAndPrint(
                            "Starting rife 4.21 Ensemble is no longer going to be supported.",
                            colorFunc="yellow",
                        )
                        return "rife421_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                    else:
                        return "rife421_v2_ensembleFalse_op20_clamp_onnxslim.onnx"
            elif modelType == "ncnn":
                if ensemble:
                    logAndPrint(
                        "Starting rife 4.21 Ensemble is no longer going to be supported.",
                        colorFunc="yellow",
                    )
                    return "rife-v4.21-ncnn.zip"
                else:
                    return "rife-v4.21-ncnn.zip"

        case (
            "rife4.18"
            | "rife4.18-tensorrt"
            | "rife4.18-ncnn"
            | "rife4.18-directml"
            | "rife4.18-openvino"
        ):
            if modelType == "pth":
                return "rife418.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        return "rife418_v2_ensembleTrue_op20_fp16_clamp_onnxslim.onnx"
                    else:
                        return "rife418_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                else:
                    if ensemble:
                        return "rife418_v2_ensembleTrue_op20_clamp_onnxslim.onnx"
                    else:
                        return "rife418_v2_ensembleFalse_op20_clamp_onnxslim.onnx"
            elif modelType == "ncnn":
                if ensemble:
                    return "rife-v4.18-ensemble-ncnn.zip"
                else:
                    return "rife-v4.18-ncnn.zip"

        case (
            "rife4.17"
            | "rife4.17-tensorrt"
            | "rife4.17-ncnn"
            | "rife4.17-directml"
            | "rife4.17-openvino"
        ):
            if modelType == "pth":
                return "rife417.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        return "rife417_v2_ensembleTrue_op20_fp16_clamp_onnxslim.onnx"
                    else:
                        return "rife417_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                else:
                    if ensemble:
                        return "rife417_v2_ensembleTrue_op20_clamp_onnxslim.onnx"
                    else:
                        return "rife417_v2_ensembleFalse_op20_clamp_onnxslim.onnx"
            elif modelType == "ncnn":
                if ensemble:
                    return "rife-v4.17-ensemble-ncnn.zip"
                else:
                    return "rife-v4.17-ncnn.zip"

        case "rife4.15-lite" | "rife4.15-lite-ncnn":
            if modelType == "pth":
                return "rife415_lite.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        return "rife_v4.15_lite_ensemble_fp16_op20_sim.onnx"
                    else:
                        return "rife_v4.15_lite_fp16_op20_sim.onnx"
                else:
                    if ensemble:
                        return "rife_v4.15_lite_ensemble_fp32_op20_sim.onnx"
                    else:
                        return "rife_v4.15_lite_fp32_op20_sim.onnx"
            elif modelType == "ncnn":
                if ensemble:
                    return "rife-v4.15-lite-ensenmble-ncnn.zip"
                else:
                    return "rife-v4.15-lite-ncnn.zip"

        case "rife4.16-lite" | "rife4.16-lite-ncnn":
            if modelType == "pth":
                return "rife416_lite.pth"
            elif modelType == "ncnn":
                if ensemble:
                    return "rife-v4.16-lite-ensemble-ncnn.zip"
                else:
                    return "rife-v4.16-lite-ncnn.zip"

        case (
            "rife4.15" | "rife4.15-tensorrt" | "rife4.15-directml" | "rife4.15-openvino"
        ):
            if modelType == "pth":
                return "rife415.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        return "rife415_v2_ensembleTrue_op20_fp16_clamp_onnxslim.onnx"
                    else:
                        return "rife415_v2_ensembleFalse_op20_fp16_clamp_onnxslim.onnx"
                else:
                    if ensemble:
                        return "rife415_v2_ensembleTrue_op20_clamp_onnxslim.onnx"
                    else:
                        return "rife415_v2_ensembleFalse_op20_clamp_onnxslim.onnx"

            elif modelType == "ncnn":
                if ensemble:
                    return "rife-v4.15-ensemble-ncnn.zip"
                else:
                    return "rife-v4.15-ncnn.zip"

        case (
            "rife4.6"
            | "rife4.6-tensorrt"
            | "rife4.6-ncnn"
            | "rife4.6-directml"
            | "rife4.6-openvino"
        ):
            if modelType == "pth":
                return "rife46.pth"
            elif modelType == "onnx":
                if half:
                    if ensemble:
                        return "rife46_v2_ensembleTrue_op16_fp16_mlrt_sim.onnx"
                    else:
                        return "rife46_v2_ensembleFalse_op16_fp16_mlrt_sim.onnx"
                else:
                    if ensemble:
                        return "rife46_v2_ensembleTrue_op16_mlrt_sim.onnx"
                    else:
                        return "rife46_v2_ensembleFalse_op16_mlrt_sim.onnx"

            elif modelType == "ncnn":
                return "rife-v4.6-ncnn.zip"

        case "segment-tensorrt" | "segment-directml":
            return "isnet_is.onnx"

        case "maxxvit-tensorrt" | "maxxvit-directml":
            if half:
                return "maxxvitv2_rmlp_base_rw_224.sw_in12k_b80_224px_20k_coloraug0.4_6ch_clamp_softmax_fp16_op17_onnxslim.onnx"
            else:
                return "maxxvitv2_rmlp_base_rw_224.sw_in12k_b80_224px_20k_coloraug0.4_6ch_clamp_softmax_op17_onnxslim.onnx"

        case "transnetv2":
            return "transnetv2-pytorch-weights.pth"

        case "omnishotcut":
            # uva-cv-lab/OmniShotCut_v1.5, args stripped to a plain state dict
            # (tools/convert_omnishotcut.py).
            return "omnishotcut_v1.5.pth"

        case "small_v2":
            return "depth_anything_v2_vits.pth"

        case "small_v2-directml" | "small_v2-tensorrt":
            if half:
                return "depth_anything_v2_vits_fp16.onnx"
            else:
                return "depth_anything_v2_vits_fp32.onnx"

        case (
            "yolov9_small-directml"
            | "yolov9_small-openvino"
            | "yolov9_small-tensorrt"
            | "yolov9_medium-directml"
            | "yolov9_medium-openvino"
            | "yolov9_medium-tensorrt"
            | "yolov9_large-directml"
            | "yolov9_large-openvino"
            | "yolov9_large-tensorrt"
        ):
            if modelType == "onnx":
                modelName = (
                    model.replace("-directml", "")
                    .replace("-openvino", "")
                    .replace("-tensorrt", "")
                )
                return f"{modelName}_mit.onnx"
            else:
                raise ValueError(
                    f"Model type {modelType} not supported for YOLOv9 models."
                )

        case "og_video_small_v2":
            if modelType == "pth":
                return "video_depth_anything_vits.pth"

        case "video_small_v2-tensorrt":
            if modelType == "onnx":
                if half:
                    return "video_depth_anything_vits_fp16_op20_slim.onnx"
                else:
                    return "video_depth_anything_vits_fp32_op20_slim.onnx"

        case "small_v3" | "video_small_v3":
            if modelType == "pth":
                return "depth_anything_v3_vits.safetensors"

        case "base_v3" | "video_base_v3":
            if modelType == "pth":
                return "depth_anything_v3_vitb.safetensors"

        # DA3MONO-LARGE, sha256 7a799a7f... (identical to the upstream
        # depth-anything/DA3MONO-LARGE model.safetensors). The asset was
        # renamed from `depth_anything_v3_vitl.safetensors`, which until
        # 2026-10-16 held a copy with 50 of 64 head tensors zeroed (a flat
        # depth map); the new name makes cached copies of it miss and
        # re-download.
        case "large_v3":
            if modelType == "pth":
                return "depth_anything_v3_vitl_mono.safetensors"

        # Limbo is an anime finetune of DA3-small, exported at two fixed input
        # resolutions rather than a dynamic one. The CLI methods are "limbo"
        # (v1), "limbo_v2" (v2) and "limbo_v3" (v3); the ONNX backends resolve the aspect
        # themselves and ask for the "_43" name when the source is closer to
        # 4:3 (_shared.limboResolution).
        case "video_limbo-tensorrt":
            # Streaming ONNX is exported locally from these source weights.
            return "Limbo.safetensors"

        case "video_limbo_v2-tensorrt":
            return "LimboV2.safetensors"

        case "video_limbo_v3-tensorrt":
            return "LimboV3.safetensors"

        case "moge3":
            if modelType == "pth":
                return "moge3_vitl.safetensors"

        case "limbo" | "video_limbo":
            if modelType == "pth":
                return "Limbo.safetensors"

        case "limbo_v2" | "video_limbo_v2":
            if modelType == "pth":
                return "LimboV2.safetensors"

        case "limbo_v3" | "video_limbo_v3":
            if modelType == "pth":
                return "LimboV3.safetensors"

        case "limbo-tensorrt" | "limbo-directml":
            if half:
                return "Limbo_504x280_fp16.onnx"
            else:
                return "Limbo_504x280_fp32.onnx"

        case "limbo_43-tensorrt" | "limbo_43-directml":
            if half:
                return "Limbo_504x378_fp16.onnx"
            else:
                return "Limbo_504x378_fp32.onnx"

        case "limbo_v2-tensorrt" | "limbo_v2-directml":
            if half:
                return "LimboV2_504x280_fp16.onnx"
            else:
                return "LimboV2_504x280_fp32.onnx"

        case "limbo_v2_43-tensorrt" | "limbo_v2_43-directml":
            if half:
                return "LimboV2_504x378_fp16.onnx"
            else:
                return "LimboV2_504x378_fp32.onnx"

        case "limbo_v3-tensorrt" | "limbo_v3-directml":
            if half:
                return "LimboV3_504x280_fp16.onnx"
            else:
                return "LimboV3_504x280_fp32.onnx"

        case "limbo_v3_43-tensorrt" | "limbo_v3_43-directml":
            if half:
                return "LimboV3_504x378_fp16.onnx"
            else:
                return "LimboV3_504x378_fp32.onnx"

        case _:
            raise ValueError(f"Model {model} not found.")
