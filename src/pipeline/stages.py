"""Stage-adapter vocabulary shared by the planner and the executor.

A stage is one unit of the processing chain (smooth-dedup detection, restore,
upscale, interpolate, resize, scene-cut). The driver objects in
``src/upscale``, ``src/interpolate``, ``src/unifiedRestore.py`` and the rest are
not changed to fit this: the executor calls them the way the old engine did.
The one stage implemented in this package, ``Resize``, lives in
``src/pipeline/executor.py``.
"""

DROP = object()
"""Returned by a filter stage to drop the slot it was given."""

_BASE_STATELESS_UPSCALE_METHODS = frozenset(
    {
        "shufflecugan",
        "cyte",
        "span",
        "open-proteus",
        "aniscale2",
        "rtmosr",
        "saryn",
        "fallin_soft",
        "fallin_strong",
        "gauss",
        "figsr",
        "smosr",
    }
)
# figsr ships only a .pth; adore ships only ONNX (its .pth was retired).
_ONNX_STATELESS_UPSCALE_BASES = (_BASE_STATELESS_UPSCALE_METHODS - {"figsr"}) | {
    "adore"
}
_ORT_STATELESS_UPSCALE_METHODS = frozenset(
    method
    for base in _ONNX_STATELESS_UPSCALE_BASES
    for method in (f"{base}-directml", f"{base}-openvino")
)
STATELESS_UPSCALE_ALLOWLIST = {
    "UniversalPytorch": _BASE_STATELESS_UPSCALE_METHODS,
    "UniversalPytorchMPS": frozenset(
        f"{method}-mps" for method in _BASE_STATELESS_UPSCALE_METHODS
    ),
    "UniversalPytorchROCm": frozenset(
        f"{method}-rocm" for method in _BASE_STATELESS_UPSCALE_METHODS
    ),
    "UniversalKernel": frozenset(
        f"{method}-kernel"
        for method in (
            "shufflecugan",
            "cyte",
            "span",
            "open-proteus",
            "aniscale2",
            "fallin_soft",
            "fallin_strong",
        )
    ),
    "UniversalDirectML": _ORT_STATELESS_UPSCALE_METHODS,
    "UniversalNCNN": frozenset({"shufflecugan-ncnn", "span-ncnn"}),
    "UniversalTensorRT": frozenset(
        f"{method}-tensorrt" for method in _ONNX_STATELESS_UPSCALE_BASES
    ),
}


# Upscale batching (``--upscale ... batch=N``): N frames per model forward.
MAX_UPSCALE_BATCH = 16
# The backend classes that implement ``maxBatch``/``processBatch``. Measured on
# an RTX 3090: TensorRT had no batch size both faster and bit-identical to its
# batch-1 engine, tas-kernels refuses N > 1, and DirectML/OpenVINO/ROCm/MPS
# were not measured, so they run one frame at a time.
BATCH_CAPABLE_CLASSES = ("UniversalPytorch",)
# The methods of a capable class that may batch: only the ones measured faster
# end to end and identical to their frame-by-frame output. The larger models
# gained under 5%, and cuDNN picks other kernels for some of them at batch N
# whose output differs on flat frames (shufflecugan, fallin_soft at 720p).
BATCH_METHODS = frozenset({"cyte"})


def upscaleBatchRefusal(upscaleMethod: str, customModel) -> str | None:
    """Why an upscale stage cannot run several frames per forward, or ``None``.

    Only a model that keeps no state between frames may batch (the same rule as
    the held-reuse memo, ``isStatelessUpscale``), and only on a backend that
    implements it. The driver itself may still fall back to one frame at a time
    when its build-time check finds the batched output differs.
    """
    if customModel:
        return "a custom model is not known to keep no state between frames"
    if upscaleMethod in BATCH_METHODS and any(
        upscaleMethod in STATELESS_UPSCALE_ALLOWLIST[name]
        for name in BATCH_CAPABLE_CLASSES
    ):
        return None
    if any(
        upscaleMethod in methods for methods in STATELESS_UPSCALE_ALLOWLIST.values()
    ):
        allowed = ", ".join(sorted(BATCH_METHODS))
        return f"batching is only verified faster and output-identical for {allowed}"
    return "the model is not a stateless per-frame upscaler"


def isStatelessUpscale(upscaleProcess, upscaleMethod: str, customModel) -> bool:
    """Whether a built upscaler keeps no state between frames, so one output can
    serve every copy of the same source frame inside an interpolation gap.

    Resolved per built instance: the driver's class, the CLI method and the custom
    model all have to agree with the allowlist. A custom model is never stateless.
    """
    if customModel or getattr(upscaleProcess, "customModel", None):
        return False
    allowedMethods = STATELESS_UPSCALE_ALLOWLIST.get(type(upscaleProcess).__name__)
    return allowedMethods is not None and upscaleMethod in allowedMethods
