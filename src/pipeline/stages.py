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
# figsr ships only a .pth; adore ships only ONNX (adore-kernel reads that too).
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
            "adore",
            "rtmosr",
            "saryn",
            "gauss",
            "figsr",
            "smosr",
            "artcnn_c4f16",
            "artcnn_c4f16_dn",
            "artcnn_c4f16_ds",
            "artcnn_c4f32",
            "artcnn_c4f32_dn",
            "artcnn_c4f32_ds",
            "artcnn_r8f64",
            "artcnn_r16f96",
        )
    ),
    "UniversalDirectML": _ORT_STATELESS_UPSCALE_METHODS,
    "UniversalNCNN": frozenset({"shufflecugan-ncnn", "span-ncnn"}),
    "UniversalTensorRT": frozenset(
        f"{method}-tensorrt" for method in _ONNX_STATELESS_UPSCALE_BASES
    ),
}


# TemporalFix restore methods (``temporalfix``, ``-rocm``, ``-tensorrt``) read
# the frames around each frame, so a restore stage holding one runs nothing else.
TEMPORALFIX_PREFIX = "temporalfix"


def isTemporalFix(method) -> bool:
    return str(method).startswith(TEMPORALFIX_PREFIX)


def formatStrength(strength) -> str:
    """A temporalfix strength as typed: ``1.5``, ``2``, ``0``."""
    text = f"{round(float(strength), 2):.2f}".rstrip("0").rstrip(".")
    return text or "0"


def temporalFixAloneMessage(method: str, methods) -> str:
    """Why ``method`` cannot share a restore stage with ``methods``, with the
    stages to type instead, in the order given: each temporalfix gets its own
    ``--restore``, the methods between them stay together."""
    stages, pending = [], []
    for name in methods:
        if isTemporalFix(name):
            if pending:
                stages.append(pending)
                pending = []
            stages.append([name])
        else:
            pending.append(name)
    if pending:
        stages.append(pending)
    suggestion = " ".join("--restore " + " ".join(stage) for stage in stages)
    return (
        f"{method} reads the frames around each frame, so it needs a restore "
        f"stage of its own: {suggestion}"
    )


# Upscale batching (``--upscale ... batch=N``): N frames per model forward.
MAX_UPSCALE_BATCH = 16
# Upscale methods whose model reads neighbouring frames: a batch would hand it
# frames whose predecessor it has not seen yet.
_TEMPORAL_UPSCALE_PREFIXES = ("animesr", "smovsr")


def upscaleBatchRefusal(upscaleMethod: str, customModel) -> str | None:
    """Why an upscale stage cannot run several frames per forward, or ``None``.

    Every plain CUDA (PyTorch), TensorRT and `-kernel` upscaler batches, a
    custom model on any of them included: the user decides whether the speed is
    worth the memory. CUDA and TensorRT may pick other kernels for N frames than
    for one, so batch N can differ slightly from batch 1 (rounding); the CUDA
    driver keeps a batch only when it stays within a tolerance of one frame at a
    time on startup test frames, and the TensorRT one when its batch slots stay
    independent and repeatable. The `-kernel` backend gives the same bits at any
    batch. Every other backend runs one frame at a time.
    """
    if upscaleMethod.startswith(_TEMPORAL_UPSCALE_PREFIXES):
        return "it reads the frames around each frame, so it runs one at a time"
    if upscaleMethod in _BASE_STATELESS_UPSCALE_METHODS:
        return None
    if upscaleMethod.endswith(("-tensorrt", "-kernel")):
        return None
    return "only the CUDA, TensorRT and -kernel upscalers batch; this backend runs one frame at a time"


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
