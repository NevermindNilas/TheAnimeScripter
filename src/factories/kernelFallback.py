"""Which method a ``-kernel`` detector or stabilizer runs as on this machine.

runnableMethod(method) -> method, or the one with the same weights that runs instead
"""

# -kernel method -> (module of tas_kernels, method with the same weights without it).
# None: PyTorch does not run that network, only the ONNX backends do.
_FAMILIES = {
    "flownets-kernel": ("flownets", "flownets"),
    "dedupnet-kernel": ("dedupnet", "dedupnet"),
    "block-kernel": ("filters", "block"),
    "transnetv2-kernel": ("transnetv2", "transnetv2"),
    "omnishotcut-kernel": ("omnishotcut", "omnishotcut"),
    "maxxvit-kernel": ("maxxvit", None),
    "yolov9_small-kernel": ("yolov9", None),
    "yolov9_medium-kernel": ("yolov9", None),
    "yolov9_large-kernel": ("yolov9", None),
    "dut-kernel": ("dut", "dut"),
}


def runnableMethod(method: str) -> str:
    """``method`` itself, unless its kernels cannot run here (tas-kernels missing or
    too old, no NVIDIA RTX 30 series GPU or newer): then, with a warning, the method
    that runs the same weights without them. Any other method comes back as it is."""
    if method not in _FAMILIES:
        return method
    # Looked up at call time: the fallback tests patch it.
    from src.upscale.kernel import familyUnavailableReason

    module, instead = _FAMILIES[method]
    reason = familyUnavailableReason(module)
    if reason is None:
        return method
    if instead is None:
        from src.factories.upscale import _tensorRTUsable

        backend = "-tensorrt" if _tensorRTUsable() else "-directml"
        instead = method.removesuffix("-kernel") + backend

    from src.infra.logAndPrint import logWarning

    logWarning(f"{method} cannot run here: {reason}. Using {instead} instead.")
    return instead
