import logging
import sys

from src.infra.logAndPrint import logAndPrint

BACKEND_SUFFIXES = (
    "-directml",
    "-ncnn",
    "-tensorrt",
    "-mps",
    "-openvino",
    "-rocm",
    "-kernel",
    "-vulkan",
)

# Preference order when downgrading a CUDA method, fastest first.
FALLBACK_SUFFIXES = ("-directml", "-ncnn")

# RIFE is the exception: its NCNN (Vulkan) path runs roughly an order of
# magnitude faster than its DirectML one (~265 fps against ~10-13 fps at 1080p),
# so interpolation must not be handed to DirectML just because a choice exists.
CAPABILITY_FALLBACK_SUFFIXES = {
    "interpolate": ("-ncnn", "-directml"),
}

# DirectML only exists on Windows: elsewhere a -directml method runs on the CPU,
# so a -ncnn sibling is what reaches the GPU.
NON_WINDOWS_FALLBACK_SUFFIXES = ("-ncnn", "-directml")

MPS_SUFFIX = "-mps"

ROCM_SUFFIX = "-rocm"

# Capabilities whose methods all have a working CPU path, so a method surviving
# the downgrade is not a problem worth warning about.
CPU_CAPABLE_CAPABILITIES = frozenset({"dedup"})

# Not auto-selected (OpenVINO is flagged experimental in the backends), but
# worth naming when telling the user what else they could pick.
SUGGESTABLE_SUFFIXES = ("-directml", "-ncnn", "-openvino", "-mps", "-rocm")

METHOD_ATTRIBUTES = {
    "interpolate_method": "interpolate",
    "upscale_method": "upscale",
    "segment_method": "segment",
    "depth_method": "depth",
    "restore_method": "restore",
    "dedup_method": "dedup",
    "obj_detect_method": "obj_detect",
}


KERNEL_SUFFIX = "-kernel"

# NCNN rounds every resample pass to 8 bits, so the validator refuses more than
# two there (_RESAMPLE_8BIT_MAX_PASSES).
NCNN_MAX_RESAMPLE = 2


def _withoutKernel(method, choices):
    """The CUDA method a ``-kernel`` one runs the weights of, or ``method``.

    Without CUDA neither can run, so a ``-kernel`` pick is downgraded like its
    CUDA method; kept, it downloaded the weights and then failed on a raw CUDA
    error. A kernel-only method (gmfss, neuflow) has no such base and stops by itself.
    """
    if not method.lower().endswith(KERNEL_SUFFIX):
        return method
    base = method[: -len(KERNEL_SUFFIX)]
    for candidate in (base, base.removesuffix("_int8")):
        if candidate in (choices or ()):
            return candidate
    # adore has no CUDA method, but its -directml build runs without CUDA: the
    # bare name lets the lookup find it.
    if f"{base}-directml" in (choices or ()):
        return base
    return method


def _ncnnCanRun():
    # NCNN RIFE crashes without a Vulkan GPU, and a CPU -directml sibling is faster.
    from src.infra.vulkanDevice import hasVulkanGpu

    return hasVulkanGpu()


def hasExplicitBackend(method):
    """Whether ``method`` names a backend anywhere in it, in any letter case."""
    name = method.lower()
    return any(suffix in name for suffix in BACKEND_SUFFIXES)


def _suffixOrder(preferMps, capability=None, preferRocm=False):
    order = CAPABILITY_FALLBACK_SUFFIXES.get(capability, FALLBACK_SUFFIXES)
    if sys.platform != "win32":
        order = NON_WINDOWS_FALLBACK_SUFFIXES
    if preferRocm:
        return (ROCM_SUFFIX, *order)
    return (MPS_SUFFIX, *order) if preferMps else order


def fallbackMethod(
    method,
    availableModels,
    preferMps=False,
    choices=None,
    capability=None,
    preferRocm=False,
):
    """Rewrite ``method`` to a non-CUDA sibling, or return it unchanged.

    ``choices`` is the CLI choice list for the flag being adjusted. Prefer it
    over ``availableModels``: the weight registry answers "are there weights
    under this name", not "can the factory build this method", and the two
    disagree. ``--segment`` is the worst case -- its registry names are
    ``segment*`` while its CLI names are ``anime*``, so no ``anime-directml``
    was ever found and the default ``--segment`` flag went on to construct
    ``AnimeSegment``, whose unguarded ``torch.cuda.Stream()`` then raised on
    every machine without CUDA. ``modelsList()`` likewise carries no
    ``rife*-directml`` entries at all.
    """
    base = method.lower()
    # A -rocm pick already names its backend; never rewrite it to -directml.
    if base.endswith(ROCM_SUFFIX):
        return method
    candidates = set(choices) if choices else set(availableModels)

    for suffix in _suffixOrder(preferMps, capability, preferRocm):
        candidate = f"{base}{suffix}"
        if candidate in candidates and (suffix != "-ncnn" or _ncnnCanRun()):
            return candidate

    return method


def _warnNoFallback(attr, method, choices, preferMps, capability, preferRocm=False):
    """Say so out loud when a CUDA-only method survives the downgrade.

    Silence here meant an opaque ``torch.cuda.Stream()`` traceback several
    seconds into the run, on a machine the user already knows has no usable
    CUDA.

    Stays quiet for capabilities whose every method has a CPU path (dedup's
    ssim/mse/vmaf all run on CPU by design), because there is nothing wrong to
    report. The suggestions include ``-openvino``, which is a real, wired-up
    choice even though it is never auto-selected, but exclude ``-mps`` off
    Darwin -- pointing a Windows user at an Apple Silicon backend is worse than
    saying nothing. Same for ``-rocm`` off ROCm boxes.
    """
    if capability in CPU_CAPABLE_CAPABILITIES:
        return

    tried = _suffixOrder(preferMps, capability, preferRocm)
    suggestable = tuple(
        suffix
        for suffix in SUGGESTABLE_SUFFIXES
        if (suffix != MPS_SUFFIX or preferMps) and (suffix != ROCM_SUFFIX or preferRocm)
    )
    alternatives = sorted(
        choice
        for choice in (choices or ())
        if any(choice.endswith(suffix) for suffix in suggestable)
    )
    # A repeated stage passes "upscale #2: upscale_method"; name it as is.
    flag = attr if ":" in attr else f"--{attr}"
    message = (
        f"'{method}' has no {'/'.join(s.lstrip('-') for s in tried)} variant, so "
        f"{flag} is unchanged and this run will fail if it needs CUDA."
    )
    if alternatives:
        shown = ", ".join(alternatives[:6])
        more = len(alternatives) - 6
        message += f" Alternatives: {shown}"
        message += f" (+{more} more, see --list_methods)." if more > 0 else "."
    logAndPrint(message, "yellow", level="WARNING")


# The capabilities that are chain stages: with a chain their methods are
# rewritten per stage, never through the global attribute.
STAGE_METHOD_ATTRIBUTES = {
    "interpolate": "interpolate_method",
    "upscale": "upscale_method",
    "restore": "restore_method",
}


def _adjustedMethods(
    attr, currentMethod, availableModels, preferMps, choices, capability, preferRocm
):
    """``currentMethod`` (a method, or the restore list) after the fallback."""
    if capability in CPU_CAPABLE_CAPABILITIES:
        # Nothing to fall back from: every dedup method has a CPU path, and the
        # CUDA-only picks were already swapped for their CPU twin by
        # validator._downgradeCudaDetector. A "-rocm" rewrite here (ROCm torch,
        # HIP unusable) turned the CPU "vmaf" into a VMAF().cuda() crash.
        return currentMethod
    if isinstance(currentMethod, (list, tuple)):
        adjusted = []
        for picked in currentMethod:
            method = _withoutKernel(picked, choices)
            if hasExplicitBackend(method):
                logging.info(
                    f"Keeping {attr} entry {method}: it already names a backend"
                )
                adjusted.append(method)
                continue

            newMethod = fallbackMethod(
                method,
                availableModels,
                preferMps=preferMps,
                choices=choices,
                capability=capability,
                preferRocm=preferRocm,
            )
            if newMethod != method:
                logging.info(f"Adjusted {attr} method from {picked} to {newMethod}")
                _tellKernelReplaced(picked, method, newMethod)
            else:
                _warnNoFallback(
                    attr, method, choices, preferMps, capability, preferRocm
                )
            adjusted.append(newMethod)
        return type(currentMethod)(adjusted)

    picked, currentMethod = currentMethod, _withoutKernel(currentMethod, choices)
    if hasExplicitBackend(currentMethod):
        logging.info(f"Keeping {attr} {currentMethod}: it already names a backend")
        return currentMethod

    newMethod = fallbackMethod(
        currentMethod,
        availableModels,
        preferMps=preferMps,
        choices=choices,
        capability=capability,
        preferRocm=preferRocm,
    )
    if newMethod != currentMethod:
        logging.info(f"Adjusted {attr} from {picked} to {newMethod}")
        _tellKernelReplaced(picked, currentMethod, newMethod)
    else:
        logging.info(f"No adjustment for {attr} ({currentMethod} remains unchanged)")
        _warnNoFallback(attr, currentMethod, choices, preferMps, capability, preferRocm)
    return newMethod


def _tellKernelReplaced(picked, base, newMethod):
    """The user named the backend, so replacing it is said on screen."""
    if picked != base:
        logAndPrint(
            f"{picked} needs an NVIDIA GPU, or a Radeon with ROCm PyTorch, that this "
            f"machine does not have (or cannot use), so {newMethod} runs instead.",
            "yellow",
            level="WARNING",
        )


def _limitResample(stage, name):
    """Clamp resample passes on a stage the fallback itself moved to NCNN."""
    passes = stage.settings.get("resample") or 0
    if passes > NCNN_MAX_RESAMPLE:
        stage.settings["resample"] = NCNN_MAX_RESAMPLE
        logAndPrint(
            f"{name}: {stage.settings['method']} replaces the CUDA model here and "
            f"takes at most {NCNN_MAX_RESAMPLE} resample passes, so "
            f"{NCNN_MAX_RESAMPLE} run instead of {passes}.",
            "yellow",
            level="WARNING",
        )


def applyBackendFallbacks(
    args,
    availableModels,
    preferMps=False,
    methodChoices=None,
    preferRocm=False,
    stages=None,
):
    """Rewrite CUDA-only methods to a sibling backend.

    ``stages`` are the chain's stage drafts (``src/cli/stageOrder.py``). When
    given, every stage's own method is rewritten (a repeated kind is named in
    the messages) and the global ``*_method`` attributes of the stage kinds are
    left to the caller's sync; the standalone capabilities always go through
    their globals.
    """
    methodChoices = methodChoices or {}
    handled = set()

    if stages is not None:
        handled = set(STAGE_METHOD_ATTRIBUTES.values())
        for stage in stages:
            attr = STAGE_METHOD_ATTRIBUTES.get(stage.kind)
            if attr is None:
                continue
            key = "methods" if stage.kind == "restore" else "method"
            display = stage.flagName(attr) if hasattr(stage, "flagName") else attr
            picked = stage.settings[key]
            stage.settings[key] = _adjustedMethods(
                display,
                picked,
                availableModels,
                preferMps,
                methodChoices.get(stage.kind),
                stage.kind,
                preferRocm,
            )
            if (
                stage.kind == "interpolate"
                and stage.settings[key] != picked
                and stage.settings[key].endswith("-ncnn")
            ):
                _limitResample(stage, display)

    for attr, flagName in METHOD_ATTRIBUTES.items():
        if attr in handled or not getattr(args, flagName, False):
            continue

        currentMethod = getattr(args, attr)
        newMethod = _adjustedMethods(
            attr,
            currentMethod,
            availableModels,
            preferMps,
            methodChoices.get(flagName),
            flagName,
            preferRocm,
        )
        if attr == "restore_method" and isinstance(currentMethod, list):
            setattr(args, attr, list(newMethod))
        elif newMethod != currentMethod:
            setattr(args, attr, newMethod)

    if getattr(args, "moblur", False):
        moblurMethod = args.moblur_method
        # -tensorrt, -kernel and -ncnn are not here: all still go through the lookup
        # (the first two need CUDA, so they are downgraded like the bare CUDA method).
        if not any(
            suffix in moblurMethod
            for suffix in ("-directml", "-openvino", "-mps", "-rocm")
        ):
            base = moblurMethod.replace("-tensorrt", "").replace("-kernel", "")
            # Checked against the choice list rather than assigned blind: this
            # used to append "-directml" unconditionally, so any method without
            # a DirectML sibling was rewritten to a string nothing can build.
            # Every current --moblur_method choice happens to have one, so this
            # is a guard against the next one that does not.
            newMethod = fallbackMethod(
                base,
                availableModels,
                preferMps=preferMps,
                choices=methodChoices.get("moblur"),
                capability="moblur",
                preferRocm=preferRocm,
            )
            if newMethod != base:
                args.moblur_method = newMethod
                logging.info(
                    f"Adjusted moblur_method from {moblurMethod} to "
                    f"{args.moblur_method} because CUDA is unavailable"
                )
                if moblurMethod.endswith(KERNEL_SUFFIX):
                    _tellKernelReplaced(moblurMethod, base, newMethod)
            else:
                # `base`, not `moblurMethod`: base is what was actually
                # probed, so naming the other one would report a string we
                # never looked up.
                _warnNoFallback(
                    "moblur_method",
                    base,
                    methodChoices.get("moblur"),
                    preferMps,
                    "moblur",
                    preferRocm,
                )
