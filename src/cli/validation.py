import math
import os


class CliValidationError(ValueError):
    """A CLI validation step failed; the message is for the user, and the
    caller prints it and exits 1."""


def validateTrimRange(args):
    from src.io.getVideoMetadata import (
        isFramePoint,
        isTrimUnset,
        parseTrimArg,
    )

    try:
        inpoint = parseTrimArg(getattr(args, "inpoint", 0))
        outpoint = parseTrimArg(getattr(args, "outpoint", 0))
    except Exception as e:
        raise CliValidationError(str(e)) from e

    # Normalize so downstream reads the canonical form (" 100F " -> "100f").
    args.inpoint = inpoint
    args.outpoint = outpoint

    if isTrimUnset(outpoint):
        return

    if isFramePoint(inpoint) and isFramePoint(outpoint):
        inFrames = int(str(inpoint).strip()[:-1].strip())
        outFrames = int(str(outpoint).strip()[:-1].strip())
        if outFrames <= inFrames:
            raise CliValidationError(
                "Invalid trim range: outpoint must be greater than inpoint "
                f"when set (inpoint={inpoint}, outpoint={outpoint})"
            )
        return

    if not isFramePoint(inpoint) and not isFramePoint(outpoint):
        inSeconds = float(inpoint or 0)
        outSeconds = float(outpoint or 0)
        if outSeconds <= inSeconds:
            raise CliValidationError(
                "Invalid trim range: outpoint must be greater than inpoint "
                f"when set (inpoint={inpoint}, outpoint={outpoint})"
            )
        return

    # Mixed seconds/frames need fps to compare; getVideoMetadata and
    # BuildBuffer raise per file via trimFrameRange instead.


def _prefix(label):
    return f"{label}: " if label else ""


def upscaleFactorValue(rawFactor, label=None):
    """``(factor, warning)`` for one upscale stage's factor.

    Config loading rejects fractional values before integer coercion; this
    guard is for callers supplying a namespace directly.
    """
    flag = "the upscale factor" if label else "--upscale_factor"
    if isinstance(rawFactor, bool) or (
        isinstance(rawFactor, float) and not rawFactor.is_integer()
    ):
        raise CliValidationError(
            f"{_prefix(label)}Invalid {flag}: {rawFactor!r}. "
            "Expected a whole number: 2, 3, or 4."
        )
    if isinstance(rawFactor, float):
        rawFactor = int(rawFactor)

    try:
        coerced = int(rawFactor)
    except Exception:
        return 2, f"{_prefix(label)}Invalid upscale_factor provided; defaulting to 2"

    if isinstance(rawFactor, str):
        try:
            if float(rawFactor) != coerced:
                raise CliValidationError(
                    f"{_prefix(label)}Invalid {flag}: {rawFactor!r}. "
                    "Expected a whole number: 2, 3, or 4."
                )
        except ValueError:
            return (
                2,
                f"{_prefix(label)}Invalid upscale_factor provided; defaulting to 2",
            )

    if coerced >= 2:
        return coerced, None

    return 2, (
        f"{_prefix(label)}Upscale factor must be at least 2 when --upscale is "
        f"enabled; defaulting to 2 (was {rawFactor})"
    )


def normalizeUpscaleFactor(args):
    warning = None
    if args.upscale and hasattr(args, "upscale_factor"):
        args.upscale_factor, warning = upscaleFactorValue(args.upscale_factor)
    return warning


def validatePreviewPort(args):
    """Reject a `--preview_port` outside the valid TCP range.

    argparse bounds nothing here, and ``--json`` assigns onto the
    namespace, so an out-of-range port would reach ``socket.bind`` and be
    reported as a generic bind failure. Raising here rather than exiting inside
    ``prepareRuntimeArgs`` also means it fires before ``checkSystem()`` and
    dependency handling, instead of after the slow startup work has run.
    """
    if not getattr(args, "preview", False):
        return
    port = getattr(args, "preview_port", None)
    if port is None:
        return
    try:
        port = int(port)
    except TypeError, ValueError:
        raise CliValidationError(
            f"--preview_port must be a whole number (got {port!r})."
        ) from None
    if not 1 <= port <= 65535:
        raise CliValidationError(
            f"--preview_port must be between 1 and 65535 (got {port})."
        )


# What VideoProcessor._selectProcessingMethod runs instead of both --moblur and
# the chain. None of them read the mask.
_MODES_IGNORING_MASK = ("autoclip", "depth", "segment", "obj_detect", "stabilize")


def validateMaskPath(args):
    """Refuse a ``--mask`` that will be read but cannot be.

    ``ProtectionMask`` treats an unreadable mask as "no mask" (a warning in the
    log file only), so a typo in the path ran the whole interpolation or motion
    blur without the protection asked for, and exited 0. Only those two read
    the mask, and neither runs next to a mode in ``_MODES_IGNORING_MASK``: without
    a reader the mask is ignored, as it always was (a front end may keep sending
    one stored mask path for every job). Reads the file
    the way ``ProtectionMask`` does (``readMaskImage``, IMREAD_UNCHANGED), so it
    accepts exactly what the loader can use. Called from
    ``validator._finalizeChain``, once the chain is final.
    """
    mask = getattr(args, "mask", "")
    if not mask:
        return
    if any(getattr(args, mode, False) for mode in _MODES_IGNORING_MASK):
        return
    readers = any(spec.kind == "interpolate" for spec in getattr(args, "chain", ()))
    if not (readers or getattr(args, "moblur", False)):
        return
    path = os.path.abspath(mask)
    from src.masking import listMaskFrames, readMaskImage

    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, "session.json")):
            # A --sam_session track is a matte, white on the object: read as a protect
            # mask it would protect everything but the object.
            raise CliValidationError(
                f"--mask folder is a rotoscope track (white is the object). Use it with "
                f"--segment_mask instead: {path}"
            )
        frames = listMaskFrames(path)
        if not frames:
            raise CliValidationError(
                "--mask folder has no per-frame images (expected names like "
                f"000123.png, numbered by source frame): {path}"
            )
        first = frames[min(frames)]
        if readMaskImage(first) is None:
            raise CliValidationError(f"--mask image cannot be read: {first}")
        return
    if not os.path.isfile(path):
        raise CliValidationError(f"--mask file not found: {path}")

    if readMaskImage(path) is None:
        raise CliValidationError(
            f"--mask is not an image that can be read (a PNG is expected): {path}"
        )


def validateSegmentMask(args):
    """Refuse a ``--segment_mask`` that is not a folder of readable mattes or a roto
    document that can be drawn.

    The matte replaces the segmentation model, so a typo in the path would
    otherwise write a fully transparent video and exit 0.
    """
    folder = getattr(args, "segment_mask", "")
    if not folder or not getattr(args, "segment", False):
        return
    path = os.path.abspath(folder)
    from src.masking import listMaskFrames, readMaskImage

    if os.path.isfile(path):
        from src.segment.rotoDoc import RotoDocError, loadRotoDoc

        try:
            doc = loadRotoDoc(path)
        except RotoDocError as error:
            raise CliValidationError(str(error)) from None
        if doc["mattes"] is None:
            if not doc["shapes"]:
                raise CliValidationError(
                    f"--segment_mask document has no mattes and no shapes: {path}"
                )
            return
        path = os.path.abspath(doc["mattes"])
    if not os.path.isdir(path):
        raise CliValidationError(f"--segment_mask folder not found: {path}")

    frames = listMaskFrames(path)
    if not frames:
        raise CliValidationError(
            "--segment_mask folder has no per-frame mattes (expected names like "
            f"000123.png, numbered by source frame): {path}"
        )
    first = frames[min(frames)]
    if readMaskImage(first) is None:
        raise CliValidationError(f"--segment_mask image cannot be read: {first}")


def interpolateFactorWarning(rawFactor, smooth, label=None, resample=0):
    """Reject an interpolation factor below 1; leave 1 and above alone.

    Nothing bounded this flag. ``gapPlan`` owes 0 frames for any factor <= 1
    over a unit gap while the frame loop still writes every source frame, so
    ``--interpolate_factor 0.5`` emitted the source frames at half the rate --
    a video twice as long as its untouched audio, exit 0, no warning. 0 and
    negatives reach the encoder as ``-r 0.0`` / ``-r -47.95``.

    Factor 1 is deliberately left enabled: on the smooth-dedup stage it is the
    supported path that regenerates each duplicated slot as a true in-between
    at unchanged duration and fps. Disabling interpolation here would silently
    switch that feature off. With ``resample`` passes it is "resample only":
    every frame is re-timed at the source frame rate, so nothing to warn about.
    """
    flag = "the interpolation factor" if label else "--interpolate_factor"
    try:
        factor = float(rawFactor)
    except TypeError, ValueError:
        raise CliValidationError(
            f"{_prefix(label)}Invalid {flag}: {rawFactor!r}. "
            "Expected a number of at least 1."
        ) from None

    if not math.isfinite(factor):
        raise CliValidationError(
            f"{_prefix(label)}{flag} must be a finite number (got {rawFactor!r})."
        )
    if factor <= 0:
        raise CliValidationError(
            f"{_prefix(label)}{flag} must be greater than 0 (got {factor:g})."
        )
    if factor < 1:
        raise CliValidationError(
            f"{_prefix(label)}{flag} must be at least 1 (got {factor:g}). "
            "A factor below 1 inserts no frames and only lowers the output "
            "frame rate, which desynchronizes the audio. To slow footage down "
            "use --slowmo, which keeps the source frame rate."
        )
    if factor == 1 and not smooth and not resample:
        return (
            f"{_prefix(label)}{flag} 1 without --smooth_dedup writes the source "
            "frames unchanged; the interpolation model is still loaded."
        )
    return None


def validateInterpolateFactor(args):
    if not getattr(args, "interpolate", False):
        return None
    return interpolateFactorWarning(
        getattr(args, "interpolate_factor", 2),
        getattr(args, "smooth_dedup", False),
        resample=getattr(args, "interpolate_resample", 0),
    )


def selectedUpscaleBackend(upscaleMethod):
    for backend in ("directml", "openvino", "tensorrt", "ncnn"):
        suffix = f"-{backend}"
        if upscaleMethod.endswith(suffix):
            return backend, upscaleMethod[: -len(suffix)]
    # The CUDA kernels load the same files as PyTorch.
    return "pytorch", upscaleMethod.removesuffix("-kernel")


def validateCustomModelPath(customModel, upscaleMethod, label=None, cudaUsable=None):
    """The absolute path of an existing custom model that ``upscaleMethod``'s
    backend can load. Raises :class:`CliValidationError`.

    ``cudaUsable`` is the run's ``args.supportsCuda`` (None: not probed). When
    it is False off macOS, the backend fallback rewrites a bare method to
    -ncnn/-directml, so the bare method is no advice for a PyTorch model; on
    macOS it lands on -mps, which loads one.
    """
    customModel = os.path.abspath(customModel)
    if not os.path.isfile(customModel):
        raise CliValidationError(
            f"{_prefix(label)}Custom model file not found: {customModel}"
        )

    extension = os.path.splitext(customModel)[1].lower()
    pytorchExtensions = {".pt", ".pth", ".ckpt", ".safetensors"}
    onnxExtensions = {".onnx"}
    selectedBackend, baseMethod = selectedUpscaleBackend(upscaleMethod)

    if upscaleMethod.startswith(("animesr", "smovsr")):
        # Their drivers are dedicated classes built at 2x that load only their
        # own weights: the file was silently ignored, and a 3x/4x stage was
        # planned at the custom scale while the driver still wrote 2x.
        model = "SMoVSR" if upscaleMethod.startswith("smovsr") else "AnimeSR"
        raise CliValidationError(
            f"{_prefix(label)}{upscaleMethod} cannot load a custom model "
            f"({customModel}). Use a general upscale method for it (for "
            "example span or shufflecugan with the matching backend suffix), "
            f"or drop --custom_model to run {model} itself."
        )

    if upscaleMethod.startswith("artcnn_") and upscaleMethod.endswith("-kernel"):
        # ArtCNN ships as ONNX only, so its kernels read that.
        if extension in onnxExtensions:
            return customModel
        raise CliValidationError(
            f"{_prefix(label)}{upscaleMethod} takes a custom ArtCNN model as an "
            f".onnx file, not {os.path.basename(customModel)}."
        )

    if extension in onnxExtensions:
        if selectedBackend not in {"directml", "openvino", "tensorrt"}:
            raise CliValidationError(
                f"{_prefix(label)}Custom ONNX upscale models require an ONNX "
                "backend. Use an upscale method ending in -directml, -openvino, "
                f"or -tensorrt, for example {baseMethod}-directml."
            )
        return customModel

    if extension in pytorchExtensions:
        if selectedBackend != "pytorch":
            import src.constants as cs

            if cudaUsable is not None and not cudaUsable and cs.SYSTEM != "Darwin":
                # Off Windows the profiles ship no openvino, and -directml
                # runs on the CPU provider.
                onnxMethods = (
                    f"{baseMethod}-directml or {baseMethod}-openvino"
                    if cs.SYSTEM == "Windows"
                    else f"{baseMethod}-directml (it runs on the CPU here)"
                )
                raise CliValidationError(
                    f"{_prefix(label)}Custom PyTorch upscale models "
                    "(.pt/.pth/.ckpt/.safetensors) need CUDA, ROCm or Apple MPS, "
                    "and this run has no usable CUDA, so the upscale runs as "
                    f"{upscaleMethod}, which cannot load "
                    f"{os.path.basename(customModel)}. Export the model to ONNX "
                    f"and use it with {onnxMethods}."
                )
            raise CliValidationError(
                f"{_prefix(label)}Custom PyTorch upscale models require a "
                "CUDA/PyTorch upscale method without a backend suffix. "
                # Adore has ONNX builds only, so it has no such method.
                f"Use {'shufflecugan' if baseMethod == 'adore' else baseMethod} "
                "for .pt/.pth/.ckpt/.safetensors files."
            )
        return customModel

    raise CliValidationError(
        f"{_prefix(label)}Unsupported custom upscale model format. Supported "
        "extensions are .pt, .pth, .ckpt, .safetensors, and .onnx."
    )


def validateCustomUpscaleModel(args):
    if not args.custom_model:
        return
    args.custom_model = validateCustomModelPath(
        args.custom_model,
        args.upscale_method,
        cudaUsable=getattr(args, "supportsCuda", None),
    )


def _repeated(drafts, draft):
    """True when ``draft``'s kind appears more than once, so messages must
    say which stage they mean."""
    return sum(1 for other in drafts if other.kind == draft.kind) > 1


def validateStageFactors(drafts):
    """Per-stage factor checks on the resolved drafts. Returns the warnings.

    Every message names its stage, ``interpolate #2 (rife4.26)``, when its
    kind repeats; a kind typed once keeps the wording it had before stages
    could repeat.
    """
    warnings = []
    for draft in drafts:
        label = draft.label if _repeated(drafts, draft) else None
        settings = draft.settings
        if draft.kind == "upscale":
            settings["factor"], warning = upscaleFactorValue(settings["factor"], label)
            warnings.append(warning)
    for draft in drafts:
        label = draft.label if _repeated(drafts, draft) else None
        if draft.kind == "interpolate":
            warnings.append(
                interpolateFactorWarning(
                    draft.settings["factor"],
                    draft.smooth,
                    label,
                    resample=draft.settings.get("resample", 0),
                )
            )
    return [warning for warning in warnings if warning]


def applyRuntimeValidation(args):
    from src.cli.stageOrder import stageDrafts, syncStageGlobals

    drafts = stageDrafts(args)
    if drafts is None:
        validateCustomUpscaleModel(args)
    else:
        for draft in drafts:
            if draft.kind == "upscale" and draft.settings.get("customModel"):
                draft.settings["customModel"] = validateCustomModelPath(
                    draft.settings["customModel"],
                    draft.settings["method"],
                    draft.label if _repeated(drafts, draft) else None,
                    cudaUsable=getattr(args, "supportsCuda", None),
                )
    validateTrimRange(args)
    validatePreviewPort(args)
    # Both normalizers can warn; join rather than let one shadow the other.
    if drafts is None:
        warnings = [normalizeUpscaleFactor(args), validateInterpolateFactor(args)]
    else:
        warnings = validateStageFactors(drafts)
        syncStageGlobals(args, drafts)
    return "\n".join(w for w in warnings if w) or None
