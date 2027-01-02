import logging
import os
import sys

import src.constants as cs
from src.cli.config import CliConfig
from src.cli.stageOrder import (
    ChildEvent,
    recordedEvents,
    stageDrafts,
    stageLabel,
    syncStageGlobals,
)
from src.cli.startup import (
    _handleDependencies,
    _resolveRequestedProfile,
    runNeedsTorch,
)
from src.cli.validation import CliValidationError, applyRuntimeValidation
from src.infra.backendFallback import NCNN_MAX_RESAMPLE
from src.infra.logAndPrint import logAndPrint
from src.io.inputNormalization import InputNormalizationError, normalizeInputArgs
from src.io.inputOutputHandler import SEQUENCE_EXTENSIONS
from src.sceneChange.prepass import PREPASS_METHODS


def isAnyOtherProcessingMethodEnabled(args):
    return any(
        [
            args.interpolate,
            args.upscale,
            args.segment,
            args.restore,
            args.stabilize,
            args.resize,
            args.dedup,
            args.depth,
            args.autoclip,
            args.obj_detect,
            args.moblur,
        ]
    )


# Sentinel for "no CUDA probe was handed in". Startup probes once (see
# prepareRuntimeArgs) and passes the result down, instead of every guard
# constructing its own CudaChecker. As a *value*, None means the probe itself
# failed -- no torch at all, e.g. a bare CI venv -- which the dedup guards
# treat as "leave the pick alone".
_UNPROBED = object()


def _probeCudaChecker():
    """One CudaChecker construction; None when torch is absent (bare CI)."""
    try:
        from src.infra.isCudaInit import CudaChecker

        return CudaChecker()
    except Exception:
        return None


def _probeCudaAvailability():
    """``_probeCudaChecker``'s ``cudaAvailable``; None when the probe failed."""
    try:
        checker = _probeCudaChecker()
        return None if checker is None else bool(checker.cudaAvailable)
    except Exception:
        return None


def _downgradeCudaDetector(method: str, flagName: str, cudaAvailable=_UNPROBED) -> str:
    """Swap a CUDA-only frame comparator for its CPU twin on a CUDA-less box.

    `--dedup`, `--smooth_dedup` and `--scenechange` drive the same comparators
    through `src/factories/dedup.py`, and the CUDA ones initialize on
    `torch.device("cuda")`. Only `--smooth_dedup` used to guard them, so
    `--dedup --dedup_method flownets` on a Mac or a CUDA-less Linux box ran all
    the way through startup, downloaded the FlowNetS weights, and then died at
    model init with a raw "Torch not compiled with CUDA enabled" that never
    named the flag.

    `cudaAvailable` is the shared startup probe (True/False), or None when the
    probe itself failed. Omitted, it probes once here, so direct callers keep
    working.
    """
    if cudaAvailable is _UNPROBED:
        cudaAvailable = _probeCudaAvailability()
    if cudaAvailable is None or cudaAvailable:
        # None is no torch at all (a bare CI venv): leave the pick alone rather
        # than rewriting it on the strength of a failed probe.
        return method

    downgrade = {
        "ssim-cuda": "ssim",
        "mse-cuda": "mse",
        "vmaf-cuda": "vmaf",
        "ssim-rocm": "ssim",
        "mse-rocm": "mse",
        "vmaf-rocm": "vmaf",
        "block-kernel": "block",
        "dedupnet-kernel": "dedupnet",
    }
    if method in downgrade:
        logging.warning(f"CUDA unavailable; {flagName} {method} -> {downgrade[method]}")
        return downgrade[method]
    if method in ("flownets", "flownets-rocm", "flownets-kernel"):
        logAndPrint(
            f"{flagName} {method} requires CUDA/ROCm, falling back to ssim",
            "yellow",
        )
        return "ssim"
    return method


# The bare rife aliases are just names for 4.22 -- that is what modelsMap()
# returns for "rife" and what the arch tables load. Left un-normalized they also
# resolve their own weights/rife*/ download folder and, on TensorRT, a second
# engine cache entry keyed off that path, so picking the alias cost a duplicate
# weight download and a duplicate multi-minute engine build for a byte-identical
# engine. Canonicalize once, here, rather than in each backend.
_BARE_RIFE_ALIASES = {
    "rife": "rife4.22",
    "rife-ncnn": "rife4.22-ncnn",
    "rife-tensorrt": "rife4.22-tensorrt",
    "rife-mps": "rife4.22-mps",
    "rife-rocm": "rife4.22-rocm",
}


# Trailing tokens that name a non-torch interpolation backend. "-lite" /
# "-heavy" are model variants, not backends, so they stay off this list.
_NON_TORCH_INTERP_BACKENDS = frozenset(
    {"tensorrt", "directml", "openvino", "ncnn", "vulkan"}
)


def _normalizeMethodAliases(args):
    drafts = stageDrafts(args)
    attributes = ("moblur_method",)
    if drafts is None:
        attributes = ("interpolate_method", "moblur_method")
    else:
        for draft in drafts:
            if draft.kind != "interpolate":
                continue
            current = draft.settings["method"]
            canonical = _BARE_RIFE_ALIASES.get(current)
            if canonical is not None:
                logging.info(
                    f"{draft.label}: '{current}' is an alias for '{canonical}'"
                )
                draft.settings["method"] = canonical
        syncStageGlobals(args, drafts)
    for attribute in attributes:
        current = getattr(args, attribute, None)
        canonical = _BARE_RIFE_ALIASES.get(current)
        if canonical is not None:
            logging.info(f"{attribute} '{current}' is an alias for '{canonical}'")
            setattr(args, attribute, canonical)


def _handleDepthSettings(args):
    if args.depth:
        logging.info("Depth enabled, audio processing will be disabled")
        cs.AUDIO = False

    isLimbo = args.depth_method.removeprefix("video_").split("-")[0].startswith("limbo")
    isMoGe = args.depth_method.startswith("moge3")

    # "openvino" belongs here too: it is not a separate backend, it is a
    # provider branch inside the same DepthDirectMLV2 class the "-directml"
    # methods use (src/factories/standalone.py), so it has the same constraint.
    # The --depth_batch clamp below already listed it. Limbo is exempt: its
    # ONNX backends export a graph at the quality's size themselves
    # (_shared.limboOnnxPath).
    backend = args.depth_method.split("-")[-1]
    if (
        args.depth_quality not in ["low"]
        and backend in ["tensorrt", "directml", "openvino"]
        and not isLimbo
        and not isMoGe
    ):
        logAndPrint(
            f"{args.depth_quality.upper()} depth estimation quality is incompatible "
            f"with the {backend} backend, defaulting to low quality",
            "yellow",
        )
        args.depth_quality = "low"

    # Normalize once so every later read is safe, including for args objects
    # built by other entrypoints that never define depth_batch.
    args.depth_batch = max(1, int(getattr(args, "depth_batch", 1)))

    if args.depth_batch > 1:
        backend = args.depth_method.split("-")[-1]
        if isMoGe:
            logAndPrint(
                "--depth_batch is not supported for MoGe-3 (voxel refinement is "
                "per frame), using 1",
                "yellow",
            )
            args.depth_batch = 1
        elif "video" in args.depth_method:
            logAndPrint(
                "--depth_batch is not supported for video depth methods, using 1",
                "yellow",
            )
            args.depth_batch = 1
        elif backend in ["directml", "openvino"]:
            logAndPrint(
                f"--depth_batch is not implemented for the {backend} depth backend, "
                f"using 1",
                "yellow",
            )
            args.depth_batch = 1
        elif isLimbo and backend == "tensorrt":
            # Limbo's ONNX bakes batch 1 into the graph, so the engine cannot be
            # built for more. The CUDA and MPS paths run the torch model and do
            # batch normally, hence the backend check rather than a blanket one.
            logAndPrint(
                f"--depth_batch is not supported for {args.depth_method} (the "
                "export is fixed at batch 1), using 1",
                "yellow",
            )
            args.depth_batch = 1


def _handleSegmentSettings(args):
    # Normalize once so every later read is safe, including for args objects
    # built by other entrypoints that never define segment_batch.
    args.segment_batch = max(1, int(getattr(args, "segment_batch", 1)))

    from src.cli.validation import validateSegmentMask

    validateSegmentMask(args)

    if args.segment_batch > 1:
        backend = args.segment_method.split("-")[-1]
        if backend in ["directml", "openvino"]:
            logAndPrint(
                f"--segment_batch is not implemented for the {backend} segmentation "
                f"backend, using 1",
                "yellow",
            )
            args.segment_batch = 1


def _applyImpliedFlags(args):
    """Resolve flags that turn other capabilities on or off.

    This runs before every guard that reads those capabilities. `--smooth_dedup`
    used to enable `--interpolate` from inside `_configureProcessingSettings`,
    which is late: the `--slowmo` and `--dynamic_scale` guards had already seen
    `interpolate=False` and silently switched themselves off.
    """
    if not getattr(args, "smooth_dedup", False):
        return

    # --smooth_dedup runs the duplicate detector itself and turns each dropped
    # frame into extra interpolation slots instead of shortening the video, so
    # the frame-dropping --dedup run must not take over.
    if args.dedup:
        logAndPrint(
            "--smooth_dedup handles duplicate frames itself, disabling --dedup",
            "yellow",
        )
        args.dedup = False

    drafts = stageDrafts(args)
    if drafts is not None:
        # The smooth stage is an interpolate stage, so syncing turns
        # --interpolate on.
        syncStageGlobals(args, drafts)
        return

    if not args.interpolate:
        logging.info("Auto-enabling --interpolate because --smooth_dedup was provided")
        args.interpolate = True


# Capabilities that run outside the frame loop, in the order main.py picks
# them (VideoProcessor._selectProcessingMethod).
_STANDALONE_CAPABILITIES = (
    "autoclip",
    "depth",
    "segment",
    "obj_detect",
    "stabilize",
    "moblur",
    "dedup",
)

# What --dedup refuses next to it: it stopped being a stage of the chain.
_DEDUP_ALONE_MESSAGE = (
    "--dedup runs on its own and cannot be combined with {stages}. To "
    "interpolate across duplicate frames use --smooth_dedup (it keeps the "
    "duration and the audio); to drop them, run --dedup as a separate pass "
    "first."
)


# Interpolation methods resample refuses, by name prefix: method -> why.
_RESAMPLE_REFUSED = {
    "maxine-": (
        "Maxine frame generation has not been verified to run as several "
        "instances at once, and each resample pass needs its own"
    ),
    # Measured on a 3s anime clip: 2 passes leave 52% of frames in animated
    # stretches held (source 53%; rife4.26: 6%). DRBA keeps the original
    # timing by design, so its "midpoint" of a held pair stays on the hold.
    "distildrba": (
        "DistilDRBA keeps the source's timing, so a pass leaves held drawings "
        "held; resample with a RIFE model instead, e.g. --interpolate rife4.26 "
        "resample=2"
    ),
}
# Backends that round every pass to 8 bits: drift grows with each pass.
_RESAMPLE_8BIT_SUFFIXES = ("-ncnn",)
_RESAMPLE_8BIT_MAX_PASSES = NCNN_MAX_RESAMPLE


def _resampleLabel(spec, chain):
    """``interpolate (rife4.26)`` when the chain has one interpolation, else
    ``interpolate #2 (rife4.26)`` / ``smooth_dedup (rife4.26)``."""
    single = sum(1 for other in chain if other.kind == "interpolate") == 1
    if single and not spec.smooth:
        return f"interpolate ({spec['method']})"
    return stageLabel(spec)


def _checkResample(args):
    """The resample rules (one hold-fixer per run, the first interpolation
    only), on the final chain and after the backend fallback, so a refused
    method is judged on the backend that will run. Raises
    :class:`CliValidationError`; prints the scene-cut and no-stage warnings.
    """
    chain = args.chain
    interpolations = [spec for spec in chain if spec.kind == "interpolate"]
    if not interpolations:
        for event in recordedEvents(args):
            if (
                isinstance(event, ChildEvent)
                and event.key == "resample"
                and not event.default
                and event.value
            ):
                logAndPrint(
                    f"{event.flag} {event.value} has no interpolation stage to "
                    "apply to; ignoring it. Add --interpolate (e.g. --interpolate "
                    f"rife4.26 1x resample={event.value} to resample at the "
                    "source frame rate).",
                    "yellow",
                )
                break
        return

    smooth = any(spec.smooth for spec in interpolations)
    for spec in interpolations:
        passes = spec.settings.get("resample", 0)
        if not passes:
            continue
        label = _resampleLabel(spec, chain)
        if smooth:
            raise CliValidationError(
                f"{label}: resample={passes} cannot be combined with "
                "--smooth_dedup. Both fix motion held on twos or threes: "
                "--smooth_dedup detects the duplicate frames and interpolates "
                "across them, resample re-times every frame without detecting "
                "anything. Use one of them."
            )
        if spec is not interpolations[0]:
            raise CliValidationError(
                f"{label}: resample={passes} is only allowed on the first "
                "interpolation, the one that still sees the source's held "
                f"drawings, and {_resampleLabel(interpolations[0], chain)} comes "
                "before it. Put resample= on the first --interpolate."
            )
        method = spec["method"]
        for prefix, reason in _RESAMPLE_REFUSED.items():
            if method.startswith(prefix):
                raise CliValidationError(
                    f"{label}: resample is not supported by {method}: {reason}."
                )
        if (
            method.endswith(_RESAMPLE_8BIT_SUFFIXES)
            and passes > _RESAMPLE_8BIT_MAX_PASSES
        ):
            raise CliValidationError(
                f"{label}: {method} rounds every pass to 8 bits, so resample is "
                f"limited to {_RESAMPLE_8BIT_MAX_PASSES} passes there (got "
                f"{passes})."
            )
        if not getattr(args, "scenechange", False):
            logAndPrint(
                f"{label}: resample morphs across scene cuts; add --scenechange "
                "to hold at cuts.",
                "yellow",
            )


def _resolveUpscaleBatch(drafts, compileMode="default"):
    """Run an upscale stage that cannot batch one frame at a time, with a warning.

    After the backend fallback, which may have moved the stage to a backend
    that does not batch. ``batch=1`` stages are left exactly as they are. A
    later stage that only inherited the batch from the one before it says so,
    since the user never typed a batch on it.
    """
    from src.pipeline.stages import upscaleBatchRefusal

    seen = False
    for draft in drafts:
        if draft.kind != "upscale":
            continue
        inherited = seen and "batch" not in draft.inline and "batch" not in draft.bound
        seen = True
        batch = int(draft.settings.get("batch", 1))
        if batch <= 1:
            continue
        method = draft.settings["method"]
        reason = upscaleBatchRefusal(method, draft.settings.get("customModel"))
        if (
            reason is None
            and compileMode != "default"
            and not method.endswith(("-tensorrt", "-kernel"))
        ):
            # A compiled model would recompile for the batch shape (minutes
            # under max-autotune), and nothing measured that combination.
            # TensorRT and -kernel methods are never compiled.
            reason = f"not with --compile_mode {compileMode}"
        if reason is None:
            continue
        asked = (
            f"the batch={batch} it inherits from the --upscale before it"
            if inherited
            else f"batch={batch}"
        )
        logAndPrint(
            f"{draft.label}: {asked} is not supported by {method} ({reason}); "
            "upscaling one frame at a time",
            "yellow",
        )
        draft.settings["batch"] = 1


def _checkTemporalFix(drafts):
    """temporalfix runs alone in its restore stage; a strength typed on a stage
    without it is ignored, with a warning.

    After the backend fallback, which may have renamed the method. A strength
    that only reached the stage as a default (a pre-stage --restore_strength,
    inheritance, a JSON form that sends every key) says nothing.
    """
    from src.pipeline.stages import (
        formatStrength,
        isTemporalFix,
        temporalFixAloneMessage,
    )

    for draft in drafts:
        if draft.kind != "restore":
            continue
        methods = list(draft.settings.get("methods", ()))
        temporal = [m for m in methods if isTemporalFix(m)]
        if temporal and len(methods) > 1:
            raise CliValidationError(
                f"{draft.label}: {temporalFixAloneMessage(temporal[0], methods)}"
            )
        if temporal:
            continue
        strength = formatStrength(draft.settings["strength"])
        if "strength" in draft.inline:
            shown = f"strength={strength}"
        elif "strength" in draft.bound:
            shown = f"{draft.bound['strength'][1]} {strength}"
        else:
            continue
        logAndPrint(
            f"{draft.label}: {shown} has no effect on this stage; only "
            "temporalfix uses a strength",
            "yellow",
        )


def _finalizeChain(args):
    """Set ``args.chain``, the per-kind booleans and the first-instance globals.

    Must run after :func:`_applyImpliedFlags` and every other enable/disable
    step, because it reads the final state. Also prints the resample warnings.
    Raises :class:`CliValidationError` for a standalone capability given more
    than one ``--resize``, ``--dedup`` next to a stage, a single-instance backend used twice, an upscale stage
    whose model cannot produce its factor (``span 4x``), an NCNN upscale
    stage whose package is not installed, and a resample= the chain cannot
    run (:func:`_checkResample`).
    """
    drafts = stageDrafts(args)
    if drafts is None:
        args.chain = ()
        return args.chain
    _resolveUpscaleBatch(drafts, getattr(args, "compile_mode", "default"))
    _checkTemporalFix(drafts)
    syncStageGlobals(args, drafts)

    standalone = next(
        (name for name in _STANDALONE_CAPABILITIES if getattr(args, name, False)),
        None,
    )
    if getattr(args, "dedup_frames", False) and standalone not in (None, "dedup"):
        # The first standalone capability runs, and it would write its video
        # (or cut list) into the .json path --dedup_frames named.
        raise CliValidationError(
            f"--dedup_frames lists the frames --dedup keeps and cannot be "
            f"combined with --{standalone}."
        )
    if getattr(args, "dedup_frames", False) and not getattr(args, "dedup", False):
        # --dedup_frames turns --dedup on (PARENT_FLAG_DEFAULTS); only
        # --smooth_dedup or an explicit "dedup": false leaves it off, and the
        # run would then write a video where a frame list was asked for.
        raise CliValidationError(
            "--dedup_frames lists the frames --dedup keeps, but --dedup is off"
            + (
                " (--smooth_dedup handles duplicate frames itself)."
                if getattr(args, "smooth_dedup", False)
                else "."
            )
        )
    resizes = [spec for spec in args.chain if spec.kind == "resize"]
    if standalone == "dedup" and len(resizes) < len(args.chain):
        # Every other standalone capability ignores the stages; --dedup was one
        # of them until now, so a chain that still names it must not silently
        # lose its upscale or interpolation.
        kinds = dict.fromkeys(
            f"--{spec.kind}" for spec in args.chain if spec.kind != "resize"
        )
        raise CliValidationError(_DEDUP_ALONE_MESSAGE.format(stages=", ".join(kinds)))
    if standalone and len(resizes) > 1:
        raise CliValidationError(
            f"--{standalone} runs outside the frame loop and takes at most one "
            f"--resize (the decoder applies it); got {len(resizes)}."
        )

    _checkResample(args)

    # A backend that cannot run as two live instances: refused here, naming
    # the stages, rather than when the second driver is built.
    from src.pipeline.instances import checkChainInstances

    try:
        checkChainInstances(args.chain)
    except ValueError as error:
        raise CliValidationError(str(error)) from None

    # A model that cannot produce its stage's factor: refused here, naming the
    # stage, after the backend fallback has settled each method, instead of at
    # model build (src/factories/upscale.py keeps the same check as a backstop).
    from src.model.registry import ncnnUpscaleRefusal, upscaleFactorRefusal

    for spec in args.chain:
        if spec.kind != "upscale":
            continue
        problem = upscaleFactorRefusal(
            spec["method"], spec["factor"], spec.settings.get("customModel")
        ) or ncnnUpscaleRefusal(spec["method"])
        if problem is not None:
            raise CliValidationError(f"{stageLabel(spec)}: {problem}")

    # A --mask that an interpolate stage or --moblur will read must be readable.
    from src.cli.validation import validateMaskPath

    validateMaskPath(args)
    return args.chain


# --dedup_sens / --smooth_dedup_sens as typed when the user leaves them alone.
_DEDUP_SENS_DEFAULT = 35


def _mapDedupSensitivity(method, sensitivity):
    """Map a 0-100 CLI sensitivity onto the threshold a detector backend wants.

    Shared by --dedup and --smooth_dedup: both drive the same detectors from
    src/factories/dedup.py, so they must agree on the scale.
    """
    if method in ["ssim", "ssim-cuda", "ssim-rocm"]:
        return 1.0 - (sensitivity / 1000)
    if method in ["vmaf", "vmaf-cuda", "vmaf-rocm"]:
        # VMAF is SSIM's "high == similar" scale times 100, so it needs the same
        # mapping. Passed through raw, a sensitivity of 35 became "any pair
        # scoring VMAF >= 35 is a duplicate" -- true of nearly every consecutive
        # pair -- and raising the flag made dedup *less* aggressive, the opposite
        # of what it does for every other method.
        return 100.0 - (sensitivity / 10.0)
    if method in ["flownets", "flownets-rocm", "flownets-kernel"]:
        # Mean |flow| of the raw FlowNetS output over the whole field. Holds
        # (encode noise, identical frames) score about 0.004-0.025; real motion
        # grows with the frame size (median 0.15 at 480p, 0.21-0.26 at 720p,
        # 0.33 at 1080p). The default 35 lands on 0.015, the largest value
        # measured to drop no visibly changed frame (mean >= 3/255) at 720p and
        # 1080p; s/100 put it at 0.35 and dropped a blink. Being a whole-frame
        # mean, it still cannot see small-area motion (a moving pupil).
        return sensitivity * 0.015 / 35
    if method in ("dedupnet", "dedupnet-kernel"):
        # No threshold: the model's calibration is in its weights.
        return sensitivity
    if method in ("block", "block-kernel"):
        # Largest 32px-block mean luma change on the 0-255 scale; the default
        # 35 lands on 5, the best single threshold measured across lossless to
        # CRF 36 encodes. Higher sensitivity -> larger change still a duplicate.
        return sensitivity / 7.0
    # MSE takes the raw value.
    return sensitivity


def _mapAutoclipSensitivity(method, sensitivity):
    """Map the 0-100 CLI sensitivity onto each autoclip backend's threshold.

    pyscenedetect: AdaptiveDetector's ``adaptive_threshold`` is a frame-score
    ratio whose usable range is roughly 0.5-6 (library default 3.0). The old
    ``100 - sens`` mapping put the DEFAULT sensitivity of 50 at threshold 50 —
    a value the ratio virtually never reaches — so a default autoclip run
    detected nothing, not even an artificial testsrc-to-smptebars hard cut.
    Map linearly so the default lands on the library default: 0 -> 6.0 (least
    sensitive), 50 -> 3.0, 100 -> 0.5 (floored; a zero threshold would cut on
    every frame).

    maxxvit / transnetv2 emit a cut probability, so the threshold is the
    inverted fraction: 50 -> 0.5. omnishotcut takes no threshold (its shot
    queries are argmax decisions) and ignores the value.
    """
    if method == "pyscenedetect":
        return max(0.5, 3.0 * (100.0 - float(sensitivity)) / 50.0)
    return float(1.0 - (float(sensitivity) / 100.0))


class _LegacyStage:
    """A namespace's global settings dressed as one stage, for callers that
    hand ``_configureProcessingSettings`` a namespace with no chain (tests,
    other entrypoints). The real run always has drafts."""

    def __init__(self, kind, settings, smooth=False):
        self.kind = kind
        self.settings = settings
        self.smooth = smooth
        self.label = "smooth_dedup" if smooth else kind
        self.repeated = False

    def flagName(self, legacy):
        return legacy


def _legacyStages(args):
    stages = []
    interpolate = {
        "method": getattr(args, "interpolate_method", "rife4.6"),
        "factor": getattr(args, "interpolate_factor", 2),
        "staticStep": getattr(args, "static_step", False),
        "dynamicScale": getattr(args, "dynamic_scale", False),
        "ensemble": getattr(args, "ensemble", False),
    }
    if getattr(args, "smooth_dedup", False):
        stages.append(
            _LegacyStage(
                "interpolate",
                {
                    **interpolate,
                    "detector": args.smooth_dedup_method,
                    "sens": args.smooth_dedup_sens,
                    "maxSpan": getattr(args, "smooth_dedup_max_span", 4),
                    "maxDiff": getattr(args, "smooth_dedup_max_diff", 40),
                },
                smooth=True,
            )
        )
    elif getattr(args, "interpolate", False):
        stages.append(_LegacyStage("interpolate", interpolate))
    return stages


def _writeLegacyStages(args, stages):
    for stage in stages:
        settings = stage.settings
        if stage.kind == "interpolate":
            if hasattr(args, "static_step"):
                args.static_step = settings["staticStep"]
            if hasattr(args, "dynamic_scale"):
                args.dynamic_scale = settings["dynamicScale"]
            if hasattr(args, "ensemble"):
                args.ensemble = settings["ensemble"]
        if stage.smooth:
            args.smooth_dedup_max_span = settings["maxSpan"]
            args.smooth_dedup_max_diff = settings["maxDiff"]
            args.smooth_dedup_method = settings["detector"]
            args.smooth_dedup_sens_raw = settings["sens"]
            args.smooth_dedup_sens = settings["threshold"]


def _resolveStaticStep(stage):
    """--static_step bakes an integer timestep ladder, so a fractional factor
    turns it off. Whole-valued floats count as whole: --interpolate_factor is a
    float flag, and testing the type turned --static_step off for every
    `--interpolate_factor 2` and every --json factor."""
    settings = stage.settings
    if settings.get("staticStep") and not float(settings["factor"]).is_integer():
        where = f" ({stage.label})" if stage.repeated else ""
        logging.info(
            f"Interpolate Factor is not a whole number, static step will be "
            f"disabled{where}"
        )
        settings["staticStep"] = False


def _resolveDynamicScale(stage):
    """--dynamic_scale is read by the RIFE torch arches only (src/rifearches/),
    i.e. by RifeCuda, RifeMPS and RifeROCm. The TensorRT / DirectML / OpenVINO
    / NCNN classes and the distildrba family never receive the flag,
    so leaving it set there was a silent no-op instead of an error. rife_elexor
    is caught later, in RifeCuda.handleModel -- its arch takes no such argument.
    """
    settings = stage.settings
    if not settings.get("dynamicScale"):
        return
    method = settings["method"]
    backend = method.rsplit("-", 1)[-1]
    where = f" on {stage.label}" if stage.repeated else ""
    if backend in _NON_TORCH_INTERP_BACKENDS:
        logAndPrint(
            f"--dynamic_scale is not supported by the {backend} interpolation "
            f"backend (CUDA, ROCm and MPS only), disabling it{where}",
            "yellow",
        )
        settings["dynamicScale"] = False
    elif not method.startswith("rife"):
        logAndPrint(
            f"--dynamic_scale is not supported by {method}, disabling it{where}",
            "yellow",
        )
        settings["dynamicScale"] = False


def _resolveFlipViews(stage):
    """rife4.26-ultra already averages four flipped views at a fixed scale, so
    --ensemble (a fifth, time-reversed pass) and --dynamic_scale have no place
    in it; the arch refuses the first and ignores the second."""
    settings = stage.settings
    if not settings["method"].startswith("rife4.26-ultra"):
        return
    where = f" on {stage.label}" if stage.repeated else ""
    for key, flag in (("ensemble", "--ensemble"), ("dynamicScale", "--dynamic_scale")):
        if settings.get(key):
            logAndPrint(
                f"{flag} is not supported by rife4.26-ultra, which already averages "
                f"four flipped views; disabling it{where}",
                "yellow",
            )
            settings[key] = False


def _resolveInterpolateFlags(stages):
    for stage in stages:
        if stage.kind == "interpolate":
            _resolveStaticStep(stage)
            _resolveDynamicScale(stage)
            _resolveFlipViews(stage)


def _configureProcessingSettings(args, cudaAvailable=_UNPROBED):
    if args.slowmo:
        cs.AUDIO = False
        logging.info("Slow motion enabled, audio processing disabled")

    drafts = stageDrafts(args)
    stages = drafts if drafts is not None else _legacyStages(args)

    _resolveInterpolateFlags(stages)
    # Motion blur's own RIFE reads the run-wide value too (main.py hands it to
    # MotionBlurPipeline), as it does --ensemble and --static_step.
    if (
        getattr(args, "dynamic_scale", False)
        and not args.interpolate
        and not getattr(args, "moblur", False)
    ):
        logging.warning("--dynamic_scale has no effect without --interpolate")
        args.dynamic_scale = False

    for stage in stages:
        if not stage.smooth:
            continue
        # --dedup is already forced off and --interpolate on, in
        # _applyImpliedFlags, ahead of every guard that reads them.
        #
        # The cap is how many source frames a gap's motion may be spread over:
        # a wider gap holds the previous drawing first and interpolates only its
        # last maxSpan frames. It is NOT a memory bound, and never was. What bounds memory is the
        # interpolation stage handing a gap on as it fills -- see
        # src/pipeline/executor.py:ExpandNode.collectLimit, which keeps a long
        # hold from holding the whole gap at once. 0 disables the cap (every run is
        # interpolated, however long); negatives normalize to 0 rather than
        # inverting the span comparison into "hold everything".
        settings = stage.settings
        settings["maxSpan"] = max(0, int(settings["maxSpan"]))
        # Largest per-pixel change (8-bit scale) a duplicate may have; 255 turns
        # the full-resolution check off. max_diff= refuses other values, the
        # long flag and JSON are clamped, with a warning: 0 would keep almost
        # every frame and silently turn smooth dedup off.
        maxDiff = int(settings["maxDiff"])
        settings["maxDiff"] = min(255, max(0, maxDiff))
        if settings["maxDiff"] != maxDiff:
            logAndPrint(
                f"{stage.flagName('smooth_dedup_max_diff')} {maxDiff} is outside "
                f"0-255; using {settings['maxDiff']}",
                "yellow",
            )

        # First CUDA guard in this function resolves the shared probe; every
        # later guard below reuses it instead of constructing its own checker.
        if cudaAvailable is _UNPROBED:
            cudaAvailable = _probeCudaAvailability()
        settings["detector"] = _downgradeCudaDetector(
            settings["detector"], stage.flagName("smooth_dedup_method"), cudaAvailable
        )
        if settings["detector"] in ("block", "block-kernel") and settings[
            "maxDiff"
        ] not in (40, 255):
            # The full-resolution guard only wraps the 224px detectors; block
            # already compares at full resolution (src/initializeModels.py).
            logAndPrint(
                f"{stage.flagName('smooth_dedup_max_diff')} {settings['maxDiff']} has "
                "no effect with the block detector; use --smooth_dedup_sens to "
                "change what counts as a duplicate",
                "yellow",
            )
        if settings["detector"] in ("dedupnet", "dedupnet-kernel"):
            # One fixed decision: neither knob reaches the model.
            if settings["maxDiff"] not in (40, 255):
                logAndPrint(
                    f"{stage.flagName('smooth_dedup_max_diff')} {settings['maxDiff']} "
                    "has no effect with the dedupnet detector",
                    "yellow",
                )
            if settings["sens"] != _DEDUP_SENS_DEFAULT:
                logAndPrint(
                    f"{stage.flagName('smooth_dedup_sens')} {settings['sens']:g} has no "
                    "effect with the dedupnet detector, which has one fixed decision",
                    "yellow",
                )

        # Duration is preserved, so audio stays in sync and is left enabled.
        settings["threshold"] = _mapDedupSensitivity(
            settings["detector"], settings["sens"]
        )
        logging.info(
            f"New smooth_dedup sensitivity for {settings['detector']} is: {settings['threshold']}"
        )

    if getattr(args, "dedup", False):
        # The run drops frames and keeps the frame rate, so the source audio
        # no longer fits.
        cs.AUDIO = False
        logging.info("Deduplication enabled, audio processing disabled")
        # Before the sensitivity mapping, which is grouped by metric and so
        # unaffected by the swap.
        if cudaAvailable is _UNPROBED:
            cudaAvailable = _probeCudaAvailability()
        args.dedup_method = _downgradeCudaDetector(
            args.dedup_method, "dedup_method", cudaAvailable
        )
        # dedup_sens_raw keeps the typed value: output naming reads it, and a
        # second pass through here maps from it again instead of from the
        # mapped value.
        typed = getattr(args, "dedup_sens_raw", None)
        if typed is None:
            typed = args.dedup_sens
        args.dedup_sens_raw = typed
        args.dedup_sens = _mapDedupSensitivity(args.dedup_method, typed)
        if (
            args.dedup_method in ("dedupnet", "dedupnet-kernel")
            and typed != _DEDUP_SENS_DEFAULT
        ):
            logAndPrint(
                f"--dedup_sens {typed:g} has no effect with the dedupnet detector, "
                "which has one fixed decision",
                "yellow",
            )
        logging.info(
            f"New dedup sensitivity for {args.dedup_method} is: {args.dedup_sens}"
        )

    if drafts is not None:
        syncStageGlobals(args, drafts)
    else:
        _writeLegacyStages(args, stages)

    if getattr(args, "stabilize", False) and args.stabilize_method in (
        "dut",
        "dut-rocm",
        "dut-kernel",
    ):
        # DUT initializes four torch models on torch.device("cuda") (HIP on
        # ROCm); same visible-downgrade contract as the CUDA frame comparators
        # above. A failed probe (None, no torch at all) counts as unavailable
        # and falls back, matching the old try/except here.
        if cudaAvailable is _UNPROBED:
            cudaAvailable = _probeCudaAvailability()
        if not cudaAvailable:
            logAndPrint(
                f"stabilize_method {args.stabilize_method} requires CUDA/ROCm, "
                "falling back to classic",
                "yellow",
            )
            args.stabilize_method = "classic"

    if args.autoclip:
        args.autoclip_sens = _mapAutoclipSensitivity(
            args.autoclip_method, args.autoclip_sens
        )
        logging.info(
            f"New autoclip sensitivity for {args.autoclip_method} is: {args.autoclip_sens}"
        )

    # Streaming scene-cut skip for the interpolation path and for motion blur.
    # Map the 0-100 sensitivity to a per-method threshold (see
    # src/sceneChange/detector.py for the compare direction of each metric).
    # Only meaningful with --interpolate or --moblur.
    args.scenechange_threshold = None
    if getattr(args, "scenechange", False):
        if not args.interpolate and not getattr(args, "moblur", False):
            logging.warning(
                "--scenechange has no effect without --interpolate or --moblur; "
                "disabling it"
            )
            args.scenechange = False
        else:
            method = args.scenechange_method
            sens = args.scenechange_sens
            # Device guard: the default (ssim-cuda) and the other CUDA/TensorRT
            # detectors initialize on torch.device("cuda"); downgrade to a
            # CPU/DML equivalent when CUDA is unavailable (CPU/MPS boxes) so
            # enabling --scenechange there does not crash at detector init. The
            # threshold formula is grouped by metric, so remapping here first is
            # threshold-neutral. A failed probe (None, no torch at all) also
            # downgrades instead of raising out of the checker construction,
            # which the old unguarded probe did on a bare CI venv.
            if cudaAvailable is _UNPROBED:
                cudaAvailable = _probeCudaAvailability()
            if not cudaAvailable:
                downgrade = {
                    "ssim-cuda": "ssim",
                    "mse-cuda": "mse",
                    "ssim-rocm": "ssim",
                    "mse-rocm": "mse",
                    "maxxvit-tensorrt": "maxxvit-directml",
                    "maxxvit-kernel": "maxxvit-directml",
                    "transnetv2-kernel": "transnetv2",
                    "omnishotcut-kernel": "omnishotcut",
                }
                if method in downgrade:
                    logging.warning(
                        f"CUDA unavailable; --scenechange {method} -> "
                        f"{downgrade[method]}"
                    )
                    method = downgrade[method]
                    args.scenechange_method = method
            if method in ("ssim", "ssim-cuda", "ssim-rocm"):
                # cut when ssim < threshold; higher sensitivity -> higher threshold
                args.scenechange_threshold = sens / 100.0
            elif method in ("mse", "mse-cuda", "mse-rocm"):
                # cut when mse > threshold; higher sensitivity -> lower threshold
                args.scenechange_threshold = (100.0 - sens) * 50.0
            elif method in ("maxxvit-tensorrt", "maxxvit-directml", "maxxvit-kernel"):
                # cut when cut-prob > threshold; mirrors autoclip maxxvit mapping
                args.scenechange_threshold = 1.0 - (sens / 100.0)
            elif method in PREPASS_METHODS:
                # The autoclip detectors, run over the whole input before the
                # first frame: the same sensitivity scale as --autoclip_sens.
                args.scenechange_threshold = _mapAutoclipSensitivity(method, sens)
                if method.startswith("omnishotcut"):
                    logging.info(
                        "omnishotcut makes its own cut decisions; "
                        "--scenechange_sens has no effect on it"
                    )
            else:
                raise ValueError(f"Unsupported scene-cut method: {method}")
            logging.info(
                f"scenechange threshold for {method} is: {args.scenechange_threshold}"
            )

    if args.compile_mode != "default":
        logging.info(
            f"Pytorch Compile mode is set to {args.compile_mode}, this will increase startup time and memory usage and may lead to instability with some models"
        )


def _adjustMethodsBasedOnCuda(
    args, availableModels=None, methodChoices=None, parser=None, cudaChecker=_UNPROBED
):
    """Rewrite CUDA-only methods to sibling backends when CUDA is unavailable.

    `parser` is the live startup parser: its choice lists decide whether a
    non-CUDA sibling exists, so it is reused here instead of building a second
    parser. `cudaChecker` is the shared startup probe (a CudaChecker, or None
    when the probe failed); omitted, it probes once here, so direct callers
    keep working.
    """
    supportsCuda = getattr(args, "supportsCuda", None)

    preferRocm = False
    if supportsCuda is None:
        from src.infra.isCudaInit import detectGPUArchitecture

        if cudaChecker is _UNPROBED:
            # None without torch at all (a bare CI venv): without a usable
            # torch.cuda there is no CUDA path, so fall back.
            cudaChecker = _probeCudaChecker()

        needsFallback = False
        if cudaChecker is not None and cudaChecker.cudaAvailable:
            if cudaChecker.rocmAvailable:
                # ROCm/HIP torch on AMD: torch.cuda works, but NVML/nvidia-smi
                # see no NVIDIA GPU, so detectGPUArchitecture would report
                # "not modern" and needlessly downgrade to DirectML. The CUDA
                # paths run via HIP; explicit -rocm picks stay as-is.
                logging.info("ROCm/HIP torch detected; keeping CUDA-capable methods")
            else:
                isModernGPU, gpuName, computeCap = detectGPUArchitecture()
                if not isModernGPU:
                    logAndPrint(
                        f"Detected {gpuName} (compute capability: {computeCap}). "
                        f"This GPU may not support modern CUDA kernels. "
                        f"Automatically switching to DirectML/NCNN backends for compatibility.",
                        "yellow",
                    )
                    needsFallback = True
        else:
            needsFallback = True
            try:
                from src.infra.isCudaInit import isRocmTorch

                # No usable torch.cuda at all; still prefer -rocm siblings in
                # the message ordering if the torch build is HIP (e.g. AMD box
                # where HIP init failed) — the suggestions stay honest.
                preferRocm = bool(isRocmTorch())
            except Exception:
                preferRocm = False
    else:
        needsFallback = not supportsCuda

    if needsFallback:
        from src.infra.backendFallback import applyBackendFallbacks

        if availableModels is None:
            from src.model import registry

            availableModels = registry.modelsList()

        if methodChoices is None:
            if parser is not None:
                # The CLI choices, not the weight registry, decide whether a
                # non-CUDA sibling exists (see fallbackMethod's docstring).
                from src.cli.parser import capabilityMethods

                methodChoices = capabilityMethods(parser)
            else:
                # Back-compat for direct calls without a parser (tests).
                from src.cli.parser import _buildParser, capabilityMethods

                methodChoices = capabilityMethods(_buildParser("."))

        drafts = stageDrafts(args)
        onMacos = cs.SYSTEM == "Darwin"
        applyBackendFallbacks(
            args,
            availableModels,
            preferMps=onMacos,
            methodChoices=methodChoices,
            preferRocm=preferRocm,
            stages=drafts,
        )
        if drafts is not None:
            syncStageGlobals(args, drafts)


def _encodeMethodAction(parser):
    for action in getattr(parser, "_actions", ()):
        if action.dest == "encode_method":
            return action
    return None


def _opensWithout(dryOpen, kwargs, extension) -> bool:
    """Whether the encoder opens once TAS's own colour options are left out."""
    try:
        dryOpen(kwargs, extension)
    except Exception:
        return False
    return True


def _openedWithoutFilters(dryOpen, kwargs, extension, error):
    """What the encoder opened with once a size-dependent -vf graph is left out.

    libavfilter could not set the graph up for the small test frame, which a
    graph written for the real frames (crop=1280:536) cannot be. When
    everything but the graph opens, the graph is settled at the run's real
    size, still before any model loads (encoderProbe.checkRunSize, called
    from VideoProcessor.start). None when the refusal stands.
    """
    if not kwargs.get("filters") or "could not be configured" not in str(error):
        return None
    bare = {key: value for key, value in kwargs.items() if key != "filters"}
    try:
        return dryOpen(bare, extension) or {}
    except Exception:
        return None


def resolveCustomEncoder(args, parser, hooks=None, dryOpen=None):
    """Turn --custom_encoder into the ``custom:`` encode method, or refuse it.

    Three layers, all before any model loads: the grammar
    (src/io/encoderString.py), its vocabulary against the installed nelux
    (which encoders, options, pixel formats, filters and muxer options exist),
    and an open of the encoder, with one test frame, into the container the
    run will write (a graph or codec that depends on the frame size is opened
    again at the real size by encoderProbe.checkRunSize).
    On success ``args.encode_method`` carries the string, so every writer and
    path rule sees it through the one slot they already read.

    ``hooks`` and ``dryOpen`` default to nelux's (src/io/encoderProbe.py).
    Raises ``CliValidationError`` with the message to show.
    """
    text = str(getattr(args, "custom_encoder", "") or "").strip()
    if not text:
        return None

    from src.io.encoderProbe import NELUX_TOO_OLD_MESSAGE, EncoderProbeUnavailable
    from src.io.encoderString import (
        EncoderStringError,
        describeKwargs,
        parseEncoderString,
        registerSpec,
    )
    from src.io.inputOutputHandler import (
        EXTENSIONS,
        OUTPUT_FILE_EXTENSIONS,
        _resolveExtension,
        isSingleImageInput,
        isUrlInput,
    )

    if getattr(args, "autoclip", False):
        logAndPrint(
            "--custom_encoder is ignored with --autoclip, which writes a cut "
            "list and no video.",
            "yellow",
        )
        return None
    if getattr(args, "segment", False):
        logAndPrint(
            "--custom_encoder is ignored with --segment: a matte is always "
            "ProRes 4444 with alpha.",
            "yellow",
        )
        return None
    if getattr(args, "dedup_frames", False):
        logAndPrint(
            "--custom_encoder is ignored with --dedup_frames, which writes a "
            "frame list and no video.",
            "yellow",
        )
        return None
    source = str(getattr(args, "input", "") or "")
    # The same test normalizeInputArgs makes: a ';' list is a single-image run
    # only when every entry is a still. On the joined list's last suffix,
    # "clip.mp4;still.png" dropped the encoder for the video too.
    if (
        source
        and not isUrlInput(source)
        and isSingleImageInput(source)
        and all(
            part.lower().endswith((".png", ".jpg", ".jpeg"))
            for part in source.split(";")
        )
    ):
        logAndPrint(
            "--custom_encoder is ignored for a single image: it is written as a PNG.",
            "yellow",
        )
        return None

    action = _encodeMethodAction(parser)
    if hooks is None:
        from src.io.encoderProbe import neluxHooks

        try:
            hooks = neluxHooks(tuple(getattr(action, "choices", None) or ()))
        except EncoderProbeUnavailable as error:
            raise CliValidationError(str(error)) from None

    output = str(getattr(args, "output", "") or "")
    outputExt = os.path.splitext(output)[1].lower()
    container = None
    if output.lower().endswith(tuple(OUTPUT_FILE_EXTENSIONS)):
        if outputExt not in EXTENSIONS:
            raise CliValidationError(
                f"--custom_encoder writes video files, which --output {output} "
                f"is not. Name one of: {', '.join(EXTENSIONS)}; for an image "
                "sequence use --encode_method png or jpeg."
            )
        container = outputExt

    baseMethod = args.encode_method
    try:
        spec = parseEncoderString(
            text, hooks, baseMethod=baseMethod, container=container
        )
    except EncoderStringError as error:
        raise CliValidationError(str(error)) from None

    default = getattr(action, "default", "x264")
    if spec.namedBase and baseMethod != default and spec.preset != baseMethod:
        logAndPrint(
            f"--custom_encoder names its own encoder ({spec.preset or spec.codec}), "
            f"so --encode_method {baseMethod} is not used.",
            "yellow",
        )

    from src.io.encodingSettings import matchNeluxEncoder

    method = registerSpec(spec)
    bitDepth = getattr(args, "bit_depth", "8bit")
    grayscale = bool(getattr(args, "depth", False))
    try:
        kwargs = matchNeluxEncoder(method, bitDepth, grayscale)
    except EncoderStringError as error:
        raise CliValidationError(str(error)) from None
    pixelFormat = kwargs.get("pixel_format")
    pixelInfo = hooks.describePixelFormat(str(pixelFormat)) if pixelFormat else None
    bits = int((pixelInfo or {}).get("bits", 8))
    if bitDepth == "16bit" and pixelInfo is not None:
        if (
            bits <= 8
            and spec.pixelFormat is None
            and spec.depthBits is None
            and spec.preset is None
        ):
            logAndPrint(
                f"--custom_encoder: {spec.codec} has no format deeper than "
                f"8 bits, so the 16-bit frames are encoded as {pixelFormat}.",
                "yellow",
            )
    elif (
        bitDepth != "16bit"
        and bits > 8
        and (spec.pixelFormat is not None or spec.depthBits is not None)
    ):
        logAndPrint(
            f"--custom_encoder: {pixelFormat} is a {bits}-bit format but the "
            "frames are 8-bit; add --bit_depth 16bit to carry full precision.",
            "yellow",
        )

    args.encode_method = method
    extension = container
    if extension is None:
        local = source if source and os.path.isfile(source) else None
        extension = _resolveExtension(args, local)

    if dryOpen is None:
        from src.io.encoderProbe import dryOpen
    # Probed with the colour options the writer adds, so an encoder that
    # refuses them (mjpeg and limited range) stops here.
    from src.io.encoderProbe import customColour
    from src.io.encodingSettings import colorSpaceOptions

    colourOptions = customColour(
        kwargs, colorSpaceOptions({}), grayscale, hooks.describePixelFormat
    )[0]
    probeKwargs = {**kwargs, "options": {**colourOptions, **kwargs["options"]}}
    try:
        opened = dryOpen(probeKwargs, extension)
    except TypeError:
        raise CliValidationError(NELUX_TOO_OLD_MESSAGE) from None
    except ValueError as error:
        opened = _openedWithoutFilters(dryOpen, probeKwargs, extension, error)
        if opened is None:
            message = f"--custom_encoder: {error}"
            if colourOptions and _opensWithout(dryOpen, kwargs, extension):
                tags = " ".join(
                    f"-{key} {value}" for key, value in colourOptions.items()
                )
                message += (
                    f" {spec.codec} does not open with the colour tags TAS adds "
                    f"for {pixelFormat} ({tags}); name the ones it takes, e.g. "
                    "-color_range pc."
                )
            raise CliValidationError(message) from None
    openedFormat = (opened or {}).get("pixel_format")
    if openedFormat and pixelFormat and openedFormat != pixelFormat:
        raise CliValidationError(
            f"--custom_encoder: {spec.codec} opened with {openedFormat} "
            f"instead of the {pixelFormat} asked for."
        )

    line = describeKwargs(kwargs)
    if spec.audioOff or extension == ".gif" or spec.codec == "gif":
        cs.AUDIO = False
        line += " | no audio"
    logAndPrint(line, "green")
    return spec


def _installFfmpegShared():
    """Install ffmpeg_shared/ as part of ``--download_requirements``.

    TAS itself only needs it for yt-dlp (installed on the first URL input), but
    the After Effects panel's Auto Cut review and Media Browser previews run
    ``ffmpeg_shared/ffprobe`` and ``ffmpeg``, and its installer runs this flag.
    Idempotent (ensureFFMPEG skips a current install). A failure only warns:
    the requirements are installed, and the URL path retries. Not on macOS,
    where TAS installs no FFmpeg of its own (ensureFFMPEG would run
    ``brew install ffmpeg`` and still leave ffmpeg_shared/ empty).
    """
    if cs.SYSTEM == "Darwin":
        return
    try:
        from src.infra.getFFMPEG import ensureFFMPEG

        ensureFFMPEG()
    except Exception as e:
        logging.exception("Failed to install FFmpeg into ffmpeg_shared")
        logAndPrint(
            f"Could not install FFmpeg into ffmpeg_shared ({e}). The panel's "
            "Auto Cut review and previews need it; run --download_requirements "
            "again to retry.",
            "yellow",
        )


def prepareRuntimeArgs(args, outputPath, parser):
    from src.version import __version__

    args.png_passthrough = False
    args.single_image_input = False

    if args.list_methods is not None:
        from src.cli.parser import _listMethods

        sys.exit(_listMethods(parser, args.list_methods))

    config = CliConfig.fromArgs(args, parser, sys.argv[1:])
    args = config.args
    cs.TRT_OPT_LEVEL = args.trt_opt_level

    if args.download_requirements is not None:
        from src.infra.dependencyHandler import DependencyChecker

        _handleDependencies(args)
        selectedProfile = _resolveRequestedProfile(
            args.download_requirements, args.dependency_profile
        )

        checker = DependencyChecker()
        if not checker.installProfile(selectedProfile):
            sys.exit(1)

        _installFfmpegShared()

        logAndPrint(
            "All required libraries have been downloaded, you can now run the script freely.",
            "green",
        )
        sys.exit()

    if args.cleanup:
        from src.infra.dependencyHandler import (
            DependencyChecker,
            getDependencyProfile,
            getRequirementsFileForProfile,
            profileRuntimePackages,
            uninstallDependencies,
        )

        checker = DependencyChecker()
        storedProfile = checker.loadStoredProfile()

        if storedProfile:
            try:
                extension = getRequirementsFileForProfile(storedProfile)
            except ValueError:
                storedProfile = None

        if not storedProfile:
            from src.infra.isCudaInit import (
                detectGPUArchitecture,
                detectNVidiaGPU,
                detectRocmGPU,
            )

            isNvidia = detectNVidiaGPU()
            supportsCuda = False
            if isNvidia:
                supportsCuda, _, _ = detectGPUArchitecture()
            try:
                isRocm = detectRocmGPU()
            except Exception:
                isRocm = False
            storedProfile = getDependencyProfile(cs.SYSTEM, supportsCuda, isRocm)
            extension = getRequirementsFileForProfile(storedProfile)

        success, message = uninstallDependencies(
            extension=extension,
            extraPackages=profileRuntimePackages(storedProfile),
        )
        checker.clearCache()

        logging.info(message)

        if success:
            logAndPrint(
                "Dependencies from the selected runtime profile were uninstalled.",
                "green",
            )
            sys.exit()
        else:
            logAndPrint(
                "Failed to uninstall dependencies, please check the logs for more details",
                "red",
            )
            logging.error("Failed to uninstall dependencies")
            print(message)
            sys.exit(1)

    # Parsed (JSON merged, chain built) and torch not imported yet: a run that
    # will open CUDA has the driver make its context while torch imports.
    from src.infra.cudaWarmup import startCudaContextWarmup

    startCudaContextWarmup(args)

    logging.info("============== Version ==============")
    logging.info(f"TAS: {__version__}\n")

    logging.info("============== Arguments ==============")
    for name, value in vars(args).items():
        if name in config.providedOptions and value not in (None, "", "none"):
            logging.info(f"{name.upper()}: {value}")

    if not args.benchmark:
        from src.infra.checkSpecs import checkSystem

        checkSystem()

    if args.preview and args.benchmark:
        logAndPrint(
            "Preview cannot be enabled in benchmark mode, disabling preview",
            "yellow",
        )
        args.preview = False

    if args.ae:
        logging.info("After Effects interface detected")
        cs.ADOBE = True
        from src.server.aeComms import startServerInThread

        def reportAeServerFailure(error):
            logging.error(f"Failed to start AE comms server: {error}")
            logAndPrint(f"Failed to start AE comms server: {error}", "red")

        # The bind is checked in the background: startup does not wait the
        # ~0.1 s the server child needs to boot and report.
        try:
            startServerInThread(host=args.ae, onFailure=reportAeServerFailure)
        except Exception as e:
            reportAeServerFailure(e)

    logging.info("\n============== Arguments Checker ==============")
    _handleDependencies(args)

    _applyImpliedFlags(args)

    if args.slowmo and not args.interpolate:
        logAndPrint(
            "Slow motion is enabled but interpolation is not, disabling slowmo",
            "yellow",
        )
        args.slowmo = False

    _normalizeMethodAliases(args)

    # One CUDA probe for the whole startup: the dedup, smooth-dedup,
    # stabilize and scenechange guards plus the backend fallback below used to
    # construct one CudaChecker each. None means the probe itself failed -- no
    # torch at all, e.g. a bare CI venv -- which the guards treat as "no CUDA"
    # (the dedup guards leave CUDA picks alone rather than rewriting them on
    # a failed probe).
    # A run that uses no torch (runNeedsTorch) is not probed: None, as for a
    # bare venv, leaves every CUDA pick alone.
    cudaChecker = _probeCudaChecker() if runNeedsTorch(args) else None
    cudaAvailable = bool(cudaChecker.cudaAvailable) if cudaChecker is not None else None

    _configureProcessingSettings(args, cudaAvailable=cudaAvailable)

    _adjustMethodsBasedOnCuda(args, parser=parser, cudaChecker=cudaChecker)

    # Again, on the backend the fallback settled: `--interpolate rife4.26
    # dynamic_scale` without CUDA became rife4.26-directml with the flag still
    # set (a silent no-op the Order line advertised), where the same method
    # typed outright drops it with a warning.
    drafts = stageDrafts(args)
    _resolveInterpolateFlags(drafts if drafts is not None else _legacyStages(args))

    # After the CUDA fallback, so the quality/batch clamps see the backend that
    # will actually run rather than the one the user typed. Before this move, a
    # CUDA-less box running `--depth --depth_quality high` passed the clamp (the
    # method was still "small_v2"), and the fallback then rewrote it to
    # "small_v2-directml" with depth_quality still "high".
    _handleDepthSettings(args)

    _handleSegmentSettings(args)

    if args.bit_depth == "16bit" and args.segment:
        logging.error(
            "16bit input is not supported with segmentation, defaulting to 8bit"
        )
        args.bit_depth = "8bit"

    if args.output:
        outDir = os.path.dirname(os.path.abspath(args.output))
        if outDir and not os.path.exists(outDir):
            os.makedirs(outDir, exist_ok=True)

    try:
        resolveCustomEncoder(args, parser)
    except CliValidationError as e:
        logAndPrint(str(e), "red")
        sys.exit(1)

    if args.encode_method == "gif" or args.encode_method in SEQUENCE_EXTENSIONS:
        logging.info(
            f"Encoding method is set to {args.encode_method}, disabling audio processing"
        )
        cs.AUDIO = False

    try:
        keepGoing = normalizeInputArgs(
            args, outputPath, isAnyOtherProcessingMethodEnabled(args)
        )
    except InputNormalizationError as e:
        logging.error(str(e))
        logAndPrint(str(e), "red")
        sys.exit(1)
    if not keepGoing:
        # The URL download was the whole job and it is done.
        sys.exit()

    try:
        warning = applyRuntimeValidation(args)
    except CliValidationError as e:
        logAndPrint(str(e), "red")
        sys.exit(1)
    if warning:
        logAndPrint(warning, "yellow")
        logging.info(warning)

    # Last enable/disable step is done: the chain reads the final enabled set.
    try:
        _finalizeChain(args)
    except CliValidationError as e:
        logAndPrint(str(e), "red")
        sys.exit(1)

    logging.info(
        f"[DEBUG] Before processing check - args.interpolate: {args.interpolate}"
    )

    # Every "this mode disables audio" rule has run by now, so freeze the intent.
    # getVideoMetadata re-derives cs.AUDIO from it per video.
    cs.AUDIO_REQUESTED = cs.AUDIO

    if not isAnyOtherProcessingMethodEnabled(args) and not args.png_passthrough:
        logAndPrint(
            "No processing methods specified, make sure to use enabler arguments like --upscale, --interpolate, etc.",
            "red",
        )
        sys.exit(1)

    return args
