import argparse
import os
import sys
from difflib import get_close_matches

from src.cli.stageOrder import SceneChangeAction, childFlag, removedFlag, stageFlag
from src.io.getVideoMetadata import parseTrimArg
from src.version import __version__


def _supportsColorStdout():
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if not hasattr(sys.stdout, "isatty") or not sys.stdout.isatty():
        return False
    if sys.platform == "win32":
        try:
            return sys.getwindowsversion().build >= 14393
        except Exception:
            return False
    return True


def str2bool(arg):
    if isinstance(arg, bool):
        return arg
    # A JSON config's 0/1, which the switches (--ensemble, ...) already take.
    if isinstance(arg, int) and arg in (0, 1):
        return bool(arg)
    if arg.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif arg.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


# Every --scenechange detector. The ssim, mse and maxxvit ones score one pair of
# frames inside the frame loop; transnetv2 and omnishotcut are autoclip detectors, which scan
# the whole input before the first frame (src/sceneChange/prepass.py).
# --autoclip's pyscenedetect is not one of them: full-size CPU decode, and its
# minimum scene length misses a cut right after an in point.
SCENECHANGE_METHODS = (
    "ssim",
    "ssim-cuda",
    "ssim-rocm",
    "mse",
    "mse-cuda",
    "mse-rocm",
    "maxxvit-tensorrt",
    "maxxvit-directml",
    "transnetv2",
    "transnetv2-rocm",
    "omnishotcut",
    "omnishotcut-rocm",
    "maxxvit-kernel",
    "transnetv2-kernel",
    "omnishotcut-kernel",
)
SCENECHANGE_DEFAULT_METHOD = "ssim-cuda"


def sceneChangeMethod(value):
    """``--scenechange``'s optional value: a detector name, never an on/off word."""
    try:
        str2bool(value)
    except argparse.ArgumentTypeError:
        return value
    raise argparse.ArgumentTypeError(
        f"--scenechange takes a detector name, not {value!r}: type --scenechange "
        "alone to turn it on and leave it out for off"
    )


def resampleCount(value):
    """--interpolate_resample's converter: a whole number of passes, 0-6."""
    from src.cli.stageValues import resamplePasses

    try:
        return resamplePasses(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def restoreStrength(value):
    """--restore_strength's converter: temporalfix's strength, 0-3."""
    from src.cli.stageValues import temporalFixStrength

    try:
        return temporalFixStrength(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def upscaleBatch(value):
    """--upscale_batch's converter: a whole number of frames, 1-16."""
    from src.cli.stageValues import upscaleBatchSize

    try:
        return upscaleBatchSize(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def customEncoderString(value):
    """--custom_encoder's converter: the string itself, once it splits.

    Only the quoting is checked here; what the words mean depends on the
    installed encoders and is resolved by the validator.
    """
    from src.io.encoderString import tokenize

    # A config file may hold a non-string: false and null mean "not set";
    # anything else was not meant as encoder settings.
    if value is None or value is False:
        return ""
    if not isinstance(value, str):
        raise argparse.ArgumentTypeError(
            f"expected one string of encoder settings, got {value!r}"
        )
    text = value.strip()
    try:
        tokenize(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return text


def encodeMethodName(value):
    """--encode_method's converter: name the replacement for a removed name.

    `<method>_nelux` picked the in-process encoder while the FFmpeg writer
    existed; every encoder is in-process now, under its plain name only.
    """
    if isinstance(value, str) and value.endswith("_nelux"):
        raise argparse.ArgumentTypeError(
            f"'{value}' was removed; every encoder runs in-process now, use "
            f"'{value.removesuffix('_nelux')}'"
        )
    return value


class DidYouMeanArgumentParser(argparse.ArgumentParser):
    """Custom ArgumentParser that provides "did you mean?" suggestions for invalid choices."""

    def getSuggestions(self, invalidValue, validChoices, maxSuggestions=5):
        choices = {choice.lower(): choice for choice in validChoices}
        matches = get_close_matches(
            invalidValue.lower(), choices, n=maxSuggestions, cutoff=0.3
        )
        return [choices[match] for match in matches]

    def _palette(self):
        useColor = _supportsColorStdout()

        def code(c):
            return c if useColor else ""

        return {
            "RED": code("\x1b[1;31m"),
            "YELLOW": code("\x1b[1;33m"),
            "GREEN": code("\x1b[1;32m"),
            "CYAN": code("\x1b[1;36m"),
            "DIM": code("\x1b[2m"),
            "RESET": code("\x1b[0m"),
        }

    @staticmethod
    def _formatChoiceList(choices):
        """Every choice, grouped by backend suffix and wrapped to the terminal."""
        import textwrap

        try:
            width = os.get_terminal_size().columns
        except ValueError, OSError:
            width = 100
        width = min(max(width, 60), 120)

        groups = TASHelpFormatter._group_choices(choices)
        labelWidth = 0 if len(groups) == 1 else max(len(b) for b in groups) + 3
        body = max(width - 4 - labelWidth, 30)

        lines = []
        for backend, items in groups.items():
            label = "" if labelWidth == 0 else f"{f'[{backend}]':<{labelWidth}}"
            wrapped = textwrap.wrap(
                ", ".join(repr(i) for i in items),
                width=body,
                break_long_words=False,
                break_on_hyphens=False,
            )
            for index, chunk in enumerate(wrapped):
                lines.append((label if index == 0 else " " * labelWidth) + chunk)
        return lines

    def _collectOptionStrings(self):
        options = []
        for action in self._actions:
            options.extend(action.option_strings)
        return options

    def _suggestOptions(self, invalidOption, validOptions, maxSuggestions=3):
        isLong = invalidOption.startswith("--")
        invalidCore = invalidOption.lstrip("-")
        options = {
            option.lstrip("-").lower(): option
            for option in validOptions
            if option.startswith("--") == isLong
        }
        matches = get_close_matches(
            invalidCore.lower(), options, n=maxSuggestions, cutoff=0.4
        )
        return [options[match] for match in matches]

    def _suggestOptionNames(self, message):
        tokens = message[len("unrecognized arguments:") :].split()
        badOptions = [t for t in tokens if t.startswith("-") and len(t) > 1]
        if not badOptions:
            return False

        validOptions = self._collectOptionStrings()
        c = self._palette()

        print(
            f"\n  {c['RED']}Error:{c['RESET']} unrecognized "
            f"{'option' if len(badOptions) == 1 else 'options'}: "
            f"{c['RED']}{' '.join(badOptions)}{c['RESET']}",
            file=sys.stderr,
        )

        for bad in badOptions:
            core = bad.split("=", 1)[0]
            suggestions = self._suggestOptions(core, validOptions)
            if suggestions:
                print(
                    f"\n  {c['YELLOW']}Did you mean:{c['RESET']} "
                    f"{c['GREEN']}{', '.join(suggestions)}{c['RESET']} "
                    f"{c['DIM']}(instead of '{core}'){c['RESET']}",
                    file=sys.stderr,
                )

        print(
            f"\n  {c['CYAN']}Tip:{c['RESET']} {c['DIM']}run "
            f"'main.py --help' for the full option list.{c['RESET']}",
            file=sys.stderr,
        )

        sys.exit(2)

    def error(self, message):
        if "invalid choice:" in message and "choose from" in message:
            import re

            match = re.search(
                r"argument (--?[\w-]+):\s*invalid choice:\s*'([^']+)'\s*\(choose from\s*(.+)\)",
                message,
            )

            if match:
                argName = match.group(1)
                invalidValue = match.group(2)
                choicesStr = match.group(3)

                choices = [
                    c.strip().strip("'\"") for c in choicesStr.split(",") if c.strip()
                ]

                if choices:
                    suggestions = self.getSuggestions(invalidValue, choices)

                    useColor = _supportsColorStdout()
                    RED = "\x1b[1;31m" if useColor else ""
                    YELLOW = "\x1b[1;33m" if useColor else ""
                    GREEN = "\x1b[1;32m" if useColor else ""
                    CYAN = "\x1b[1;36m" if useColor else ""
                    DIM = "\x1b[2m" if useColor else ""
                    RESET = "\x1b[0m" if useColor else ""

                    print(
                        f"\n  {RED}Error:{RESET} argument {argName}: "
                        f"invalid choice: {RED}'{invalidValue}'{RESET}",
                        file=sys.stderr,
                    )

                    if suggestions:
                        print(
                            f"\n  {YELLOW}Did you mean:{RESET} "
                            f"{GREEN}{', '.join(repr(s) for s in suggestions)}{RESET}",
                            file=sys.stderr,
                        )

                    print(
                        f"\n  {CYAN}Valid choices{RESET} {DIM}({len(choices)}){RESET}{CYAN}:{RESET}",
                        file=sys.stderr,
                    )
                    for line in self._formatChoiceList(choices):
                        print(f"    {DIM}{line}{RESET}", file=sys.stderr)

                    sys.exit(2)
                    return

        if message.startswith("unrecognized arguments:"):
            self._suggestOptionNames(message)

        c = self._palette()
        print(f"\n  {c['RED']}Error:{c['RESET']} {message}", file=sys.stderr)
        sys.exit(2)


class TASHelpFormatter(argparse.HelpFormatter):
    """Compact, colored help formatter that groups long choice lists by backend."""

    _INLINE_THRESHOLD = 6
    _KNOWN_BACKENDS = (
        "tensorrt",
        "directml",
        "ncnn",
        "openvino",
        "rocm",
        "mps",
        "kernel",
    )

    def __init__(self, prog, indent_increment=2, max_help_position=36, width=None):
        if width is None:
            try:
                width = os.get_terminal_size().columns
            except ValueError, OSError:
                width = 100
        super().__init__(
            prog, indent_increment, max_help_position, min(max(width, 60), 120)
        )

    def _metavar_formatter(self, action, default_metavar):
        if action.choices is not None:
            choices = [str(c) for c in action.choices]
            if action.metavar:
                result = action.metavar
            elif len(choices) > self._INLINE_THRESHOLD:
                result = action.dest.upper().rsplit("_", 1)[-1]
            else:
                result = "{{{}}}".format(", ".join(choices))

            def format(tuple_size):
                return (result,) * tuple_size

            return format
        return super()._metavar_formatter(action, default_metavar)

    def _get_help_string(self, action):
        help_text = action.help or ""
        extras = []
        if (
            action.default is not None
            and action.default is not argparse.SUPPRESS
            and action.default not in (None, False, [], "")
            and not isinstance(action.default, bool)
            and action.option_strings
            and "default:" not in help_text.lower()
            and "default is" not in help_text.lower()
        ):
            if isinstance(action.default, list):
                default_str = ", ".join(str(d) for d in action.default)
            else:
                default_str = str(action.default)
            extras.append(f"default: {default_str}")
        if extras:
            help_text += " ({})".format(", ".join(extras))
        return help_text

    def _format_action(self, action):
        result = super()._format_action(action)
        if not action.choices or len(list(action.choices)) <= self._INLINE_THRESHOLD:
            return result
        indent = " " * self._max_help_position
        groups = self._group_choices([str(c) for c in action.choices])
        lines = []
        if len(groups) == 1:
            items_str = ", ".join(list(groups.values())[0])
            lines.append(indent + items_str)
        else:
            for backend, items in groups.items():
                label = f"{f'[{backend}]':<10} "
                items_str = ", ".join(items)
                lines.append(indent + label + items_str)
        return result + "\n".join(lines) + "\n"

    @classmethod
    def _group_choices(cls, choices):
        from collections import OrderedDict

        groups = OrderedDict()
        for choice in choices:
            parts = choice.rsplit("-", 1)
            if len(parts) == 2 and parts[1] in cls._KNOWN_BACKENDS:
                backend = parts[1]
            else:
                backend = "cuda"
            groups.setdefault(backend, []).append(choice)
        return groups

    def format_help(self):
        text = super().format_help()

        if "usage:" not in text.lower():
            return text

        isUsageOnly = "\n\n" not in text.strip("\n")

        color = _supportsColorStdout()

        if isUsageOnly:
            header = ""
        elif color:
            R = "\033[0m"
            B = "\033[1m"
            C = "\033[96m"
            D = "\033[2m"
            header = (
                f"\n  {B}{C}The Anime Scripter{R} {D}v{__version__}{R}\n"
                f"  {D}AI-powered video enhancement toolkit{R}\n\n"
            )
        else:
            header = (
                f"\n  The Anime Scripter v{__version__}\n"
                f"  AI-powered video enhancement toolkit\n\n"
            )

        if not color:
            return header + text

        import re

        R = "\033[0m"
        B = "\033[1m"
        C = "\033[96m"
        G = "\033[92m"
        Y = "\033[93m"

        lines = text.split("\n")
        out = []
        for line in lines:
            m = re.match(r"^(\s{0,2})([\w][\w /()-]*):(\s*)$", line)
            if m:
                out.append(f"{m.group(1)}{B}{C}{m.group(2)}{R}")
                continue

            line = re.sub(r"^(usage:\s*|Usage:\s*)", f"{B}\\1{R}", line)
            line = re.sub(r"(--[\w][\w-]*)", f"{G}\\1{R}", line)
            line = re.sub(r"(?<=[\s,])(-[a-zA-Z])(?=[\s,\]])", f"{G}\\1{R}", line)
            line = re.sub(r"(\{[^}]+\})", f"{Y}\\1{R}", line)

            out.append(line)

        return header + "\n".join(out)


def capabilityMethods(parser, excluded=("decode_method",)):
    excluded = set(excluded)
    capabilities = {}
    for action in parser._actions:
        if not action.choices or action.dest in excluded:
            continue
        # A flag that takes its method inline (--scenechange) names its
        # capability itself; the rest are the *_method flags.
        capability = getattr(action, "capability", None)
        if capability is None and action.dest.endswith("_method"):
            capability = action.dest[: -len("_method")]
        if capability:
            capabilities[capability] = [str(choice) for choice in action.choices]
    return capabilities


def _listMethods(parser, requested):
    capabilities = capabilityMethods(parser)

    palette = parser._palette() if hasattr(parser, "_palette") else {}
    CYAN = palette.get("CYAN", "")
    DIM = palette.get("DIM", "")
    GREEN = palette.get("GREEN", "")
    YELLOW = palette.get("YELLOW", "")
    RED = palette.get("RED", "")
    RESET = palette.get("RESET", "")

    requested = (requested or "all").lower()

    if requested != "all" and requested not in capabilities:
        print(f"{RED}Unknown capability:{RESET} '{requested}'", file=sys.stderr)
        suggestions = (
            parser.getSuggestions(requested, list(capabilities))
            if hasattr(parser, "getSuggestions")
            else []
        )
        if suggestions:
            print(
                f"  {YELLOW}Did you mean:{RESET} "
                f"{GREEN}{', '.join(suggestions)}{RESET}",
                file=sys.stderr,
            )
        print(
            f"  {DIM}Capabilities: {', '.join(sorted(capabilities))}{RESET}",
            file=sys.stderr,
        )
        return 2

    targets = (
        capabilities if requested == "all" else {requested: capabilities[requested]}
    )

    for capability, methods in targets.items():
        print(f"\n{CYAN}{capability}{RESET} {DIM}({len(methods)} methods){RESET}")
        groups = TASHelpFormatter._group_choices(methods)
        if len(groups) == 1:
            print("  " + ", ".join(next(iter(groups.values()))))
        else:
            for backend, items in groups.items():
                label = f"{f'[{backend}]':<10}"
                print(f"  {DIM}{label}{RESET} {', '.join(items)}")

    return 0


def _buildParser(outputPath):
    argParser = DidYouMeanArgumentParser(
        usage="main.py [options]",
        formatter_class=TASHelpFormatter,
    )

    generalGroup = argParser.add_argument_group("General")
    generalGroup.add_argument("-v", "--version", action="version", version=__version__)
    generalGroup.add_argument("--input", type=str, help="Input video file")
    generalGroup.add_argument("--output", type=str, help="Output video file")
    generalGroup.add_argument(
        "--inpoint",
        type=parseTrimArg,
        default=0,
        help="Input start in seconds (e.g. 60), or frames with an 'f' suffix (e.g. 100f)",
    )
    generalGroup.add_argument(
        "--outpoint",
        type=parseTrimArg,
        default=0,
        help="Input end in seconds (e.g. 90), or frames with an 'f' suffix (e.g. 500f). 0 means EOF",
    )
    generalGroup.add_argument(
        "--preview", action="store_true", help="Preview the video during processing"
    )
    generalGroup.add_argument(
        "--preview_port",
        type=int,
        # None, not 5000: the fallback must distinguish "the user asked for this
        # port" from "nobody said", and `value != 5000` cannot -- it classifies
        # an explicit `--preview_port 5000` as unpinned, which is the one value
        # where the "honour it or say it is busy" rule would silently not apply.
        default=None,
        help="Port for the --preview server (default 5000). Port 5000 is heavily contested (Flask/uvicorn dev servers, and macOS AirPlay Receiver owns it by default); left unset TAS falls back to an OS-assigned port when it is busy, but a port given here is honored or reported as busy",
    )
    generalGroup.add_argument(
        "--json",
        type=str,
        help="Path to JSON configuration file with processing options",
    )

    discoveryGroup = argParser.add_argument_group("Discovery")
    discoveryGroup.add_argument(
        "--list_methods",
        type=str,
        nargs="?",
        const="all",
        default=None,
        metavar="CAPABILITY",
        help="List available methods for a capability (e.g. --list_methods upscale) "
        "or every capability when used alone, then exit.",
    )

    performanceGroup = argParser.add_argument_group("Performance")
    performanceGroup.add_argument(
        "--decode_method",
        type=str,
        choices=["cpu", "nvdec"],
        default="cpu",
        help="Decoding backend to use, default is cpu. 'nvdec' requires an NVIDIA GPU with NVDEC support.",
    )
    performanceGroup.add_argument(
        "--precision",
        type=str,
        choices=["fp16", "fp32"],
        default="fp16",
        help="Inference precision: fp16 (half) or fp32 (full) (default: fp16)",
    )
    performanceGroup.add_argument("--half", **removedFlag())
    performanceGroup.add_argument(
        "--static",
        action="store_true",
        help="Force Static Mode engine generation for TensorRT",
    )
    performanceGroup.add_argument(
        "--trt_opt_level",
        type=int,
        choices=[0, 1, 2, 3, 4, 5],
        default=3,
        help="TensorRT builder optimization level, 0-5 (default: 3). Higher "
        "levels search more kernels: slower engine builds, sometimes faster "
        "inference. Each level builds and caches its own engine.",
    )
    performanceGroup.add_argument(
        "--compile_mode",
        type=str,
        choices=["default", "max", "max-graphs"],
        default="default",
        help="[EXPERIMENTAL] Enable PyTorch compilation for CUDA models to improve performance. "
        "Note: Only compatible with CUDA workflows and may cause compatibility issues with some models. "
        "Increases startup time and memory usage. "
        "'default' uses standard CudaGraph workflow without compilation, "
        "'max' uses 'max-autotune-no-cudagraphs' mode, "
        "'max-graphs' uses 'max-autotune-no-cudagraphs' with fullGraph=True. "
        "Both 'max' options disable CudaGraphs, which may reduce performance at lower resolutions.",
    )

    _addInterpolationOptions(argParser)
    _addUpscalingOptions(argParser)
    _addDedupOptions(argParser)
    _addSmoothDedupOptions(argParser)
    _addVideoProcessingOptions(argParser)
    _addMotionBlurOptions(argParser)
    _addMaskOptions(argParser)
    _addSegmentationOptions(argParser)
    _addSceneDetectionOptions(argParser)
    _addDepthOptions(argParser)
    _addEncodingOptions(argParser)

    objectGroup = argParser.add_argument_group("Object Detection")
    objectGroup.add_argument(
        "--obj_detect", action="store_true", help="Detect objects in the video"
    )
    objectGroup.add_argument(
        "--obj_detect_method",
        type=str,
        default="yolov9_small-directml",
        choices=[
            "yolov9_small-directml",
            "yolov9_medium-directml",
            "yolov9_large-directml",
            "yolov9_small-openvino",
            "yolov9_medium-openvino",
            "yolov9_large-openvino",
            "yolov9_small-tensorrt",
            "yolov9_medium-tensorrt",
            "yolov9_large-tensorrt",
            "yolov9_small-kernel",
            "yolov9_medium-kernel",
            "yolov9_large-kernel",
        ],
    )
    objectGroup.add_argument(
        "--obj_detect_disable_annotations",
        type=str2bool,
        default=False,
        help="Disable class labels and confidence percentages on detection boxes (default: False)",
    )

    _addMiscOptions(argParser)

    return argParser


def createParser(outputPath):
    from src.cli.validator import prepareRuntimeArgs

    argParser = _buildParser(outputPath)
    args = argParser.parse_args()
    return prepareRuntimeArgs(args, outputPath, argParser)


def _addInterpolationOptions(argParser):
    interpolationGroup = argParser.add_argument_group("Interpolation")
    interpolationGroup.add_argument(
        "--interpolate",
        help="Interpolate. Values: a method (rife4.26), a factor (2x, 2.5x or 2), "
        "ensemble, dynamic_scale, static_step, resample=N, or method=/factor=. Repeat it to "
        "interpolate again; a repeat without values reuses the previous one's "
        "settings. Where it is typed is where it runs",
        **stageFlag("interpolate"),
    )
    interpolationGroup.add_argument(
        "--interpolate_factor",
        type=float,
        default=2,
        help="Interpolation factor. Binds to the last --interpolate/--smooth_dedup typed before it; typed before all of them it is their default",
        **childFlag(),
    )

    interpolationMethods = [
        "distildrba",
        "distildrba-lite",
        "distildrba-tensorrt",
        "distildrba-lite-tensorrt",
        "distildrba-rocm",
        "distildrba-lite-rocm",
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
        "rife4.26_int8-kernel",
        "rife4.26-heavy-kernel",
        "rife4.26-ultra-kernel",
        "rife_elexor-kernel",
        "distildrba-kernel",
        "distildrba-lite-kernel",
        "gmfss-kernel",
        "gmfss_int8-kernel",
        "neuflow-kernel",
        "neuflow_int8-kernel",
        "neuflow-ultra-kernel",
        "neuflow-ultra_int8-kernel",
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
        "rife-ncnn",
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
        "rife4.25-lite-enhanced-vulkan",
        "rife4.6-tensorrt",
        "rife4.15-tensorrt",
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
        "rife-tensorrt",
        "rife_elexor",
        "rife_elexor-tensorrt",
        "rife4.6-directml",
        "rife4.15-directml",
        "rife4.17-directml",
        "rife4.18-directml",
        "rife4.20-directml",
        "rife4.21-directml",
        "rife4.22-directml",
        "rife4.22-lite-directml",
        "rife4.25-directml",
        "rife4.25-lite-directml",
        "rife4.25-heavy-directml",
        "rife4.26-directml",
        "rife4.26-heavy-directml",
        "rife4.26-ultra-directml",
        "rife4.6-openvino",
        "rife4.15-openvino",
        "rife4.17-openvino",
        "rife4.18-openvino",
        "rife4.20-openvino",
        "rife4.21-openvino",
        "rife4.22-openvino",
        "rife4.22-lite-openvino",
        "rife4.25-openvino",
        "rife4.25-lite-openvino",
        "rife4.25-heavy-openvino",
        "rife4.26-openvino",
        "rife4.26-heavy-openvino",
        "rife4.26-ultra-openvino",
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
        "maxine-low",
        "maxine-medium",
        "maxine-high",
    ]

    interpolationGroup.add_argument(
        "--interpolate_method",
        type=str,
        choices=interpolationMethods,
        default="rife4.6",
        help="Interpolation method. Binds to the last --interpolate/--smooth_dedup typed before it; typed before all of them it is their default",
        **childFlag(),
    )
    interpolationGroup.add_argument(
        "--slowmo",
        action="store_true",
        help="Enable slow motion interpolation, this will slow down the video instead of increasing the frame rate",
    )
    interpolationGroup.add_argument(
        "--ensemble",
        help="Use the ensemble model for interpolation (inline: ensemble)",
        **childFlag(flag=True),
    )
    interpolationGroup.add_argument(
        "--dynamic_scale",
        **childFlag(flag=True),
        help="Pick the RIFE pyramid scale per frame pair instead of using a fixed one: near-duplicate pairs get a finer pyramid, heavily changed pairs a coarser one. Costs some performance, RIFE CUDA, ROCm and MPS only",
    )
    interpolationGroup.add_argument(
        "--static_step",
        help="Force Static Timestep generation for Rife CUDA",
        **childFlag(flag=True),
    )
    interpolationGroup.add_argument(
        "--interpolate_resample",
        type=resampleCount,
        nargs="?",
        const=2,
        default=0,
        metavar="PASSES",
        help="Re-time held drawings (anime on twos/threes) without duplicate "
        "detection: each pass replaces every frame by the flow midpoint of it and "
        "its neighbour. 2 for twos, 3 for threes, 0-6; alone it means 2 (inline: "
        "resample=N, or resample). Only on the first interpolation, not with "
        "--smooth_dedup. Binds to the last --interpolate "
        "typed before it; never adds a stage",
        **childFlag(),
    )


def _addUpscalingOptions(argParser):
    upscaleGroup = argParser.add_argument_group("Upscaling")
    upscaleGroup.add_argument(
        "--upscale",
        help="Upscale. Values: a method (span), a factor (2x, 3x, 4x), a custom "
        "model path, or method=/factor=/model=. Repeat it to upscale again; a "
        "repeat without values reuses the previous one's settings",
        **stageFlag("upscale"),
    )
    upscaleGroup.add_argument(
        "--upscale_factor",
        type=int,
        choices=[2, 3, 4],
        default=2,
        help="Upscaling factor (minimum 2). Binds to the last --upscale typed before it; typed before every --upscale it is their default",
        **childFlag(),
    )
    upscaleGroup.add_argument(
        "--upscale_batch",
        type=upscaleBatch,
        default=1,
        metavar="FRAMES",
        help="Frames per upscale model forward, 1-16 (inline: batch=N). Opt-in, "
        "CUDA, -tensorrt and -kernel upscalers: each extra frame costs GPU "
        "memory and the gain, if any, depends on the model. The output may "
        "differ from batch 1: CUDA slightly, by rounding (a startup check "
        "catches faults), TensorRT by its kernel choice; -kernel gives the same "
        "output at any batch. Other backends run one frame at a time, with a "
        "warning. Binds to the last --upscale typed before it; typed before "
        "every --upscale it is their default; it does not enable upscaling "
        "itself",
        **childFlag(),
    )

    upscaleMethods = [
        "shufflecugan",
        "adore-tensorrt",
        "adore-directml",
        "adore-openvino",
        "fallin_soft",
        "fallin_soft-tensorrt",
        "fallin_soft-directml",
        "fallin_strong",
        "fallin_strong-tensorrt",
        "fallin_strong-directml",
        "cyte",
        "cyte-tensorrt",
        "cyte-directml",
        "cyte-openvino",
        "cyte-mps",
        "span",
        "span-directml",
        "shufflecugan-ncnn",
        "shufflecugan-directml",
        "shufflecugan-openvino",
        "span-ncnn",
        "span-tensorrt",
        "shufflecugan-tensorrt",
        "open-proteus",
        "open-proteus-tensorrt",
        "open-proteus-directml",
        "aniscale2",
        "aniscale2-tensorrt",
        "aniscale2-directml",
        "rtmosr",
        "rtmosr-tensorrt",
        "rtmosr-directml",
        "saryn",
        "saryn-tensorrt",
        "saryn-directml",
        "animesr",
        "animesr-tensorrt",
        "animesr-directml",
        "animesr-openvino",
        "span-openvino",
        "open-proteus-openvino",
        "aniscale2-openvino",
        "rtmosr-openvino",
        "saryn-openvino",
        "fallin_soft-openvino",
        "fallin_strong-openvino",
        "gauss",
        "gauss-tensorrt",
        "gauss-directml",
        "gauss-openvino",
        "figsr",
        "smosr",
        "smosr-tensorrt",
        "smosr-directml",
        "smosr-openvino",
        "smovsr",
        "smovsr-tensorrt",
        "smovsr-directml",
        "smovsr-openvino",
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
        "shufflecugan-kernel",
        "cyte-kernel",
        "span-kernel",
        "open-proteus-kernel",
        "aniscale2-kernel",
        "fallin_soft-kernel",
        "fallin_strong-kernel",
        "adore-kernel",
        "rtmosr-kernel",
        "saryn-kernel",
        "gauss-kernel",
        "figsr-kernel",
        "smosr-kernel",
        "smovsr-kernel",
        "animesr-kernel",
        "artcnn_c4f16-kernel",
        "artcnn_c4f16_dn-kernel",
        "artcnn_c4f16_ds-kernel",
        "artcnn_c4f32-kernel",
        "artcnn_c4f32_dn-kernel",
        "artcnn_c4f32_ds-kernel",
        "artcnn_r8f64-kernel",
        "artcnn_r16f96-kernel",
        "maxine-bicubic",
        "maxine-low",
        "maxine-medium",
        "maxine-high",
        "maxine-ultra",
        "maxine-highbitrate_low",
        "maxine-highbitrate_medium",
        "maxine-highbitrate_high",
        "maxine-highbitrate_ultra",
    ]

    upscaleGroup.add_argument(
        "--upscale_method",
        type=str,
        choices=upscaleMethods,
        default="shufflecugan",
        help="Upscaling method. Binds to the last --upscale typed before it; typed before every --upscale it is their default",
        **childFlag(),
    )
    upscaleGroup.add_argument(
        "--custom_model",
        type=str,
        default="",
        **childFlag(),
        help="Path to a custom upscale model. Use .pt/.pth/.ckpt/.safetensors with CUDA/-rocm methods and .onnx with -directml, -openvino, or -tensorrt methods. Binds to the last --upscale typed before it; typed before every --upscale it is their default; it does not enable upscaling itself",
    )


def _addDedupOptions(argParser):
    dedupGroup = argParser.add_argument_group("Deduplication")
    dedupGroup.add_argument(
        "--dedup",
        action="store_true",
        help="Remove duplicate frames. Runs on its own, like --depth: it cannot "
        "be combined with --upscale, --interpolate or --restore, the output is "
        "shorter and has no audio. To interpolate across duplicates and keep "
        "the duration, use --smooth_dedup",
    )
    dedupGroup.add_argument(
        "--dedup_method",
        type=str,
        default="block",
        choices=[
            "ssim",
            "mse",
            "ssim-cuda",
            "mse-cuda",
            "ssim-rocm",
            "mse-rocm",
            "flownets",
            "flownets-rocm",
            "block",
            "dedupnet",
            "flownets-kernel",
            "block-kernel",
            "dedupnet-kernel",
            "vmaf",
            "vmaf-cuda",
            "vmaf-rocm",
        ],
        help="Deduplication method",
    )
    dedupGroup.add_argument(
        "--dedup_sens",
        type=float,
        default=35,
        help="Deduplication sensitivity, 0-100. Not used by dedupnet, which has one fixed decision",
    )
    dedupGroup.add_argument(
        "--dedup_frames",
        action="store_true",
        help="Implies --dedup. Write the frames --dedup keeps to the output as "
        "JSON (a .json file) instead of encoding a video: kept frame numbers "
        "counted from the first frame of the --inpoint/--outpoint range, that "
        "frame's index in the source, the frame rate and the frames read",
    )


def _addSmoothDedupOptions(argParser):
    smoothDedupGroup = argParser.add_argument_group("Smooth Deduplication")
    smoothDedupGroup.add_argument(
        "--smooth_dedup",
        help="Dedup-aware interpolation: detect duplicate frames (anime on twos/threes) and interpolate across them, so motion is recovered while the original duration is preserved. It is an interpolate stage of its own (at most one, and the first interpolation) and disables --dedup. Values: an interpolation method, a detection method, a factor (2x), a sensitivity (40%% or sens=40), ensemble, dynamic_scale, static_step, detector=, max_span=, max_diff=. Without interpolation values it takes over a single --interpolate",
        **stageFlag("smooth_dedup"),
    )
    smoothDedupGroup.add_argument(
        "--smooth_dedup_method",
        type=str,
        default="block",
        choices=[
            "ssim",
            "mse",
            "ssim-cuda",
            "mse-cuda",
            "ssim-rocm",
            "mse-rocm",
            "flownets",
            "flownets-rocm",
            "block",
            "dedupnet",
            "flownets-kernel",
            "block-kernel",
            "dedupnet-kernel",
            "vmaf",
            "vmaf-cuda",
            "vmaf-rocm",
        ],
        help="Duplicate detection method used by --smooth_dedup. Binds to --smooth_dedup (and enables it when it is not typed)",
        **childFlag(),
    )
    smoothDedupGroup.add_argument(
        "--smooth_dedup_sens",
        type=float,
        default=35,
        help="Duplicate detection sensitivity for --smooth_dedup (not used by dedupnet). Binds to --smooth_dedup (and enables it when it is not typed)",
        **childFlag(),
    )
    smoothDedupGroup.add_argument(
        "--smooth_dedup_max_span",
        type=int,
        default=4,
        help="Most source frames --smooth_dedup spreads one motion over; a longer hold keeps the previous drawing and interpolates only its last frames, so motion does not start early. 0 removes the cap so the motion is spread over the whole run",
        **childFlag(),
    )
    smoothDedupGroup.add_argument(
        "--smooth_dedup_max_diff",
        type=int,
        default=40,
        help="Largest per-pixel change (0-255) a frame may have and still count as a duplicate for --smooth_dedup, checked at full resolution so mouth flaps, blinks and small UI changes are kept. Applies to ssim, mse, vmaf and flownets; block and dedupnet already see small changes. 255 turns the check off",
        **childFlag(),
    )


def _addVideoProcessingOptions(argParser):
    processingGroup = argParser.add_argument_group("Video Processing")
    processingGroup.add_argument(
        "--restore",
        help="Restore. Values: one or more restore methods, run in the order "
        "given (scunet nafnet). Repeat it to restore again; a repeat without "
        "values reuses the previous one's methods",
        **stageFlag("restore"),
    )
    processingGroup.add_argument(
        "--stabilize", action="store_true", help="Stabilize the video"
    )
    processingGroup.add_argument(
        "--stabilize_method",
        type=str,
        default="classic",
        choices=["classic", "dut", "dut-rocm", "dut-kernel"],
        help=(
            "Stabilization method. classic: feature-point global "
            "translation/rotation smoothing (CPU). dut: DUT deep unsupervised "
            "stabilization with per-region mesh warping (CUDA only, downloads "
            "weights on first use). dut-rocm: same DUT on AMD ROCm/HIP. "
            "dut-kernel: same DUT on the tas-kernels CUDA kernels (RTX 30+). "
            "Specifying this auto-enables --stabilize"
        ),
    )

    restoreMethods = [
        "scunet",
        "scunet-tensorrt",
        "scunet-directml",
        "scunet-openvino",
        "scunet-rocm",
        "nafnet",
        "nafnet-rocm",
        "dpir",
        "dpir-rocm",
        "real-plksr",
        "real-plksr-rocm",
        "anime1080fixer",
        "anime1080fixer-tensorrt",
        "anime1080fixer-directml",
        "anime1080fixer-openvino",
        "anime1080fixer-rocm",
        "fastlinedarken",
        "fastlinedarken-rocm",
        "fastlinedarken-tensorrt",
        "autocas",
        "gater3",
        "gater3-directml",
        "gater3-openvino",
        "gater3-rocm",
        "deepdeband-f",
        "deepdeband-f-rocm",
        "deh264_real",
        "deh264_real-tensorrt",
        "deh264_real-directml",
        "deh264_real-openvino",
        "deh264_real-rocm",
        "deh264_span",
        "deh264_span-tensorrt",
        "deh264_span-directml",
        "deh264_span-openvino",
        "deh264_span-rocm",
        "hurrdeblur",
        "hurrdeblur-tensorrt",
        "hurrdeblur-directml",
        "hurrdeblur-openvino",
        "hurrdeblur-rocm",
        "dehalo",
        "dehalo-tensorrt",
        "dehalo-directml",
        "dehalo-openvino",
        "dehalo-rocm",
        "real-plksr-kernel",
        "anime1080fixer-kernel",
        "deh264_real-kernel",
        "deh264_span-kernel",
        "hurrdeblur-kernel",
        "dehalo-kernel",
        "scunet-kernel",
        "nafnet-kernel",
        "dpir-kernel",
        "gater3-kernel",
        "deepdeband-f-kernel",
        "temporalfix-kernel",
        "fastlinedarken-kernel",
        "autocas-kernel",
        "linethinner-lite-kernel",
        "linethinner-medium-kernel",
        "linethinner-heavy-kernel",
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
        "linethinner-lite",
        "linethinner-medium",
        "linethinner-heavy",
        "linethinner-lite-cuda",
        "linethinner-medium-cuda",
        "linethinner-heavy-cuda",
        "linethinner-lite-rocm",
        "linethinner-medium-rocm",
        "linethinner-heavy-rocm",
        "maxine-denoise_low",
        "maxine-denoise_medium",
        "maxine-denoise_high",
        "maxine-denoise_ultra",
        "maxine-deblur_low",
        "maxine-deblur_medium",
        "maxine-deblur_high",
        "maxine-deblur_ultra",
        "temporalfix",
        "temporalfix-rocm",
        "temporalfix-tensorrt",
    ]

    processingGroup.add_argument(
        "--restore_method",
        type=str,
        nargs="+",
        default=["anime1080fixer"],
        choices=restoreMethods,
        help="Denoising method(s), can specify multiple for chaining. Binds to the last --restore typed before it; typed before every --restore it is their default",
        **childFlag(),
    )
    processingGroup.add_argument(
        "--restore_strength",
        type=restoreStrength,
        default=2.0,
        metavar="STRENGTH",
        help="temporalfix's strength, 0-3 (inline: strength=N; default 2). "
        "Higher removes more flicker but may smear small movements; higher "
        "resolutions tend to need more. Other restore methods ignore it. Binds "
        "to the last --restore typed before it; typed before every --restore it "
        "is their default; it does not enable restoring itself",
        **childFlag(),
    )
    processingGroup.add_argument(
        "--resize",
        help="Resize, wherever it is typed in the chain. One target: a size "
        "(1920x1080, 1440p, 4k, 8k; even, at least 16) or a scale (0.5, 0.5x, "
        "50%%), or size=/scale=. Np keeps the aspect ratio. Repeatable; a "
        "leading --resize is done by the decoder",
        **stageFlag("resize"),
    )
    # Removed: a migration error instead of "unrecognized arguments".
    processingGroup.add_argument("--resize_factor", **removedFlag())
    processingGroup.add_argument("--output_scale", **removedFlag())


def _addMotionBlurOptions(argParser):
    moblurGroup = argParser.add_argument_group("Motion Blur")
    moblurGroup.add_argument(
        "--moblur",
        action="store_true",
        help="Add motion blur via interpolation and frame blending",
    )
    moblurGroup.add_argument(
        "--moblur_method",
        type=str,
        default="rife4.25",
        choices=[
            "rife4.6",
            "rife4.25",
            "rife4.6-directml",
            "rife4.25-directml",
            "rife4.6-tensorrt",
            "rife4.25-tensorrt",
            "rife4.6-mps",
            "rife4.25-mps",
            "rife4.6-rocm",
            "rife4.25-rocm",
            "rife4.6-kernel",
            "rife4.25-kernel",
        ],
        help="Interpolation model + backend used to synthesize the motion-blur samples. "
        "rife4.25 is sharper/slower, rife4.6 is faster. Suffix picks the backend: "
        "none = CUDA (NVIDIA; windowed-sample speedup), "
        "-kernel = tas-kernels (NVIDIA RTX 30+, or Radeon RX 7000/9000 on ROCm; windowed; falls back to the CUDA method), "
        "-tensorrt = CUDA via TensorRT, -directml = AMD/Intel GPUs, -mps = Apple Silicon, "
        "-rocm = AMD ROCm/HIP (eager, no windowing).",
    )
    moblurGroup.add_argument(
        "--moblur_factor",
        type=int,
        default=8,
        help="Interpolation factor for motion blur sample generation (8-16 recommended; higher = smoother trails)",
    )
    moblurGroup.add_argument(
        "--moblur_strength",
        type=str,
        default="gaussian_sym",
        choices=["equal", "gaussian_sym", "pyramid", "ascending", "descending"],
        help="Frame-weighting scheme. gaussian_sym mimics natural shutter falloff",
    )
    moblurGroup.add_argument(
        "--moblur_shutter_angle",
        type=float,
        default=180.0,
        help="Virtual shutter angle in degrees (0-360). 180 = cinema standard, 360 = max smear, 90 = crisp, 0 = disabled",
    )
    moblurGroup.add_argument(
        "--moblur_no_linear_blend",
        action="store_true",
        help="Disable gamma-correct (linear-light) blending. Not recommended -- produces muddy highlights and lifted shadows",
    )


def _addMaskOptions(argParser):
    maskGroup = argParser.add_argument_group("Masking")
    maskGroup.add_argument(
        "--mask",
        type=str,
        default="",
        help="Path to a transparent PNG marking regions to protect, or a folder of per-frame images named by "
        "source frame (000123.png) for a mask that moves. Paint opaque dark pixels on a transparent "
        "background -- those areas stay sharp and static (HUD/text/subtitles), transparent areas are processed "
        "normally. Applies to --moblur (protected areas are not blurred) and --interpolate (protected areas are "
        "not morphed between source frames).",
    )


def _addSegmentationOptions(argParser):
    segmentationGroup = argParser.add_argument_group(
        "Segmentation / Background Removal"
    )
    segmentationGroup.add_argument(
        "--segment", action="store_true", help="Segment the video"
    )
    segmentationGroup.add_argument(
        "--segment_method",
        type=str,
        default="anime",
        choices=[
            "anime",
            "anime-tensorrt",
            "anime-directml",
            "anime-rocm",
            "birefnet",
            "birefnet-rocm",
            "anime-kernel",
            "birefnet-kernel",
        ],
        help="Segmentation method",
    )
    segmentationGroup.add_argument(
        "--segment_mask",
        type=str,
        default="",
        help="Rotoscoping: a folder of per-frame mattes named by source frame (000123.png; white is "
        "the object, black is background, grey is partial), or a .json roto document that adds "
        "hand-drawn shapes and edge refinement (feather, contrast, shift edge, reduce chatter, specks, "
        "holes, decontaminate) to such a folder. Cuts the objects out with an alpha channel instead of "
        "running --segment_method. A frame without a matte is fully transparent. --sam_session writes "
        "the folders for a front end's click-to-track tool. Implies --segment.",
    )
    segmentationGroup.add_argument(
        "--segment_batch",
        type=int,
        default=1,
        help="Number of frames processed per model forward. 1 = default (one "
        "frame at a time). Higher values raise throughput by amortizing "
        "kernel-launch overhead, at a proportional VRAM cost. Supported on the "
        "CUDA, ROCm and TensorRT backends; forced to 1 for DirectML/OpenVINO, where "
        "batching measured slower.",
    )


def _addSceneDetectionOptions(argParser):
    sceneGroup = argParser.add_argument_group("Scene Detection")
    sceneGroup.add_argument(
        "--autoclip", action="store_true", help="Detect scene changes"
    )
    sceneGroup.add_argument(
        "--autoclip_method",
        type=str,
        default="pyscenedetect",
        choices=[
            "pyscenedetect",
            "maxxvit-directml",
            "maxxvit-tensorrt",
            "transnetv2",
            "transnetv2-rocm",
            "omnishotcut",
            "omnishotcut-rocm",
            "maxxvit-kernel",
            "transnetv2-kernel",
            "omnishotcut-kernel",
        ],
        help="Autoclip detection backend",
    )
    sceneGroup.add_argument(
        "--autoclip_sens", type=float, default=50, help="Autoclip sensitivity"
    )
    sceneGroup.add_argument(
        "--scenechange",
        action=SceneChangeAction,
        nargs="?",
        default=False,
        type=sceneChangeMethod,
        choices=SCENECHANGE_METHODS,
        metavar="METHOD",
        help="Skip interpolating across hard scene cuts (hold the frame instead "
        "of morphing across the cut); with --moblur, do not blur across them. "
        "Requires --interpolate or --moblur. Optionally name "
        f"the detector (default {SCENECHANGE_DEFAULT_METHOD}): ssim/mse (no "
        "model) and maxxvit-tensorrt/-directml judge each pair of frames as it "
        "is decoded; transnetv2 and omnishotcut (--autoclip detectors) scan the whole input once before the first frame.",
    )
    # Removed as a flag. The hidden action still owns the default of
    # args.scenechange_method, which --scenechange's value is stored in.
    sceneGroup.add_argument(
        "--scenechange_method", **removedFlag(), default=SCENECHANGE_DEFAULT_METHOD
    )
    sceneGroup.add_argument(
        "--scenechange_sens",
        type=float,
        default=50,
        help="Scene-cut sensitivity for --scenechange (0-100, higher = more "
        "cuts detected). Mapped to a per-method threshold.",
    )


def _addDepthOptions(argParser):
    depthGroup = argParser.add_argument_group("Depth Estimation")
    depthGroup.add_argument(
        "--depth", action="store_true", help="Estimate the depth of the video"
    )

    depthMethods = [
        "small_v2",
        "small_v2-mps",
        "small_v2-rocm",
        "video_small_v2",
        "video_small_v2-rocm",
        "video_small_v3",
        "video_small_v3-rocm",
        "video_base_v3",
        "video_base_v3-rocm",
        "video_limbo",
        "video_limbo_v2",
        "video_limbo_v3",
        "video_limbo-rocm",
        "video_limbo_v2-rocm",
        "video_limbo_v3-rocm",
        "video_limbo-tensorrt",
        "video_limbo_v2-tensorrt",
        "video_limbo_v3-tensorrt",
        "video_limbo-kernel",
        "video_limbo_v2-kernel",
        "video_limbo_v3-kernel",
        "video_small_v2-kernel",
        "video_small_v3-kernel",
        "video_base_v3-kernel",
        "video_small_v2-tensorrt",
        "small_v2-tensorrt",
        "small_v2-directml",
        "small_v3",
        "base_v3",
        "large_v3",
        "small_v3-mps",
        "base_v3-mps",
        "large_v3-mps",
        "small_v3-rocm",
        "base_v3-rocm",
        "large_v3-rocm",
        "small_v2-openvino",
        "limbo",
        "limbo-mps",
        "limbo-rocm",
        "limbo-tensorrt",
        "limbo-directml",
        "limbo-openvino",
        "limbo-kernel",
        "limbo_v2",
        "limbo_v2-mps",
        "limbo_v2-rocm",
        "limbo_v2-tensorrt",
        "limbo_v2-directml",
        "limbo_v2-openvino",
        "limbo_v2-kernel",
        "limbo_v3",
        "limbo_v3-mps",
        "limbo_v3-rocm",
        "limbo_v3-tensorrt",
        "limbo_v3-directml",
        "limbo_v3-openvino",
        "limbo_v3-kernel",
        "small_v2-kernel",
        "small_v3-kernel",
        "base_v3-kernel",
        "large_v3-kernel",
        "moge3",
        "moge3-mps",
        "moge3-rocm",
        "moge3-tensorrt",
        "moge3-directml",
        "moge3-openvino",
        "moge3-kernel",
    ]

    depthGroup.add_argument(
        "--depth_method",
        type=str,
        choices=depthMethods,
        default="small_v2",
        help="Depth estimation method",
    )
    depthGroup.add_argument(
        "--depth_quality",
        type=str,
        choices=["low", "medium", "high"],
        default="low",
        help="This will determine the quality of the depth map, low is significantly faster but lower quality. TensorRT/DirectML/OpenVINO depth methods fall back to low, except Limbo",
    )
    depthGroup.add_argument(
        "--depth_window",
        type=int,
        choices=[4, 8, 16, 32],
        default=32,
        help="Temporal window for video depth methods. For video_*_v3 and video_limbo*, "
        "the chunk size with 50%% overlap; smaller windows reduce memory and "
        "latency. For video_small_v2, the attended history (32 = full window).",
    )
    depthGroup.add_argument(
        "--depth_batch",
        type=int,
        default=1,
        help="Number of frames processed per model forward for the image depth "
        "methods. 1 = default (one frame at a time). Higher values raise "
        "throughput at lower resolutions where the model is launch-bound "
        "(e.g. --depth_quality low/medium) at a small VRAM cost; negligible "
        "gain at high quality. Supported on the CUDA, ROCm, MPS, and TensorRT "
        "image backends; forced to 1 for video_* methods and the "
        "DirectML/OpenVINO backends.",
    )


def _addEncodingOptions(argParser):
    encodingGroup = argParser.add_argument_group("Encoding")

    encodeMethods = [
        "x264",
        "slow_x264",
        "x264_10bit",
        "x264_animation",
        "x264_animation_10bit",
        "x265",
        "slow_x265",
        "x265_10bit",
        "nvenc_h264",
        "slow_nvenc_h264",
        "nvenc_h265",
        "slow_nvenc_h265",
        "nvenc_h265_10bit",
        "nvenc_av1",
        "slow_nvenc_av1",
        "qsv_h264",
        "qsv_h265",
        "qsv_h265_10bit",
        "av1",
        "slow_av1",
        "h264_amf",
        "hevc_amf",
        "hevc_amf_10bit",
        "prores",
        "prores_segment",
        "gif",
        "vp9",
        "qsv_vp9",
        "lossless",
        "lossless_nvenc",
        "png",
        "jpeg",
    ]

    encodingGroup.add_argument(
        "--encode_method",
        type=encodeMethodName,
        choices=encodeMethods,
        default="x264",
        help="Encoding method",
    )
    encodingGroup.add_argument(
        "--custom_encoder",
        type=customEncoderString,
        default="",
        metavar="STRING",
        help="Your own encoder settings in ffmpeg's vocabulary, as ONE quoted "
        'string: "libx265 10bit crf=16 slow" or "-c:v libx264 -crf 16 -vf hqdn3d". '
        "Starts from an --encode_method preset or an encoder name; a single "
        "dash word needs the = form (--custom_encoder=-an). See PARAMETERS.MD",
    )


def _addMiscOptions(argParser):
    miscGroup = argParser.add_argument_group("Miscellaneous")
    miscGroup.add_argument(
        "--benchmark", action="store_true", help="Benchmark the script"
    )
    miscGroup.add_argument(
        "--profile",
        action="store_true",
        help="Enable torch.profiler to analyze GPU/CPU performance bottlenecks",
    )
    miscGroup.add_argument(
        "--low_cpu",
        action="store_true",
        help=(
            "Sleep through most of each wait on the GPU instead of keeping a CPU "
            "core busy-waiting (NVIDIA CUDA only): up to ~80%% less CPU at "
            "~0.5-1%% lower FPS, ~1%% faster when the CPU is the limit; "
            "-kernel methods sleep through the whole wait: up to ~97%% less "
            "CPU at up to ~5%% lower FPS"
        ),
    )
    miscGroup.add_argument(
        "--detect_ahead",
        action="store_true",
        help=(
            "Run the --smooth_dedup / --scenechange detectors a frame ahead on "
            "their own thread (NVIDIA CUDA): ~3-9%% more FPS for ~10-60 MB more "
            "VRAM and ~2-6%% more CPU; output is unchanged. No effect on --moblur"
        ),
    )
    miscGroup.add_argument(
        "--ae",
        type=str,
        default="",
        help="Notify if script is run from After Effects interface",
    )
    miscGroup.add_argument(
        "--bit_depth",
        type=str,
        default="8bit",
        choices=["8bit", "16bit"],
        help="Bit depth of the frames handed to the encoder",
    )
    miscGroup.add_argument(
        "--download_requirements",
        type=str,
        nargs="?",
        const="",
        default=None,
        metavar="PROFILE",
        help=(
            "Download dependencies for a runtime profile. Supported profiles: "
            "windows-cuda, windows-lite, windows-rocm, linux-cuda, linux-lite, "
            "linux-rocm, macos-mps, macos-lite. When used "
            "without a profile, prompts for the current OS full CUDA / TensorRT "
            "or lite dependencies, with guidance for newer NVIDIA GPUs, Apple "
            "Silicon MPS, and CPU-only hardware. With no terminal to prompt in, "
            "installs the profile detected from the hardware instead (it can "
            "only detect windows-rocm / linux-rocm once a ROCm torch is "
            "installed; name it explicitly). windows-rocm detects the AMD GPU "
            "target to install kernels for; set ROCM_BOOTSTRAP_FORCE_GFX_ARCH "
            "(e.g. gfx1100) to override it."
        ),
    )
    miscGroup.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove unused libraries from the script, in case if there were migrations or changes in the script",
    )
