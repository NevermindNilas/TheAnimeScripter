import difflib
import json
import logging
import os
import sys
from dataclasses import dataclass, field

from src.cli.stageOrder import (
    CHILD_FLAGS,
    PER_STAGE_JSON_KEYS,
    STAGE_FLAGS,
    ChildEvent,
    StageChainError,
    buildFromNamespace,
    recordChild,
    recordedEvents,
    recordJsonChain,
    recordStage,
    removedFlagMessage,
    splitChainEntry,
)
from src.infra.logAndPrint import logAndPrint

# --json keys whose flags were removed: the old --resize/--output_scale pair,
# and --half (now --precision).
REMOVED_JSON_KEYS = ("output_scale", "resize_factor", "half")


def _actionsByDest(parser):
    """Cached ``{dest: action}`` map for a parser (built once, then reused).

    :func:`validateChoiceForKey` and :func:`coerceValueForKey` used to scan
    ``parser._actions`` on every call, so a JSON config (one call per key)
    re-scanned the whole action list hundreds of times. The map is cached on the
    parser instance itself, so each built parser pays for one scan.
    """
    cached = getattr(parser, "_tas_actions_by_dest", None)
    if cached is None:
        cached = {action.dest: action for action in parser._actions}
        parser._tas_actions_by_dest = cached
    return cached


def _defaultsByDest(parser):
    """Cached ``{dest: default}`` map for a parser (built once, then reused)."""
    cached = getattr(parser, "_tas_defaults_by_dest", None)
    if cached is None:
        cached = {
            action.dest: action.default
            for action in parser._actions
            if action.dest not in ("help", "version", "json")
        }
        parser._tas_defaults_by_dest = cached
    return cached


def validateChoiceForKey(parser, key, value, sourceLabel):
    """Reject a value argparse would have rejected on the command line.

    Config sources that assign straight onto the namespace (``--json``)
    bypass every ``choices=`` list the parser declares, so a stale or
    hand-edited value used to travel all the way into a factory before anything
    noticed. Exits with the same red diagnostic argparse would have produced at
    parse time.

    Returns the value normalized to the parser's canonical casing: the AE
    panel serialized its decode dropdown label as ``"CPU"``, which the JSON
    path tolerated for years before this validation existed, so a
    case-insensitive match is accepted and mapped onto the declared choice.
    Callers must assign the return value, not the original.
    """
    action = _actionsByDest(parser).get(key)
    if action is None or not action.choices:
        return value

    choices = list(action.choices)
    canonicalByLower = {c.lower(): c for c in choices if isinstance(c, str)}
    values = value if isinstance(value, list) else [value]
    normalized = []
    for item in values:
        if item in choices:
            normalized.append(item)
            continue
        if isinstance(item, str) and item.lower() in canonicalByLower:
            canonical = canonicalByLower[item.lower()]
            logging.info(
                f"Normalized '{key}' in {sourceLabel}: {item!r} -> {canonical!r}"
            )
            normalized.append(canonical)
            continue

        message = f"Invalid value for '{key}' in {sourceLabel}: {item!r}."
        if len(choices) <= 8:
            message += f" Valid choices: {', '.join(str(c) for c in choices)}."
        else:
            close = difflib.get_close_matches(str(item), [str(c) for c in choices], 3)
            if close:
                message += f" Did you mean: {', '.join(close)}?"
            capability = getattr(action, "capability", None)
            if capability is None and key.endswith("_method"):
                capability = key[: -len("_method")]
            if capability:
                message += (
                    f" Run --list_methods {capability} to see all "
                    f"{len(choices)} choices."
                )
            else:
                message += f" {len(choices)} valid choices, see --help."
        logAndPrint(message, "red")
        sys.exit(1)

    return normalized if isinstance(value, list) else normalized[0]


_TYPE_LABELS = {int: "a whole number", float: "a number", str: "a string"}


def _switchValue(value):
    """A config switch as a bool: a bool, 0/1, or a str2bool word. None for
    anything else."""
    if isinstance(value, bool):
        return value
    # Keep accepting 0/1 and "true"/"yes"/... -- panels already send those
    # and they have always worked by truthiness; only ambiguity is an error.
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        from src.cli.parser import str2bool

        try:
            return str2bool(value)
        except Exception:
            return None
    return None


def _expectedLabel(converter):
    """A human-readable name for what a parser ``type=`` converter accepts."""
    if converter in _TYPE_LABELS:
        return _TYPE_LABELS[converter]
    if getattr(converter, "__name__", "") == "str2bool":
        return "true or false"
    if getattr(converter, "__name__", "") == "parseTrimArg":
        return "seconds (e.g. 60 or 60.5) or frames with an 'f' suffix (e.g. 100f)"
    if getattr(converter, "__name__", "") == "resampleCount":
        return "a whole number of passes from 0 to 6 (2 for animation on twos, 3 for threes)"
    if getattr(converter, "__name__", "") == "upscaleBatch":
        return "a whole number of frames from 1 to 16"
    if getattr(converter, "__name__", "") == "customEncoderString":
        return (
            "one string of encoder settings, e.g. 'libx265 10bit crf=16 slow' "
            "or '-c:v libx264 -crf 16'"
        )
    if getattr(converter, "__name__", "") == "encodeMethodName":
        return "the method's plain name: the '_nelux' names were removed (use 'x264', not 'x264_nelux')"
    return f"a value accepted by {getattr(converter, '__name__', converter)}"


def coerceValueForKey(parser, key, value, sourceLabel):
    """Apply the parser's own type conversion to a config-file value.

    Companion to :func:`validateChoiceForKey`, which guards ``choices=`` only.
    ``--json`` assigns JSON scalars straight onto the
    namespace, so nothing ever ran ``action.type`` over them and a panel or
    hand-written file that quoted a number carried a ``str`` into the run: it
    died at ``main.py``'s ``self.fps * self.interpolateFactor`` with "can't
    multiply sequence by non-int of type 'float'", naming neither the option
    nor the file.

    The worse half is silent. ``store_true`` flags carry no ``type`` at all,
    so ``{"interpolate": "false"}`` used to assign the *string* ``"false"`` --
    truthy -- and turned interpolation on for a config that asked for it off.

    Exits 1 with the same red diagnostic style as the choices check. Returns
    the coerced value; callers must assign it.
    """
    action = _actionsByDest(parser).get(key)
    if action is None or value is None:
        return value

    def fail(item, expected):
        logAndPrint(
            f"Invalid value for '{key}' in {sourceLabel}: {item!r}. "
            f"Expected {expected}.",
            "red",
        )
        sys.exit(1)

    # store_true/store_false: argparse gives them no converter because the
    # command line never supplies a value. A config file can, and does.
    if action.nargs == 0:
        switch = _switchValue(value)
        if switch is None:
            fail(value, "true or false")
        return switch

    # A list only for an option that takes several values (nargs "+"/"*"),
    # and not an empty one where argparse demands one (nargs "+"): anywhere
    # else the list reached input normalization or the stage build as a single
    # value and died there ('list' object has no attribute 'lower'), and an
    # empty restore_method built a restore stage that ran no model.
    if isinstance(value, list):
        if action.nargs not in ("+", "*"):
            hint = " (several inputs go in one string separated by ';')"
            fail(value, "a single value" + (hint if key == "input" else ""))
        if action.nargs == "+" and not value:
            fail(value, "at least one value")

    # A single value for a several-values option is the one-item list the
    # command line gives: left a bare string, "restore_method":
    # "anime1080fixer" never equalled the list default and added a restore
    # stage to a config that asked for none.
    if action.nargs in ("+", "*") and not isinstance(value, list):
        value = [value]

    converter = action.type
    if converter is None:
        return value

    values = value if isinstance(value, list) else [value]
    converted = []
    for item in values:
        # int() silently truncates JSON floats and accepts booleans. Reject
        # those before conversion, while the original value is still available.
        if converter is int and (
            isinstance(item, bool)
            or (isinstance(item, float) and not item.is_integer())
        ):
            fail(item, _expectedLabel(converter))
        # `isinstance(item, converter)` is only meaningful when the converter
        # is a real class. `--obj_detect_disable_annotations` declares
        # `type=str2bool`, a plain function, and isinstance() against it raises
        # TypeError. `type(x) is C` also sidesteps bool-is-an-int.
        if isinstance(converter, type) and type(item) is converter:
            converted.append(item)
            continue
        try:
            converted.append(converter(item))
        except Exception:
            # str2bool raises argparse.ArgumentTypeError, which is not a
            # ValueError, so this catch has to stay broad.
            fail(item, _expectedLabel(converter))

    return converted if isinstance(value, list) else converted[0]


PARENT_FLAG_DEFAULTS = {
    "interpolate_method": ("interpolate", "rife4.6"),
    "interpolate_factor": ("interpolate", 2.0),
    "upscale_method": ("upscale", "shufflecugan"),
    "upscale_factor": ("upscale", 2),
    "dedup_method": ("dedup", "block"),
    "dedup_sens": ("dedup", 35.0),
    "dedup_frames": ("dedup", False),
    "smooth_dedup_method": ("smooth_dedup", "block"),
    "smooth_dedup_sens": ("smooth_dedup", 35.0),
    "smooth_dedup_max_span": ("smooth_dedup", 4),
    "smooth_dedup_max_diff": ("smooth_dedup", 40),
    "restore_method": ("restore", ["anime1080fixer"]),
    "segment_method": ("segment", "anime"),
    "segment_mask": ("segment", ""),
    "stabilize_method": ("stabilize", "classic"),
    "depth_method": ("depth", "small_v2"),
    "obj_detect_method": ("obj_detect", "yolov9_small-directml"),
    "autoclip_method": ("autoclip", "pyscenedetect"),
    "moblur_method": ("moblur", "rife4.25"),
    "moblur_factor": ("moblur", 8),
    "moblur_strength": ("moblur", "gaussian_sym"),
    "moblur_shutter_angle": ("moblur", 180.0),
}


@dataclass(frozen=True)
class CliConfig:
    args: object
    parser: object
    argv: list[str]
    providedOptions: set[str]
    jsonKeys: set[str]
    # Every recognized key the JSON actually contained, whatever its value.
    # jsonKeys holds only the ones that ask for something (value != default);
    # this one answers "did the config mention this at all", which is what an
    # explicit "upscale": false needs to beat a sibling "upscale_method".
    jsonPresentKeys: set[str] = field(default_factory=set)

    @classmethod
    def fromArgs(cls, args, parser, argv=None):
        tokens = list(sys.argv[1:] if argv is None else argv)
        config = cls(
            args, parser, tokens, cls.collectProvidedOptions(tokens, parser), set()
        )
        config.normalize()
        return config

    @staticmethod
    def collectProvidedOptions(argv, parser=None):
        """Return normalized long-option names provided on the command line.

        With ``parser``, an abbreviation argparse accepted (``--jso``,
        ``--depth_meth``) is counted under the option it resolved to, not
        under the prefix as typed: ``--jso cfg.json`` was refused as "--json
        with other command line arguments".
        """
        longOptions = {}
        if parser is not None and getattr(parser, "allow_abbrev", False):
            longOptions = {
                option[2:]: action.dest
                for action in parser._actions
                for option in action.option_strings
                if option.startswith("--")
            }
        provided = set()
        for arg in argv:
            if arg.startswith("--"):
                name = arg[2:].split("=", 1)[0]
                if name and name not in longOptions:
                    dests = {
                        dest
                        for option, dest in longOptions.items()
                        if option.startswith(name)
                    }
                    if len(dests) == 1:
                        name = dests.pop()
                provided.add(name.replace("-", "_"))
        return provided

    def optionWasProvided(self, optionName):
        return optionName in self.providedOptions or optionName in self.jsonKeys

    @property
    def parserDefaults(self):
        # Reuses the parser-level cache: no per-access rebuild. Read-only;
        # callers must not mutate the returned map.
        return _defaultsByDest(self.parser)

    def normalize(self):
        # Order matters: each step reads what the one before it wrote.
        if self.args.json:
            self.mergeJsonConfig()
        self.autoEnableParentFlags()
        self.buildChain()

    def buildChain(self):
        """Turn what was recorded (flags or --json) into the stage drafts and
        point the per-kind booleans and global settings at them."""
        if self.parser is None:
            return
        try:
            buildFromNamespace(self.args, self.parser)
        except StageChainError as error:
            self.failChain(str(error))

    def failChain(self, message):
        """A stage error: exit 2 with the parser's style for a command line
        (it replaces argparse's own value checks), exit 1 for --json like every
        other config error."""
        if not getattr(self.args, "json", None) and hasattr(self.parser, "error"):
            self.parser.error(message)
        logAndPrint(f"JSON config: {message}", "red")
        sys.exit(1)

    def _jsonStageSwitch(self, key, value):
        """``"upscale": true`` -- a stage key in key-order mode is on or off."""
        if value is None:
            return False
        switch = _switchValue(value)
        if switch is not None:
            return switch
        logAndPrint(
            f"Invalid value for '{key}' in JSON config: {value!r}. Expected true "
            f'or false. For per-stage values use "chain", e.g. "chain": '
            f'["{key} ..."].',
            "red",
        )
        sys.exit(1)

    def _jsonSceneChange(self, value):
        """``"scenechange": true`` or ``"scenechange": "transnetv2"``.

        Returns ``(enabled, method)``; ``method`` is None for a plain switch,
        which keeps the default detector.
        """
        switch = _switchValue(value)
        if switch is not None:
            return switch, None
        if isinstance(value, str):
            choices = _actionsByDest(self.parser)["scenechange"].choices
            if value.lower() in {str(choice).lower() for choice in choices}:
                return True, validateChoiceForKey(
                    self.parser, "scenechange", value, "JSON config"
                )
            close = difflib.get_close_matches(value, [str(c) for c in choices], 3)
            logAndPrint(
                f"Invalid value for 'scenechange' in JSON config: {value!r}. "
                "Expected true, false or a detector name"
                + (f" (did you mean {', '.join(close)}?)" if close else "")
                + ". Run --list_methods scenechange to see the detectors.",
                "red",
            )
            sys.exit(1)
        logAndPrint(
            f"Invalid value for 'scenechange' in JSON config: {value!r}. Expected "
            'true, false or a detector name, e.g. "scenechange": "transnetv2".',
            "red",
        )
        sys.exit(1)

    def _jsonResize(self, value):
        """``"resize": "1440p"`` -- one resize stage at the key's position."""
        # A frontend that serializes every field as text writes the removed
        # on/off switch as "true"/"false"; that is the same migration.
        if isinstance(value, bool) or (
            isinstance(value, str)
            and value.strip().lower() in ("true", "false", "yes", "no", "on", "off")
        ):
            self.failChain(
                '"resize": true/false was removed: give the target instead, '
                'e.g. "resize": "1440p", "resize": "1920x1080" or "resize": 0.5.'
            )
        if isinstance(value, (int, float)):
            return [repr(value) if isinstance(value, float) else str(value)]
        if isinstance(value, str):
            try:
                return splitChainEntry(value)
            except ValueError as error:
                self.failChain(f'"resize": cannot split {value!r}: {error}.')
        self.failChain(
            f'"resize" must be a size or scale such as "1440p" or 0.5, got {value!r}.'
        )

    def mergeJsonConfig(self):
        if self.providedOptions - {"json"}:
            logAndPrint(
                "Cannot use --json with other command line arguments. Use --json alone.",
                "red",
            )
            sys.exit(1)

        jsonConfig = self.loadJsonConfig()
        if not isinstance(jsonConfig, dict):
            logAndPrint(
                "JSON config must be an object of option names, e.g. "
                '{"input": "clip.mp4", "chain": ["upscale span"]}.',
                "red",
            )
            sys.exit(1)

        if "scenechange_method" in jsonConfig:
            method = jsonConfig["scenechange_method"]
            shown = method if isinstance(method, str) and method else "transnetv2"
            self.failChain(
                '"scenechange_method" was removed: name the detector on the '
                f'switch itself, "scenechange": "{shown}" (true keeps the default).'
            )

        for key in REMOVED_JSON_KEYS:
            if key in jsonConfig:
                self.failChain(
                    removedFlagMessage(key, jsonConfig[key]) + f' (JSON key "{key}")'
                )

        if "chain" in jsonConfig:
            # The chain describes every stage; a per-stage key next to it would
            # be a second, conflicting description.
            clashing = [key for key in jsonConfig if key in PER_STAGE_JSON_KEYS]
            if clashing:
                self.failChain(
                    '"chain" cannot be combined with per-stage keys '
                    f"({', '.join(repr(k) for k in clashing)}). Put their "
                    'values on the chain entries, e.g. "upscale span 2x".'
                )

        defaults = self.parserDefaults
        loadedKeys = set()
        presentKeys = set()
        switchedOff = set()
        for key, value in jsonConfig.items():
            if key == "json":
                continue

            if key == "chain":
                presentKeys.add(key)
                try:
                    recordJsonChain(self.args, value)
                except StageChainError as error:
                    self.failChain(str(error))
                continue

            if key in STAGE_FLAGS:
                # The file's key order is the processing order, as the command
                # line's flag order is.
                presentKeys.add(key)
                if key == "resize":
                    values = self._jsonResize(value)
                    recordStage(self.args, key, values, '"resize"', where='"resize"')
                    setattr(self.args, key, True)
                    loadedKeys.add(key)
                    continue
                enabled = self._jsonStageSwitch(key, value)
                setattr(self.args, key, enabled)
                if enabled:
                    recordStage(self.args, key, (), f'"{key}"')
                    loadedKeys.add(key)
                else:
                    switchedOff.add(key)
                logging.info(f"Loaded from JSON: {key} = {enabled}")
                continue

            if key == "scenechange":
                presentKeys.add(key)
                if value is None:
                    logging.info("JSON config: 'scenechange' is null, keeping it off")
                    continue
                enabled, method = self._jsonSceneChange(value)
                self.args.scenechange = enabled
                if method is not None:
                    self.args.scenechange_method = method
                if enabled:
                    loadedKeys.add(key)
                logging.info(
                    f"Loaded from JSON: scenechange = {enabled}"
                    + (f" ({method})" if method else "")
                )
                continue

            # Coerce first: `"upscale_factor": "2"` is a valid choice once it
            # is an int, and reporting it as an invalid choice against
            # `2, 3, 4` reads like nonsense.
            if value is None and hasattr(self.args, key):
                # null keeps the default: assigned, it crashed startup
                # (int(None) for segment_batch/depth_batch), turned motion
                # blur on (moblur_factor) or meant fp32 (the old half). The key still
                # counts as present, so `"moblur": null` stays an explicit off
                # that a sibling key cannot turn back on.
                presentKeys.add(key)
                logging.info(f"JSON config: '{key}' is null, keeping its default")
                continue

            value = coerceValueForKey(self.parser, key, value, "JSON config")
            value = self.validateJsonChoice(key, value)

            if hasattr(self.args, key):
                presentKeys.add(key)
                currentValue = getattr(self.args, key)
                defaultValue = defaults.get(key)

                if currentValue == defaultValue:
                    setattr(self.args, key, value)
                    logging.info(f"Loaded from JSON: {key} = {value}")
                if key in CHILD_FLAGS and value is not None:
                    # Same rule as the command line, with one difference: a
                    # key at its default asks for nothing (it never creates
                    # or binds), it only keeps its typed value as a default.
                    recordChild(
                        self.args,
                        key,
                        value,
                        f'"{key}"',
                        default=value == defaultValue,
                    )
                if value != defaultValue:
                    # Only a key that actually asks for something counts as
                    # "provided". The After Effects panel serializes its whole
                    # form, so every capability's *_method arrives at its
                    # default value -- and marking those provided made
                    # autoEnableParentFlags turn on upscale, depth, segment,
                    # dedup and restore for a config that asked for
                    # interpolation alone.
                    loadedKeys.add(key)
            else:
                # logging.warning alone only reaches TAS-Log.log, so a typo'd
                # key changed nothing and said nothing.
                message = f"Unknown option in JSON config: '{key}'; ignoring it."
                close = difflib.get_close_matches(key, list(defaults), 1)
                if close:
                    message += f" Did you mean '{close[0]}'?"
                logAndPrint(message, "yellow")

        # The config named the capability itself and said off. A sibling key
        # must not overrule that: a JSON carrying both "upscale": false and
        # "upscale_method" used to upscale anyway. The key still configures a
        # stage that exists for another reason ("interpolate": false next to
        # "smooth_dedup": true keeps its "interpolate_method").
        for event in recordedEvents(self.args):
            if isinstance(event, ChildEvent) and event.group in switchedOff:
                event.creates = False

        self.jsonKeys.update(loadedKeys)
        self.jsonPresentKeys.update(presentKeys)

    def validateJsonChoice(self, key, value):
        """Reject JSON values argparse would have rejected on the command line.

        ``--json`` assigns straight onto the namespace, so it used to bypass
        every ``choices=`` list the parser declares. A bad value therefore
        travelled all the way into the factory before anything noticed: the AE
        bridge sent ``depth_method: "small_v3-directml"``, a method with no CLI
        choice and no backend class, and the run died several seconds later in
        ``src/factories/standalone.py:depth()`` after decoding metadata.

        Returns the value with any case-insensitive matches normalized to the
        parser's canonical casing (the AE panel sends ``decode_method: "CPU"``).
        """
        return validateChoiceForKey(self.parser, key, value, "JSON config")

    def loadJsonConfig(self):
        jsonPath = os.path.abspath(self.args.json)

        if not os.path.exists(jsonPath):
            logAndPrint(f"JSON config file not found: {jsonPath}", "red")
            sys.exit(1)

        try:
            # Bytes, so json detects the encoding from the byte-order mark:
            # Notepad's "UTF-8 with BOM" and PowerShell 5's UTF-16 were refused
            # as invalid JSON when the file was decoded as plain UTF-8.
            with open(jsonPath, "rb") as f:
                return json.loads(f.read())
        except json.JSONDecodeError as e:
            logAndPrint(f"Invalid JSON format in config file: {e}", "red")
            sys.exit(1)
        except Exception as e:
            logAndPrint(f"Error reading JSON config: {e}", "red")
            sys.exit(1)

    def autoEnableParentFlags(self):
        logging.debug(f"Options requested by the JSON config: {sorted(self.jsonKeys)}")
        args = self.args
        for option, (switch, default) in PARENT_FLAG_DEFAULTS.items():
            if not hasattr(args, option):
                continue

            provided = self.optionWasProvided(option)
            if option == "interpolate_method":
                logging.info(
                    f"[DEBUG] interpolate_method - providedOnCLI: "
                    f"{option in self.providedOptions}, "
                    f"isExplicitlyProvided: {provided}"
                )

            if getattr(args, switch):
                continue
            if switch in self.jsonPresentKeys:
                logging.info(
                    f"Not auto-enabling --{switch}: the config sets it explicitly"
                )
                continue

            if provided:
                reason = f"--{option} was provided"
            elif getattr(args, option) != default:
                reason = f"{option} differs from default"
            else:
                continue
            setattr(args, switch, True)
            logging.info(f"Auto-enabling --{switch} because {reason}")
