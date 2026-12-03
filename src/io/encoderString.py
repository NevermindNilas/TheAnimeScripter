"""The ``--custom_encoder`` string: tokenizer, grammar and the parsed spec.

Pure: no torch, no nelux, no argparse. Everything this module needs to know
about the installed FFmpeg (which encoders exist, which options and pixel
formats one takes, which filters and muxer options exist) comes through an
``EncoderHooks``; ``src/io/encoderProbe.py`` builds the real one from nelux and
the tests build fakes.

The string is ffmpeg's encoder vocabulary, minus everything TAS decides itself
(input, output, frame rate, size, audio codec, trimming):

    libx265 10bit crf=16 slow                 # words
    -c:v libx264 -crf 16 -pix_fmt yuv420p10le # ffmpeg pairs
    x265 -x265-params aq-mode=3:bframes=8     # an --encode_method preset, overridden
    ffv1 -vf hqdn3d,scale=1280:-2             # filters

A parsed string is carried in the ``encode_method`` slot as ``custom:`` plus
its canonical form, so no writer or driver signature knows about it;
``src/io/encodingSettings.py:matchNeluxEncoder`` turns it back into
``nelux.VideoEncoder`` keywords.
"""

from __future__ import annotations

import difflib
import math
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field

CUSTOM_PREFIX = "custom:"

# --encode_method presets that write an image sequence: no video container.
SEQUENCE_PRESETS = ("png", "jpeg")

# Tried only when the word is neither a preset nor an encoder name itself.
NICKNAMES = {
    "h264": "libx264",
    "avc": "libx264",
    "h265": "libx265",
    "hevc": "libx265",
    "av1": "libsvtav1",
    "svtav1": "libsvtav1",
    "vp9": "libvpx-vp9",
}

HARDWARE_SUFFIXES = ("_nvenc", "_qsv", "_amf", "_vaapi")

# Options that set a quality target. A user one replaces the base preset's.
QUALITY_KEYS = ("crf", "qp", "cq", "global_quality")

# FF_QP2LAMBDA: ffmpeg's -q:v N is flags=+qscale with global_quality = N * 118.
QP2LAMBDA = 118

ACCEPTED_FORMS = (
    "Accepted: an --encode_method preset or an encoder name (libx265, ffv1), "
    "a pixel format (yuv420p10le) or 8bit/10bit/12bit and 420/422/444, a "
    "preset/tune/profile word (slow, animation, main10), key=value (crf=16), "
    "and ffmpeg pairs (-crf 16, -pix_fmt yuv420p10le, -vf hqdn3d)."
)

_CODEC_NAMES = ("c", "codec", "vcodec")
_FILTER_NAMES = ("vf", "filter")
_QSCALE_NAMES = ("q", "qscale")
# Tool flags that take no value. Only the first two are accepted.
_VALUELESS = ("an", "y", "sn", "vn", "dn", "n", "shortest", "copyts")

_AUDIO_MESSAGE = (
    "TAS copies the source's audio and subtitles itself (or transcodes them "
    "to the container's default); the encoder string is for video only. "
    "-an turns audio off."
)
_TRIM_MESSAGE = "trim with --inpoint and --outpoint."

# ffmpeg options that are not the encoder's to take, with what TAS has instead.
REFUSED_OPTIONS = {
    "r": "TAS sets the frame rate; use --interpolate or --slowmo.",
    "s": "TAS sets the size; use --resize (or -vf scale=W:H).",
    "f": "the container comes from the --output extension.",
    "i": "the input is --input.",
    "map": "TAS writes one video stream and copies the source's audio and subtitles.",
    "ss": _TRIM_MESSAGE,
    "to": _TRIM_MESSAGE,
    "t": _TRIM_MESSAGE,
    "frames": _TRIM_MESSAGE,
    "vframes": _TRIM_MESSAGE,
    "sn": _AUDIO_MESSAGE,
    "vn": "TAS always writes video.",
    "dn": _AUDIO_MESSAGE,
    "n": "TAS never asks before writing; it picks a free name itself.",
    "shortest": "TAS writes every processed frame.",
    "copyts": "TAS stamps the frames itself.",
    "acodec": _AUDIO_MESSAGE,
    "scodec": _AUDIO_MESSAGE,
    "ab": _AUDIO_MESSAGE,
    "ar": _AUDIO_MESSAGE,
    "ac": _AUDIO_MESSAGE,
    "af": _AUDIO_MESSAGE,
    "aq": _AUDIO_MESSAGE,
    "pass": "two-pass encoding is not supported: TAS produces each frame once.",
    "passlogfile": "two-pass encoding is not supported: TAS produces each frame once.",
    "tag": "the container picks the codec tag.",
    "bsf": "bitstream filters are not supported.",
    "metadata": "metadata is not set through the encoder string.",
    "force_key_frames": "use the encoder's own keyframe options (-g, -keyint_min).",
    "fps_mode": "TAS writes every processed frame at a constant rate.",
    "vsync": "TAS writes every processed frame at a constant rate.",
    "filter_complex": "only a simple -vf chain (one video in, one out) is supported.",
    "lavfi": "only a simple -vf chain (one video in, one out) is supported.",
    "sws_flags": "Nelux converts the frame to the pixel format before the "
    "filters run; put the flags on a scale filter instead (-vf scale=flags=lanczos).",
    "aspect": "use -vf setsar or setdar.",
}

# Filters that change how many frames there are or when they are shown. The
# writer hands the encoder one frame per processed frame at a fixed rate.
REFUSED_FILTERS = {
    "fps": "use --interpolate or --slowmo",
    "framerate": "use --interpolate",
    "minterpolate": "use --interpolate",
    "decimate": "use --dedup",
    "mpdecimate": "use --dedup",
    "dedup": "use --dedup",
    "tmix": "",
    "tblend": "",
    "framestep": "",
    "select": "",
    "trim": "use --inpoint and --outpoint",
    "setpts": "use --slowmo",
    "settb": "",
    "tpad": "",
    "loop": "",
    "reverse": "",
    "freezeframes": "",
    "freezedetect": "",
    "telecine": "",
    "detelecine": "",
    "fieldmatch": "",
    "pullup": "",
    "dejudder": "",
    "interlace": "",
    "tinterlace": "",
    "separatefields": "",
    "weave": "",
    "doubleweave": "",
    "yadif": "",
    "bwdif": "",
    "w3fdif": "",
    "estdif": "",
    "nnedi": "",
    "random": "",
    "shuffleframes": "",
    "frameselect": "",
    "thumbnail": "",
    "realtime": "",
    # One video in and one out, yet not one frame out per frame in (measured
    # on nelux 0.25.0, 24 frames in): zoompan writes d frames per frame at its
    # own 25 fps, tile and untile merge or split frames, palettegen writes one
    # palette, mestimate repeats its first frame's time, and the temporal
    # ones below never hand over their last frames.
    "zoompan": "",
    "tile": "",
    "untile": "",
    "palettegen": "",
    "repeatfields": "",
    "mestimate": "",
    "tmedian": "",
    "tlut2": "",
    "amplify": "",
    "drawgraph": "",
    "graphmonitor": "",
    "setparams": "use -colorspace/-color_primaries/-color_trc/-color_range",
}

# nelux lists video encoders only, so an audio or subtitle encoder is known
# by name: it gets the reason instead of "no such encoder".
_OTHER_STREAM_ENCODERS = frozenset(
    {
        "aac",
        "libfdk_aac",
        "aac_at",
        "ac3",
        "ac3_fixed",
        "eac3",
        "alac",
        "dca",
        "dts",
        "flac",
        "libmp3lame",
        "mp3",
        "mp2",
        "libtwolame",
        "libopus",
        "opus",
        "libvorbis",
        "vorbis",
        "truehd",
        "mlp",
        "tta",
        "wavpack",
        "wmav1",
        "wmav2",
        "libspeex",
        "aptx",
        "srt",
        "subrip",
        "ass",
        "ssa",
        "mov_text",
        "webvtt",
        "dvdsub",
        "dvbsub",
    }
)
_OTHER_STREAM_PREFIXES = ("pcm_", "adpcm_")


def _isOtherStreamEncoder(name) -> bool:
    lowered = str(name).lower()
    return lowered in _OTHER_STREAM_ENCODERS or lowered.startswith(
        _OTHER_STREAM_PREFIXES
    )


def _notVideoMessage(name) -> str:
    return f"--custom_encoder: '{name}' is not a video encoder. {_AUDIO_MESSAGE}"


# preset/tune/profile words of the encoders whose FFmpeg wrapper declares the
# option as a free string (libx264/libx265 hand it to the library), so
# describe_encoder lists no constants for it.
_X26X_PRESETS = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
    "placebo",
)
_X264_WORDS = {
    "preset": _X26X_PRESETS,
    "tune": (
        "film",
        "animation",
        "grain",
        "stillimage",
        "psnr",
        "ssim",
        "fastdecode",
        "zerolatency",
    ),
    "profile": ("baseline", "main", "high", "high10", "high422", "high444"),
}
KNOWN_WORDS = {
    "libx264": _X264_WORDS,
    "libx264rgb": _X264_WORDS,
    "libx265": {
        "preset": _X26X_PRESETS,
        "tune": ("psnr", "ssim", "grain", "zerolatency", "fastdecode", "animation"),
        "profile": (
            "main",
            "main10",
            "main12",
            "main422-10",
            "main422-12",
            "main444-8",
            "main444-10",
            "main444-12",
            "mainstillpicture",
        ),
    },
}
_WORD_KEYS = ("preset", "tune", "profile")

# Muxers an output TAS writes can use; a name any of them takes is a muxer
# option when the encoder does not have it.
MUXER_CANDIDATES = ("mp4", "mov", "matroska", "webm", "avi", "gif")

# Tried for 8bit/10bit/420/... on an encoder that lists no pixel formats.
_COMMON_FORMATS = (
    "yuv420p",
    "yuv422p",
    "yuv444p",
    "yuv420p10le",
    "yuv422p10le",
    "yuv444p10le",
    "yuv420p12le",
    "yuv422p12le",
    "yuv444p12le",
    "yuv420p16le",
    "yuv422p16le",
    "yuv444p16le",
    "gbrp",
    "gbrp10le",
    "gbrp12le",
    "gbrp16le",
    "rgb24",
    "rgb48le",
    "gray",
    "gray10le",
    "gray12le",
    "gray16le",
)

_OUTPUT_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".gif",
    ".m4v",
    ".ts",
    ".flv",
    ".wmv",
    ".png",
    ".jpg",
    ".jpeg",
)

_PAIR_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*(:[A-Za-z0-9:]*)?$")
_DEPTH_WORD = re.compile(r"^(\d{1,2})-?bit$")
_CHROMA_WORDS = ("420", "422", "444")


class EncoderStringError(ValueError):
    """A --custom_encoder string TAS cannot use; the message is user-facing."""


def _noNames():
    return []


def defaultPresetKwargs(name):
    """An --encode_method preset's nelux keywords, or None for anything else."""
    if isCustomEncoder(name):
        return None
    from src.io.encodingSettings import matchNeluxEncoder

    return matchNeluxEncoder(name)


@dataclass(frozen=True)
class EncoderHooks:
    """What the grammar asks the installed FFmpeg (nelux's ``describe_*``)."""

    describeEncoder: Callable[[str], dict | None]
    describePixelFormat: Callable[[str], dict | None]
    describeFilter: Callable[[str], dict | None]
    describeMuxer: Callable[[str], dict | None]
    availableEncoders: Callable[[], list]
    presetKwargs: Callable[[str], dict | None] = defaultPresetKwargs
    # Only for "did you mean": exact names are tested through presetKwargs.
    presetNames: tuple = ()
    availableFilters: Callable[[], list] = _noNames


@dataclass(frozen=True)
class EncoderSpec:
    """A parsed --custom_encoder string.

    ``preset`` is the --encode_method preset the string builds on (None for a
    raw encoder); ``pixelFormat`` is set only when the string named one, and is
    then used as written. ``depthBits`` (8bit/10bit/12bit) and ``chroma``
    (420/422/444) are the shorthands: they are applied when the keywords are
    built, to the format the base has at the run's --bit_depth, so "x264 444"
    is yuv444p at 8bit and yuv444p10le at 16bit. A string never carries both a
    named format and a shorthand. ``options`` and ``muxerOptions`` are what the user
    typed, in order; a preset's own settings are added when the keywords are
    built. The ``raw*`` and ``codecFormats`` fields are what the encoder
    reported, kept so the writer can pick a default format without asking
    again; ``formatTraits`` is describe_pixel_format's answer for each format
    a shorthand can pick, and ``muxerContainers`` the muxers that take every
    muxer option of the string.
    """

    codec: str
    preset: str | None = None
    pixelFormat: str | None = None
    depthBits: int | None = None
    chroma: str | None = None
    options: tuple = ()
    muxerOptions: tuple = ()
    filters: str | None = None
    audioOff: bool = False
    isHardware: bool = False
    codecFormats: tuple = ()
    rawFormat8: str | None = None
    rawFormat16: str | None = None
    # Not part of what was asked for: where the base came from and what to
    # tell the user about it.
    namedBase: bool = field(default=True, compare=False)
    notes: tuple = field(default=(), compare=False)
    formatTraits: tuple = field(default=(), compare=False)
    muxerContainers: tuple = field(default=(), compare=False)

    def canonical(self) -> str:
        """One line that parses back to this spec (see ``parseEncoderString``)."""
        words = [self.preset] if self.preset else ["-c:v", self.codec]
        if self.pixelFormat:
            words += ["-pix_fmt", self.pixelFormat]
        if self.depthBits is not None:
            words.append(f"{self.depthBits}bit")
        if self.chroma:
            words.append(self.chroma)
        for key, value in self.options + self.muxerOptions:
            words += [f"-{key}", value]
        if self.filters:
            words += ["-vf", self.filters]
        if self.audioOff:
            words.append("-an")
        return " ".join(quoteToken(str(word)) for word in words)

    def method(self) -> str:
        """The ``encode_method`` value that carries this spec."""
        return CUSTOM_PREFIX + self.canonical()


def isCustomEncoder(method) -> bool:
    return isinstance(method, str) and method.startswith(CUSTOM_PREFIX)


# Specs the validator resolved, keyed by their encode_method value: the writer
# and the path handler read them back without asking nelux a second time.
_RESOLVED: dict[str, EncoderSpec] = {}


def registerSpec(spec: EncoderSpec) -> str:
    """Remember ``spec`` and return the ``encode_method`` value carrying it."""
    method = spec.method()
    _RESOLVED[method] = spec
    return method


def lookupSpec(method) -> EncoderSpec | None:
    return _RESOLVED.get(method)


def tokenize(text: str) -> list[str]:
    """Split on whitespace; single and double quotes group, backslashes are
    literal (the same rule as a ``--json`` chain entry)."""
    lexer = shlex.shlex(text, posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError as error:
        raise EncoderStringError(
            f"--custom_encoder: cannot split {text!r}: {error}."
        ) from None


def quoteToken(token: str) -> str:
    """``token`` as ``tokenize`` reads it back, quoted only when it has to be."""
    if token and not re.search(r"[\s'\"]", token):
        return token
    return "'" + token.replace("'", "'\"'\"'") + "'"


def didYouMean(word, candidates, cutoff=0.6, count=3) -> str:
    """`` Did you mean 'a', 'b'?`` (leading space), or an empty string."""
    byLower = {}
    for candidate in candidates:
        byLower.setdefault(str(candidate).lower(), str(candidate))
    close = difflib.get_close_matches(
        str(word).lower(), list(byLower), n=count, cutoff=cutoff
    )
    if not close:
        return ""
    return " Did you mean " + ", ".join(repr(byLower[name]) for name in close) + "?"


def _splitName(text, shown):
    """``crf``, ``b:v``, ``c:v:0`` -> the bare option name.

    A video stream specifier is dropped; an audio or subtitle one is refused.
    """
    name, _, specifier = text.partition(":")
    if not name:
        raise EncoderStringError(f"--custom_encoder: {shown!r} names no option.")
    if specifier:
        first = specifier.split(":")[0].lower()
        if first in ("a", "s", "d", "t"):
            raise EncoderStringError(f"--custom_encoder: {shown!r}: {_AUDIO_MESSAGE}")
        if not re.fullmatch(r"[vV](:0)?|0", specifier):
            raise EncoderStringError(
                f"--custom_encoder: {shown!r}: stream specifier ':{specifier}' is "
                "not supported. TAS writes one video stream; write the option "
                "bare or with ':v'."
            )
    return name


@dataclass(frozen=True)
class _Item:
    kind: str  # "pair", "flag" (value-less tool flag) or "word"
    name: str
    value: str | None
    shown: str


def _classify(tokens):
    """Tokens -> pairs, value-less flags and bare words, in typed order."""
    items = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token.startswith("-") and len(token) > 1:
            body = token.lstrip("-")
            if not body:
                raise EncoderStringError(
                    f"--custom_encoder: {token!r} is not an option. {ACCEPTED_FORMS}"
                )
            if "=" in body and _PAIR_NAME.match(body.partition("=")[0]):
                # --crf=16: a pair glued with '=' is taken as one.
                left, _, value = body.partition("=")
                items.append(_Item("pair", _splitName(left, token), value, token))
                continue
            name = _splitName(body, token)
            if name.lower() in _VALUELESS:
                items.append(_Item("flag", name.lower(), None, token))
                continue
            if index >= len(tokens):
                refusal = REFUSED_OPTIONS.get(name.lower())
                if refusal:
                    raise EncoderStringError(
                        f"--custom_encoder: {token} is not supported: {refusal}"
                    )
                raise EncoderStringError(
                    f"--custom_encoder: {token} needs a value (as in "
                    f"'{token} VALUE' or '{name}=VALUE')."
                )
            # Always its value, even when it starts with '-' or '+'.
            items.append(_Item("pair", name, tokens[index], f"{token} {tokens[index]}"))
            index += 1
            continue
        left, equals, value = token.partition("=")
        if equals and _PAIR_NAME.match(left):
            items.append(_Item("pair", _splitName(left, token), value, token))
            continue
        items.append(_Item("word", token, None, token))
    return items


def _encoderNames(hooks):
    names = []
    for entry in hooks.availableEncoders() or []:
        name = entry.get("name") if isinstance(entry, dict) else entry
        if name:
            names.append(str(name))
    return names


def _resolveCodecWord(word, hooks, encoders, *, explicit):
    """An encoder name or nickname -> the encoder; None when it is neither."""
    lowered = word.lower()
    if lowered in encoders:
        return lowered
    if lowered in NICKNAMES and (explicit or hooks.presetKwargs(lowered) is None):
        return NICKNAMES[lowered]
    return None


def _checkEncoder(codec, hooks, encoders):
    """describe_encoder's dict for a usable video encoder, else an error."""
    info = hooks.describeEncoder(codec)
    if info is None:
        if codec in encoders or _isOtherStreamEncoder(codec):
            raise EncoderStringError(_notVideoMessage(codec))
        raise EncoderStringError(
            f"--custom_encoder: this build has no encoder '{codec}'."
            f"{didYouMean(codec, encoders)}"
        )
    formats = [str(name) for name in info.get("pixel_formats") or []]
    if "vulkan" in codec:
        raise EncoderStringError(
            f"--custom_encoder: '{codec}' only takes Vulkan hardware frames, "
            "which TAS does not produce."
        )
    if info.get("is_hardware") and not formats:
        raise EncoderStringError(
            f"--custom_encoder: '{codec}' only takes hardware surfaces, which "
            "TAS does not produce. Use its software encoder or an NVENC/QSV/AMF one."
        )
    return info, formats


def _formatInfo(name, hooks):
    info = hooks.describePixelFormat(name)
    if info is None or info.get("is_hwaccel"):
        return None
    return info


def _rawDefaults(formats, hooks):
    """The 8-bit and >8-bit formats a raw encoder gets when none is named."""
    if not formats:
        return "yuv420p", "yuv420p10le"
    usable = [name for name in formats if _formatInfo(name, hooks) is not None]
    first = _formatInfo(usable[0], hooks) if usable else None
    if first and first.get("full_range_default"):
        # mjpeg lists yuvj420p first and refuses a limited-range yuv420p.
        eight = usable[0]
    else:
        eight = next((name for name in ("yuv420p", "nv12") if name in formats), None)
    if eight is None:
        eight = usable[0] if usable else formats[0]
    deep = next((name for name in ("yuv420p10le", "p010le") if name in formats), None)
    if deep is None:
        deep = next(
            (
                name
                for name in usable
                if int((_formatInfo(name, hooks) or {}).get("bits", 8)) > 8
            ),
            None,
        )
    return eight, deep


def _depthLabel(bits, chroma, info):
    if chroma:
        kind = f"{chroma[0]}:{chroma[1]}:{chroma[2]}"
    elif info.get("is_gray"):
        kind = "gray"
    elif info.get("is_rgb"):
        kind = "RGB"
    else:
        kind = ""
    return f"{bits}-bit {kind}".strip()


_TRAIT_KEYS = ("bits", "chroma", "is_rgb", "is_gray", "has_alpha", "full_range_default")


def _formatTraits(names, hooks):
    """((name, {trait: value}), ...) for the software formats among ``names``."""
    traits = []
    seen = set()
    for name in names:
        if not name or name in seen:
            continue
        seen.add(name)
        info = _formatInfo(name, hooks)
        if info is None:
            continue
        traits.append((str(name), tuple((key, info.get(key)) for key in _TRAIT_KEYS)))
    return tuple(traits)


def _pickFormat(current, codec, traits, listed, *, bits=None, chroma=None, relax=False):
    """The codec's format with this depth/chroma, keeping the rest of ``current``.

    ``traits`` is ``_formatTraits``' table, in the encoder's priority order.
    ``relax`` (the run's real base format, which the parse could not check)
    keeps what was asked for and gives up the inherited depth or chroma when
    the encoder has no format with both.
    """
    table = [(name, dict(info)) for name, info in traits]
    currentInfo = dict(table).get(str(current), {})
    currentBits = int(currentInfo.get("bits") or 8)
    wantBits = bits if bits is not None else currentBits

    def inherits(info):
        return (
            info.get("chroma", "") == currentInfo.get("chroma", "")
            and bool(info.get("is_rgb")) == bool(currentInfo.get("is_rgb"))
            and bool(info.get("is_gray")) == bool(currentInfo.get("is_gray"))
        )

    best = None
    for index, (name, info) in enumerate(table):
        infoBits = int(info.get("bits") or 0)
        if bits is not None and infoBits != bits:
            continue
        if chroma is not None and info.get("chroma", "") != chroma:
            continue
        depthOff = infoBits != wantBits
        classOff = chroma is None and not inherits(info)
        if (depthOff or classOff) and not relax:
            continue
        rank = (
            classOff,
            depthOff,
            infoBits > currentBits,
            abs(infoBits - currentBits),
            bool(info.get("has_alpha")) != bool(currentInfo.get("has_alpha")),
            bool(info.get("full_range_default"))
            != bool(currentInfo.get("full_range_default")),
            name.endswith("be"),
            index,
        )
        if best is None or rank < best[0]:
            best = (rank, name)
    if best is not None:
        return best[1]
    wantChroma = chroma if chroma is not None else currentInfo.get("chroma", "")
    names = list(listed) or [name for name, _ in table]
    raise EncoderStringError(
        f"--custom_encoder: {codec} has no "
        f"{_depthLabel(wantBits, wantChroma, currentInfo)} pixel format. "
        f"It takes: {', '.join(names) if names else 'none it reports'}."
    )


def shorthandFormat(spec: EncoderSpec, current, *, relax=True):
    """``current`` with the string's 8bit/10bit/420/... applied, or ``current``."""
    if spec.depthBits is None and not spec.chroma:
        return current
    return _pickFormat(
        current,
        spec.codec,
        spec.formatTraits,
        spec.codecFormats,
        bits=spec.depthBits,
        chroma=spec.chroma,
        relax=relax,
    )


def _optionTable(info):
    """name -> option. A name both the encoder and the generic context declare
    (profile, level) is listed once per class: the encoder's own entry is the
    one avcodec_open2 applies, so it wins."""
    table: dict = {}
    for option in (info or {}).get("options") or []:
        name = str(option.get("name"))
        if name not in table or option.get("private"):
            table[name] = option
    return table


def _wordOwners(codec, optionTable, word):
    """The preset/tune/profile options of ``codec`` that ``word`` is a value of."""
    owners = []
    for key in _WORD_KEYS:
        if key not in optionTable:
            continue
        constants = set(optionTable[key].get("constants") or [])
        constants.update(KNOWN_WORDS.get(codec, {}).get(key, ()))
        if word in constants:
            owners.append(key)
    return owners


def filterGraphNames(graph: str) -> list[str]:
    """The filter names of an ffmpeg ``-vf`` graph, in order.

    Splits on ``,`` and ``;`` outside quotes and escapes, skips ``[labels]``
    and reads each filter's name up to its ``=`` (or ``@id``).
    """
    segments = []
    current = []
    quoted = False
    escaped = False
    depth = 0
    for char in graph:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            current.append(char)
            escaped = True
        elif char == "'":
            current.append(char)
            quoted = not quoted
        elif quoted:
            current.append(char)
        elif char == "[":
            depth += 1
            current.append(char)
        elif char == "]":
            depth = max(depth - 1, 0)
            current.append(char)
        elif char in ",;" and depth == 0:
            segments.append("".join(current))
            current = []
        else:
            current.append(char)
    segments.append("".join(current))

    names = []
    for segment in segments:
        text = re.sub(r"^(\s*\[[^\]]*\])+", "", segment.strip()).strip()
        match = re.match(r"[A-Za-z0-9_]+", text)
        if not match:
            raise EncoderStringError(
                f"--custom_encoder: the filter graph {graph!r} has an empty "
                "filter. Write filters as name=args separated by commas, e.g. "
                "-vf hqdn3d,scale=1280:-2."
            )
        names.append(match.group(0))
    return names


def validateFilterGraph(graph: str, hooks: EncoderHooks) -> None:
    """Refuse a -vf graph the writer cannot run, naming the filter."""
    if not graph.strip():
        raise EncoderStringError("--custom_encoder: -vf needs a filter graph.")
    for name in filterGraphNames(graph):
        if name == "sws_flags":
            raise EncoderStringError(
                f"--custom_encoder: sws_flags is not supported: "
                f"{REFUSED_OPTIONS['sws_flags']}"
            )
        if name in REFUSED_FILTERS:
            instead = REFUSED_FILTERS[name]
            raise EncoderStringError(
                f"--custom_encoder: the '{name}' filter changes how many frames "
                "there are or when they are shown, which the writer does not "
                "allow (it encodes exactly the frames TAS produced)"
                + (f"; {instead}." if instead else ".")
            )
        info = hooks.describeFilter(name)
        if info is None:
            raise EncoderStringError(
                f"--custom_encoder: this build has no filter '{name}'."
                f"{didYouMean(name, hooks.availableFilters() or [])}"
            )
        if info.get("is_hardware"):
            raise EncoderStringError(
                f"--custom_encoder: '{name}' is a hardware filter; the frames "
                "reach the filters in system memory, so only software filters "
                "are supported."
            )
        counts = (
            info.get("inputs"),
            info.get("outputs"),
            info.get("video_inputs"),
            info.get("video_outputs"),
        )
        if any(count != 1 for count in counts):
            raise EncoderStringError(
                f"--custom_encoder: the '{name}' filter does not take exactly "
                "one video in and give one video out. Only a simple chain is "
                "supported (e.g. -vf hqdn3d,scale=1280:-2,format=yuv420p10le)."
            )


def _muxerOptions(name, hooks):
    info = hooks.describeMuxer(name)
    return set(info.get("options") or []) if info else set()


def _muxerOwners(option, hooks):
    return [name for name in MUXER_CANDIDATES if option in _muxerOptions(name, hooks)]


def _looksLikeOutput(word):
    lowered = word.lower()
    return lowered.endswith(_OUTPUT_EXTENSIONS) or "/" in word or "\\" in word


def parseEncoderString(
    text: str,
    hooks: EncoderHooks,
    *,
    baseMethod: str | None = None,
    container: str | None = None,
) -> EncoderSpec:
    """Parse a --custom_encoder string into an ``EncoderSpec``.

    ``baseMethod`` is --encode_method's value, the base when the string names
    none. ``container`` is the output extension when --output names one
    (".mkv"): a muxer option is then checked against that muxer.

    Raises ``EncoderStringError`` (a ``ValueError``) with a user-facing message.
    """
    items = _classify(tokenize(text))
    if not items:
        raise EncoderStringError(f"--custom_encoder is empty. {ACCEPTED_FORMS}")
    encoders = _encoderNames(hooks)

    # --- the base: one preset or one encoder, wherever it was typed ----------
    bases = []  # (shown, preset, codec, index, the bare word or None)
    for index, item in enumerate(items):
        if item.kind == "pair" and item.name.lower() in _CODEC_NAMES:
            value = str(item.value)
            if value.lower() == "copy":
                raise EncoderStringError(
                    "--custom_encoder: '-c:v copy' is not supported: TAS "
                    "encodes the frames it processed."
                )
            codec = _resolveCodecWord(value, hooks, encoders, explicit=True)
            if codec is None:
                hint = ""
                if hooks.presetKwargs(value.lower()) is not None:
                    hint = (
                        f" '{value}' is an --encode_method preset: write it "
                        "as a bare word."
                    )
                if _isOtherStreamEncoder(value):
                    raise EncoderStringError(_notVideoMessage(value))
                raise EncoderStringError(
                    f"--custom_encoder: this build has no encoder '{value}'."
                    f"{didYouMean(value, encoders)}{hint}"
                )
            bases.append((item.shown, None, codec, index, None))
        elif item.kind == "word":
            lowered = item.name.lower()
            if hooks.presetKwargs(lowered) is not None:
                bases.append((item.shown, lowered, None, index, item.name))
                continue
            codec = _resolveCodecWord(item.name, hooks, encoders, explicit=False)
            if codec is not None:
                bases.append((item.shown, None, codec, index, item.name))
    distinct = {(entry[1], entry[2]) for entry in bases}
    if len(distinct) > 1:
        # A word can be a preset name and also a preset/tune/profile value of
        # the encoder named next to it ("h264_nvenc lossless": NVENC's
        # lossless tune). It is the value when exactly one reading of the
        # string leaves one base.
        readings = []
        for candidate in sorted(distinct, key=str):
            candidateCodec = candidate[1]
            if candidate[0] is not None:
                candidateCodec = (hooks.presetKwargs(candidate[0]) or {}).get("codec")
            table = _optionTable(hooks.describeEncoder(str(candidateCodec)))
            others = [entry for entry in bases if (entry[1], entry[2]) != candidate]
            if all(
                entry[4] is not None
                and (
                    _wordOwners(candidateCodec, table, entry[4])
                    or _wordOwners(candidateCodec, table, entry[4].lower())
                )
                for entry in others
            ):
                readings.append(candidate)
        if len(readings) != 1:
            shown = " and ".join(repr(entry[0]) for entry in bases)
            raise EncoderStringError(
                f"--custom_encoder names more than one encoder ({shown}). Name "
                "one preset or one encoder; its settings are changed with "
                "key=value (a preset, tune or profile that is also a preset "
                "name is written tune=NAME)."
            )
        bases = [entry for entry in bases if (entry[1], entry[2]) == readings[0]]
    baseIndexes = {entry[3] for entry in bases}
    namedBase = bool(bases)
    preset = None
    codec = None
    if bases:
        preset, codec = bases[0][1], bases[0][2]
    elif baseMethod:
        preset = baseMethod
    else:
        raise EncoderStringError(
            f"--custom_encoder names no encoder. Start with an --encode_method "
            f"preset (x265) or an encoder name (libx265). {ACCEPTED_FORMS}"
        )

    baseKwargs: dict = {}
    if preset is not None:
        if preset in SEQUENCE_PRESETS:
            raise EncoderStringError(
                "--custom_encoder writes video files; use --encode_method png or jpeg."
            )
        kwargs = hooks.presetKwargs(preset)
        if kwargs is None:
            raise EncoderStringError(
                f"--custom_encoder: '{preset}' is not an --encode_method preset."
                f"{didYouMean(preset, hooks.presetNames)}"
            )
        baseKwargs = dict(kwargs)
        codec = str(baseKwargs["codec"])
    codec = str(codec)
    info, formats = _checkEncoder(codec, hooks, encoders)
    optionTable = _optionTable(info)
    rawFormat8, rawFormat16 = _rawDefaults(formats, hooks)

    def wordOwners(word):
        return _wordOwners(codec, optionTable, word)

    def allWords():
        words = []
        for key in _WORD_KEYS:
            if key in optionTable:
                words.extend(optionTable[key].get("constants") or [])
                words.extend(KNOWN_WORDS.get(codec, {}).get(key, ()))
        return words

    options: dict[str, str] = {}
    muxerOptions: dict[str, str] = {}
    state = {"pixelFormat": None, "filters": None, "audioOff": False}
    shorthands = {}  # "depth" / "chroma" -> (value, shown)

    def setShorthand(kind, value, shown):
        if kind in shorthands and shorthands[kind][0] != value:
            raise EncoderStringError(
                f"--custom_encoder: {shorthands[kind][1]!r} and {shown!r} "
                "disagree. Give one."
            )
        shorthands[kind] = (value, shown)

    def setOption(table, key, value, shown):
        if value == "":
            raise EncoderStringError(f"--custom_encoder: {shown!r} has no value.")
        if key in table and table[key] != value:
            raise EncoderStringError(
                f"--custom_encoder: '{key}' is given twice ({table[key]} and "
                f"{value}). Give it once."
            )
        table[key] = value

    def setPixelFormat(name, shown):
        described = hooks.describePixelFormat(name)
        if described is None:
            raise EncoderStringError(
                f"--custom_encoder: {shown!r}: there is no pixel format "
                f"'{name}'.{didYouMean(name, formats or _COMMON_FORMATS)}"
            )
        if described.get("is_hwaccel"):
            raise EncoderStringError(
                f"--custom_encoder: '{name}' is a hardware surface format; "
                "name the software format the encoder takes (nv12, p010le, ...)."
            )
        # An endian-less name (yuv420p10) is the native-endian format.
        name = str(described.get("name") or name)
        if formats and name not in formats:
            raise EncoderStringError(
                f"--custom_encoder: {codec} does not take '{name}'. It takes: "
                f"{', '.join(formats)}."
            )
        if state["pixelFormat"] not in (None, name):
            raise EncoderStringError(
                f"--custom_encoder: two pixel formats are named "
                f"({state['pixelFormat']} and {name}). Name one."
            )
        state["pixelFormat"] = name

    def unknownOption(name):
        hint = ""
        if hooks.describeFilter(name) is not None:
            hint = f" '{name}' is a filter: write it as -vf {name}=..."
        candidates = (
            list(optionTable)
            + ["pix_fmt", "vf", "c:v", "b:v", "q:v"]
            + sorted(_muxerOptions("mp4", hooks))
        )
        return EncoderStringError(
            f"--custom_encoder: {codec} has no option '{name}'."
            f"{didYouMean(name, candidates)}{hint}"
        )

    for index, item in enumerate(items):
        if index in baseIndexes:
            continue
        if item.kind == "flag":
            if item.name == "an":
                state["audioOff"] = True
            elif item.name != "y":
                raise EncoderStringError(
                    f"--custom_encoder: {item.shown} is not supported: "
                    f"{REFUSED_OPTIONS[item.name]}"
                )
            continue

        if item.kind == "pair":
            name = item.name
            lowered = name.lower()
            value = str(item.value)
            if lowered in REFUSED_OPTIONS:
                raise EncoderStringError(
                    f"--custom_encoder: {item.shown!r} is not supported: "
                    f"{REFUSED_OPTIONS[lowered]}"
                )
            if lowered == "pix_fmt":
                setPixelFormat(value, item.shown)
            elif lowered in _FILTER_NAMES:
                if state["filters"] is not None:
                    raise EncoderStringError(
                        "--custom_encoder: -vf is given twice. Write one graph, "
                        "its filters separated by commas."
                    )
                validateFilterGraph(value, hooks)
                state["filters"] = value
            elif lowered in _QSCALE_NAMES:
                try:
                    quality = float(value)
                except ValueError:
                    quality = math.nan
                if not math.isfinite(quality):
                    raise EncoderStringError(
                        f"--custom_encoder: {item.shown!r}: -q:v takes a number."
                    )
                setOption(options, "flags", "+qscale", item.shown)
                setOption(
                    options,
                    "global_quality",
                    str(int(round(quality * QP2LAMBDA))),
                    item.shown,
                )
            elif name in optionTable:
                setOption(options, name, value, item.shown)
            else:
                target = _muxerOptions(f"output{container}", hooks) if container else ()
                owners = _muxerOwners(name, hooks)
                if container and name in target:
                    setOption(muxerOptions, name, value, item.shown)
                elif owners and not (container and target):
                    setOption(muxerOptions, name, value, item.shown)
                elif owners:
                    raise EncoderStringError(
                        f"--custom_encoder: '{name}' is an option of the "
                        f"{'/'.join(owners)} muxer, which a {container} output "
                        "does not use."
                    )
                else:
                    raise unknownOption(name)
            continue

        word = item.name
        lowered = word.lower()
        if hooks.describePixelFormat(lowered) is not None:
            setPixelFormat(lowered, item.shown)
            continue
        depth = _DEPTH_WORD.match(lowered)
        if depth:
            setShorthand("depth", int(depth.group(1)), item.shown)
            continue
        if lowered in _CHROMA_WORDS:
            setShorthand("chroma", lowered, item.shown)
            continue
        owners = wordOwners(word) or wordOwners(lowered)
        if len(owners) == 1:
            setOption(
                options,
                owners[0],
                word if wordOwners(word) else lowered,
                item.shown,
            )
            continue
        if len(owners) > 1:
            spellings = " or ".join(f"{key}={word}" for key in owners)
            raise EncoderStringError(
                f"--custom_encoder: '{word}' is both a {' and a '.join(owners)} "
                f"of {codec}. Write {spellings}."
            )
        if _looksLikeOutput(word):
            raise EncoderStringError(
                f"--custom_encoder: {word!r} looks like an output file. TAS "
                "names the output with --output."
            )
        if _isOtherStreamEncoder(word):
            raise EncoderStringError(_notVideoMessage(word))
        candidates = (
            list(optionTable)
            + allWords()
            + list(hooks.presetNames)
            + encoders
            + list(formats)
        )
        raise EncoderStringError(
            f"--custom_encoder: unknown value '{word}'."
            f"{didYouMean(word, candidates)} {ACCEPTED_FORMS}"
        )

    pixelFormat = state["pixelFormat"]
    depthBits = shorthands["depth"][0] if "depth" in shorthands else None
    chroma = shorthands["chroma"][0] if "chroma" in shorthands else None
    base8 = baseKwargs.get("pixel_format") or rawFormat8
    formatTraits = _formatTraits(
        [*(formats or _COMMON_FORMATS), base8, rawFormat16, pixelFormat], hooks
    )
    if pixelFormat is not None and shorthands:
        # A named format is used as written, so a shorthand can only repeat
        # what it already says.
        named = dict(dict(formatTraits).get(pixelFormat, ()))
        for kind, key, label in (("depth", "bits", "-bit"), ("chroma", "chroma", "")):
            if kind not in shorthands:
                continue
            value, shown = shorthands[kind]
            if named.get(key) != value:
                has = named.get(key)
                if not has:
                    what = "no chroma subsampling"
                elif kind == "chroma":
                    what = ":".join(str(has))
                else:
                    what = f"{has}{label}"
                raise EncoderStringError(
                    f"--custom_encoder: {shown!r} does not fit the pixel format "
                    f"{pixelFormat} ({what}). A pixel format you name is used "
                    "as written: name the format or the shorthand, not both."
                )
        depthBits = chroma = None
    elif shorthands:
        # Checked now against the base's 8-bit format; the run's own
        # --bit_depth is applied when the keywords are built.
        _pickFormat(
            str(base8), codec, formatTraits, formats, bits=depthBits, chroma=chroma
        )
    muxerContainers = ()
    if muxerOptions:
        muxerContainers = tuple(
            name
            for name in MUXER_CANDIDATES
            if all(key in _muxerOptions(name, hooks) for key in muxerOptions)
        )

    return EncoderSpec(
        codec=codec,
        preset=preset,
        pixelFormat=pixelFormat,
        depthBits=depthBits,
        chroma=chroma,
        options=tuple(options.items()),
        muxerOptions=tuple(muxerOptions.items()),
        filters=state["filters"],
        audioOff=bool(state["audioOff"]),
        isHardware=bool(info.get("is_hardware")) or codec.endswith(HARDWARE_SUFFIXES),
        codecFormats=tuple(formats),
        rawFormat8=rawFormat8,
        rawFormat16=rawFormat16,
        namedBase=namedBase,
        formatTraits=formatTraits,
        muxerContainers=muxerContainers,
    )


# nelux's own quiet log level for the encoders whose -params string a user
# value replaces whole.
_PARAM_LOG_LEVELS = {"x265-params": "log-level=none", "svtav1-params": "log-level=1"}


def buildEncoderKwargs(spec: EncoderSpec, base: dict | None, bitDepth: str) -> dict:
    """``nelux.VideoEncoder`` keywords for ``spec``.

    ``base`` is the preset's own keywords (already resolved for the run's bit
    depth) or None for a raw encoder. User options go on top: a quality target
    or a bit rate replaces the preset's quality target, a preset replaces the
    preset's preset. A depth or chroma shorthand is applied to the format the
    base has at this bit depth; a named format is used as written. ``strict``
    is always on, so an option or pixel format the encoder does not take is an
    error instead of a silently different file.
    """
    userOptions = dict(spec.options)
    if base is not None:
        kwargs = {key: value for key, value in base.items() if key != "options"}
        baseOptions = dict(base.get("options") or {})
        if any(key in userOptions for key in (*QUALITY_KEYS, "b")):
            # -b:v too: left in place, a preset's crf / cq / global_quality
            # kept deciding the size and the bit rate was ignored or only a cap.
            kwargs.pop("cq", None)
            for key in QUALITY_KEYS:
                baseOptions.pop(key, None)
            if baseOptions.get("flags") == "+qscale":
                baseOptions.pop("flags")
        if "preset" in userOptions:
            kwargs.pop("preset", None)
        options = {**baseOptions, **userOptions}
    else:
        kwargs = {"codec": spec.codec}
        fallback = spec.rawFormat8
        chosen = spec.rawFormat16 if bitDepth == "16bit" else spec.rawFormat8
        if chosen or fallback:
            kwargs["pixel_format"] = chosen or fallback
        options = userOptions
        if not any(key in userOptions for key in (*QUALITY_KEYS, "b")):
            # The codec's own rate control, as the ffmpeg CLI runs it with no
            # -b:v; nelux would otherwise set its 4 Mb/s default.
            kwargs["bit_rate"] = 0
    if spec.pixelFormat:
        kwargs["pixel_format"] = spec.pixelFormat
    elif kwargs.get("pixel_format"):
        kwargs["pixel_format"] = shorthandFormat(spec, kwargs["pixel_format"])
    for key, entry in _PARAM_LOG_LEVELS.items():
        # A user value replaces nelux's whole string, its quiet log level included.
        if key in options and "log-level" not in options[key]:
            options[key] = f"{options[key]}:{entry}" if options[key] else entry
    kwargs["options"] = options
    if spec.muxerOptions:
        kwargs["muxer_options"] = dict(spec.muxerOptions)
    if spec.filters:
        kwargs["filters"] = spec.filters
    kwargs["strict"] = True
    return kwargs


def describeKwargs(kwargs: dict) -> str:
    """The startup line: what the encoder will be opened with."""
    words = [str(kwargs.get("codec", ""))]
    if kwargs.get("pixel_format"):
        words.append(str(kwargs["pixel_format"]))
    for key in ("preset", "cq"):
        if kwargs.get(key) is not None:
            words.append(f"{key}={kwargs[key]}")
    words += [f"{key}={value}" for key, value in (kwargs.get("options") or {}).items()]
    line = "Encoder: " + " ".join(words)
    if kwargs.get("muxer_options"):
        line += " | container: " + " ".join(
            f"{key}={value}" for key, value in kwargs["muxer_options"].items()
        )
    if kwargs.get("filters"):
        line += f" | filters: {kwargs['filters']}"
    return line


__all__ = [
    "ACCEPTED_FORMS",
    "CUSTOM_PREFIX",
    "EncoderHooks",
    "EncoderSpec",
    "EncoderStringError",
    "REFUSED_FILTERS",
    "REFUSED_OPTIONS",
    "buildEncoderKwargs",
    "describeKwargs",
    "didYouMean",
    "filterGraphNames",
    "isCustomEncoder",
    "lookupSpec",
    "parseEncoderString",
    "quoteToken",
    "registerSpec",
    "shorthandFormat",
    "tokenize",
    "validateFilterGraph",
]
