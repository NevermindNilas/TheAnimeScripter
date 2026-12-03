"""nelux's side of --custom_encoder: the describe_* hooks and the dry-open.

Everything here imports nelux lazily, so the grammar in
``src/io/encoderString.py`` and the validator stay importable without it.
``describe_encoder`` and its siblings, ``VideoEncoder(strict=, filters=,
muxer_options=)`` and the ``pixel_format`` property are nelux >= 0.25.0.
"""

from __future__ import annotations

import os
import shutil
import tempfile

from src.io.encoderString import HARDWARE_SUFFIXES, EncoderHooks

NELUX_TOO_OLD_MESSAGE = (
    "--custom_encoder needs nelux >= 0.25.0; run --download_requirements"
)

# Small, even, and legal for every encoder family the string can name
# (prores and dnxhd included): the validator's dry-open only checks that the
# encoder and the container accept the settings. What depends on the frame
# size (a -vf crop=1280:536, DNxHD's fixed sizes) is checked by
# ``checkRunSize`` once the run knows its output size.
PROBE_WIDTH = 256
PROBE_HEIGHT = 144
PROBE_FPS = 24


class EncoderProbeUnavailable(RuntimeError):
    """The installed nelux has no describe_encoder (older than 0.25.0)."""


def _nelux():
    import nelux

    return nelux


def neluxHooks(presetNames=()) -> EncoderHooks:
    """The grammar's hooks, answered by the installed nelux.

    Raises ``EncoderProbeUnavailable`` when nelux is missing or too old.
    """
    try:
        nelux = _nelux()
    except Exception as error:
        raise EncoderProbeUnavailable(NELUX_TOO_OLD_MESSAGE) from error
    if not hasattr(nelux, "describe_encoder"):
        raise EncoderProbeUnavailable(NELUX_TOO_OLD_MESSAGE)
    return EncoderHooks(
        describeEncoder=nelux.describe_encoder,
        describePixelFormat=nelux.describe_pixel_format,
        describeFilter=nelux.describe_filter,
        describeMuxer=nelux.describe_muxer,
        availableEncoders=nelux.get_available_encoders,
        presetNames=tuple(presetNames),
        availableFilters=getattr(nelux, "get_available_filters", list),
    )


def describePixelFormat(name) -> dict | None:
    """nelux's describe_pixel_format, or None when it cannot be asked."""
    if not name:
        return None
    try:
        return _nelux().describe_pixel_format(str(name))
    except Exception:
        return None


def isFullRange(pixelFormat, options, info=None) -> bool:
    """Whether a YUV encode is full range: a yuvj* format or -color_range pc."""
    colourRange = str((options or {}).get("color_range", "")).lower()
    if colourRange in ("pc", "jpeg", "full", "2"):
        return True
    if colourRange in ("tv", "mpeg", "limited", "1"):
        return False
    if info is None:
        info = describePixelFormat(pixelFormat)
    if info is not None:
        return bool(info.get("full_range_default"))
    return str(pixelFormat or "").startswith("yuvj")


def customColour(kwargs: dict, sourceColour: dict, grayscale: bool, describe=None):
    """What a --custom_encoder destination is and the colour options it gets.

    Returns ``(colourOptions, yuvOutput, fullRange, bits)``. Shared by the
    writer and the validator's dry-open, so the encoder is probed with the
    options the run will open it with (mjpeg refuses limited range).

    - YUV: ``sourceColour`` (the bt709 / bt2020 matrix and tags), tagged ``pc``
      when the destination is full range (yuvj*, or the user's -color_range).
    - RGB: no matrix; tagged ``rgb`` / ``pc`` as the ffmpeg CLI tags it. nelux
      would otherwise tag its default YUV matrix, which makes libx264rgb write
      a stream decoders read as YUV.
    - Gray, and a gray (depth) pipe into a YUV format: none.
    - A gray pipe into an RGB format (libx264rgb takes nothing else) is tagged
      as RGB is: untagged, the GBR stream was read back as limited-range YUV,
      a green and magenta depth map.

    The user's own colour options are not in the result; they go on top.
    ``describe`` replaces nelux's describe_pixel_format (the validator's hooks).
    """
    describe = describe or describePixelFormat
    pixelFormat = str(kwargs.get("pixel_format", "") or "")
    info = describe(pixelFormat) if pixelFormat else None
    if info is None:
        yuvOutput = pixelFormat.startswith(("yuv", "nv", "p0"))
        isRgb = False
        bits = 8
    else:
        isRgb = bool(info.get("is_rgb"))
        yuvOutput = not (isRgb or info.get("is_gray"))
        bits = int(info.get("bits", 8))
    if isRgb:
        return {"colorspace": "rgb", "color_range": "pc"}, False, False, bits
    if grayscale:
        return {}, yuvOutput, False, bits
    if not yuvOutput:
        return {}, False, False, bits
    fullRange = isFullRange(pixelFormat, kwargs.get("options"), info)
    colourOptions = dict(sourceColour)
    if fullRange:
        colourOptions["color_range"] = "pc"
    return colourOptions, True, fullRange, bits


def uint16White(
    yuvOutput: bool, fullRange: bool, bits: int, hardware: bool = False
) -> float:
    """The uint16 RGB value nelux's encoder takes for white (measured, 0.25.0).

    Into YUV deeper than 8 bits it is 65283 in either range (65283 lands on
    940 limited and on 1023 full at 10-bit; 65535 gives 943 limited and clips
    full). Into 8-bit YUV nelux's CPU path divides by 257 first, so white is
    65535 in either range (65283 is 254 there: luma 234 instead of 235). An
    8-bit limited NVENC/QSV/AMF destination keeps 65283, what the
    --encode_method presets send those encoders (their GPU convert was not
    measured for this). RGB and gray are not rescaled.
    """
    if not yuvOutput:
        return 65535.0
    if bits <= 8 and (fullRange or not hardware):
        return 65535.0
    return 65283.0


def _blackFrame(width: int, height: int):
    """One uint8 RGB frame for the dry-open, or None without torch."""
    try:
        import torch
    except Exception:
        return None
    return torch.zeros((height, width, 3), dtype=torch.uint8)


def dryOpen(
    kwargs: dict,
    extension: str,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
) -> dict | None:
    """Open the encoder, write one black frame and close; what it opened with.

    Without a size it is the startup probe: the small test frame first, then
    ``_FIXED_FORMAT_PROBES`` for an encoder that only takes fixed frame sizes
    (h263, h261, dvvideo). One that opens at any of them passes, and the run's
    own size is settled by ``checkRunSize``; when none opens, the first
    refusal is the one reported. With a size, that size alone is tried.
    """
    if width is not None and height is not None:
        return _openOnce(kwargs, extension, width, height, fps or PROBE_FPS)
    try:
        return _openOnce(kwargs, extension, PROBE_WIDTH, PROBE_HEIGHT, PROBE_FPS)
    except ValueError as first:
        for probeWidth, probeHeight, probeFps in _FIXED_FORMAT_PROBES:
            try:
                return _openOnce(kwargs, extension, probeWidth, probeHeight, probeFps)
            except ValueError:
                continue
        raise first


# Frame sizes and rates the fixed-format encoders take: CIF, PAL and NTSC
# SD, and 1080p.
_FIXED_FORMAT_PROBES = (
    (352, 288, 25),
    (720, 576, 25),
    (720, 480, 30000 / 1001),
    (1920, 1080, 25),
)


def _openOnce(
    kwargs: dict, extension: str, width: int, height: int, fps: float
) -> dict | None:
    """One open of the encoder at one frame size and rate (see ``dryOpen``).

    The frame is what makes the muxer write its header, which is where libav
    refuses a codec the container cannot hold (AV1 into .mov, 10-bit rawvideo
    into .mkv): a frameless open passed those.

    Returns ``{"pixel_format", "width", "height"}`` (values None where the
    encoder does not report them), or None for a hardware encoder: those need
    a GPU session, so they are left to the writer's own failure path. Raises
    ``ValueError`` carrying nelux's message when the encoder, an option, the
    pixel format, the filter graph or the container is refused.
    """
    codec = str(kwargs.get("codec", ""))
    if codec.endswith(HARDWARE_SUFFIXES):
        return None
    nelux = _nelux()
    folder = tempfile.mkdtemp(prefix="tas-encoder-probe-")
    encoder = None
    try:
        try:
            encoder = nelux.VideoEncoder(
                os.path.join(folder, f"probe{extension}"),
                width=int(width),
                height=int(height),
                fps=fps or PROBE_FPS,
                **kwargs,
            )
        except TypeError:
            # A nelux without strict=/filters=/muxer_options= is not a verdict
            # on the settings: callers tell it apart from a refusal.
            raise
        except Exception as error:
            raise ValueError(str(error)) from error
        opened = {
            "pixel_format": getattr(encoder, "pixel_format", None),
            "width": getattr(encoder, "width", None),
            "height": getattr(encoder, "height", None),
        }
        frame = _blackFrame(int(width), int(height))
        try:
            if frame is not None:
                encoder.encode_frame(frame)
            closing, encoder = encoder, None
            closing.close()
        except Exception as error:
            message = str(error)
            if "writing header" in message:
                # libav's whole message for a codec the container cannot hold.
                message += (
                    f": a {extension} file cannot hold {codec}"
                    + (
                        f" in {opened['pixel_format']}"
                        if opened["pixel_format"]
                        else ""
                    )
                    + "; name another --output extension or pixel format"
                )
            raise ValueError(message) from error
        return opened
    finally:
        if encoder is not None:
            try:
                encoder.close()
            except Exception:
                pass
        shutil.rmtree(folder, ignore_errors=True)


def probeKwargs(kwargs: dict, grayscale: bool = False, describe=None) -> dict:
    """``kwargs`` with the colour options the writer adds for a default source."""
    from src.io.encodingSettings import colorSpaceOptions

    colourOptions = customColour(kwargs, colorSpaceOptions({}), grayscale, describe)[0]
    return {**kwargs, "options": {**colourOptions, **(kwargs.get("options") or {})}}


def checkRunSize(
    method, output, width, height, bitDepth="8bit", grayscale=False, fps=None
):
    """Open a --custom_encoder method once at the run's real output size and rate.

    The validator's dry-open runs at a small test size, before the frame size
    is known. A filter graph written for the real frames (crop=1280:536) or a
    codec with size rules is settled here, still before any model loads.
    Raises ``ValueError`` with the message to show. Hardware encoders and a
    nelux that cannot be asked are left to the writer.
    """
    from src.io.encodingSettings import matchNeluxEncoder

    extension = os.path.splitext(str(output or ""))[1].lower()
    if not extension:
        return
    kwargs = probeKwargs(matchNeluxEncoder(method, bitDepth, grayscale), grayscale)
    try:
        dryOpen(kwargs, extension, int(width), int(height), fps or PROBE_FPS)
    except TypeError:
        return
    except ValueError as error:
        raise ValueError(
            f"--custom_encoder cannot encode {int(width)}x{int(height)} frames "
            f"into {os.path.basename(str(output))}: {error}"
        ) from None


# (encode_method, extension) pairs already opened in this process.
_CONTAINER_CHECKS: dict[tuple[str, str], str | None] = {}


def checkContainer(kwargs: dict, method: str, extension: str) -> None:
    """Raise ``ValueError`` when ``extension``'s muxer refuses this encoder.

    One dry-open per (method, extension), so a batch pays for each container
    once. Silent when nelux cannot be asked (the writer then reports it).
    Without the filter graph: it has no say in what the container holds, and
    one written for the run's frame size cannot be set up on the test frame
    (``checkRunSize`` opens it at the real size).
    """
    key = (method, extension.lower())
    if key not in _CONTAINER_CHECKS:
        try:
            bare = {name: value for name, value in kwargs.items() if name != "filters"}
            dryOpen(bare, extension.lower())
            _CONTAINER_CHECKS[key] = None
        except ValueError as error:
            _CONTAINER_CHECKS[key] = str(error)
        except Exception:
            _CONTAINER_CHECKS[key] = None
    message = _CONTAINER_CHECKS[key]
    if message:
        raise ValueError(message)
