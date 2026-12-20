"""One definition of "did this run actually produce its output?".

`main.py:_videoFailed` and `src/server/aeComms.py:reportTerminalStatus` both
answer that question -- for the batch exit code and for the After Effects
panel -- and they have to agree, or a run is reported one way to the shell and
the other way to the UI.
"""

import logging
import os
import re
import shutil

# The image2 muxer's frame counter: ``%d`` or a zero-padded ``%05d``.
_FRAME_COUNTER = re.compile(r"%(?:0(\d+))?d")


def isSequencePattern(path) -> bool:
    """Whether ``path`` is an FFmpeg image2 pattern rather than a real file.

    A bare ``%`` is not enough: ``50%_off.mp4`` is an ordinary file name, and
    mistaking it for a pattern means skipping the checks that would otherwise
    catch it missing.
    """
    return _FRAME_COUNTER.search(os.path.basename(str(path or ""))) is not None


def sequenceWrote(patternPath: str) -> bool:
    """Whether an image2 pattern like ``frames_%05d.png`` produced any frame.

    FFmpeg expands the ``%05d`` itself, so the pattern is never a real path and
    ``os.path.getsize`` on it always raises. Look in its directory instead --
    but match the counter, not just the prefix and the extension, or a stray
    ``frames_old.png`` the user left in the folder reads as a written frame.
    """
    basename = os.path.basename(patternPath or "")
    counter = _FRAME_COUNTER.search(basename)
    if counter is None:
        return False
    # ``%05d`` is a minimum width rather than a fixed one: FFmpeg writes a
    # sixth digit once the counter passes 99999.
    width = int(counter.group(1) or 1)
    frame = re.compile(
        re.escape(basename[: counter.start()])
        + rf"\d{{{width},}}"
        + re.escape(basename[counter.end() :])
    )
    directory = os.path.dirname(patternPath) or "."
    try:
        entries = os.listdir(directory)
    except OSError:
        return False
    for name in entries:
        if not frame.fullmatch(name):
            continue
        try:
            if os.path.getsize(os.path.join(directory, name)) > 0:
                return True
        except OSError:
            continue
    return False


def truncatedDecodeError(readBuffer, expectedFrames: int, writeBuffer=None):
    """The pipeline error to blame for a bad output, or ``None``.

    A decode that dies part-way can only signal it by putting its end-of-stream
    sentinel, which reads exactly like a clean EOF, so every consumer used to
    finish "successfully" on a truncated file. But an error raised *after* the
    last frame was queued -- a decoder teardown error, a corrupt trailing
    packet -- leaves a complete, correct output, and failing that run would be
    a lie in the other direction. Only frames actually missing count.

    The writer has the same shape: it catches every encoding exception, logs
    it, and leaves the output file's size as the only signal. That is enough
    for a single file, which ends up 0 bytes, but not for an image sequence --
    one written frame out of five hundred looks exactly like success.
    """
    error = getattr(writeBuffer, "encodeError", None)
    if error is not None:
        return error

    error = getattr(readBuffer, "decodeError", None)
    if error is None:
        return None
    delivered = getattr(readBuffer, "_emittedFrames", 0)
    if expectedFrames and delivered >= expectedFrames:
        logging.warning(
            f"Decoder raised after delivering {delivered}/{expectedFrames} "
            f"frames; output is complete: {error}"
        )
        return None
    return error


def _ebmlSize(f):
    """The EBML size at ``f``'s position, or ``None`` for an unknown one."""
    first = f.read(1)[0]
    length = 9 - first.bit_length()
    value = int.from_bytes(bytes([first & (0xFF >> length)]) + f.read(length - 1))
    return None if value == (1 << (7 * length)) - 1 else value


def cutOffInputError(inputPath: str):
    """Why a Matroska/WebM input that decoded to its end is not whole, or ``None``.

    A cut-off AVI or MP4 makes the decoder raise; a cut-off MKV or WebM ends
    like a complete one. But its Segment says how long it should be, unless it
    was streamed or never finished (an interrupted recording): those have no
    size to compare with and are taken as they are.
    """
    try:
        size = os.path.getsize(inputPath)
        with open(inputPath, "rb") as f:
            if f.read(4) != b"\x1a\x45\xdf\xa3":
                return None
            f.seek(_ebmlSize(f), os.SEEK_CUR)
            if f.read(4) != b"\x18\x53\x80\x67":
                return None
            segment = _ebmlSize(f)
            expected = None if segment is None else f.tell() + segment
    except OSError, TypeError, ValueError, IndexError:
        return None
    if expected is None or size >= expected:
        return None
    return RuntimeError(
        f"The input '{inputPath}' is cut off: it should be {expected} bytes but is "
        f"{size}. The output ends where the input does. Download or copy it again."
    )


def recordWriterFailure(owner) -> None:
    """Fold the writer's own error into ``owner.processingError``.

    Call it only once the writer thread has FINISHED. ``truncatedDecodeError``
    reads ``encodeError`` as the frame loop ends, while the encoder may still
    be working through its queue, so an encoder error raised later (on the
    last frames, or nothing to encode) was never counted, and the
    size-only ``outputWasWritten`` then took a partial file -- or an earlier
    run's file at the same path -- for this run's output.
    """
    if getattr(owner, "processingError", None) is None:
        owner.processingError = getattr(
            getattr(owner, "writeBuffer", None), "encodeError", None
        )


# Containers of the mov muxer, which writes its index (moov) only on close.
_MOV_FAMILY = (".mp4", ".mov", ".m4v")

# Less free space than this after a run means the encoder ran out of it.
_DISK_FULL_BYTES = 1 << 16


def _diskIsFull(path) -> bool:
    """Whether the output's disk is known to be full. A mount that cannot say
    (an error, or every figure 0 on some network and FUSE mounts) is not."""
    try:
        usage = shutil.disk_usage(os.path.dirname(os.path.abspath(path)))
    except OSError:
        return False
    return usage.total > 0 and usage.free < _DISK_FULL_BYTES


def _movIsComplete(path) -> bool:
    """Whether an MP4/MOV has its index and media, and every box is whole."""
    size = os.path.getsize(path)
    position = 0
    hasIndex = hasMedia = False
    with open(path, "rb") as f:
        while position < size:
            f.seek(position)
            header = f.read(16)
            if len(header) < 8:
                return False
            length = int.from_bytes(header[:4], "big")
            if length == 1:
                length = int.from_bytes(header[8:16], "big")
            elif length == 0:  # runs to the end of the file
                length = size - position
            if length < 8 or position + length > size:
                return False
            hasIndex = hasIndex or header[4:8] == b"moov"
            # 16: the header of a 64-bit box, the largest an empty one has.
            hasMedia = hasMedia or (header[4:8] == b"mdat" and length > 16)
            position += length
    return hasIndex and hasMedia


def unfinishedOutputError(outputPath: str):
    """Why a closed output is not a whole file, or ``None``.

    nelux only logs a failed write, so a disk that filled up mid-encode ended
    as exit 0 with an unplayable file. An MP4/MOV shows it by itself: its index
    is written last. The other containers and image sequences stay readable when
    cut short, so for them the full disk itself is the evidence.
    """
    try:
        isMov = os.path.splitext(outputPath)[1].lower() in _MOV_FAMILY
        if isMov and _movIsComplete(outputPath):
            return None
    except FileNotFoundError:
        return None  # nothing was written: outputWasWritten reports that
    except OSError as error:
        return RuntimeError(f"The output {outputPath} cannot be read back: {error}")
    if _diskIsFull(outputPath):
        return RuntimeError(
            f"The disk is full, so {outputPath} is incomplete. Free some space "
            "and run again."
        )
    if isMov:
        return RuntimeError(
            f"{outputPath} was not finished and will not play: the encoder could "
            "not write all of it (a full disk, a file size limit or a lost drive)."
        )
    return None


def outputWasWritten(outputPath: str) -> bool:
    """Whether the run left something at ``outputPath``.

    Handles the image-sequence case, where the path is an FFmpeg pattern
    rather than a file. A bare ``%`` does not make one: ``50%_off.mp4`` is a
    perfectly ordinary file name, and skipping its size check for a directory
    listing would report the wrong outcome for it.
    """
    if isSequencePattern(outputPath):
        return sequenceWrote(outputPath)
    try:
        return os.path.getsize(outputPath) > 0
    except OSError, TypeError:
        return False
