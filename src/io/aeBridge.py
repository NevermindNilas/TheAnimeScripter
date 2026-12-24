"""Frames straight from After Effects, without a rendered file in between.

The TAS panel's After Effects plug-in renders a comp and serves it over a local
pipe (its ``native/frame-bridge``, where the protocol is described). A run reads
it when ``--input`` is ``ae-bridge:<pipe name>:<session>``: the size, the frame
rate and the audio come first, then every frame once, in order. There is no
seeking and no second reading, so only the frame loop can take such an input.
"""

import atexit
import json
import logging
import os
import re
import socket
import struct
import tempfile
import time
import wave

_INPUT = re.compile(r"ae-bridge:([\w.-]+):(\w+)")

# The one stream of this run: the metadata probe opens it, the decoder reads it.
_opened: AeBridgeStream | None = None

# Runs that read the input themselves instead of through the frame loop.
_OWN_READERS = (
    "autoclip",
    "dedup",
    "depth",
    "moblur",
    "obj_detect",
    "segment",
    "stabilize",
)


class AeBridgeError(RuntimeError):
    """After Effects stopped sending frames; the message says why."""


def isAeBridgeInput(value) -> bool:
    return _INPUT.fullmatch(str(value or "").strip()) is not None


def unsupportedReason(args) -> str | None:
    """Why this run cannot read its input from After Effects, or ``None``."""
    from src.sceneChange.prepass import PREPASS_METHODS

    for flag in _OWN_READERS:
        if getattr(args, flag, False):
            return f"--{flag} cannot read frames from After Effects directly"
    if (
        getattr(args, "scenechange", False)
        and getattr(args, "scenechange_method", None) in PREPASS_METHODS
    ):
        return (
            f"--scenechange {args.scenechange_method} reads the input twice, which "
            "frames from After Effects do not allow"
        )
    if getattr(args, "inpoint", 0) or getattr(args, "outpoint", 0):
        return "--inpoint and --outpoint have no use on frames from After Effects"
    return None


def openBridge(value) -> AeBridgeStream:
    """The stream for this ``--input``, connected on first use."""
    global _opened
    if _opened is None or _opened.source != value:
        closeBridge()
        _opened = AeBridgeStream(value)
    return _opened


def closeBridge() -> None:
    global _opened
    if _opened is not None:
        _opened.close()
        _opened = None


def audioSource(videoInput):
    """The file a writer copies audio from: the input, or After Effects' audio."""
    if not isAeBridgeInput(videoInput):
        return videoInput
    return openBridge(videoInput).audioPath or ""


def _connect(name: str):
    """The pipe as a raw, unbuffered file."""
    if os.name != "nt":
        connection = socket.socket(socket.AF_UNIX)
        connection.connect(os.path.join(tempfile.gettempdir(), f"{name}.sock"))
        # The file keeps the socket open.
        with connection:
            return connection.makefile("rwb", buffering=0)
    for _ in range(100):
        try:
            return open(rf"\\.\pipe\{name}", "r+b", buffering=0)
        except OSError as error:
            if getattr(error, "winerror", None) != 231:  # ERROR_PIPE_BUSY
                raise
            time.sleep(0.02)
    raise TimeoutError("the pipe stayed busy")


class AeBridgeStream:
    def __init__(self, source: str):
        self.source = source
        self.audioPath: str | None = None
        self._next: tuple[bytes, int] | None = None
        name, session = _INPUT.fullmatch(source.strip()).groups()
        try:
            self._pipe = _connect(name)
        except OSError as error:
            raise AeBridgeError(
                f"After Effects is not sending frames: {error}"
            ) from error
        try:
            self._pipe.write(
                json.dumps({"cmd": "attach", "session": session}).encode() + b"\n"
            )
            reply = json.loads(self._readLine())
            if not reply["ok"]:
                raise AeBridgeError(reply["error"])
            info = reply["info"]
            self.width: int = info["width"]
            self.height: int = info["height"]
            self.fps: float = info["fpsNum"] / info["fpsDen"]
            self.frameCount: int = info["frames"]
            self.bitDepth: int = info["bitDepth"]
            self._readAudio(info["audio"])
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Hangs up. After Effects stops rendering if there were frames left."""
        self._pipe.close()

    def frames(self):
        """Every frame, as HWC uint8 or uint16 arrays."""
        import numpy as np

        dtype = np.dtype("u1" if self.bitDepth == 8 else "<u2")
        for _ in range(self.frameCount):
            kind, length = self._header()
            frame = np.empty((self.height, self.width, 3), dtype)
            if kind != b"F" or length != frame.nbytes:
                raise AeBridgeError(f"unexpected {kind!r} message of {length} bytes")
            self._readInto(memoryview(frame).cast("B"))
            yield frame
        # The end message: After Effects learns that everything arrived.
        self._header()

    def _readAudio(self, audio) -> None:
        """Saves the audio, which is all sent before the first frame, as a file
        for the encoder."""
        if not audio:
            return
        handle, path = tempfile.mkstemp(prefix="TAS-AE-", suffix=".wav")
        atexit.register(_remove, path)
        with os.fdopen(handle, "wb") as file, wave.open(file, "wb") as out:
            out.setnchannels(audio["channels"])
            out.setsampwidth(2)
            out.setframerate(audio["rate"])
            while True:
                kind, length = self._header()
                if kind != b"A":
                    self._next = (kind, length)
                    break
                samples = bytearray(length)
                self._readInto(memoryview(samples))
                out.writeframesraw(samples)
        self.audioPath = path

    def _header(self) -> tuple[bytes, int]:
        """The next message's type and length. An end message is read whole, and
        raises when it is there because After Effects could not go on."""
        if self._next is not None:
            header, self._next = self._next, None
            return header
        raw = bytearray(5)
        self._readInto(memoryview(raw))
        kind, length = struct.unpack("<cI", raw)
        if kind == b"E":
            text = bytearray(length)
            self._readInto(memoryview(text))
            end = json.loads(text)
            if not end["ok"]:
                raise AeBridgeError(end["error"])
        return kind, length

    def _readLine(self) -> bytes:
        line = bytearray()
        byte = bytearray(1)
        while byte != b"\n":
            self._readInto(memoryview(byte))
            line += byte
        return bytes(line)

    def _readInto(self, view: memoryview) -> None:
        while view:
            try:
                count = self._pipe.readinto(view)
            except OSError as error:
                raise AeBridgeError(f"After Effects hung up: {error}") from error
            if not count:
                raise AeBridgeError("After Effects hung up")
            view = view[count:]


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError as error:
        logging.debug(f"Could not remove {path}: {error}")
