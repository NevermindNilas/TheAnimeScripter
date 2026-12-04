"""Push-fed lag ring for one edge of the frame pipeline.

Every stage in the processing chain receives its input as a stream of
``FrameSlot`` objects pushed from upstream. A temporal driver needs neighbouring
frames handed to it, so each stage owns a ``LagRing``: it holds the last ``past``
slots plus the ``future`` slots that have not yet been emitted, and runs a
*centre* only once its future neighbours have arrived. Drivers declare their
demand as ``temporalWindow = (past, future)`` on the class; ``temporalDemand``
reads it, and a stage with no declaration is ``(0, 0)`` and runs as soon as its
frame arrives.

Three properties beyond the window size:

**Domain.** A neighbour is only meaningful in the same processing domain as the
frame it neighbours. Each edge carries the frames of its own stream, so a
driver's neighbour is the next item on that stream: the restore-domain source
frame for a stage before interpolation, the next interpolated output for a stage
after it (see ``src/pipeline/executor.py``, option A).

**Validity.** A neighbour across a hard scene cut is not context, it is a
different shot. ``Window.following`` is ``None`` there, exactly as it is at the
end of the stream, and every temporal driver already treats ``nextFrame=None``
as "no future context". ``Window.past`` and ``Window.ahead`` stop at the cut
the same way, on their own side.

**Order.** A centre is run exactly once, in increasing index order, so recurrent
drivers (AnimeSR carries ``prevFrame`` and a hidden ``state``) see frames in
sequence.
"""

from collections import namedtuple

Window = namedtuple("Window", "centre past following ahead", defaults=((),))
"""One run of a stage: the slot being processed, the slots before it in its
shot up to the declared ``past`` (oldest first, starting at the cut slot that
opens the shot at the earliest; empty when the centre is a cut), the slot after
it (``None`` at the end of the stream or across a scene cut), and every slot
after it up to the declared ``future`` (oldest first, stopping before a cut or
at the end of the stream, so ``ahead[0]`` is ``following``)."""


class FrameSlot:
    """One frame on a stream, plus the metadata later stages depend on.

    ``frame`` is the frame in the stream's own domain. ``isCut`` marks a hard scene
    cut *at* this frame, i.e. between it and the frame before it on the same
    stream. ``dupsBefore`` is how many source frames the smooth-dedup detector
    dropped between the previous admitted frame and this one, so the interpolation
    gap can be widened to cover them. ``sourcePos`` is the source position the frame
    was produced for. ``isCentre`` marks a frame that belongs to a source position
    (as opposed to an interpolated or held frame) and so is what a trailing
    duplicate is cloned from. ``cacheKey`` names the source slot a held copy was
    copied from; a downstream stateless upscaler reuses its output for copies that
    share a key within one interpolation gap. ``gapPositions`` is set on a frame an
    expander generated or held while a mask is in the run: the 0-based decoded
    frames its pixels came from, sorted. ``None`` means the frame is decoded frame
    ``sourcePos - 1`` itself.
    """

    __slots__ = (
        "frame",
        "isCut",
        "dupsBefore",
        "sourcePos",
        "isCentre",
        "cacheKey",
        "gapPositions",
    )

    def __init__(
        self,
        frame,
        isCut: bool = False,
        dupsBefore: int = 0,
        sourcePos: int = 0,
        isCentre: bool = False,
        cacheKey=None,
        gapPositions: tuple[int, ...] | None = None,
    ):
        self.frame = frame
        self.isCut = isCut
        self.dupsBefore = dupsBefore
        self.sourcePos = sourcePos
        self.isCentre = isCentre
        self.cacheKey = cacheKey
        self.gapPositions = gapPositions


class LagRing:
    """Bounded push-fed window that releases each centre once its future is known.

    ``push`` takes the next slot of the stream and returns the ``Window`` s that
    became runnable, in order. ``flush`` is the end of the stream: every remaining
    centre is released with whatever future it has (``None`` at the very end).
    At most ``past + 1 + future`` slots are retained.
    """

    __slots__ = ("past", "future", "_buf", "_base", "_next", "_seen")

    def __init__(self, past: int = 0, future: int = 0):
        if past < 0 or future < 0:
            raise ValueError(f"window bounds must be non-negative, got {past, future}")
        self.past = past
        self.future = future
        self._buf: list = []  # slots still needed, oldest first
        self._base = 0  # absolute stream index of _buf[0]
        self._next = 0  # absolute index of the next centre to release
        self._seen = 0  # slots pushed so far

    @property
    def capacity(self) -> int:
        """Slots this edge keeps alive at once: past, centre and future."""
        return self.past + 1 + self.future

    def push(self, slot) -> list:
        self._buf.append(slot)
        self._seen += 1
        ready = []
        while self._next + self.future < self._seen:
            ready.append(self._take())
        return ready

    def flush(self) -> list:
        ready = []
        while self._next < self._seen:
            ready.append(self._take())
        return ready

    def _take(self) -> Window:
        index = self._next
        local = index - self._base
        centre = self._buf[local]
        past = self._behind(local)
        ahead = self._ahead(index)
        following = ahead[0] if ahead else None
        self._next += 1
        # Slots older than the new centre's past are no longer reachable.
        keepFrom = self._next - self.past - self._base
        if keepFrom > 0:
            del self._buf[:keepFrom]
            self._base += keepFrom
        return Window(centre, past, following, ahead)

    def _behind(self, local: int) -> tuple:
        """The slots before ``_buf[local]`` in its shot, at most ``past`` of
        them, oldest first.

        Stops at the start of the stream or at the slot that opens the
        centre's shot: a centre that is itself a cut has none.
        """
        slots = []
        if self._buf[local].isCut:
            return ()
        for earlier in range(local - 1, max(-1, local - 1 - self.past), -1):
            slot = self._buf[earlier]
            slots.append(slot)
            if slot.isCut:
                break
        return tuple(reversed(slots))

    def _ahead(self, index: int) -> tuple:
        """The slots after ``index`` in its shot, at most ``future`` of them.

        Stops at the end of the stream or before the first slot that opens a
        new shot: a frame across a cut is not context.
        """
        slots = []
        for following in range(index + 1, min(index + 1 + self.future, self._seen)):
            slot = self._buf[following - self._base]
            if slot.isCut:
                break
            slots.append(slot)
        return tuple(slots)


def temporalDemand(*stages) -> tuple[int, int]:
    """Widest ``(past, future)`` window any of ``stages`` asks to be handed.

    Stages that are disabled (``None``) or non-temporal contribute ``(0, 0)``.
    """
    past = future = 0
    for stage in stages:
        if stage is None:
            continue
        stagePast, stageFuture = getattr(stage, "temporalWindow", (0, 0))
        past = max(past, stagePast)
        future = max(future, stageFuture)
    return past, future
