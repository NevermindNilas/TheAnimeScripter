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

    Not immutable: a stage that owns its input ("Slots" in
    ``src/pipeline/executor.py``) rewrites the slot it was handed and passes the
    same object on, so whatever keeps a slot after handing it on keeps the later
    stage's output alive.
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

    ``advance`` is ``push`` for the per-frame path. A push releases at most one
    centre, because the ring never falls more than ``future`` slots behind, so
    it returns that one window as a plain tuple in ``Window`` order, or ``None``:
    no list and no namedtuple per frame (707 -> 50 ns for a (0, 1) ring,
    875 -> 258 ns for (3, 3)). It is bound per ring, to the shape's own code.

    The ring counts the cut slots it holds as they come in and as they leave,
    and builds its windows without looking for a cut while that count is 0. So a
    slot's ``isCut`` must not change while a ring holds it: whoever marks a cut
    does it before the slot is pushed.
    """

    __slots__ = ("past", "future", "advance", "_buf", "_centre", "_cuts")

    def __init__(self, past: int = 0, future: int = 0):
        if past < 0 or future < 0:
            raise ValueError(f"window bounds must be non-negative, got {past, future}")
        self.past = past
        self.future = future
        self._buf: list = []  # slots still needed, oldest first
        self._centre = 0  # index in _buf of the next centre to release
        self._cuts = 0  # cut slots in _buf: none means no window is clipped
        self.advance = self._advance
        if past == 0 and future == 1:
            self.advance = self._advancePair

    @property
    def capacity(self) -> int:
        """Slots this edge keeps alive at once: past, centre and future."""
        return self.past + 1 + self.future

    def push(self, slot) -> list:
        released = self.advance(slot)
        return [] if released is None else [Window._make(released)]

    def _advance(self, slot) -> tuple | None:
        buf = self._buf
        buf.append(slot)
        if slot.isCut:
            self._cuts += 1
        if self._centre + self.future < len(buf):
            return self._take()
        return None

    def _advancePair(self, slot) -> tuple | None:
        """``_advance`` for a (0, 1) ring, the shape of every driver that takes
        the next frame: the one slot it holds runs now, with the new one as its
        neighbour unless that opens a shot (189 -> 50 ns)."""
        buf = self._buf
        if not buf:
            buf.append(slot)
            return None
        centre = buf[0]
        buf[0] = slot
        if slot.isCut:
            return centre, (), None, ()
        return centre, (), slot, (slot,)

    def flush(self) -> list:
        ready = []
        while self._centre < len(self._buf):
            ready.append(Window._make(self._take()))
        return ready

    def _take(self) -> tuple:
        """Release the next centre as ``(centre, past, following, ahead)``."""
        buf = self._buf
        local = self._centre
        centre = buf[local]
        after = local + 1
        last = after + self.future
        if last > len(buf):
            last = len(buf)

        if not self._cuts:
            # One shot (every window but the few around a cut): the slices are
            # the windows, with nothing to look for (258 instead of 488 ns per
            # push for a (3, 3) ring).
            past = tuple(buf[:local]) if local else ()
            if last - after == 1:
                ahead = (buf[after],)
            else:
                ahead = tuple(buf[after:last])
        else:
            # The slots before the centre in its shot, oldest first. The buffer
            # never starts more than ``past`` slots before the centre, so that
            # is everything before it, from the slot that opens its shot on: a
            # centre that is itself a cut has none.
            past = ()
            if local and not centre.isCut:
                first = 0
                for earlier in range(local - 1, 0, -1):
                    if buf[earlier].isCut:
                        first = earlier
                        break
                past = tuple(buf[first:local])
            # The slots after it in its shot, at most ``future`` of them: the
            # end of the stream or the first slot that opens a new shot ends
            # them, a frame across a cut is not context.
            for later in range(after, last):
                if buf[later].isCut:
                    last = later
                    break
            ahead = tuple(buf[after:last])
        following = ahead[0] if ahead else None

        # Slots older than the next centre's past are no longer reachable.
        keepFrom = after - self.past
        if keepFrom > 0:
            if self._cuts:
                for dropped in buf[:keepFrom]:
                    if dropped.isCut:
                        self._cuts -= 1
            del buf[:keepFrom]
            after -= keepFrom
        self._centre = after
        return centre, past, following, ahead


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
