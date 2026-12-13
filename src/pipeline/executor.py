"""Runs a planned chain over the decoded frame stream.

Each unit of the plan becomes a node with its own input ring (``LagRing``,
see ``src/io/frameWindow.py``). Frames are pushed from the source into the head
node; a node runs a centre as soon as its declared future has arrived, and
pushes its output into the next node inside ``put``. So the order of driver
calls is the order the old engine made them in, and a temporal stage after
interpolation sees its true neighbours on its own stream (option A: the lag ring
persists across interpolation gaps, and ``end`` drains it with ``None``).

Stream contract. Every stage returns a tensor whose producing work is finished:
the adapters that cast, transfer or clone a frame synchronize the stream they
used before the frame leaves them. The writer copies on its own private stream
and never waits on the pipeline, so no writer-edge sync exists.

Cuts. A hard cut is ``FrameSlot.isCut``. A filter that drops a slot ORs its cut
into the next admitted slot. An interpolation gap across a cut is held: the
slots before the cut's final source step are copies of the previous frame, the
rest are copies of the new one, and the first copy of the new shot carries
``isCut`` so a downstream temporal stage gets no neighbour across it.

Slots. A slot is handed on once, and the stage that handed it on never writes
it again (a ring counts its cut slots as they arrive, so an ``isCut`` written
later would be missed). So a stage that is handed slots nothing else holds
rewrites the slot it was given and hands that same object on, instead of
building a new one per frame (``ownsInput``, set by ``Pipeline``; a node built
by hand always builds a new slot, so its caller's slots stay as they were). Two stages still read what
they handed on, which decides who owns: an expander keeps its centre as the
previous frame of the next gap, and a gap's slots until all of them are handed
on, so the stage after an expander owns nothing; and a stage whose ring looks
back reads the frames behind each centre, so it never rewrites a frame. A
rewritten slot carries the stage's output, so whatever else still refers to it
keeps that output alive: the windows a ring releases at the end of the stream
are dropped one by one as they run (``_Node.end``).

Several expanders. Each interpolate stage is its own ``ExpandNode`` with its own
source position, gap plan, cut holds, ``MaskedSink`` and stream pin. A later
expander's "source" is the stream the stages before it hand on, so its gaps are
measured in those frames; only the smooth-dedup expander (always the first)
widens gaps by dropped duplicates.

Resample passes. A ``ResampleNode`` replaces every frame with the flow midpoint
of it and a neighbour and keeps the frame count. Passes alternate: a LEAD pass
writes slot k as mid(k, k+1) and copies the last frame, a LAG pass writes
mid(k-1, k) and copies the first, so an even number of passes does not shift
the picture in time. A cut starts and ends a shot like the stream does, so the
passes never blend two shots and the cut stays on the same slot.
"""

import logging
import threading
from queue import Empty, Queue

import torch

from src.infra.cudaStreams import waitForCaller
from src.interpolate._timesteps import (
    cutHoldSplit,
    gapPlan,
    slotsThrough,
    sourceOnGrid,
)
from src.io.frameWindow import FrameSlot, LagRing, temporalDemand
from src.pipeline.planner import factorFraction
from src.pipeline.stages import DROP, isStatelessUpscale

# Stages that hand a slot's cacheKey on: what they emit for two copies of one
# held frame is identical, so a stateless upscaler after them may still serve
# both copies from one computation.
_KEY_FORWARDING = ("smooth-dedup", "scenechange", "resize")

# Detector stages that may run ahead of the rest of the chain (see Pipeline's
# detectAhead): they only read the frame and annotate or drop its slot.
_DETECTOR_KINDS = ("smooth-dedup", "scenechange")

# Results the detect-ahead thread may have ready before the process thread
# takes them. One keeps the detectors a frame ahead of the driver, which is all
# the overlap needs, for one decoded frame alive beyond the old loop's.
_AHEAD_DEPTH = 1

_END = object()

# How a MapNode calls its driver: fn(frame), fn(frame, next),
# fn(frame, ahead) or fn(frame, past, ahead).
_CALL_FRAME, _CALL_NEXT, _CALL_AHEAD, _CALL_WINDOW = range(4)


# The engine tests replace this module attribute to record every sync, so call it
# by this name: a reference bound elsewhere would drop out of what they compare.
def _syncAfter(frame) -> None:
    """Finish the work that produced ``frame`` before another stream reads it."""
    device = getattr(frame, "device", None)
    if device is None:
        return
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _defaultStream():
    """The default CUDA stream, or ``None`` when this run never initialized CUDA.

    Resolved once per pipeline: entering a stream context costs ~8 us, and a run
    on DirectML/OpenVINO/NCNN must not create a CUDA context just to ask.
    """
    if torch.cuda.is_initialized():
        return torch.cuda.default_stream()
    return None


def _slotPositions(slot) -> tuple[int, ...]:
    """The 0-based decoded frames ``slot``'s pixels came from."""
    if slot.gapPositions is not None:
        return slot.gapPositions
    return (slot.sourcePos - 1,)


# (device type, dtype, antialias) -> whether bicubic F.interpolate runs natively.
# A fact about the installed torch, the same for every instance.
_NATIVE_BICUBIC: dict = {}


def _bicubicRunsNatively(device, dtype, antialias: bool) -> bool:
    """Whether bicubic resampling exists for ``dtype`` on ``device``.

    Probed once per combination on a tiny tensor. torch 2.14's CPU kernel has no
    fp16 antialias path ("compute_index_ranges_weights" not implemented for
    'Half'), while plain fp16 bicubic works; the probe keeps that knowledge out
    of the code, so a future torch that adds it is used as is.
    """
    key = (device.type, dtype, antialias)
    native = _NATIVE_BICUBIC.get(key)
    if native is None:
        probe = torch.zeros((1, 1, 4, 4), device=device, dtype=dtype)
        try:
            torch.nn.functional.interpolate(
                probe,
                size=(2, 2) if antialias else (8, 8),
                mode="bicubic",
                align_corners=False,
                antialias=antialias,
            )
            native = True
        except NotImplementedError, RuntimeError:
            native = False
        _NATIVE_BICUBIC[key] = native
    return native


class Resize:
    """The ``resize`` stage: bicubic to a fixed size, stateless.

    Antialiased when either axis shrinks, plain bicubic otherwise, then clamped
    to [0, 1]. Out-of-place, so the input frame (which a held-copy memo, a mask
    anchor or a ring slot may still hold) is never written. Keeps the frame's
    dtype and device; where the device has no kernel for that dtype the
    resample runs in float32 and is cast back. The result is synchronized
    before it leaves (stream contract: the writer never waits on our stream).
    """

    temporalWindow = (0, 0)

    def __init__(self, width: int, height: int):
        self.width = int(width)
        self.height = int(height)

    def __call__(self, frame):
        inHeight, inWidth = frame.shape[-2], frame.shape[-1]
        antialias = self.width < inWidth or self.height < inHeight
        source = frame
        if not _bicubicRunsNatively(frame.device, frame.dtype, antialias):
            source = frame.float()
        out = torch.nn.functional.interpolate(
            source,
            size=(self.height, self.width),
            mode="bicubic",
            align_corners=False,
            antialias=antialias,
        ).clamp(0, 1)
        if out.dtype != frame.dtype:
            out = out.to(frame.dtype)
        _syncAfter(out)
        return out


class _Node:
    """A stage of the chain: owns its input ring and forwards what it produces."""

    def __init__(self, name: str, window, downstream, outShape=(0, 0), inShape=None):
        past, future = window
        self.name = name
        # The stage kind; Pipeline sets it from the plan unit.
        self.kind = name
        self.ring = LagRing(past, future)
        self.downstream = downstream
        self.outShape = outShape
        # The ring holds this node's INPUT frames.
        self.inShape = outShape if inShape is None else inShape
        # A stage that sees no neighbours runs each frame as it arrives: its put
        # is the run itself, with no ring, no call in between and no Window
        # (building one alone cost 113 ns per stage and frame). The binding is
        # per instance, so a subclass overrides _run, never put.
        if past == 0 and future == 0:
            self.put = self._run
        # Whether this stage rewrites the slot it is given and hands that on
        # (-50 ns per stage and frame); see "Slots" above.
        self.ownsInput = False

    def put(self, slot) -> None:
        released = self.ring.advance(slot)
        if released is not None:
            self._run(*released)

    def end(self) -> None:
        # Each window is let go before the next one runs: a stage that rewrites
        # its slots (ownsInput) would otherwise keep every centre's OUTPUT
        # alive through this list until the last window has run.
        windows = self.ring.flush()
        windows.reverse()
        try:
            while windows:
                self._run(*windows.pop())
        finally:
            # A stage that raises leaves this call in the error's traceback for
            # as long as the error is kept (main.py keeps it): the windows that
            # did not run must not stay alive with it.
            windows.clear()
        self.downstream.end()

    def _run(self, slot, /, past=(), following=None, ahead=()) -> None:
        """Run one centre: ``slot`` with the neighbours of ``Window``, in its order."""
        raise NotImplementedError


class FilterNode(_Node):
    """The smooth-dedup detector: drops the slots it calls duplicates.

    The drop count goes to the next admitted slot as ``dupsBefore``, so the
    interpolation gap that follows is widened to cover the source frames that
    were dropped.
    """

    def __init__(self, name, detector, downstream, *, outShape=(0, 0)):
        super().__init__(name, (0, 0), downstream, outShape)
        self.detector = detector
        self.drops = 0
        self.pendingDups = 0
        self._pendingCut = False

    def _run(self, slot, /, past=(), following=None, ahead=()) -> None:
        frame = slot.frame
        verdict = self.detector(frame)
        if verdict is DROP or verdict:
            self.drops += 1
            self.pendingDups += 1
            self._pendingCut = self._pendingCut or slot.isCut
            return
        dups = self.pendingDups
        isCut = slot.isCut or self._pendingCut
        self.pendingDups = 0
        self._pendingCut = False
        if self.ownsInput:
            slot.isCut = isCut
            slot.dupsBefore = dups
            self.downstream.put(slot)
            return
        self.downstream.put(
            FrameSlot(
                frame,
                isCut,
                dups,
                slot.sourcePos,
                slot.isCentre,
                slot.cacheKey,
                slot.gapPositions,
            )
        )


class MapNode(_Node):
    """Replaces each frame with the driver's output. The input is never modified.

    ``takesNext`` gives the driver its neighbour (upscalers always take one). A
    driver that sets ``takesLookahead`` is handed every frame its window holds
    after the centre instead (``Window.ahead``: up to its declared future, cut at
    a scene cut or the stream end), as a tuple. A driver that sets
    ``takesWindow`` (TemporalFix) is called ``fn(frame, past, ahead)`` with the
    frames of ``Window.past`` and ``Window.ahead``, both in its shot and oldest
    first, whatever ``takesNext`` says. A stateless upscaler with
    ``memo`` set serves every copy of one held source slot from one computation
    within the current interpolation gap.
    """

    def __init__(
        self,
        name,
        fn,
        window,
        downstream,
        *,
        takesNext=False,
        outShape=(0, 0),
        forwardsKey=False,
    ):
        super().__init__(name, window, downstream, outShape)
        self.fn = fn
        self.takesNext = takesNext
        self.takesLookahead = takesNext and bool(getattr(fn, "takesLookahead", False))
        self.takesWindow = bool(getattr(fn, "takesWindow", False))
        # How the driver is called, decided once instead of per frame: the
        # three attributes above are not read again.
        if self.takesWindow:
            self._callShape = _CALL_WINDOW
        elif self.takesLookahead:
            self._callShape = _CALL_AHEAD
        elif takesNext:
            self._callShape = _CALL_NEXT
        else:
            self._callShape = _CALL_FRAME
        self.memo = None
        # A stateless function of the frame alone (resize): two copies of one
        # held frame stay identical through it, so their cacheKey is kept.
        self.forwardsKey = forwardsKey

    def _run(self, slot, /, past=(), following=None, ahead=()) -> None:
        if self.memo is not None and slot.cacheKey is not None:
            frame = self._reuse(slot)
        else:
            # Called here and not through a helper (-32 ns per frame).
            call = self._callShape
            if call == _CALL_NEXT:
                frame = self.fn(
                    slot.frame, None if following is None else following.frame
                )
            elif call == _CALL_FRAME:
                frame = self.fn(slot.frame)
            elif call == _CALL_WINDOW:
                frame = self.fn(
                    slot.frame,
                    tuple([earlier.frame for earlier in past]),
                    tuple([later.frame for later in ahead]),
                )
            else:
                frame = self.fn(slot.frame, tuple([later.frame for later in ahead]))
            if frame is None:
                raise RuntimeError(f"the {self.name} stage returned no frame")
        if self.ownsInput:
            slot.frame = frame
            if not self.forwardsKey:
                slot.cacheKey = None
            self.downstream.put(slot)
            return
        self.downstream.put(
            FrameSlot(
                frame,
                slot.isCut,
                slot.dupsBefore,
                slot.sourcePos,
                slot.isCentre,
                slot.cacheKey if self.forwardsKey else None,
                slot.gapPositions,
            )
        )

    def _reuse(self, slot):
        """Serve a held copy. Only a stateless upscaler has a memo (see
        ``Pipeline._wireReuse``), and none of those reads a neighbour."""
        cached = self.memo.get(slot.cacheKey)
        if cached is None:
            cached = self.fn(slot.frame, None)
            if cached is None:
                raise RuntimeError(f"the {self.name} stage returned no frame")
            self.memo[slot.cacheKey] = cached
        cloned = cached.clone()
        _syncAfter(cloned)
        return cloned


class BatchMapNode(MapNode):
    """A stateless upscale stage that runs up to ``batch`` frames per forward.

    Used only for an upscale stage whose spec asks for ``batch`` > 1 and whose
    driver was built for it (``maxBatch``; see ``Pipeline._build``); every other
    stage, and every upscale at batch 1, is a plain ``MapNode``. Frames are held
    until ``batch`` of them are pending or the stream ends, then handed on in
    arrival order with their slot fields unchanged, exactly as ``MapNode``
    would have handed them on one by one.

    Held copies (``cacheKey``) are served as ``MapNode._reuse`` serves them: one
    computation per key, every copy a synchronized clone of it. A key already in
    the expander's memo is resolved to its tensor on arrival, and a key already
    pending in this batch to that computation, so an expander clearing its memo
    before the flush changes nothing; the driver is a pure function of the
    frame, so a copy served across a gap boundary is the value a recomputation
    gives.
    """

    def __init__(self, name, driver, batch, downstream, *, outShape=(0, 0)):
        super().__init__(name, driver, (0, 0), downstream, outShape=outShape)
        self.batch = int(batch)
        # Each entry: (slot, source). source is an int (index into the frames
        # this flush computes) or a finished tensor (a memo hit).
        self._pending: list = []
        self._frames: list = []
        self._keys: dict = {}  # cacheKey -> index into _frames, this batch only

    def _run(self, slot, /, past=(), following=None, ahead=()) -> None:
        key = slot.cacheKey if self.memo is not None else None
        if key is None:
            source = len(self._frames)
            self._frames.append(slot.frame)
        else:
            source = self.memo.get(key)
            if source is None:
                source = self._keys.get(key)
            if source is None:
                source = len(self._frames)
                self._frames.append(slot.frame)
                self._keys[key] = source
        self._pending.append((slot, source))
        if len(self._pending) >= self.batch:
            self._flush()

    def _flush(self) -> None:
        pending = self._pending
        if not pending:
            return
        frames = self._frames
        keys = self._keys
        self._pending, self._frames, self._keys = [], [], {}
        outputs = self.fn.processBatch(frames) if frames else []
        if len(outputs) != len(frames):
            raise RuntimeError(
                f"the {self.name} stage returned {len(outputs)} frames for a "
                f"batch of {len(frames)}"
            )
        if self.memo is not None:
            for key, index in keys.items():
                self.memo[key] = outputs[index]
        for slot, source in pending:
            keyed = self.memo is not None and slot.cacheKey is not None
            frame = outputs[source] if isinstance(source, int) else source
            if frame is None:
                raise RuntimeError(f"the {self.name} stage returned no frame")
            if keyed:
                frame = frame.clone()
                _syncAfter(frame)
            self.downstream.put(
                FrameSlot(
                    frame,
                    slot.isCut,
                    slot.dupsBefore,
                    slot.sourcePos,
                    slot.isCentre,
                    None,
                    slot.gapPositions,
                )
            )

    def end(self) -> None:
        self._flush()
        # The expander's last clear ran before this flush stored its keys; the
        # stream is over, so nothing can be served from them any more.
        if self.memo is not None:
            self.memo.clear()
        self.downstream.end()


class AnnotateNode(_Node):
    """Scene-cut detector: marks the slot whose frame opens a new shot.

    A detector that sets ``takesSourcePos`` already knows the cuts (a prepass
    found them, see ``src/sceneChange/prepass.py``) and is asked by the slot's
    source position instead of scoring the frame.
    """

    def __init__(
        self, name, detector, downstream, *, scoreSource=None, outShape=(0, 0)
    ):
        super().__init__(name, (0, 0), downstream, outShape)
        self.detector = detector
        self.scoreSource = scoreSource
        self.byPosition = bool(getattr(detector, "takesSourcePos", False))
        self.cuts = 0

    def _run(self, slot, /, past=(), following=None, ahead=()) -> None:
        detector = self.detector
        if self.byPosition:
            verdict = detector(slot.frame, slot.sourcePos)
        else:
            score = None
            if self.scoreSource is not None:
                score = getattr(self.scoreSource, "lastReusableScore", None)
            if score is not None and getattr(detector, "supportsScoreReuse", False):
                verdict = detector(slot.frame, score)
            else:
                verdict = detector(slot.frame)
        isCut = True if verdict else False
        if isCut:
            self.cuts += 1
        if self.ownsInput:
            if isCut:
                slot.isCut = True
            self.downstream.put(slot)
            return
        self.downstream.put(
            FrameSlot(
                slot.frame,
                slot.isCut or isCut,
                slot.dupsBefore,
                slot.sourcePos,
                slot.isCentre,
                slot.cacheKey,
                slot.gapPositions,
            )
        )


class _DriverSink:
    """What an interpolation driver puts its intermediate frames into."""

    # put is the receiving callable itself, not a method that calls it:
    # -14 ns per generated frame.
    __slots__ = ("node", "put")

    def __init__(self, node, put):
        self.node = node
        self.put = put


class ExpandNode(_Node):
    """Interpolation: emits the frames owed to each source interval, then the centre
    when its source time is an output slot (always, for an integer factor).

    The gap for source frame ``k`` covers ``(previous, k]``, so a smooth-dedup
    gap widened by dropped duplicates gets proportionally more slots. A gap over a
    hard cut is filled with copies instead of inference (see ``_emitHeldGap``). A
    smooth-dedup hold longer than ``smoothDedupMaxSpan`` source frames keeps the
    previous drawing on screen and interpolates only across its last
    ``smoothDedupMaxSpan`` frames, so a long hold does not drift into the next
    drawing early and still moves into it smoothly.
    """

    def __init__(
        self,
        name,
        driver,
        factorNum,
        factorDen,
        downstream,
        *,
        smoothDedup=False,
        smoothDedupMaxSpan=0,
        maskedSink=None,
        outShape=(0, 0),
    ):
        past, future = getattr(driver, "temporalWindow", (0, 0))
        super().__init__(name, (past, future), downstream, outShape)
        self.driver = driver
        self.factorNum = int(factorNum)
        self.factorDen = int(factorDen)
        self.smoothDedup = smoothDedup
        self.maxSpan = smoothDedupMaxSpan
        self.maskedSink = maskedSink
        # A driver that declares a future neighbour is handed it as an argument.
        self.takesNext = future > 0
        # Whether _run may take its short path for a gap without a cut: not
        # with a mask (its positions and anchor are per gap). Decided here, like
        # the plans below: a plain gap does not read maskedSink or the factor
        # again, so neither may be set later.
        self._plainGaps = maskedSink is None
        # What gapPlan owes a gap one source frame wide. A whole factor owes
        # the same frames every time; any other factor repeats every factorDen
        # source frames, so its plans are kept by phase.
        self._wholeInsert = None
        if self.factorNum % self.factorDen == 0:
            self._wholeInsert = self.factorNum // self.factorDen - 1
        self._phasePlans: dict = {}
        self.memos: list = []
        # A gap's frames are collected and handed on after the driver returns,
        # as the old engine's _FrameCollector did: writing each frame mid-call
        # wakes the writer thread between RIFE's timestep launches and cost
        # 1-1.3% at x4/360p. ``collectLimit`` (the writer's queue depth) bounds
        # what one gap keeps alive, so a long --smooth_dedup hold stays flat.
        self.collectLimit = 32  # set by Pipeline
        self._collected: list = []
        self.defaultStream = None  # set by Pipeline; see _flushCollected
        self._driverPin = None  # see _flushCollected
        self.sourcePos = 0
        self._lastFed = None
        self._maskAnchor = None
        self._maskPositions = None
        self._origin = 0
        self._standIn = 0
        self._gapEmitted = 0
        self._sink = _DriverSink(self, self.emitFrame)
        # The frames of a gap that should not reach collectLimit, as the driver
        # put them; see _run.
        self._made: list = []
        self._gather = _DriverSink(self, self._gatherFrame)

    def _run(self, centre, /, past=(), following=None, ahead=()) -> None:
        if centre.isCut or not self._plainGaps:
            self._runGap(centre, following)
            return
        span = 1
        if centre.dupsBefore and self.smoothDedup:
            span += centre.dupsBefore
            if self.maxSpan and span > self.maxSpan:
                # A hold longer than the cap has a held head.
                self._runGap(centre, following)
                return

        # The plain gap: no cut, no mask, nothing held. This is _runGap with
        # what it would find known in advance: the gap's frames are the
        # driver's, then the centre when it is on the grid (engine only, 1261 ->
        # 730 ns per decoded frame at 2x, 1690 -> 1070 at 2.5x).
        pos = self.sourcePos
        insert = self._wholeInsert
        if insert is not None and span == 1:
            timesteps = None
            onGrid = True
            standIn = 0
        else:
            insert, timesteps, onGrid = self._plan(pos, span)
            standIn = 0 if onGrid else insert
        frame = centre.frame
        origin = centre.sourcePos
        self.sourcePos = pos + span
        memos = self.memos
        if memos:
            self._clearMemos()
        # Fewer frames than collectLimit: none of them leaves before the driver
        # returns, so its put only keeps the frame and the slots are built here
        # (-54 ns per generated frame at 2x, -65 at 4x). Only a driver that
        # puts more frames than it was asked for can still reach the limit
        # inside its call; _gatherFrame counts for that one.
        gathers = insert < self.collectLimit
        sink = self._gather if gathers else self._sink
        self._origin = origin
        self._standIn = standIn
        self._gapEmitted = 0
        try:
            if self.takesNext:
                nextFrame = None if following is None else following.frame
                self.driver(frame, nextFrame, sink, insert, timesteps)
            else:
                self.driver(frame, sink, insert, timesteps)
            # The driver has returned, so the rest of the gap goes on from
            # here, never pinned.
            put = self.downstream.put
            if gathers:
                if standIn:
                    first = self._gapEmitted + 1
                    for count, generated in enumerate(self._made, first):
                        put(FrameSlot(generated, False, 0, origin, count == standIn))
                else:
                    for generated in self._made:
                        put(FrameSlot(generated, False, 0, origin))
            elif self._collected:
                collected = self._collected
                self._collected = []
                for slot in collected:
                    put(slot)
            if onGrid:
                if self.ownsInput:
                    # Nothing else holds this slot (and _lastFed only reads its
                    # frame and positions): it goes on as the centre itself.
                    centre.isCentre = True
                    centre.cacheKey = None
                    put(centre)
                else:
                    put(
                        FrameSlot(
                            frame,
                            False,
                            centre.dupsBefore,
                            origin,
                            True,
                            None,
                            centre.gapPositions,
                        )
                    )
        finally:
            if gathers:
                self._made.clear()
            else:
                self._collected.clear()
            if memos:
                self._clearMemos()
        self._lastFed = centre

    def _plan(self, pos, span) -> tuple:
        """``(framesToInsert, timesteps, onGrid)`` for the gap of ``span``
        source frames that starts at ``sourcePos`` ``pos``: what ``_runGap``
        asks ``gapPlan`` and ``sourceOnGrid`` for.

        A gap one frame wide depends only on ``pos % factorDen``: a step of
        factorDen source frames moves the grid by exactly factorNum slots, so
        gapPlan's integer numerators, and with them every timestep, repeat bit
        for bit. Those plans are kept; the driver still gets a list of its own.
        """
        num, den = self.factorNum, self.factorDen
        if span != 1:
            gridCur = pos - 1 + span
            framesToInsert, timesteps = gapPlan(pos - 1, gridCur, num, den)
            return framesToInsert, timesteps, sourceOnGrid(gridCur, num, den)
        phase = pos % den
        plan = self._phasePlans.get(phase)
        if plan is None:
            framesToInsert, timesteps = gapPlan(phase - 1, phase, num, den)
            plan = (framesToInsert, tuple(timesteps), sourceOnGrid(phase, num, den))
            self._phasePlans[phase] = plan
        return plan[0], list(plan[1]), plan[2]

    def _runGap(self, centre, following) -> None:
        """Any gap: plan it, hold or drive its frames, write the centre if it is
        on the output grid."""
        nextFrame = None if following is None else following.frame
        prevPos = self.sourcePos
        # A cut on the very first frame has no previous shot to hold: the driver
        # still has to be seeded, and the gap before it is the normal first one.
        isCut = centre.isCut and self._lastFed is not None
        dups = centre.dupsBefore if self.smoothDedup else 0
        curPos = prevPos + 1 + dups
        span = curPos - prevPos
        # The output grid is anchored on the first frame this expander receives
        # (sourcePos 1 = output slot 0), so a fractional factor's slots fall at
        # first + o / factor, not at a phantom frame before the first one.
        gridPrev, gridCur = prevPos - 1, curPos - 1
        num, den = self.factorNum, self.factorDen
        framesToInsert, timesteps = gapPlan(gridPrev, gridCur, num, den)
        if den == 1 and span == 1:
            # Identical values, but the driver's own ladder keeps its timestep
            # buffer cached on the common path.
            timesteps = None
        onGrid = sourceOnGrid(gridCur, num, den)
        holdFromPrev = cutHoldSplit(gridPrev, gridCur, num, den) if isCut else 0
        # A run longer than the cap: the previous drawing holds until the last
        # ``maxSpan`` source frames, and only those are interpolated. The held
        # head and the driven tail together own exactly the gap's slots.
        driveFrames, driveTimesteps = framesToInsert, timesteps
        if not isCut and self.smoothDedup and self.maxSpan and span > self.maxSpan:
            gridSplit = gridCur - self.maxSpan
            holdFromPrev = slotsThrough(gridPrev, gridSplit, num, den)
            driveFrames, driveTimesteps = gapPlan(gridSplit, gridCur, num, den)
        self.sourcePos = curPos
        self._origin = centre.sourcePos
        if self.maskedSink is not None:
            self._maskPositions = self._gapPositions(centre)
        # Off the grid the centre is not written; the gap's last frame (the
        # nearest to it) stands in for it as what trailing duplicates copy.
        self._standIn = 0 if onGrid else framesToInsert
        self._gapEmitted = 0

        memos = self.memos
        if memos:
            self._clearMemos()
        try:
            if isCut:
                fromCurrent = self._emitHeldGap(centre, framesToInsert, holdFromPrev)
                self.driver.cacheFrameReset(centre.frame)
            else:
                if holdFromPrev:
                    self._emitHeldGap(centre, holdFromPrev, holdFromPrev)
                self._drive(centre, nextFrame, driveFrames, driveTimesteps)
                fromCurrent = 0
            if onGrid:
                self._emitCentre(centre, curPos, fromCurrent, isCut)
            self._flushCollected()
        finally:
            self._collected.clear()
            if memos:
                self._clearMemos()

        if self.maskedSink is not None:
            # Only a masked gap reads the anchor (_drive).
            self._maskAnchor = centre.frame
        self._lastFed = centre

    def _gapPositions(self, centre) -> tuple[int, ...]:
        """The 0-based decoded frames behind the gap about to be filled.

        Every driver fills the gap between the frame it was last fed and the
        centre, including one that declares a future neighbour: DistilDRBA reads
        that frame as motion context and generates between I0 and I1. An end that
        an earlier expander generated stands for its whole source gap.
        """
        positions = _slotPositions(centre)
        if self._lastFed is None:
            return positions
        return tuple(sorted({*_slotPositions(self._lastFed), *positions}))

    def _emitHeldGap(self, centre, framesToInsert, holdFromPrev) -> int:
        """Fill the gap with copies: from the previous frame first, then the current one.

        Returns how many copies came from the current frame (the centre's own
        cache key only matters when there are some).
        """
        prev = self._lastFed
        fromPrev = min(holdFromPrev, framesToInsert) if prev is not None else 0
        for _ in range(fromPrev):
            self._emitHeld(prev.frame, prev, cut=False)
        fromCurrent = framesToInsert - fromPrev
        for index in range(fromCurrent):
            self._emitHeld(centre.frame, centre, cut=centre.isCut and index == 0)
        return fromCurrent

    def _drive(self, centre, nextFrame, framesToInsert, timesteps) -> None:
        sink = self._sink
        if self.maskedSink is not None:
            anchor = centre.frame if self.takesNext else self._maskAnchor
            sink = self.maskedSink.bind(sink, anchor, self._maskPositions)
        if self.takesNext:
            self.driver(centre.frame, nextFrame, sink, framesToInsert, timesteps)
        else:
            self.driver(centre.frame, sink, framesToInsert, timesteps)

    def _emitCentre(self, centre, curPos, fromCurrent, isCut) -> None:
        # The centre opens the new shot only when no copy of the new frame came
        # before it; otherwise the first copy did.
        isCut = isCut and fromCurrent == 0
        cacheKey = centre if fromCurrent else None
        self._emit(
            FrameSlot(
                centre.frame,
                isCut,
                centre.dupsBefore,
                self._origin,
                True,
                cacheKey,
                centre.gapPositions,
            )
        )

    def _emitHeld(self, frame, key, *, cut: bool) -> None:
        held = frame.clone()
        _syncAfter(held)
        # A copy is exactly the frame it copies, whichever side of the gap that is.
        positions = _slotPositions(key) if self.maskedSink is not None else None
        self._emit(
            FrameSlot(held, cut, 0, self._origin, self._isStandIn(), key, positions)
        )

    def _isStandIn(self) -> bool:
        """Count one gap frame; True for the one standing in for an off-grid centre."""
        self._gapEmitted += 1
        return self._gapEmitted == self._standIn

    def emitFrame(self, frame) -> None:
        """A frame a driver produced (not held, not the centre)."""
        self._collected.append(
            FrameSlot(
                frame,
                False,
                0,
                self._origin,
                self._isStandIn(),
                None,
                self._maskPositions,
            )
        )
        if len(self._collected) >= self.collectLimit:
            self._flushCollected(fromDriver=True)

    def _gatherFrame(self, frame) -> None:
        """``emitFrame`` for a plain gap that asked for fewer frames than
        ``collectLimit``: the slot is built once the driver has returned."""
        made = self._made
        made.append(frame)
        if len(made) >= self.collectLimit:
            # More frames than the gap asked for: they go through emitFrame
            # after all, and its last one hands them on from inside this put.
            gathered = made[:]
            made.clear()
            for generated in gathered:
                self.emitFrame(generated)

    def _emit(self, slot) -> None:
        self._collected.append(slot)
        if len(self._collected) >= self.collectLimit:
            self._flushCollected()

    def _flushCollected(self, fromDriver: bool = False) -> None:
        """Hand the collected frames on, in order.

        The stages after interpolation run here, and they expect the default
        stream. At the end of a gap this runs on the main thread, which is
        already on it. A mid-gap flush (the collect limit) runs inside the
        driver's put, and a driver may put from inside its private stream, so
        that case is pinned -- checked once per driver, because entering a
        stream context costs ~8 us.
        """
        collected = self._collected
        if not collected:
            return
        self._collected = []
        if fromDriver:
            pin = self._driverPin
            if pin is None:
                stream = self.defaultStream
                pin = stream is not None and torch.cuda.current_stream() != stream
                self._driverPin = pin
            if pin:
                waitForCaller(self.defaultStream)
                with torch.cuda.stream(self.defaultStream):
                    for slot in collected:
                        self.downstream.put(slot)
                return
        for slot in collected:
            self.downstream.put(slot)

    def _clearMemos(self) -> None:
        for memo in self.memos:
            memo.clear()

    def trailingOwed(self, trailing: int) -> int:
        """Output slots owed to ``trailing`` duplicates that closed the stream."""
        # On the same grid as _run: sourcePos 1 is output slot 0.
        endPos = self.sourcePos + trailing
        owed = ((endPos - 1) * self.factorNum) // self.factorDen - (
            (self.sourcePos - 1) * self.factorNum
        ) // self.factorDen
        self.sourcePos = endPos
        return owed


class _PassSink:
    """Collects what a resample pass's driver emits for one call."""

    __slots__ = ("frames",)

    def __init__(self):
        self.frames = []

    def put(self, frame) -> None:
        self.frames.append(frame)


class ResampleNode(_Node):
    """One resample pass: every frame becomes a flow midpoint, the count is kept.

    The driver is called once per input frame, exactly as an expander calls it
    with one frame per gap (``(1, None)`` is t=0.5): the first frame seeds it, a
    cut re-anchors it (``cacheFrameReset``, so no pair spans two shots), and
    every other frame yields mid(previous, frame). Output slot k always carries
    input slot k's metadata:

    - LAG (``lead=False``): slot k = mid(k-1, k); a shot's first frame is
      written as is.
    - LEAD (``lead=True``): slot k = mid(k, k+1); a shot's last frame is written
      as is, at the next cut or at the end of the stream.

    A midpoint is handed on only after the driver returns (never from inside its
    ``put``), clamped to [0, 1] out of place because the next pass feeds it to a
    model again. A frame written as is is forwarded once and never modified, so
    it is not copied. With a mask, protected pixels of slot k come from input
    slot k, so they stay on their source frame through every pass.
    """

    def __init__(
        self, name, driver, lead, downstream, *, maskedSink=None, outShape=(0, 0)
    ):
        past, future = getattr(driver, "temporalWindow", (0, 0))
        super().__init__(name, (past, future), downstream, outShape)
        self.driver = driver
        self.lead = bool(lead)
        self.maskedSink = maskedSink
        # A driver that declares a future neighbour is handed it as an argument.
        self.takesNext = future > 0
        self._sink = _PassSink()
        self._fed = False
        self._previous = None  # the last input slot (the driver's anchor)
        self._pending = None  # LEAD: the input slot whose output is still owed
        self._emitted = 0

    def _run(self, slot, /, past=(), following=None, ahead=()) -> None:
        nextFrame = None
        if self.takesNext and following is not None:
            nextFrame = following.frame
        if not self._fed:
            # Seed even if the first slot is flagged a cut: RIFE's
            # cacheFrameReset keeps firstRun, which would swallow the next pair.
            self._call(slot, nextFrame, None, None, expected=0)
            self._fed = True
            if not self.lead:
                self._forward(slot.frame, slot, slot.gapPositions)
        elif slot.isCut:
            self.driver.cacheFrameReset(slot.frame)
            ended = self._pending if self.lead else slot
            self._forward(ended.frame, ended, ended.gapPositions)
        else:
            owner = self._pending if self.lead else slot
            positions = None
            if self.maskedSink is not None:
                # The midpoint's pixels come from both frames of the pair.
                positions = tuple(
                    sorted({*_slotPositions(self._previous), *_slotPositions(slot)})
                )
            midpoint = self._call(slot, nextFrame, owner, positions, expected=1)
            out = midpoint.clamp(0, 1)
            _syncAfter(out)
            self._forward(out, owner, positions)
        self._previous = slot
        if self.lead:
            self._pending = slot

    def end(self) -> None:
        # Not let go one by one as in _Node.end: a pass builds a new slot for
        # everything it hands on, so these windows only hold its input.
        for window in self.ring.flush():
            self._run(*window)
        if self.lead and self._pending is not None:
            last = self._pending
            self._pending = None
            self._forward(last.frame, last, last.gapPositions)
        self.downstream.end()

    def _call(self, slot, nextFrame, owner, positions, *, expected: int):
        """Run the driver for ``slot``; return the one midpoint (``expected=1``).

        With a mask, ``owner`` (the input slot the output is written for) is the
        pristine frame whose protected pixels the midpoint keeps.
        """
        frames = self._sink.frames
        frames.clear()
        sink = self._sink
        if self.maskedSink is not None and owner is not None:
            sink = self.maskedSink.bind(sink, owner.frame, positions)
        if self.takesNext:
            self.driver(slot.frame, nextFrame, sink, 1, None)
        else:
            self.driver(slot.frame, sink, 1, None)
        if len(frames) != expected:
            raise RuntimeError(
                f"the {self.name} stage expected {expected} frame(s) from its "
                f"interpolation driver for one call, got {len(frames)}"
            )
        if not expected:
            return None
        # Not kept here: the raw midpoint would stay alive until the next call
        # (a frame per pass that no ring count includes).
        midpoint = frames[0]
        frames.clear()
        return midpoint

    def _forward(self, frame, owner, positions) -> None:
        # A cut before the stream's first frame means nothing, and an expander
        # downstream must not treat its first frame as a held gap.
        isCut = owner.isCut and self._emitted > 0
        self._emitted += 1
        self.downstream.put(
            FrameSlot(frame, isCut, 0, owner.sourcePos, True, None, positions)
        )


class _Terminal:
    """The writer. Remembers the last centre frame, which trailing duplicates copy."""

    def __init__(self, writer):
        self.writer = writer
        self.lastCentre = None

    def put(self, slot) -> None:
        frame = slot.frame
        if slot.isCentre:
            self.lastCentre = frame
        self.writer.write(frame)

    def end(self) -> None:
        pass

    def payout(self, owed: int) -> None:
        for _ in range(owed):
            held = self.lastCentre.clone()
            _syncAfter(held)
            self.writer.write(held)


def _runsAhead(rawFrame) -> bool:
    """Whether the detector prefix may run on its own thread for this stream.

    NVIDIA CUDA frames only, where it was measured: the win is the driver's GPU
    no longer idling through the detector's host read. ROCm (also "cuda" to
    torch), MPS and CPU frames keep the synchronous path.
    """
    device = getattr(rawFrame, "device", None)
    return (
        device is not None
        and device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
    )


class _AheadSink:
    """Where the detector prefix hands its slots on the detect-ahead thread."""

    __slots__ = ("slots",)

    def __init__(self):
        self.slots = []

    def put(self, slot) -> None:
        self.slots.append(slot)

    def end(self) -> None:
        pass


class _DetectAhead:
    """Runs the chain's leading detector nodes on their own thread, a frame ahead.

    The smooth-dedup filter and the scene-cut detector each end in a host read
    of a small amount of GPU work. On the process thread that read sits between
    two interpolation calls with the driver's GPU idle. Here the same nodes run,
    in the same order and with the same code, on a helper thread while the
    process thread drives the previous frame.

    One item per decoded frame goes to the process thread: the slots the prefix
    admitted (none for a dropped duplicate) with the counters as they stood
    after that frame, so the progress bar moves exactly as before. The thread
    reads a frame only once the process thread has taken the last admitted
    one, so it keeps one decoded frame alive beyond what the old loop held. A
    dropped duplicate holds nothing, so duplicates do not count against that.

    Streams: the detectors run on this thread's current stream, the default one,
    as they did on the process thread. A private stream would overlap them with
    the driver a little more, but its own allocator pool cost 20-60 MB of VRAM.
    Every frame the prefix read is finished before its slot is handed on or
    dropped (a blocking event, so this thread sleeps instead of spinning), so no
    pending read outlives the hand-off.
    """

    def __init__(self, prefix, read, first):
        self.prefix = prefix
        self.read = read
        self.first = first
        self.items = Queue()
        # Results the process thread has not taken yet, at most _AHEAD_DEPTH.
        self.space = threading.Semaphore(_AHEAD_DEPTH)
        self.stop = threading.Event()
        self.sink = _AheadSink()
        prefix[-1].downstream = self.sink
        self.thread = threading.Thread(
            target=self._run, name="TAS-detect-ahead", daemon=True
        )
        self.thread.start()

    def _counters(self) -> tuple[int, int]:
        dropped = sum(n.drops for n in self.prefix if isinstance(n, FilterNode))
        cuts = sum(n.cuts for n in self.prefix if isinstance(n, AnnotateNode))
        return dropped, cuts

    def _waitForSpace(self) -> bool:
        while not self.stop.is_set():
            if self.space.acquire(timeout=0.1):
                return True
        return False

    def _finish(self) -> None:
        """Wait for the work queued so far on this thread's stream, sleeping."""
        if torch.cuda.is_initialized():
            done = torch.cuda.Event(blocking=True)
            done.record()
            done.synchronize()

    def _run(self) -> None:
        head = self.prefix[0]
        sink = self.sink
        consumed = 0
        try:
            frame, self.first = self.first, None
            # A permit per frame read: freed when the process thread takes it.
            if not self._waitForSpace():
                return
            while frame is not None:
                consumed += 1
                head.put(FrameSlot(frame, False, 0, consumed))
                frame = None
                self._finish()
                slots, sink.slots = sink.slots, []
                if not slots:
                    # A dropped duplicate keeps no frame alive: its permit goes
                    # straight back, so a run of duplicates is judged at
                    # decode speed while the driver works.
                    self.space.release()
                self.items.put((slots, consumed, *self._counters()))
                slots = None
                if not self._waitForSpace():
                    return
                frame = self.read()
            head.end()
            self._finish()
            slots, sink.slots = sink.slots, []
            self.items.put((_END, consumed, *self._counters(), slots))
        except BaseException as error:  # handed to the process thread
            self.items.put((error, consumed, *self._counters()))

    def take(self):
        item = self.items.get()
        if item[0]:
            self.space.release()
        return item

    def close(self, timeout: float = 30.0) -> None:
        """Stop the thread and let go of every frame it still holds."""
        self.stop.set()
        self.thread.join(timeout)
        if self.thread.is_alive():
            logging.warning("The detect-ahead thread did not stop in time")
        while True:
            try:
                self.items.get_nowait()
            except Empty:
                break


def _heldFrames(node) -> int:
    """Input frames ``node`` keeps alive beyond the one it is working on."""
    held = node.ring.capacity - 1
    if isinstance(node, BatchMapNode):
        held += node.batch - 1
    return held


def _upscaleBatch(unit, driver) -> int:
    """Frames per forward for an upscale unit: what its stage asked for, capped
    by what its driver was built for, and 1 for a driver that looks at
    neighbouring frames. A driver sets ``maxBatch`` above 1 only when it runs
    each frame of a batch on its own (``processBatch``), so a custom model the
    driver accepted batches too."""
    batch = min(int(unit.settings.get("batch", 1)), int(getattr(driver, "maxBatch", 1)))
    if batch <= 1 or temporalDemand(driver) != (0, 0):
        return 1
    return batch


def _frameBytes(shape, half: bool) -> int:
    """Bytes of one 3-channel frame of ``shape`` (width, height) at fp16 or fp32."""
    width, height = shape
    return 3 * int(width) * int(height) * (2 if half else 4)


class Pipeline:
    """The chain of nodes for one plan, fed one decoded frame at a time.

    Every per-stage setting (interpolation factor, smooth-dedup span, upscale
    method and custom model) is read from the plan's units, never from the
    processor. ``maskedSinkFactory`` returns a fresh ``MaskedSink`` (or a
    stand-in); every expander gets its own, because a sink is bound to one
    expander's gap while that gap runs, and a later expander runs inside it.
    """

    def __init__(
        self,
        plan,
        drivers,
        writer,
        *,
        maskedSinkFactory=None,
        half: bool = False,
        collectLimit: int = 32,
        detectAhead: bool = False,
    ):
        self.plan = plan
        self.half = half
        self.consumed = 0
        self.terminal = _Terminal(writer)
        self.smoothDedup = any(
            unit.kind == "interpolate" and unit.spec is not None and unit.spec.smooth
            for unit in plan.units
        )

        downstream = self.terminal
        nodes = []
        for index in range(len(plan.units) - 1, -1, -1):
            unit = plan.units[index]
            precedingDetector = None
            if index > 0 and plan.units[index - 1].kind == "smooth-dedup":
                precedingDetector = drivers.get(plan.units[index - 1].name)
            node = self._build(
                unit, drivers, downstream, maskedSinkFactory, precedingDetector
            )
            node.inShape = (unit.inWidth, unit.inHeight)
            node.kind = unit.kind
            nodes.append(node)
            downstream = node
        self.head = downstream
        self.nodes = list(reversed(nodes))
        upstream = None
        for node in self.nodes:
            # See "Slots" above. An expander only marks its centre and leaves
            # the frame alone, so what its own ring reads does not matter.
            node.ownsInput = not isinstance(upstream, ExpandNode) and (
                node.ring.past == 0 or isinstance(node, ExpandNode)
            )
            upstream = node
        # The nodes that count, found once: the counters are read every frame.
        self._filters = [n for n in self.nodes if isinstance(n, FilterNode)]
        self._annotators = [n for n in self.nodes if isinstance(n, AnnotateNode)]
        # False when nothing in this chain can drop a frame or mark a cut, so
        # ``dropped`` and ``cuts`` stay 0 and need not be read.
        self.hasCounters = bool(self._filters or self._annotators)
        defaultStream = _defaultStream()
        for node in self.nodes:
            if isinstance(node, ExpandNode):
                node.defaultStream = defaultStream
                node.collectLimit = max(1, int(collectLimit))
                if plan.enlargedBefore(node.name):
                    # On enlarged frames the opposite wins: the writer's copy
                    # of each large frame overlaps the driver's next timestep
                    # only if it is handed on at once (the old interpolate-last
                    # path wrote straight to the writer; collecting there cost
                    # 0.4% at 720p->1440p).
                    node.collectLimit = 1
        self._wireReuse(drivers)

        # The leading detector nodes, when they may run on the detect-ahead
        # thread (decided on the first frame, see pull), and the node after them.
        self._ahead = None
        self._aheadDone = False
        self._aheadCounts = (0, 0)
        self._prefix = None
        if detectAhead:
            count = 0
            while count < len(self.nodes) and self.nodes[count].kind in _DETECTOR_KINDS:
                count += 1
            # A position lookup does no frame work, so a prefix of nothing else
            # has nothing to overlap with the driver: the thread would only add
            # its per-frame handoff.
            worthIt = any(
                not getattr(node, "byPosition", False) for node in self.nodes[:count]
            )
            if 0 < count < len(self.nodes) and worthIt:
                self._prefix = self.nodes[:count]
                self._entry = self.nodes[count]
        # Whether pull has detect-ahead to think about: a prefix that waits for
        # its first frame, or the thread. One test per frame for both.
        self._detecting = self._prefix is not None

    @staticmethod
    def _build(unit, drivers, downstream, maskedSinkFactory, precedingDetector):
        name = unit.name
        kind = unit.kind
        outShape = (unit.outWidth, unit.outHeight)
        if kind == "smooth-dedup":
            return FilterNode(name, drivers[name], downstream, outShape=outShape)
        if kind == "scenechange":
            return AnnotateNode(
                name,
                drivers[name],
                downstream,
                scoreSource=precedingDetector,
                outShape=outShape,
            )
        if kind == "interpolate":
            spec = unit.spec
            factor = factorFraction(spec["factor"])
            smooth = bool(spec.smooth)
            return ExpandNode(
                name,
                drivers[name],
                factor.numerator,
                factor.denominator,
                downstream,
                smoothDedup=smooth,
                smoothDedupMaxSpan=int(spec["maxSpan"]) if smooth else 0,
                maskedSink=maskedSinkFactory() if maskedSinkFactory else None,
                outShape=outShape,
            )
        if kind == "resample":
            # Pass 1 leads, pass 2 lags, ...: an even count cancels the shift.
            return ResampleNode(
                name,
                drivers[name],
                unit.passIndex % 2 == 1,
                downstream,
                maskedSink=maskedSinkFactory() if maskedSinkFactory else None,
                outShape=outShape,
            )
        if kind == "resize":
            resize = drivers.get(name) or Resize(unit.outWidth, unit.outHeight)
            return MapNode(
                name, resize, (0, 0), downstream, outShape=outShape, forwardsKey=True
            )
        driver = drivers[name]
        if kind == "upscale":
            batch = _upscaleBatch(unit, driver)
            if batch > 1:
                return BatchMapNode(name, driver, batch, downstream, outShape=outShape)
        return MapNode(
            name,
            driver,
            temporalDemand(driver),
            downstream,
            takesNext=kind == "upscale",
            outShape=outShape,
        )

    def _wireReuse(self, drivers) -> None:
        """Give each expander's first stateless upscaler a memo that expander clears.

        The memo serves every copy of one held source frame from one upscale.
        Only stages that forward the copies' cacheKey (filters, the scene-cut
        detector, resize) may sit between the two; any other stage ends the
        search for that expander. Statelessness is decided per stage, from that
        stage's own method and custom model.
        """
        for index, node in enumerate(self.nodes):
            if not isinstance(node, ExpandNode):
                continue
            for later in self.nodes[index + 1 :]:
                if later.kind in _KEY_FORWARDING:
                    continue
                if later.kind == "upscale" and later.memo is None:
                    unit = self.plan.unit(later.name)
                    settings = unit.settings if unit is not None else {}
                    if isStatelessUpscale(
                        drivers[later.name],
                        settings.get("method", ""),
                        settings.get("customModel") or None,
                    ):
                        later.memo = {}
                        node.memos.append(later.memo)
                break

    # Counters ----------------------------------------------------------

    @property
    def dropped(self) -> int:
        if self._ahead is not None:
            return self._aheadCounts[0]
        dropped = 0
        for node in self._filters:
            dropped += node.drops
        return dropped

    @property
    def cuts(self) -> int:
        if self._ahead is not None:
            return self._aheadCounts[1]
        cuts = 0
        for node in self._annotators:
            cuts += node.cuts
        return cuts

    def ringFrames(self) -> int:
        """Frames the rings keep alive beyond the one each stage is working on.

        A batched upscale stage holds up to ``batch - 1`` input frames besides
        the one in flight, so they count here too.
        """
        return sum(_heldFrames(node) for node in self.nodes)

    def ringBytes(self) -> int:
        """Bytes of ``ringFrames``, each at its ring's (input) frame size."""
        return sum(
            _heldFrames(node) * _frameBytes(node.inShape, self.half)
            for node in self.nodes
        )

    # Driving -----------------------------------------------------------

    def feed(self, rawFrame) -> None:
        self.consumed += 1
        self.head.put(FrameSlot(rawFrame, False, 0, self.consumed))

    def pull(self, read) -> bool:
        """Read one decoded frame and run it through the chain. False at the end.

        Reading and feeding happen in one call, as the old FrameWindow did: the
        frame goes into the head stage the moment the decode queue hands it
        over. Returning to the caller's loop in between cost ~40 us per frame
        at 360p (measured), because the decode thread, woken by the queue,
        takes the GIL right there.

        With ``detectAhead`` and CUDA frames, the leading detectors read and
        judge each frame on their own thread (``_DetectAhead``); a pull then
        takes that frame's result and runs the rest of the chain on it. Still
        one pull per decoded frame, dropped duplicates included.
        """
        if self._detecting:
            return self._pullDetecting(read)
        rawFrame = read()
        if rawFrame is None:
            return False
        self.consumed = consumed = self.consumed + 1
        self.head.put(FrameSlot(rawFrame, False, 0, consumed))
        return True

    def _pullDetecting(self, read) -> bool:
        """``pull`` while the detectors may run ahead; the first frame decides."""
        if self._ahead is not None:
            return self._pullAhead()
        rawFrame = read()
        if rawFrame is None:
            return False
        prefix, self._prefix = self._prefix, None
        if _runsAhead(rawFrame):
            # The sink replaces the rest of the chain on the thread.
            self._ahead = _DetectAhead(prefix, read, rawFrame)
            return self._pullAhead()
        self._detecting = False
        self.feed(rawFrame)
        return True

    def _pullAhead(self) -> bool:
        """Take one decoded frame's result from the detect-ahead thread."""
        if self._aheadDone:
            return False
        payload, self.consumed, dropped, cuts, *tail = self._ahead.take()
        self._aheadCounts = (dropped, cuts)
        if payload is _END:
            self._aheadDone = True
            for slot in tail[0]:
                self._entry.put(slot)
            return False
        if isinstance(payload, BaseException):
            # The thread has stopped; nothing more will come.
            self._aheadDone = True
            raise payload
        for slot in payload:
            self._entry.put(slot)
        return True

    def drain(self) -> None:
        """End of stream: every ring releases its remaining centres, in chain order."""
        if self._ahead is not None:
            # The detector prefix already ended on its thread.
            self._entry.end()
            return
        self.head.end()

    def close(self) -> None:
        """Stop the detect-ahead thread, if one runs. Safe to call more than once."""
        if self._ahead is not None:
            self._ahead.close()

    def payoutTrailing(self) -> None:
        """Pay out the duplicates that closed the stream, as clones of the last centre.

        They are never routed back through upscale: a recurrent upscaler would
        change its output, and a stateless one would waste work on the copies.
        """
        if not self.smoothDedup or not self.nodes:
            return
        smooth = self.nodes[0]
        expanders = [node for node in self.nodes if isinstance(node, ExpandNode)]
        if not expanders or not isinstance(smooth, FilterNode):
            return
        trailing = smooth.pendingDups
        if not trailing or self.terminal.lastCentre is None:
            return
        # The smooth expander owes slots for the duplicates; each later expander
        # then owes its own factor's share of the slots the one before it owed.
        owed = trailing
        for expander in expanders:
            owed = expander.trailingOwed(owed)
        smooth.pendingDups = 0
        self.terminal.payout(owed)


__all__ = [
    "DROP",
    "ExpandNode",
    "FilterNode",
    "MapNode",
    "BatchMapNode",
    "AnnotateNode",
    "Pipeline",
    "ResampleNode",
    "Resize",
]
