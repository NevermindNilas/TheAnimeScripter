"""The frame loop of a chain run: every decoded frame goes through the pipeline,
and the progress bar and its counters follow.

``runFrames`` is the per-frame code of ``VideoProcessor.process`` on top of the
engine (``src/pipeline/executor.py``). It runs once per decoded frame on the
process thread, so the loop reads what it needs through locals.
"""


def runFrames(pipeline, read, bar, plan, barStats) -> None:
    """Pull every frame ``read`` hands over through ``pipeline``, drain it at
    the end of the stream, and keep ``bar`` on the output position.

    ``bar`` is advanced after every decoded frame by the frames the plan writes
    for it (``Plan.outputFrames``), so it counts output frames in whole steps
    whatever the factor. ``barStats(dropped, cuts)`` gives the ``(full, short)``
    texts it shows for the pipeline's counters.
    """
    # An entered ProgressBarLogic binds its mode's callable to `advance` (calling
    # the bar goes through __call__ first, 32 to 44 ns a frame); a stand-in bar
    # that is only callable is called as it is.
    advance = getattr(bar, "advance", bar)
    outputFrames = plan.outputFrames
    # Without a smooth-dedup or scene-cut stage both counters stay 0 for the
    # whole run, so there is nothing to read.
    counted = pipeline.hasCounters
    pull = pipeline.pull
    emitted = 0
    shownDropped = shownCuts = 0
    while pull(read):
        # The bar tracks decoded frames, so the duplicates smooth dedup folds
        # away still advance it.
        position = outputFrames(pipeline.consumed)
        if position != emitted:
            advance(position - emitted)
            emitted = position
        if counted:
            # Compared as two integers: a tuple per frame cost 12 ns.
            dropped = pipeline.dropped
            cuts = pipeline.cuts
            if dropped != shownDropped or cuts != shownCuts:
                bar.setStats(*barStats(dropped, cuts))
                shownDropped = dropped
                shownCuts = cuts

    # End of stream: every stage releases what it still holds, so the last gap
    # is interpolated with no next frame.
    pipeline.drain()
    position = outputFrames(pipeline.consumed)
    if position != emitted:
        advance(position - emitted)
    if counted:
        dropped = pipeline.dropped
        cuts = pipeline.cuts
        if dropped != shownDropped or cuts != shownCuts:
            bar.setStats(*barStats(dropped, cuts))
