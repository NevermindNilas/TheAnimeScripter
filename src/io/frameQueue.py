"""The bounded hand-off queue between the decode, process and encode threads."""

from queue import Empty, SimpleQueue


def _discard(item) -> None:
    """``FrameQueue.put`` once ``discardPuts`` was called."""


class FrameQueue:
    """A bounded FIFO queue: ``queue.Queue(maxsize)`` at a seventh of the cost.

    ``queue.Queue`` runs ``put``/``get`` in Python under a mutex and two
    Conditions, and every frame of a run crosses two of them (decode ->
    process, process -> encode) with all four calls serialized by the GIL. This
    one is two C ``SimpleQueue``s, the items and one permit per free slot:
    ``put`` takes a permit and then queues the item, ``get`` takes an item and
    then hands its permit back. Measured per item, put + get: 510 -> 70 ns
    uncontended, 716 -> 206 ns with one side blocked (queue kept full by the
    producer or kept empty by the consumer).

    The same contract as the queue it replaces, for the calls the buffers make:

    - FIFO, and ``None`` is an ordinary item (the end-of-stream sentinel).
    - Never more than ``maxsize`` items queued; this is the backpressure that
      bounds the frames (RAM and VRAM) a run keeps alive. An item ``get`` has
      taken counts until its permit is back, so the bound is never looser.
    - ``put`` blocks while the queue is full, ``get`` while it is empty, both
      inside ``SimpleQueue.get``: the thread is parked with the GIL released
      until the other side wakes it or the timeout passes, with no polling.
    - Any number of producers and consumers. Each buffer normally has one of
      each, but the detect-ahead thread and the drain helpers read too.

    Not offered, because nothing uses them: a ``put`` timeout, ``put_nowait``,
    ``task_done``/``join``, and ``maxsize=0`` for an unbounded queue.

    An exception raised between the two steps of a call can only be an
    asynchronous one (KeyboardInterrupt, main thread); it leaves that one slot
    taken for good. The bound gets tighter by one, never looser.
    """

    def __init__(self, maxsize: int):
        if maxsize < 1:
            raise ValueError(f"FrameQueue needs maxsize >= 1, got {maxsize}")
        items, permits = SimpleQueue(), SimpleQueue()
        for _ in range(maxsize):
            permits.put(None)
        self._items = items
        # The bound C methods are kept, not looked up through the queues on
        # every call: 77 -> 70 ns per put + get.
        self._enqueue, self._dequeue = items.put, items.get
        self._takePermit, self._returnPermit = permits.get, permits.put

    def put(self, item) -> None:
        """Queue ``item``, blocking while ``maxsize`` items are queued."""
        self._takePermit()
        self._enqueue(item)

    def get(self, block: bool = True, timeout: float | None = None):
        """The oldest item, blocking until there is one.

        With a ``timeout`` in seconds, raises ``queue.Empty`` once it passes;
        with ``block`` false, at once. Both arguments are ``queue.Queue.get``'s,
        in its order, so a ``get(True)`` written for that class blocks here
        too. A keyword-only ``timeout`` would refuse that call instead, but
        costs every ``get()`` 3.5 ns (70 -> 73 ns per put + get).
        """
        item = self._dequeue(block, timeout)
        self._returnPermit(None)
        return item

    def get_nowait(self):
        """The oldest item, or ``queue.Empty`` when nothing is queued."""
        return self.get(False)

    def getKeepingSlot(self, *, timeout: float | None = None):
        """``get()`` that leaves the item's slot taken until ``freeSlot()``.

        For a consumer that has to look at an item before it is ready to
        process it: the queue admits no item in its place meanwhile, so the
        frames alive are what they were while it was still queued.
        """
        return self._dequeue(True, timeout)

    def freeSlot(self) -> None:
        """Give back the slot of an item taken with ``getKeepingSlot()``."""
        self._returnPermit(None)

    def discardPuts(self) -> None:
        """Drop every queued item, and every item ``put`` is handed from now on.

        For a consumer that stops for good while a producer may still write: a
        put blocked on the full queue returns (its item may stay queued), and
        none blocks again. Costs nothing per call until then, because ``put``
        is looked up on the instance.
        """
        self.put = _discard
        while True:
            try:
                self._dequeue(False)
            except Empty:
                return
            self._returnPermit(None)

    def empty(self) -> bool:
        """Whether nothing is queued right now."""
        return self._items.empty()

    def qsize(self) -> int:
        """How many items are queued right now, never above ``maxsize``."""
        return self._items.qsize()
