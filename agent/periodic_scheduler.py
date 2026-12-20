"""One process-wide timer thread for periodic maintenance callbacks.

Replaces the per-child ``while not stop.wait(interval): body()`` daemon
threads (delegate heartbeat, durable turn-lease refresher, turn-liveness
watchdog).  With ~130 in-process subagents those added 2-3 sleeping OS
threads per child.  This module keeps ONE daemon thread that only orders due
times; every due body runs on its own short-lived daemon worker.  A blocked
callback therefore cannot delay unrelated lease/liveness timers, while
steady-state thread use stays near zero (workers exist only while a body is
actually running, never one per scheduled handle).

Semantics match the loop they replace: the first call happens ``interval``
seconds after :func:`schedule`, and each following call ``interval`` seconds
after the previous body *returned* (drift-free wrt. body duration was never
a property of the old loops either).  A body that returns ``False`` stops
itself; a body that raises is logged at debug and rescheduled — one bad
callback must never kill the shared thread.  A handle never overlaps itself:
it is re-queued only once its in-flight run has returned.  A worker-start
failure never retires the handle: it is re-queued and logged at warning.

``Thread.start()`` never runs under the scheduler's lock.  It waits, without a
timeout, for the new thread to signal, so a thread that dies first (out of
memory, python/cpython#140746) hangs its starter forever; under the lock that
wedged every turn in the process.  A timer thread stuck that way is replaced by
the next :func:`schedule`.
"""

from __future__ import annotations

from contextvars import Context, copy_context
import heapq
import itertools
import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_THREAD_NAME = "hermes-periodic-scheduler"
_CALLBACK_THREAD_PREFIX = "hermes-periodic-callback"
# A worker start normally takes well under a millisecond. Past this the timer thread counts as stuck;
# replacing one that was only slow is harmless (see ``_claim_timer``).
_START_STALL_S = 5.0


class ScheduledHandle:
    """Cancel token for one scheduled periodic callback."""

    __slots__ = ("_cancelled", "_context", "_fn", "_interval", "_runner", "_scheduler")

    def __init__(self, scheduler: PeriodicScheduler, fn: Callable[[], object], interval: float):
        self._scheduler = scheduler
        self._fn: Optional[Callable[[], object]] = fn
        self._interval = interval
        self._cancelled = False
        self._runner: Optional[threading.Thread] = None
        # Safe to reuse because this scheduler never overlaps runs of one handle.
        self._context: Optional[Context] = copy_context()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self, wait: Optional[float] = None) -> None:
        """Stop future runs.  ``wait`` (seconds) additionally blocks until an
        in-flight run of this callback finishes — the analogue of
        ``thread.join(timeout=wait)`` on the old per-child thread."""
        self._scheduler._cancel(self, wait)


class PeriodicScheduler:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._heap: list = []  # (due, seq, handle)
        self._seq = itertools.count()
        self._thread: Optional[threading.Thread] = None  # the timer thread, set by itself
        # (since, handle) while the timer thread starts a worker that has not reported in yet.
        self._starting: Optional[tuple[float, ScheduledHandle]] = None

    def schedule(self, fn: Callable[[], object], interval: float) -> ScheduledHandle:
        handle = ScheduledHandle(self, fn, float(interval))
        with self._cond:
            self._requeue(handle)
            running, replaced = self._timer_running(), self._thread
            self._cond.notify()
        if not running:
            if replaced is not None:
                logger.warning("periodic timer thread died or is stuck starting a worker; replacing it")
            # Racing callers may each start one; ``_claim_timer`` lets a single thread drive the queue.
            threading.Thread(target=self._run, name=_THREAD_NAME, daemon=True).start()
        return handle

    def _timer_running(self) -> bool:
        """Whether a timer thread is alive and not stuck in a worker start (``_cond`` held)."""
        if self._thread is None or not self._thread.is_alive():
            return False
        return self._starting is None or time.monotonic() - self._starting[0] < _START_STALL_S

    def _claim_timer(self) -> bool:
        """Make the current thread the timer thread, or return False when another one is running
        (``_cond`` held). Takes over the handle whose worker start the previous one is stuck in."""
        me = threading.current_thread()
        if self._thread is not me:
            if self._timer_running():
                return False
            self._thread = me
            if self._starting is not None:
                handle = self._starting[1]
                handle._runner = None
                if not handle._cancelled:
                    self._requeue(handle)
        self._starting = None
        return True

    def _cancel(self, handle: ScheduledHandle, wait: Optional[float]) -> None:
        with self._cond:
            self._retire(handle)
            self._cond.notify()
            runner = handle._runner
        # A worker that is not alive yet finds the handle cancelled and never runs the body.
        if wait and runner is not None and runner.is_alive() and threading.current_thread() is not runner:
            runner.join(wait)

    def _dispatch(self, handle: ScheduledHandle, runner: threading.Thread) -> None:
        """Start ``handle``'s worker.  Called without ``_cond``: the start can hang."""
        try:
            runner.start()
        except Exception:
            logger.warning(
                "failed to start periodic callback worker %r; retrying in %s s",
                handle._fn,
                handle._interval,
                exc_info=True,
            )
            with self._cond:
                if handle._runner is runner:
                    handle._runner = self._starting = None
                    if not handle._cancelled:
                        self._requeue(handle)

    @staticmethod
    def _retire(handle: ScheduledHandle) -> None:
        """Mark cancelled and drop the callback (``_cond`` held). The callback is usually a bound method of
        the handle's owner, which keeps the handle: an owner -> handle -> method -> owner cycle that outlives
        the turn and, on a quiet gateway, pins the whole agent until a full GC."""
        handle._cancelled = True
        handle._fn = handle._context = None

    def _requeue(self, handle: ScheduledHandle) -> None:
        """Push ``handle``'s next due time (``_cond`` held)."""
        heapq.heappush(self._heap, (time.monotonic() + handle._interval, next(self._seq), handle))

    def _run_callback(self, handle: ScheduledHandle) -> None:
        with self._cond:
            if handle._runner is not threading.current_thread():
                return  # started so late that the handle was given to another worker
            if self._starting is not None and self._starting[1] is handle:
                self._starting = None
            fn, context = handle._fn, handle._context
            if fn is None or context is None:  # cancelled before this worker got going
                handle._runner = None
                return
        stop = False
        try:
            stop = context.run(fn) is False
        except Exception:
            logger.debug("periodic callback %r raised", fn, exc_info=True)
        finally:
            with self._cond:
                handle._runner = None
                if stop:
                    self._retire(handle)
                elif not handle._cancelled:
                    self._requeue(handle)
                self._cond.notify()

    def _next_run(self) -> Optional[tuple[ScheduledHandle, threading.Thread]]:
        """Wait for the next due handle and give it a worker; None when another thread is the timer."""
        with self._cond:
            if not self._claim_timer():
                return None
            while True:
                if not self._heap:
                    self._cond.wait()
                    continue
                due, _, handle = self._heap[0]
                if handle._cancelled:
                    heapq.heappop(self._heap)
                    continue
                delay = due - time.monotonic()
                if delay > 0:
                    self._cond.wait(delay)
                    continue
                heapq.heappop(self._heap)
                handle._runner = threading.Thread(
                    target=self._run_callback,
                    args=(handle,),
                    name=f"{_CALLBACK_THREAD_PREFIX}-{id(handle):x}",
                    daemon=True,
                )
                self._starting = (time.monotonic(), handle)
                return handle, handle._runner

    def _run(self) -> None:
        while (due := self._next_run()) is not None:
            self._dispatch(*due)


_DEFAULT = PeriodicScheduler()


def schedule(fn: Callable[[], object], interval: float) -> ScheduledHandle:
    """Run ``fn()`` every ``interval`` seconds via the shared scheduler."""
    return _DEFAULT.schedule(fn, interval)
