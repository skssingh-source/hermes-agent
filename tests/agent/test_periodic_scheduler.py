"""agent/periodic_scheduler: one timer thread dispatches isolated callbacks."""

import threading
import time

from agent import periodic_scheduler
from agent.periodic_scheduler import PeriodicScheduler, schedule

_REAL_THREAD = threading.Thread


def _wait_until(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.005)
    return pred()


def test_two_intervals_fire_proportionally_and_cancel_stops_one():
    sched = PeriodicScheduler()
    fast, slow = [], []
    h_fast = sched.schedule(lambda: fast.append(time.monotonic()), 0.01)
    h_slow = sched.schedule(lambda: slow.append(time.monotonic()), 0.05)

    assert _wait_until(lambda: len(slow) >= 3)
    assert len(fast) > len(slow)  # 5x interval ratio -> clearly more fast ticks
    assert sched._thread is not None and sched._thread.is_alive()

    h_fast.cancel(wait=1.0)
    n_fast = len(fast)
    time.sleep(0.1)
    assert len(fast) == n_fast, "cancelled callback kept firing"
    assert len(slow) > 3, "sibling callback stopped when another was cancelled"
    h_slow.cancel(wait=1.0)
    # With every handle quiesced, scheduling + cancelling adds no persistent thread.
    before = threading.active_count()
    sched.schedule(lambda: None, 0.01).cancel(wait=1.0)
    assert threading.active_count() == before


def test_raising_callback_is_rescheduled_and_does_not_kill_sibling():
    sched = PeriodicScheduler()
    boom, ok = [], []

    def raises():
        boom.append(1)
        raise RuntimeError("bad callback")

    h1 = sched.schedule(raises, 0.01)
    h2 = sched.schedule(lambda: ok.append(1), 0.01)
    assert _wait_until(lambda: len(boom) >= 3 and len(ok) >= 3)
    h1.cancel()
    h2.cancel()


def test_returning_false_stops_callback_and_cancel_wait_joins_inflight():
    sched = PeriodicScheduler()
    calls = []
    sched.schedule(lambda: (calls.append(1), False)[1], 0.01)
    assert _wait_until(lambda: len(calls) == 1)
    time.sleep(0.05)
    assert calls == [1]

    entered = threading.Event()
    release = threading.Event()

    def blocking():
        entered.set()
        release.wait(2.0)

    h = sched.schedule(blocking, 0.01)
    assert entered.wait(2.0)
    threading.Timer(0.05, release.set).start()
    t0 = time.monotonic()
    h.cancel(wait=2.0)  # returns once the in-flight run finished
    assert release.is_set()
    assert time.monotonic() - t0 < 1.5


def test_module_level_schedule_uses_shared_default():
    hits = []
    h = schedule(lambda: hits.append(1), 0.01)
    assert _wait_until(lambda: hits)
    h.cancel(wait=1.0)
    thread = periodic_scheduler._DEFAULT._thread
    assert thread is not None and thread.name == "hermes-periodic-scheduler"
    # Scheduling more timers on the shared default adds no persistent OS threads.
    before = threading.active_count()
    handles = [schedule(lambda: None, 0.01) for _ in range(20)]
    for handle in handles:
        handle.cancel(wait=1.0)
    assert threading.active_count() == before


def test_blocked_callback_does_not_stall_due_sibling(monkeypatch):
    scheduler = PeriodicScheduler()
    monkeypatch.setattr(periodic_scheduler, "_DEFAULT", scheduler)
    blocker_entered = threading.Event()
    release_blocker = threading.Event()
    sibling_ran = threading.Event()

    def blocker():
        blocker_entered.set()
        release_blocker.wait(5.0)
        return False

    def sibling():
        sibling_ran.set()
        return False

    blocker_handle = schedule(blocker, 0.01)
    assert blocker_entered.wait(2.0)
    sibling_handle = schedule(sibling, 0.01)
    try:
        # Ordering, not a wall-clock bound: the sibling must fire WHILE the blocker still holds
        # its worker. On main the sibling only runs after the blocker's 5 s wait expires.
        assert sibling_ran.wait(2.0) and not release_blocker.is_set(), (
            "a blocked periodic callback stalled an unrelated due callback"
        )
    finally:
        release_blocker.set()
        blocker_handle.cancel(wait=1.0)
        sibling_handle.cancel(wait=1.0)


def test_worker_start_failure_keeps_timer(monkeypatch):
    sched = PeriodicScheduler()
    fired: list = []
    real_thread = threading.Thread
    attempts = {"n": 0}

    def flaky(*args, **kwargs):
        # Only this scheduler's own callback worker fails, once; a leaked handle on the shared
        # _DEFAULT scheduler must not be the one that consumes the single Boom.
        # Bound methods are fresh objects per access: compare with ==, never `is`.
        if kwargs.get("target") == sched._run_callback and attempts["n"] == 0:
            attempts["n"] += 1

            class Boom:
                def start(self):
                    raise RuntimeError("no threads")

            return Boom()
        return real_thread(*args, **kwargs)

    monkeypatch.setattr(periodic_scheduler.threading, "Thread", flaky)
    handle = sched.schedule(lambda: fired.append(1), 0.01)
    try:
        assert _wait_until(lambda: bool(fired), timeout=3.0), (
            "worker-start failure silently retired the timer"
        )
        assert attempts["n"] == 1, "the fake never intercepted the callback worker"
        assert not handle.cancelled
    finally:
        handle.cancel(wait=1.0)


class _HeldStarts:
    """``threading.Thread`` stand-in whose first start of ``target`` hangs, as CPython's does when the
    new thread dies before it signals its starter (python/cpython#140746)."""

    def __init__(self, monkeypatch, target):
        self.entered, self.release, self.started = threading.Event(), threading.Event(), threading.Event()
        self.held: list = []
        held_starts = self

        class Thread(threading.Thread):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.hold = kwargs.get("target") == target and not held_starts.held
                if self.hold:
                    held_starts.held.append(self)

            def start(self):
                if self.hold:
                    held_starts.entered.set()
                    held_starts.release.wait()
                super().start()
                if self.hold:
                    held_starts.started.set()

        monkeypatch.setattr(periodic_scheduler.threading, "Thread", Thread)

    def finish(self):
        """Let the held start go through and wait for the late thread to end."""
        self.release.set()
        assert self.started.wait(5.0)
        self.held[0].join(5.0)
        assert not self.held[0].is_alive()


def _in_thread(fn):
    """Run ``fn`` on its own thread so a deadlock fails the test instead of hanging it."""
    result: list = []
    thread = _REAL_THREAD(target=lambda: result.append(fn()), daemon=True)
    thread.start()
    thread.join(5.0)
    assert result, "blocked behind another thread's hung Thread.start()"
    return result[0]


def test_hung_worker_start_blocks_no_caller_and_keeps_every_timer(monkeypatch):
    monkeypatch.setattr(periodic_scheduler, "_START_STALL_S", 0.0, raising=False)
    sched = PeriodicScheduler()
    starts = _HeldStarts(monkeypatch, sched._run_callback)
    first_ran, second_ran = threading.Event(), threading.Event()
    runs: list = []

    def first():
        runs.append(threading.current_thread())
        first_ran.set()
        return False

    sched.schedule(first, 0.01)
    assert starts.entered.wait(5.0)
    stuck_timer = sched._thread
    try:
        _in_thread(lambda: sched.schedule(lambda: second_ran.set() or False, 0.01))
        assert second_ran.wait(5.0), "timers stopped behind a hung worker start"
        assert first_ran.wait(5.0), "the handle whose worker never started was lost"
    finally:
        starts.finish()
    # The late worker and the replaced timer both stand down.
    stuck_timer.join(5.0)
    assert not stuck_timer.is_alive() and sched._thread.is_alive()
    assert len(runs) == 1 and runs[0] is not starts.held[0]


def test_cancel_during_hung_worker_start_returns_and_the_body_never_runs(monkeypatch):
    sched = PeriodicScheduler()
    starts = _HeldStarts(monkeypatch, sched._run_callback)
    ran: list = []
    handle = sched.schedule(lambda: ran.append(1), 0.01)
    assert starts.entered.wait(5.0)
    try:
        _in_thread(lambda: handle.cancel(wait=1.0))
    finally:
        starts.finish()
    assert ran == []


def test_racing_schedules_leave_one_timer_when_the_first_start_hangs(monkeypatch):
    sched = PeriodicScheduler()
    starts = _HeldStarts(monkeypatch, sched._run)
    first_ran, second_ran = threading.Event(), threading.Event()
    _REAL_THREAD(target=lambda: sched.schedule(lambda: first_ran.set() or False, 0.01), daemon=True).start()
    assert starts.entered.wait(5.0)
    try:
        _in_thread(lambda: sched.schedule(lambda: second_ran.set() or False, 0.01))
        assert first_ran.wait(5.0) and second_ran.wait(5.0)
        timer = sched._thread
    finally:
        starts.finish()  # the late timer thread ends: it never drives the queue next to ``timer``
    assert sched._thread is timer and timer.is_alive()
