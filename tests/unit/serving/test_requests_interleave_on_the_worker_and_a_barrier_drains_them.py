"""The worker's batch (`--max-concurrent`): stepped requests interleave their units on its one thread, a barrier drains
them before it runs, a request that must wait is held until a sibling ends, and each unit sees its own request's state.

Card-less and model-less: the requests are generators that log each unit. Injections (each seen red, then restored):
  * `_take_stepped` ignores the barrier at the head of the queue (the batch keeps taking past it) - the drain test;
  * the batch takes one job at a time whatever `max_concurrent` says - the interleave test;
  * `around` not entered around each unit - the isolation test;
  * `MustWait` read as any failure (no hold) - the deferral test;
  * `decode_stop.Binding` leaves its event bound on exit - the Binding test.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

import pytest

from neurobrix import decode_stop
from neurobrix.core.serving.request_scope import MustWait
from neurobrix.serving.worker import InferenceWorker, SteppedWork

CURRENT = {"name": None}


def _work(log, name, units, *, fail_at=None, wait_while=None, results=None):
    """A request of `units` units; `fail_at`: the unit that raises; `wait_while`: a set of live names that make its
    FIRST unit raise MustWait; `results`: where `end` records (name, result, error)."""
    state = {"attempts": 0}

    @contextmanager
    def around():
        CURRENT["name"] = name
        try:
            yield
        finally:
            CURRENT["name"] = None

    def steps():
        state["attempts"] += 1
        if wait_while is not None and state["attempts"] == 1 and any(w in LIVE for w in wait_while):
            raise MustWait(f"{name} must wait")
        LIVE.add(name)
        try:
            for i in range(units):
                log.append((name, i, CURRENT["name"]))
                if fail_at == i:
                    raise RuntimeError(f"{name} failed")
                yield i
            return f"{name}-done"
        finally:
            LIVE.discard(name)

    def end(result, error):
        if results is not None:
            results.append((name, result, error, state["attempts"]))
        return (name, result, error)
    return SteppedWork(lambda: True, steps, around, end)


LIVE: set = set()


@pytest.fixture(autouse=True)
def _clean():
    LIVE.clear()
    CURRENT["name"] = None
    yield


def _run(worker, *jobs):
    for j in jobs:
        assert j.done.wait(10), j.name
    worker.stop()
    return [j.outcome() for j in jobs]


def _held_worker(max_concurrent, gate):
    """A worker whose thread is busy until `gate` is set, so that everything submitted after is queued together."""
    w = InferenceWorker("t", max_concurrent=max_concurrent, token_budget=max(max_concurrent, 1) or None)
    started = threading.Event()
    j0 = w.submit(lambda: (started.set(), gate.wait(10)), "blocker")
    assert started.wait(5)
    return w, j0


def test_two_requests_interleave_their_units_and_each_unit_sees_its_own_state():
    gate = threading.Event()
    w, j0 = _held_worker(2, gate)
    log = []
    a = w.submit_stepped(_work(log, "a", 3), "a")
    b = w.submit_stepped(_work(log, "b", 3), "b")
    gate.set()
    _run(w, j0, a, b)
    assert [n for n, _, _ in log] == ["a", "b", "a", "b", "a", "b"]
    assert all(n == c for n, _, c in log), log                  # each unit ran inside ITS request's `around`


def test_at_max_concurrent_one_a_request_runs_to_its_end_before_the_next():
    gate = threading.Event()
    w = InferenceWorker("t")
    started = threading.Event()
    j0 = w.submit(lambda: (started.set(), gate.wait(10)), "blocker")
    assert started.wait(5)
    log = []
    a = w.submit_stepped(_work(log, "a", 3), "a")
    b = w.submit_stepped(_work(log, "b", 3), "b")
    gate.set()
    _run(w, j0, a, b)
    assert [n for n, _, _ in log] == ["a", "a", "a", "b", "b", "b"]


def test_a_barrier_drains_the_live_requests_and_runs_alone_before_the_next_one_starts():
    gate = threading.Event()
    w, j0 = _held_worker(2, gate)
    log = []
    a = w.submit_stepped(_work(log, "a", 3), "a")
    barrier = w.submit(lambda: log.append(("BARRIER", None, tuple(sorted(LIVE)))), "barrier")
    c = w.submit_stepped(_work(log, "c", 2), "c")
    gate.set()
    _run(w, j0, a, barrier, c)
    names = [n for n, _, _ in log]
    assert names == ["a", "a", "a", "BARRIER", "c", "c"], names       # the barrier waited for a, and c waited for it
    assert log[3][2] == ()                                            # alone: nothing was live


def test_a_request_that_must_wait_is_held_until_a_sibling_ends_and_then_runs():
    gate = threading.Event()
    w, j0 = _held_worker(2, gate)
    log, results = [], []
    a = w.submit_stepped(_work(log, "a", 3, results=results), "a")
    b = w.submit_stepped(_work(log, "b", 2, wait_while={"a"}, results=results), "b")
    gate.set()
    _run(w, j0, a, b)
    names = [n for n, _, _ in log]
    assert names == ["a", "a", "a", "b", "b"], names                  # b started only after a ended
    by = {n: (r, e, att) for n, r, e, att in results}
    assert by["b"] == ("b-done", None, 2)                             # a second attempt, no error


def test_a_request_that_must_wait_with_nobody_live_fails_with_its_refusal():
    gate = threading.Event()
    w, j0 = _held_worker(2, gate)
    LIVE.add("ghost")
    results = []
    b = w.submit_stepped(_work([], "b", 2, wait_while={"ghost"}, results=results), "b")
    gate.set()
    _run(w, j0, b)
    ((_, result, error, attempts),) = results
    assert result is None and isinstance(error, MustWait) and attempts == 1


def test_a_request_that_fails_ends_alone_and_its_sibling_completes_intact():
    gate = threading.Event()
    w, j0 = _held_worker(2, gate)
    log, results = [], []
    a = w.submit_stepped(_work(log, "a", 4, results=results), "a")
    b = w.submit_stepped(_work(log, "b", 4, fail_at=1, results=results), "b")
    gate.set()
    _run(w, j0, a, b)
    by = {n: (r, e) for n, r, e, _ in results}
    assert by["a"] == ("a-done", None)
    assert by["b"][0] is None and isinstance(by["b"][1], RuntimeError)
    assert [i for n, i, _ in log if n == "a"] == [0, 1, 2, 3]


def test_a_stop_flag_stops_its_own_request_and_no_other():
    """Each request holds its own `decode_stop.Binding` around its units: the flag of one is never read by the other."""
    gate = threading.Event()
    w, j0 = _held_worker(2, gate)
    ev_a, ev_b = threading.Event(), threading.Event()
    bind_a, bind_b = decode_stop.Binding(ev_a), decode_stop.Binding(ev_b)
    made = {}

    def request(name, binding):
        @contextmanager
        def around():
            with binding:
                yield

        def steps():
            n = 0
            while n < 6:
                n += 1
                if name == "a" and n == 3:
                    ev_a.set()                      # a is cancelled at its third unit
                if decode_stop.requested(n):
                    break
                yield n
            made[name] = n
            return n
        return SteppedWork(lambda: True, steps, around, lambda r, e: (r, e))
    a, b = w.submit_stepped(request("a", bind_a), "a"), w.submit_stepped(request("b", bind_b), "b")
    gate.set()
    _run(w, j0, a, b)
    assert made == {"a": 3, "b": 6}
    assert bind_a.honoured_at == 3 and bind_b.honoured_at is None


def test_a_binding_leaves_nothing_bound_on_the_thread():
    ev = threading.Event()
    ev.set()
    with decode_stop.Binding(ev):
        assert decode_stop.requested(1)
    assert not decode_stop.requested(2) and decode_stop.honoured_at() is None


def test_max_concurrent_above_one_needs_its_budget_and_refuses_a_bad_value():
    with pytest.raises(ValueError, match="needs a positive token budget"):
        InferenceWorker("t", max_concurrent=2)
    with pytest.raises(ValueError, match="max_concurrent must be >= 1"):
        InferenceWorker("t", max_concurrent=0)


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_an_interrupt_in_a_unit_ends_every_live_and_held_request_and_the_worker_goes_on(interrupt):
    """The scheduler catches Exception only: an interrupt in one unit ended the thread and left both clients waiting.
    Injection (seen red): no guard around `sched.tick()` - the jobs never end and the next job never runs."""
    gate = threading.Event()
    w, j0 = _held_worker(3, gate)
    results = []

    def boom_work():
        def steps():
            yield 0
            raise interrupt("stop")
        return SteppedWork(lambda: True, steps, _work([], "x", 1).around, lambda r, e: results.append(("boom", e)))
    a = w.submit_stepped(boom_work(), "boom")
    b = w.submit_stepped(_work([], "b", 3, results=results), "b")
    # c starts with the others, is refused on its first unit while b is live (held, so it never reaches `end`), and the
    # interrupt of the next tick finds it held. Injection (seen red): the held jobs not ended in `Batch._abort`.
    c = w.submit_stepped(_work([], "c", 1, wait_while={"b"}, results=results), "c")
    gate.set()
    for j in (j0, a, b, c):
        assert j.done.wait(10), j.name
    assert not any(name == "c" for name, *_ in results), results       # c was held: its `end` never ran before the abort
    for j in (a, b, c):
        assert isinstance(j.error, interrupt)
    after = w.submit(lambda: "still serving", "after")
    assert after.done.wait(10) and after.outcome() == "still serving"      # the thread lived
    w.stop()


def test_every_held_request_starts_again_when_two_requests_end_in_the_same_tick():
    """a and b end together; c and d, held behind them, both start again at once (their units interleave). Injection
    (seen red): one held request restarted per tick (d then waits for c to end)."""
    gate = threading.Event()
    w, j0 = _held_worker(4, gate)
    log = []
    a = w.submit_stepped(_work(log, "a", 2), "a")
    b = w.submit_stepped(_work(log, "b", 2), "b")
    c = w.submit_stepped(_work(log, "c", 2, wait_while={"a", "b"}), "c")
    d = w.submit_stepped(_work(log, "d", 2, wait_while={"a", "b"}), "d")
    gate.set()
    _run(w, j0, a, b, c, d)
    names = [n for n, _, _ in log]
    assert names[-4:] == ["c", "d", "c", "d"], names


def test_two_live_requests_may_carry_the_same_operation_id():
    """The scheduler's keys belong to the worker, not to the client's operation id: a client that reuses an id while
    the first request still runs must not stop the worker. Injection (seen red): the key built from the job's name
    and an attempt count (the second `a#1` is a duplicate, ValueError, the thread dies)."""
    gate = threading.Event()
    w, j0 = _held_worker(2, gate)
    log = []
    a = w.submit_stepped(_work(log, "a", 6), "a")
    a2 = w.submit_stepped(_work(log, "a2", 2), "a")             # the same operation id, live at the same time
    b = w.submit_stepped(_work(log, "b", 8), "b")
    gate.set()
    for j in (j0, a, b, a2):
        assert j.done.wait(10), j.name
    assert a2.error is None and b.error is None
    w.stop()


def test_the_scheduler_keeps_no_record_of_a_request_that_ended():
    """Continuous traffic keeps a batch live for long: an ended request leaves the scheduler at once (memory and the
    per-tick scan stay bounded). Injection (seen red): `sched.jobs.pop` read as `sched.jobs[...]`."""
    from neurobrix.serving.batch import Batch
    from neurobrix.serving.worker import Job
    queue = [Job(None, f"r{i}", stepped=_work([], f"r{i}", 2 + i)) for i in range(5)]       # staggered: the batch never empties
    ended = []
    batch = Batch(2, 2, lambda: queue.pop(0) if queue else None, ended.append)
    batch.run(queue.pop(0))
    assert len(ended) == 5 and all(j.error is None for j in ended)
    assert batch._sched.jobs == {}
