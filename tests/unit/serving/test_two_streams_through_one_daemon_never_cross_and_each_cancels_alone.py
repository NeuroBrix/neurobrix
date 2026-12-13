"""`ServingDaemon.run_operation` with `--max-concurrent 2`: two requests' token streams, stop flags and states stay their
own while their units interleave on the one worker; a request that must wait starts when a sibling ends; a request that
is not stepped runs alone, in its place.

A real daemon object (no socket) with a fake engine whose requests are generators that emit tokens and read the stop
seam exactly where both engines' decode loops do. Injections (each seen red, then restored):
  * the stop flag bound once for the thread instead of per request (`_around` without `binding`) - the cancel test;
  * the listener left set by the previous unit (`_around` without its own `set_listener`) - the streams test;
  * the stepped path ignored (a Work's steps dropped): the interleave assertion fails.
"""
from __future__ import annotations

import threading
import time

import pytest

from neurobrix import decode_progress, decode_stop
from neurobrix.core.serving.request_scope import MustWait
from neurobrix.serving.server import ServingDaemon
from neurobrix.serving.worker import Work


class FakeEngine:
    family = "llm"
    tokenizer = None
    is_loaded = True

    def __init__(self):
        self.log = []
        self.lock = threading.Lock()
        self.live = set()

    def sync_devices(self):
        pass

    def steps(self, name, base, n, *, wait_for=None):
        def gen():
            if wait_for is not None and wait_for in self.live and not getattr(gen, "retried", False):
                gen.retried = True
                raise MustWait(f"{name} waits for {wait_for}")
            self.live.add(name)
            try:
                made = []
                for i in range(n):
                    made.append(base + i)
                    with self.lock:
                        self.log.append(name)
                    decode_progress.emit(i, len(made), base + i, i == n - 1)
                    time.sleep(0.02)                  # a unit takes time: a cancel set by the client lands mid-request
                    if decode_stop.requested(len(made)):
                        break
                    yield i
                return {"text": name, "token_ids": made}
            finally:
                self.live.discard(name)
        return gen

    def call(self, name, base, n):
        out = None
        for _ in self.steps(name, base, n)():
            pass
        return {"text": name}


@pytest.fixture
def daemon():
    engine = FakeEngine()
    d = ServingDaemon("fake", "none", engine=engine, idle_timeout=60, max_concurrent=2)
    yield d, engine
    d._worker.stop()


def _go(d, method, work, deliver=None):
    op = d._ops.open(method, None)
    out = {}

    def run():
        out["r"] = d.run_operation(op, work, deliver)
    t = threading.Thread(target=run)
    t.start()
    return op, out, t


def _gate_worker(d):
    """Keep the worker busy so that what is submitted next is queued together (the interleave is then certain)."""
    gate, started = threading.Event(), threading.Event()
    d._worker.submit(lambda: (started.set(), gate.wait(10)), "blocker")
    assert started.wait(5)
    return gate


def _wait_queued(d, n):
    for _ in range(200):
        with d._worker._cv:
            if len(d._worker._jobs) >= n:
                return
        time.sleep(0.01)
    raise AssertionError("jobs never queued")


def test_two_streams_interleave_and_each_listener_receives_only_its_own_tokens(daemon):
    d, e = daemon
    a_ev, b_ev = [], []
    gate = _gate_worker(d)
    oa, ra, ta = _go(d, "generate", Work(lambda: e.call("a", 100, 4), e.steps("a", 100, 4)), lambda *x: a_ev.append(x))
    ob, rb, tb = _go(d, "generate", Work(lambda: e.call("b", 200, 4), e.steps("b", 200, 4)), lambda *x: b_ev.append(x))
    _wait_queued(d, 2)
    gate.set()
    ta.join(10), tb.join(10)
    assert [x[2] for x in a_ev] == [100, 101, 102, 103] and [x[2] for x in b_ev] == [200, 201, 202, 203]
    assert e.log == ["a", "b", "a", "b", "a", "b", "a", "b"]          # their units interleaved on the one worker
    assert ra["r"][0] == "completed" and rb["r"][0] == "completed"
    assert (oa.steps, ob.steps) == (4, 4)


def test_cancelling_one_request_stops_it_alone_and_its_sibling_completes(daemon):
    d, e = daemon
    gate = _gate_worker(d)
    oa, ra, ta = _go(d, "generate", Work(lambda: e.call("a", 100, 8), e.steps("a", 100, 8)), lambda *x: None)
    ob, rb, tb = _go(d, "generate", Work(lambda: e.call("b", 200, 8), e.steps("b", 200, 8)), lambda *x: None)
    _wait_queued(d, 2)
    d._ops.request_stop(oa.op_id, "cancel")          # a is cancelled before it runs a unit; b must not notice
    gate.set()
    ta.join(10), tb.join(10)
    assert ra["r"] == (None, None) and d._ops.snapshot(oa)["state"] == "cancelled"      # it never ran
    assert d._ops.snapshot(ob)["state"] == "completed" and ob.steps == 8


def test_a_stop_set_during_a_request_is_honoured_by_that_request_only(daemon):
    d, e = daemon
    gate = _gate_worker(d)
    seen = []
    oa, ra, ta = _go(d, "generate", Work(lambda: e.call("a", 100, 8), e.steps("a", 100, 8)),
                     lambda step, n, tok, done: (seen.append(n), n == 2 and d._ops.request_stop(oa.op_id, "cancel")))
    ob, rb, tb = _go(d, "generate", Work(lambda: e.call("b", 200, 8), e.steps("b", 200, 8)), lambda *x: None)
    _wait_queued(d, 2)
    gate.set()
    ta.join(10), tb.join(10)
    snap_a, snap_b = d._ops.snapshot(oa), d._ops.snapshot(ob)
    assert snap_a["state"] == "cancelled" and snap_a["steps"] < 8
    assert snap_b["state"] == "completed" and snap_b["steps"] == 8


def test_a_request_that_must_wait_starts_when_its_sibling_ends(daemon):
    d, e = daemon
    gate = _gate_worker(d)
    oa, ra, ta = _go(d, "generate", Work(lambda: e.call("a", 100, 3), e.steps("a", 100, 3)), lambda *x: None)
    ob, rb, tb = _go(d, "generate", Work(lambda: e.call("b", 200, 3), e.steps("b", 200, 3, wait_for="a")), lambda *x: None)
    _wait_queued(d, 2)
    gate.set()
    ta.join(10), tb.join(10)
    assert e.log == ["a", "a", "a", "b", "b", "b"]                    # b was held, then ran after a
    assert d._ops.snapshot(ob)["state"] == "completed"


def test_a_request_that_is_not_stepped_runs_alone_between_the_stepped_ones(daemon):
    d, e = daemon
    gate = _gate_worker(d)
    oa, ra, ta = _go(d, "generate", Work(lambda: e.call("a", 100, 3), e.steps("a", 100, 3)), lambda *x: None)
    on, rn, tn = _go(d, "chat", Work(lambda: e.call("chat", 300, 2)), lambda *x: None)       # no steps: a barrier
    _wait_queued(d, 2)
    oc, rc, tc = _go(d, "generate", Work(lambda: e.call("c", 400, 2), e.steps("c", 400, 2)), lambda *x: None)
    _wait_queued(d, 3)
    gate.set()
    ta.join(10), tn.join(10), tc.join(10)
    assert e.log == ["a", "a", "a", "chat", "chat", "c", "c"], e.log
