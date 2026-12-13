"""The token-budget scheduler runs one unit per request per tick, within a budget, and never starves or loses a request.

`core/serving/scheduler` decides whose unit of work (a prefill chunk, a decode step: the generators of
`core/runtime/steps`) runs next. It enters no context and touches no device.

What this test does if the code is wrong:
1. a decode request waits behind a long prompt's chunks (priority ignored) or the chunks are not interleaved: red;
2. a tick runs past its budget while a unit still fits, or counts the estimate instead of what the unit yielded: red;
3. a chunk bigger than what is left of the budget is never run (starved), or the first unit of a tick is refused: red;
4. a phase does not receive what the previous one returned, or the job's result is not the last phase's: red;
5. one request's raise stops the others, or leaves its generator open: red;
6. a cancelled request keeps running, or its generator is not closed (its `finally` not run): red;
7. a context a generator entered is left between two of its units (the scheduler does not own it): red;
8. the module imports Torch or the library: red;
9. a phase's `around` is not entered around each unit, is held across the yields, or is left open by a unit that raises: red;
10. a budget of zero, a duplicate id, a job with no phase are accepted: red.
Stand-in generators that record what ran. Run: python -m pytest tests/unit/serving/test_a_token_budget_scheduler_interleaves_requests_within_its_budget.py
"""
import contextlib
import subprocess
import sys

import pytest

from neurobrix.core.serving import (
    CANCELLED, DONE, FAILED, Phase, TokenBudgetScheduler, cumulative, per_step)
from neurobrix.core.runtime.steps import drain


def prefill(log, name, chunks, rows_each, result=None):
    """A chunked prefill: yields the rows run so far after each chunk, as the flows' `prefill_chunk_steps` do."""
    def start(carry):
        def gen():
            run = 0
            for i in range(chunks):
                log.append((name, "chunk", i))
                run += rows_each
                yield run
            return result
        return gen()
    return Phase("prefill", start, rows_each, cumulative, priority=1)


def decode(log, name, steps):
    """A decode: yields the step index after each token, as `decode_steps` does."""
    def start(carry):
        def gen():
            for i in range(steps):
                log.append((name, "token", i, carry))
                yield i
            return steps
        return gen()
    return Phase("decode", start, 1, per_step(1), priority=0)


def test_a_decode_runs_between_the_chunks_of_a_long_prompt():
    log = []
    s = TokenBudgetScheduler(token_budget=5)
    s.submit("long", [prefill(log, "long", 3, 4)])
    s.submit("chat", [decode(log, "chat", 3)])
    ticks = s.run()
    firsts = [[u.job_id for u in t if u.cost] for t in ticks]
    assert firsts[:3] == [["chat", "long"]] * 3, firsts
    assert [e[0] for e in log[:2]] == ["chat", "long"]


def test_a_tick_stays_within_the_budget_by_what_the_units_cost():
    log = []
    s = TokenBudgetScheduler(token_budget=6)
    for n in "abc":
        s.submit(n, [prefill(log, n, 2, 4)])
    first = s.tick()
    assert [u.job_id for u in first] == ["a"] and sum(u.cost for u in first) == 4
    assert s.jobs["b"].skipped and s.jobs["c"].skipped
    assert s.jobs["a"].tokens == 4


def test_the_cost_is_what_the_unit_yielded_not_the_estimate():
    log = []
    padded = Phase("prefill", lambda c: iter([32, 64]), 4, cumulative, priority=1)
    s = TokenBudgetScheduler(token_budget=34)
    s.submit("p", [padded])
    s.submit("q", [prefill(log, "q", 1, 4)])
    first = s.tick()
    assert [(u.job_id, u.cost) for u in first] == [("p", 32)]
    assert s.jobs["q"].skipped


def test_a_chunk_larger_than_the_budget_still_runs_when_it_is_the_tick_s_first_unit():
    s = TokenBudgetScheduler(token_budget=2)
    s.submit("big", [prefill([], "big", 2, 8)])
    assert [(u.job_id, u.cost) for u in s.tick()] == [("big", 8)]


def test_a_skipped_chunk_runs_first_in_its_class_next_tick_and_is_held_to_the_budget_after():
    log = []
    s = TokenBudgetScheduler(token_budget=4)
    s.submit("d", [decode(log, "d", 5)])
    s.submit("b", [prefill(log, "b", 5, 2)])      # older, small chunks: they fit
    s.submit("a", [prefill(log, "a", 2, 4)])      # younger, 4-row chunks: skipped while the budget is short
    ids = [[u.job_id for u in s.tick()] for _ in range(3)]
    assert ids[0] == ["d", "b"]
    assert ids[1] == ["d", "a"], ids             # skipped: first of its class, over the budget (then b no longer fits)
    assert "a" not in ids[2], ids                # its next chunk is held to the budget again (not a standing pass)
    assert ids[2] == ["d", "b"]


def test_a_chunk_skipped_for_budget_is_not_starved_by_a_stream_of_decodes():
    log = []
    s = TokenBudgetScheduler(token_budget=4)
    for n in range(4):
        s.submit(f"d{n}", [decode(log, f"d{n}", 50)])
    s.submit("p", [prefill(log, "p", 1, 4)])
    for _ in range(3):
        s.tick()
    assert ("p", "chunk", 0) in log


def test_a_phase_gets_what_the_previous_one_returned_and_the_job_ends_with_the_last():
    log = []
    s = TokenBudgetScheduler(token_budget=10)
    job = s.submit("r", [prefill(log, "r", 2, 4, result="hidden"), decode(log, "r", 2)])
    s.run()
    assert [e for e in log if e[1] == "token"] == [("r", "token", 0, "hidden"), ("r", "token", 1, "hidden")]
    assert job.state == DONE and job.result == 2 and job.tokens == 8 + 2 and s.idle


def test_a_job_run_alone_makes_the_calls_a_drain_makes():
    a, b = [], []
    s = TokenBudgetScheduler(token_budget=3)
    s.submit("r", [prefill(a, "r", 3, 4, result="h"), decode(a, "r", 3)])
    s.run()
    hidden = drain(prefill(b, "r", 3, 4, result="h").start(None))
    drain(decode(b, "r", 3).start(hidden))
    assert a == b


def test_a_request_that_raises_fails_alone_and_its_generator_is_closed():
    closed, log = [], []

    def start(carry):
        def gen():
            try:
                yield 1
                raise RuntimeError("boom")
            finally:
                closed.append(True)
        return gen()
    s = TokenBudgetScheduler(token_budget=10)
    bad = s.submit("bad", [Phase("decode", start, 1, per_step(1))])
    s.submit("ok", [decode(log, "ok", 3)])
    s.run()
    assert bad.state == FAILED and isinstance(bad.error, RuntimeError) and closed == [True]
    assert s.jobs["ok"].state == DONE and s.jobs["ok"].result == 3


def test_a_cancelled_request_stops_and_its_generator_is_closed():
    closed, log, held = [], [], []   # `held`: a reference, so only an explicit close can end the generator

    def start(carry):
        def gen():
            try:
                while True:
                    log.append("unit")
                    yield 1
            finally:
                closed.append(True)
        held.append(gen())
        return held[-1]
    s = TokenBudgetScheduler(token_budget=10)
    s.submit("c", [Phase("decode", start, 1, per_step(1))])
    s.tick()
    assert s.cancel("c") is True and s.jobs["c"].state == CANCELLED and closed == [True]
    assert s.idle and s.tick() == [] and log == ["unit"]
    assert s.cancel("c") is False


def test_a_context_a_generator_entered_stays_entered_between_its_units():
    log = []

    @contextlib.contextmanager
    def mode(name):
        log.append((name, "enter"))
        try:
            yield
        finally:
            log.append((name, "exit"))

    def start_with(name):
        def start(carry):
            def gen():
                with mode(name):
                    for i in range(2):
                        log.append((name, "unit", i))
                        yield i
            return gen()
        return Phase("decode", start, 1, per_step(1))
    s = TokenBudgetScheduler(token_budget=10)
    s.submit("a", [start_with("a")])
    s.submit("b", [start_with("b")])
    s.run()
    assert log == [("a", "enter"), ("a", "unit", 0), ("b", "enter"), ("b", "unit", 0),
                   ("a", "unit", 1), ("b", "unit", 1), ("a", "exit"), ("b", "exit")]


def test_the_module_imports_neither_torch_nor_the_library():
    code = ("import sys\n"
            "class B:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('torch', 'nbxtensor', 'triton', 'numpy'):\n"
            "            raise ImportError(name)\n"
            "sys.meta_path.insert(0, B())\n"
            "import neurobrix.core.serving as S\n"
            "assert S.TokenBudgetScheduler\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-400:]


@pytest.mark.parametrize("budget", [0, -3])
def test_a_budget_that_is_not_positive_is_refused(budget):
    with pytest.raises(ValueError):
        TokenBudgetScheduler(token_budget=budget)


def test_a_duplicate_id_and_a_job_with_no_phase_are_refused():
    s = TokenBudgetScheduler(token_budget=4)
    s.submit("x", [decode([], "x", 1)])
    with pytest.raises(ValueError):
        s.submit("x", [decode([], "x", 1)])
    with pytest.raises(ValueError):
        s.submit("y", [])


class ThreadFlag:
    """A stand-in for Torch's inference mode: thread state that a context sets and restores to what it found."""
    on = False
    seen = []

    @classmethod
    @contextlib.contextmanager
    def mode(cls):
        before, cls.on = cls.on, True
        try:
            yield
        finally:
            cls.on = before


def _flagged(name, steps, raise_at=None):
    def start(carry):
        def gen():
            for i in range(steps):
                if i == raise_at:
                    raise RuntimeError("boom")
                ThreadFlag.seen.append((name, i, ThreadFlag.on))
                yield i
        return gen()
    return Phase("decode", start, 1, per_step(1), around=ThreadFlag.mode)


def test_the_thread_s_mode_is_entered_around_each_unit_so_interleaved_requests_all_run_in_it():
    ThreadFlag.on, ThreadFlag.seen = False, []
    s = TokenBudgetScheduler(token_budget=10)
    s.submit("a", [_flagged("a", 3)])
    s.submit("b", [_flagged("b", 3)])
    s.run()
    assert [e[2] for e in ThreadFlag.seen] == [True] * 6 and len(ThreadFlag.seen) == 6
    assert ThreadFlag.on is False                      # nothing is left open between or after the units


def test_the_thread_s_mode_is_left_by_a_unit_that_raises():
    ThreadFlag.on, ThreadFlag.seen = False, []
    s = TokenBudgetScheduler(token_budget=10)
    bad = s.submit("bad", [_flagged("bad", 3, raise_at=1)])
    s.submit("ok", [_flagged("ok", 2)])
    s.run()
    assert bad.state == FAILED and ThreadFlag.on is False
    assert all(on for *_, on in ThreadFlag.seen)
