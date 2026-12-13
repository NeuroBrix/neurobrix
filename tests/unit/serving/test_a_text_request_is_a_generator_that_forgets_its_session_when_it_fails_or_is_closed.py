"""A text request run as a generator (a unit per prefill chunk and per token step) keeps the session's contract and yields
where a scheduler can interleave it.

`session_turn_steps` is `session_turn` for a generator: a turn that returns leaves its session; a turn that raises, or that
is closed before its end (a cancelled request), leaves the session holding nothing (`forget`). Both branches' sessions give
`prefill_steps`: a chunked prefill is a unit per chunk and returns the last chunk's rows, a one-pass prefill is one unit
that yields nothing and returns its rows.

What this test does if the code is wrong:
1. the return value of the generator is lost (`yield from` dropped): red;
2. a failing turn does not forget its session: red;
3. a turn closed early does not forget its session (the `BaseException` catch narrowed to `Exception`): red;
4. a turn that ends normally forgets its session: red;
5. a session-less request (`kv_session` None) raises on failure instead of re-raising its own error: red;
6. `prefill_steps` yields nothing for a chunked prefill, or yields for a one-pass one: red (both sessions).
No device and no model: the session, the chunk loop and the one-pass run are stand-ins.
Run: python -m pytest tests/unit/serving/test_a_text_request_is_a_generator_that_forgets_its_session_when_it_fails_or_is_closed.py
"""
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.steps import drain
from neurobrix.core.state.kv_session import session_turn_steps


class _Session:
    def __init__(self):
        self.forgotten = 0

    def forget(self):
        self.forgotten += 1


def _handler(session, steps):
    @session_turn_steps
    def execute_steps(self, kv_session):
        assert kv_session is session
        return (yield from steps())

    return SimpleNamespace(ctx=SimpleNamespace(kv_session=session), execute_steps=execute_steps)


def _run(handler):
    return handler.execute_steps(handler)


def test_a_turn_that_ends_returns_its_value_and_keeps_its_session():
    s = _Session()

    def steps():
        yield 1
        yield 2
        return "outputs"
    assert drain(_run(_handler(s, steps))) == "outputs" and s.forgotten == 0


def test_a_turn_that_raises_forgets_its_session_and_the_error_goes_on():
    s = _Session()

    def steps():
        yield 1
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        drain(_run(_handler(s, steps)))
    assert s.forgotten == 1


def test_a_turn_closed_before_its_end_forgets_its_session():
    s = _Session()

    def steps():
        yield 1
        yield 2
    turn = _run(_handler(s, steps))
    next(turn)
    turn.close()
    assert s.forgotten == 1


def test_a_request_without_a_session_just_raises_its_own_error():
    def steps():
        raise ValueError("no session")
        yield
    with pytest.raises(ValueError, match="no session"):
        drain(_run(_handler(None, steps)))


def _chunk_steps(rows):
    def steps(*_a, **_k):
        for n in range(1, 4):
            yield n
        return rows
    return steps


def test_the_pytorch_session_yields_a_unit_per_chunk_and_none_for_a_one_pass_prefill():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession
    s = GraphLMSession.__new__(GraphLMSession)
    ids = torch.zeros((1, 5), dtype=torch.long)
    s.prefill_chunk_steps = _chunk_steps("chunked rows")
    s._prefill_one_pass = lambda *_a, **_k: "one-pass rows"
    s._prefill_plan = lambda *_a, **_k: (4, True)
    units = []
    gen = s.prefill_steps(ids, 1, start=0, chunk=4)
    try:
        while True:
            units.append(next(gen))
    except StopIteration as done:
        assert done.value == "chunked rows"
    assert units == [1, 2, 3]
    s._prefill_plan = lambda *_a, **_k: (None, False)
    gen = s.prefill_steps(ids, 1)
    with pytest.raises(StopIteration) as done:
        next(gen)
    assert done.value.value == "one-pass rows"


def test_the_triton_session_yields_a_unit_per_chunk_and_none_for_a_one_pass_prefill():
    pytest.importorskip("nbxtensor")
    from neurobrix.triton.session import TritonLMSession
    s = TritonLMSession.__new__(TritonLMSession)
    s.prefill_chunk_steps = _chunk_steps("chunked rows")
    s._prefill_one_pass = lambda *_a, **_k: "one-pass rows"
    s._prefill_plan = lambda *_a, **_k: (4, True)
    ids = SimpleNamespace(shape=(1, 5))
    units = []
    gen = s.prefill_steps(ids, 1, start=0, chunk=4, ids=[1, 2, 3, 4, 5])
    try:
        while True:
            units.append(next(gen))
    except StopIteration as done:
        assert done.value == "chunked rows"
    assert units == [1, 2, 3]
    s._prefill_plan = lambda *_a, **_k: (None, False)
    gen = s.prefill_steps(ids, 1)
    with pytest.raises(StopIteration) as done:
        next(gen)
    assert done.value.value == "one-pass rows"
