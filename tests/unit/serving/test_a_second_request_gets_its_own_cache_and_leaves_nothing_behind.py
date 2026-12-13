"""What a request that starts beside another one owns and gives back (core/serving/request_scope.py): the last one out
drops the invariant state, a second Triton request holds a KV cache of its own that must fit and whose replay plans leave
with it, the units run inside the handler's own context, a request's cleanups all run. Card-less; each test was seen
failing on the deliberate injection named in its docstring."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.steps import in_context
from neurobrix.core.serving.request_scope import SharedState


def _live_pair():
    """Two scopes alive on one shared object: `first` has started, `second` is the one under test."""
    shared = SharedState([], name="executor")
    first = shared.scope("first")
    run = first.run(_units())
    next(run)
    return shared, first, run


def _units():
    yield 1
    yield 2
    yield 3


def _executor_with_state(counter):
    return SimpleNamespace(executors={"lm": SimpleNamespace(release_invariant_state=lambda: counter.append(1))})


def _executor_classes():
    import importlib.util
    classes = []
    if importlib.util.find_spec("torch") is not None:
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as PT
        classes.append(("pytorch", PT))
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor as TR
    classes.append(("triton", TR))
    return classes


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_invariant_state_ends_with_the_last_request_out_and_not_before(branch):
    """Injection: `_end_of_request` releases it unconditionally (the other live request loses its state)."""
    cls = dict(_executor_classes()).get(branch)
    if cls is None:
        pytest.skip("torch is not installed: the compiled branch's executor cannot be imported")
    released = []
    me = _executor_with_state(released)
    shared, first, run = _live_pair()
    second = shared.scope("second")
    next(second.run(_units()))
    cls._end_of_request(me, second)              # `first` is alive: it still needs the state
    assert released == []
    run.close()                                  # `first` leaves
    cls._end_of_request(me, second)              # `second` is now alone
    assert released == [1]


def _handler(scope):
    from neurobrix.triton.flow import autoregressive as ar
    h = object.__new__(ar.TritonAutoregressiveHandler)
    h.ctx = SimpleNamespace(scope=scope, plan=SimpleNamespace(kv_cache_plan=SimpleNamespace(memory_bytes=1 << 20)),
                            variable_resolver=SimpleNamespace(resolved={}), pkg=SimpleNamespace(defaults={}), kv_tier=None)
    return h


def _patch_cache(monkeypatch):
    from neurobrix.triton.flow import autoregressive as ar
    made = []

    def make(kv_params, plan, hardware=None):
        cache = SimpleNamespace(holder=None, cleared=0, decode_budget=0, window_ceiling=0, _uid=len(made) + 1,
                                clear=lambda: None, tier_length=lambda: 0)
        made.append(cache)
        return cache
    monkeypatch.setattr(ar, "paged_kv_cache", make)
    monkeypatch.setattr(ar, "max_tokens_of", lambda *a, **k: 16)
    monkeypatch.setattr(ar, "session_kv_params", lambda *a, **k: {
        "num_layers": 1, "num_kv_heads": 2, "k_head_dim": 64, "v_head_dim": 64, "max_cache_len": 128, "dtype": "f16"})
    import neurobrix.core.state.kv_tier as kt
    monkeypatch.setattr(kt, "attach_spill", lambda *a, **k: "spill")
    import nbxtensor.memory as nm
    monkeypatch.setattr(nm, "device_free_bytes", lambda device_idx=None: 8 << 20)
    return made


def test_a_request_beside_another_gets_a_cache_of_its_own_and_the_memo_stays_the_first_ones(monkeypatch):
    """Injection: the private cache removed (`memo.get(key)` for a request that is not alone): the two requests share
    one cache and the second's prefill clears the first's positions."""
    made = _patch_cache(monkeypatch)
    executor = SimpleNamespace()
    lm = {"max_position_embeddings": 128}
    shared, first, run = _live_pair()
    alone_h = _handler(None)
    cache_a = alone_h._get_or_create_kv_cache(executor, lm, "none", None)
    assert alone_h._get_or_create_kv_cache(executor, lm, "none", None) is cache_a      # a lone request reuses the memo
    assert len(made) == 1
    second = shared.scope("second")
    next(second.run(_units()))
    beside_h = _handler(second)
    cache_b = beside_h._get_or_create_kv_cache(executor, lm, "none", None)
    assert cache_b is not cache_a and len(made) == 2
    assert next(iter(executor.__dict__["_kv_cache_memo"].values())) is cache_a          # the memo is still the first's
    run.close()


def test_a_second_cache_the_card_cannot_hold_is_refused_by_name(monkeypatch):
    """Injection: `admit` removed (the allocation runs into an out-of-memory instead of a refusal)."""
    from neurobrix.triton.flow import private_cache
    import nbxtensor.memory as nm
    plan = SimpleNamespace(memory_bytes=100 << 20)
    monkeypatch.setattr(nm, "device_free_bytes", lambda device_idx=None: 99 << 20)
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*100 MB for one cache.*99 MB free"):
        private_cache.admit(plan)
    monkeypatch.setattr(nm, "device_free_bytes", lambda device_idx=None: 100 << 20)
    private_cache.admit(plan)                                  # fits exactly: admitted
    with pytest.raises(RuntimeError, match="the plan prices none"):
        private_cache.admit(SimpleNamespace(memory_bytes=0))
    with pytest.raises(RuntimeError, match="the plan prices none"):
        private_cache.admit(None)


def test_the_flow_refuses_a_second_cache_before_it_allocates_it(monkeypatch):
    made = _patch_cache(monkeypatch)
    import nbxtensor.memory as nm
    monkeypatch.setattr(nm, "device_free_bytes", lambda device_idx=None: 1 << 10)       # the plan prices 1 MB
    shared, first, run = _live_pair()
    second = shared.scope("second")
    next(second.run(_units()))
    h = _handler(second)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*KV cache of its own"):
        h._get_or_create_kv_cache(SimpleNamespace(), {"max_position_embeddings": 128}, "none", None)
    assert made == []
    run.close()


def test_the_replay_plans_of_a_private_cache_are_dropped_when_its_request_ends(monkeypatch):
    """Injection: `retire_plans_at_end` not registered (the plans, graphs and slabs of every interleaved request stay)."""
    from neurobrix.triton import replay
    from neurobrix.triton.flow import private_cache
    dropped = []
    monkeypatch.setattr(replay, "drop_plans_by_contribution", lambda pred: dropped.append(pred) or 0)
    shared, first, run = _live_pair()
    second = shared.scope("second")
    ending = second.run(_units())
    next(ending)
    private_cache.retire_plans_at_end(second, SimpleNamespace(_uid=7))
    assert dropped == []                                       # not before the request ends
    ending.close()
    assert len(dropped) == 1
    pred = dropped[0]
    assert pred(("kv_decode_paged", 2, 1, 7, 3)) and pred(("kv_decode_paged", 4, 1, 7, 9, 2))     # any generation of ITS cache
    assert not pred(("kv_decode_paged", 2, 1, 8, 3))                                              # another cache's stay
    assert not pred(("other", 2, 1, 7, 3)) and not pred("kv")
    run.close()


def test_every_cleanup_of_a_request_runs_and_the_first_failure_is_raised():
    """Injection: `_end` stops at the first raising cleanup (the others never run)."""
    shared = SharedState([], name="executor")
    scope = shared.scope("mine")
    order = []

    def boom():
        order.append("boom")
        raise ValueError("first failure")
    scope.at_end(lambda: order.append("a"))
    scope.at_end(boom)
    scope.at_end(lambda: order.append("c"))
    run = scope.run(_units())
    next(run)
    with pytest.raises(ValueError, match="first failure"):
        run.close()
    assert order == ["c", "boom", "a"]                         # last made first, all of them
    assert scope not in shared._live


def test_the_units_of_a_flow_run_inside_its_context_and_leave_it_before_each_yield():
    """Injection: `in_context` runs the steps without the context (a unit outside, for example, Torch inference mode)."""
    events = []

    @contextmanager
    def context():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def steps():
        events.append("unit1")
        yield 1
        events.append("unit2")
        yield 2
        events.append("end")
        return "done"
    run = in_context(steps(), context)
    next(run)
    assert events == ["enter", "unit1", "exit"]                # left before the yield: another request runs there
    next(run)
    assert events[3:] == ["enter", "unit2", "exit"]
    with pytest.raises(StopIteration) as done:
        next(run)
    assert events[6:] == ["enter", "end", "exit"] and done.value.value == "done"
