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
    return SimpleNamespace(executors={"lm": SimpleNamespace(release_invariant_state=lambda: counter.append(1))}, _disarm_user_lora=lambda: None,
                           _container_identity=lambda: "a-container")      # the Triton request's end hands its stimulus back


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


EXECUTOR = SimpleNamespace()


def _handler(scope):
    from neurobrix.triton.flow import autoregressive as ar
    h = object.__new__(ar.TritonAutoregressiveHandler)
    memory = SimpleNamespace(activation_bytes=300_000, kv_bytes=100_000, overhead_bytes=50_000)     # headroom 250_000
    h.ctx = SimpleNamespace(scope=scope, executors={"lm": EXECUTOR},
                            plan=SimpleNamespace(kv_cache_plan=SimpleNamespace(memory_bytes=1 << 20, max_cache_len=128),
                                                 component_memory={"lm": memory}),
                            variable_resolver=SimpleNamespace(resolved={}), pkg=SimpleNamespace(defaults={}, topology={}), kv_tier=None)
    return h


def _patch_cache(monkeypatch):
    from neurobrix.triton.flow import autoregressive as ar
    made = []

    def make(kv_params, plan, hardware=None):
        cache = SimpleNamespace(holder=None, cleared=0, decode_budget=0, window_ceiling=0, uid=len(made) + 1, release=lambda: 0,
                                held_bytes=lambda: 0, clear=lambda: None, tier_length=lambda: 0)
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
    executor = EXECUTOR
    lm = {"max_position_embeddings": 128}
    shared, first, run = _live_pair()
    alone_h = _handler(None)
    cache_a = alone_h._get_or_create_kv_cache(executor, lm, "none", None)
    assert alone_h._get_or_create_kv_cache(executor, lm, "none", None) is cache_a      # a lone request reuses the memo
    assert len(made) == 1
    second = shared.scope("second")
    ending = second.run(_units())          # kept: a temporary generator is finalised at once and would end `second`
    next(ending)
    try:
        beside_h = _handler(second)
        cache_b = beside_h._get_or_create_kv_cache(executor, lm, "none", None)
        assert cache_b is not cache_a and len(made) == 2
        assert next(iter(executor.__dict__["_kv_cache_memo"].values())) is cache_a      # the memo is still the first's
        assert executor.__dict__["_private_kv_caches"] == [cache_b]
    finally:
        ending.close()
        run.close()
    assert executor.__dict__["_private_kv_caches"] == []             # the private cache left with its request


def _free(monkeypatch, nbytes):
    import nbxtensor.memory as nm
    monkeypatch.setattr(nm, "device_free_bytes", lambda device_idx=None: nbytes)


def test_a_second_cache_is_admitted_against_the_price_of_both_requests(monkeypatch):
    """The newcomer's cache at full price, its activations, and what each live cache may still grow into must be free.
    Injection: `admit` compares the price alone with the free bytes (the live request's growth is handed to the newcomer)."""
    from neurobrix.triton.flow import private_cache
    plan = SimpleNamespace(memory_bytes=100)
    half = SimpleNamespace(held_bytes=lambda: 40)              # a live cache holding 40 of its 100: 60 still to take
    _free(monkeypatch, 100 + 25 + 60 - 1)
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*1 live cache\(s\) may still take"):
        private_cache.admit(plan, [half], 25)
    _free(monkeypatch, 100 + 25 + 60)
    private_cache.admit(plan, [half], 25)                      # fits exactly: admitted
    _free(monkeypatch, 100 + 25)
    private_cache.admit(plan, [SimpleNamespace(held_bytes=lambda: 100)], 25)       # a live cache at full price needs no more
    with pytest.raises(RuntimeError, match="the plan prices none"):
        private_cache.admit(SimpleNamespace(memory_bytes=0), [], 0)
    with pytest.raises(RuntimeError, match="the plan prices none"):
        private_cache.admit(None, [], 0)


def test_the_headroom_is_the_language_models_activations_and_overhead_beside_its_cache():
    """Injection: the cache's own bytes counted again as headroom (`kv_bytes` not taken off)."""
    from neurobrix.triton.flow import private_cache
    lm = object()
    plan = SimpleNamespace(component_memory={"lm": SimpleNamespace(activation_bytes=300, kv_bytes=100, overhead_bytes=50)})
    assert private_cache.lm_headroom(plan, lm, {"other": object(), "lm": lm}) == 250
    with pytest.raises(RuntimeError, match="no memory figures for the component 'None'"):
        private_cache.lm_headroom(plan, lm, {"other": object()})


def test_the_flow_refuses_a_second_cache_before_it_allocates_it(monkeypatch):
    made = _patch_cache(monkeypatch)
    _free(monkeypatch, 1 << 10)                                # the plan prices 1 MB
    shared, first, run = _live_pair()
    second = shared.scope("second")
    ending = second.run(_units())
    next(ending)
    try:
        h = _handler(second)
        with pytest.raises(RuntimeError, match="ZERO FALLBACK.*KV cache of its own"):
            h._get_or_create_kv_cache(EXECUTOR, {"max_position_embeddings": 128}, "none", None)
        assert made == []
    finally:
        ending.close()
        run.close()


def _second_request_asks(monkeypatch, free):
    """The flow's own admission for a second request, beside a lone first one whose cache holds nothing yet. The plan
    prices 1 MB, the language model's headroom is 250_000, the live cache may still take its 1 MB."""
    made = _patch_cache(monkeypatch)
    _free(monkeypatch, free)
    EXECUTOR.__dict__.pop("_kv_cache_memo", None)
    EXECUTOR.__dict__.pop("_private_kv_caches", None)
    shared, first, run = _live_pair()
    lm = {"max_position_embeddings": 128}
    _handler(None)._get_or_create_kv_cache(EXECUTOR, lm, "none", None)       # the first request's memoised cache
    second = shared.scope("second")
    ending = second.run(_units())
    next(ending)
    try:
        _handler(second)._get_or_create_kv_cache(EXECUTOR, lm, "none", None)
        return len(made)
    finally:
        ending.close()
        run.close()


def test_the_flow_counts_the_live_caches_growth_when_it_admits_a_second_request(monkeypatch):
    """Free = the newcomer's price + headroom: enough alone, not with the live cache's growth. Injection: the flow hands
    `admit` an empty list of live caches (`live_caches(executor, memo)` replaced by `[]`)."""
    with pytest.raises(RuntimeError, match=r"1 live cache\(s\) may still take"):
        _second_request_asks(monkeypatch, (1 << 20) + 250_000)
    assert _second_request_asks(monkeypatch, 2 * (1 << 20) + 250_000) == 2          # with the growth free too: admitted


def test_the_flow_counts_the_language_models_headroom_when_it_admits_a_second_request(monkeypatch):
    """Free = price + the live cache's growth, no headroom. Injection: `lm_headroom(...)` replaced by 0."""
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*MB of activations"):
        _second_request_asks(monkeypatch, 2 * (1 << 20))
    assert _second_request_asks(monkeypatch, 2 * (1 << 20) + 250_000) == 2


def test_the_flow_refuses_a_long_prompt_on_a_private_cache_before_its_prefill(monkeypatch):
    """The flow's own path: the private cache is built beside a live request, then the prompt's length is checked against
    the plan's price. The plan prices 64 positions; the stand-in cache reserves the prompt plus a decode budget of 16.
    Injection M10b: `self._private_kv = kv_cache` removed (the check never finds a private cache)."""
    made = _patch_cache(monkeypatch)
    _free(monkeypatch, 64 << 20)
    EXECUTOR.__dict__.pop("_kv_cache_memo", None)
    EXECUTOR.__dict__.pop("_private_kv_caches", None)
    shared, first, run = _live_pair()
    lm = {"max_position_embeddings": 128}
    _handler(None)._get_or_create_kv_cache(EXECUTOR, lm, "none", None)
    second = shared.scope("second")
    ending = second.run(_units())
    next(ending)
    try:
        h = _handler(second)
        h.ctx.plan.kv_cache_plan.max_cache_len = 64
        h._private_kv = None
        h._refuse_oversized_reservation(10_000)                      # no private cache: nothing to check
        h._get_or_create_kv_cache(EXECUTOR, lm, "none", None)
        made[-1].capacity_for = lambda prompt_end: max(64, prompt_end + 16)
        h._refuse_oversized_reservation(48)                          # 64 positions: the price
        with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*reserves 116 KV positions.*plan priced 64"):
            h._refuse_oversized_reservation(100)
    finally:
        ending.close()
        run.close()


@pytest.mark.parametrize("path", ["src/neurobrix/triton/flow/autoregressive.py"])
def test_the_flow_checks_the_reservation_once_the_prompt_is_known_and_before_it_prefills(path):
    """The check is a bare statement of `execute_steps` itself (never under an `if`, never in a boolean), fed the length of
    the very ids the generator was given, after them and before the first yield; and the request's cache slot is cleared
    before its session is created. Injections: the call skipped (M10), `0 and call` (M13), the call with 0 (M14), the call
    under `if False` (M15), the reset removed (M16)."""
    import ast
    from pathlib import Path
    tree = ast.parse((Path(__file__).resolve().parents[3] / path).read_text())
    fn = next(f for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for f in c.body
              if isinstance(f, ast.FunctionDef) and f.name == "execute_steps")

    def method(stmt):
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        return call.func.attr if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) else None
    body = fn.body
    given = next(s for s in body if method(s) == "set_prompt_ids")
    ids = given.value.args[0]
    assert isinstance(ids, ast.Name), ast.dump(ids)
    checks = [s for s in body if method(s) == "_refuse_oversized_reservation"]
    assert len(checks) == 1, "the check is not one bare statement of execute_steps"
    arg = checks[0].value.args
    assert len(arg) == 1 and isinstance(arg[0], ast.Call) and getattr(arg[0].func, "id", "") == "len" \
        and [ast.dump(a) for a in arg[0].args] == [ast.dump(ids)], "the check is not given the length of the prompt ids"
    assert given.lineno < checks[0].lineno
    first_yield = min((n.lineno for n in ast.walk(fn) if isinstance(n, (ast.Yield, ast.YieldFrom))), default=10 ** 9)
    assert checks[0].lineno < first_yield
    reset = next((s for s in body if isinstance(s, ast.Assign) and ast.dump(s.targets[0]).endswith("attr='_private_kv', ctx=Store())")
                  and isinstance(s.value, ast.Constant) and s.value.value is None), None)
    create = next(s for s in body if isinstance(s, ast.Assign) and any(
        isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_create_session" for n in ast.walk(s)))
    assert reset is not None and reset.lineno < create.lineno, "the request's private cache slot is not cleared before its session"


def test_a_reservation_beyond_what_the_plan_priced_is_refused_by_name_before_the_prefill_allocates():
    """The plan priced 1024 positions; a 2048-token prompt with a decode budget of 16 under a 4096 window reserves 2064.
    Injection: `refuse_beyond_price` returns without comparing (the request passes admission and OOMs at its prefill)."""
    from neurobrix.triton.flow import private_cache
    plan = SimpleNamespace(max_cache_len=1024, memory_bytes=1 << 20)

    def capacity_for(prompt_end, budget=16, window=4096):
        return max(1024, min(prompt_end + budget, window))
    cache = SimpleNamespace(capacity_for=capacity_for)
    private_cache.refuse_beyond_price(plan, cache, 100)             # 116 positions: within the price
    private_cache.refuse_beyond_price(plan, cache, 1008)            # 1024: exactly the price
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*reserves 2064 KV positions.*plan priced 1024"):
        private_cache.refuse_beyond_price(plan, cache, 2048)


def test_a_live_private_cache_is_counted_for_the_next_request_and_leaves_the_count_with_its_request(monkeypatch):
    """The second request's cache still to grow weighs on a third. Injection: the private cache not registered."""
    from neurobrix.triton import replay
    from neurobrix.triton.flow import private_cache
    monkeypatch.setattr(replay, "drop_plans_by_contribution", lambda pred: 0)
    executor = SimpleNamespace()
    shared, first, run = _live_pair()
    second = shared.scope("second")
    ending = second.run(_units())
    next(ending)
    released = []
    cache = SimpleNamespace(uid=7, release=lambda: released.append(1) or 0)
    private_cache.keep_until_end(second, executor, cache)
    assert private_cache.live_caches(executor, {"k": "memo"}) == ["memo", cache]
    ending.close()
    assert private_cache.live_caches(executor, {}) == []
    run.close()


def test_the_replay_plans_of_a_private_cache_are_dropped_when_its_request_ends(monkeypatch):
    """Injection: `keep_until_end` registers no cleanup (the plans, graphs and slabs of every interleaved request stay)."""
    from neurobrix.triton import replay
    from neurobrix.triton.flow import private_cache
    dropped = []
    monkeypatch.setattr(replay, "drop_plans_by_contribution", lambda pred: dropped.append(pred) or 0)
    shared, first, run = _live_pair()
    second = shared.scope("second")
    ending = second.run(_units())
    next(ending)
    private_cache.keep_until_end(second, SimpleNamespace(), SimpleNamespace(uid=7, release=lambda: 0))
    assert dropped == []                                       # not before the request ends
    ending.close()
    assert len(dropped) == 1
    pred = dropped[0]
    assert pred(("kv_decode_paged", 2, 1, 7, 3)) and pred(("kv_decode_paged", 4, 1, 7, 9, 2))     # any generation of ITS cache
    assert not pred(("kv_decode_paged", 2, 1, 8, 3))                                              # another cache's stay
    assert not pred(("other", 2, 1, 7, 3)) and not pred("kv")


def test_one_reading_of_the_replay_key_serves_the_growth_and_the_end_of_a_request():
    """`retire_replay_plans` (a pool growth: one generation) and the end-of-request drop read the key through the same
    predicate. Injection: a generation given and ignored."""
    from neurobrix.triton.flow.private_cache import retire_predicate
    growth = retire_predicate(7, 3)
    assert growth(("kv_decode_paged", 2, 1, 7, 3)) and not growth(("kv_decode_paged", 2, 1, 7, 4))
    assert retire_predicate(7)(("kv_decode_paged", 2, 1, 7, 4))


def test_every_cleanup_of_a_request_runs_and_the_first_failure_is_raised():
    """Injection: `_end` stops at the first raising cleanup (the others never run)."""
    shared = SharedState([], name="executor")
    scope = shared.scope("mine")
    order = []

    def boom():
        order.append("boom")
        raise ValueError("first failure")
    scope.ends.append(lambda: order.append("a"))
    scope.ends.append(boom)
    scope.ends.append(lambda: order.append("c"))
    run = scope.run(_units())
    next(run)
    with pytest.raises(ValueError, match="first failure"):
        run.close()
    assert order == ["c", "boom", "a"]                         # last made first, all of them
    assert scope not in shared._live


def test_an_interrupt_in_one_cleanup_does_not_stop_the_earlier_ones():
    """A KeyboardInterrupt is a BaseException. Injection: `_end` catches `Exception` only (the cleanups made before the
    interrupted one never run, a private cache stays registered)."""
    shared = SharedState([], name="executor")
    scope = shared.scope("mine")
    order = []

    def interrupted():
        order.append("interrupted")
        raise KeyboardInterrupt
    scope.ends.append(lambda: order.append("a"))
    scope.ends.append(interrupted)
    run = scope.run(_units())
    next(run)
    with pytest.raises(KeyboardInterrupt):
        run.close()
    assert order == ["interrupted", "a"]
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
