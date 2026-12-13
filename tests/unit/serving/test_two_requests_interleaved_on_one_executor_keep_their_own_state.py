"""Two requests whose units interleave on one executor each keep their own state; a request that cannot share it is refused by name.

`core/serving/request_scope` holds, per request, what a request sets up on a shared object (the executor's resolver, the
interceptors its graph executors call) and swaps it only when the request that runs is not the one that ran last.

What this test does if the code is wrong:
1. a unit reads the state the other request left (the swap on an owner change removed): red;
2. a request that runs alone reads or writes a slot (the swap is not lazy): red;
3. a request that raises mid-flight leaves its state to the other, keeps the object alive, or skips its own cleanup: red;
4. a request that demands to run alone is joined (or joins one that did): red; the refusal does not name why: red;
5. a served session, a sampling request, speculation, a recurrent state or a non-paged cache shares the executor: red;
6. an executor's units are not wired through the scope on either branch (`scope=` in the context, `in_context`): red.
No device, no model: stand-in requests record what they read. Run: python -m pytest tests/unit/serving/test_two_requests_interleaved_on_one_executor_keep_their_own_state.py
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import importlib.util

import pytest

from neurobrix.core.flow.autoregressive import claim_the_executor
from neurobrix.core.serving import FAILED, DONE, Phase, TokenBudgetScheduler, per_step
from neurobrix.core.serving.request_scope import SharedState, executor_slots

ROOT = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


class Graph:
    """A graph executor's interceptor registry, as `core/runtime/held_interceptors` reads and installs it."""
    def __init__(self):
        self._op_interceptors, self.writes = {}, 0

    @property
    def ops(self):
        return self._op_interceptors

    def register_op_interceptors(self, ops):
        self.writes += 1
        self._op_interceptors.update(ops)


class Executor:
    def __init__(self):
        self.variable_resolver = None
        self.executors = {"lm": Graph()}
        self.shared = SharedState(executor_slots(self, ("variable_resolver",)))


def request(ex, name, units, log, fail_at=None):
    """The steps of a request: the first unit sets its state up, every unit checks it reads its own."""
    def steps():
        try:
            ex.variable_resolver = f"resolver-{name}"
            ex.executors["lm"].ops["sdpa"] = f"kv-{name}"
            for i in range(units):
                log.append((name, i, ex.variable_resolver, ex.executors["lm"].ops["sdpa"]))
                if fail_at == i:
                    raise ValueError(f"{name} fails")
                yield i
            return name
        finally:
            log.append((name, "closed", ex.variable_resolver))
    return steps()


def job(ex, scheduler, name, units, log, fail_at=None):
    scope = ex.shared.scope(name)
    scheduler.submit(name, [Phase("decode", lambda carry: scope.run(request(ex, name, units, log, fail_at)), 1, per_step(1))])
    return scope


def own_state_everywhere(log):
    return all(r[2] == f"resolver-{r[0]}" and (len(r) < 4 or r[3] == f"kv-{r[0]}") for r in log)


def test_two_interleaved_requests_each_read_their_own_state():
    ex, log = Executor(), []
    s = TokenBudgetScheduler(token_budget=8)
    job(ex, s, "a", 4, log)
    job(ex, s, "b", 4, log)
    s.run()
    assert [r[0] for r in log if r[1] != "closed"][:4] == ["a", "b", "a", "b"], "the units did not interleave"
    assert own_state_everywhere(log), log
    assert s.jobs["a"].result == "a" and s.jobs["b"].result == "b"
    assert ex.shared._live == []


def test_the_test_sees_the_state_leak_when_the_swap_is_removed(monkeypatch):
    monkeypatch.setattr(SharedState, "acquire", lambda self, scope: None)
    ex, log = Executor(), []
    s = TokenBudgetScheduler(token_budget=8)
    job(ex, s, "a", 3, log)
    job(ex, s, "b", 3, log)
    s.run()
    assert not own_state_everywhere(log)


def test_a_request_that_runs_alone_swaps_nothing():
    ex, log = Executor(), []
    s = TokenBudgetScheduler(token_budget=8)
    job(ex, s, "a", 5, log)
    s.run()
    assert ex.executors["lm"].writes == 0 and own_state_everywhere(log)


def test_a_request_that_raises_leaves_the_other_its_own_state_and_closes_itself():
    ex, log = Executor(), []
    s = TokenBudgetScheduler(token_budget=8)
    job(ex, s, "a", 4, log, fail_at=1)
    job(ex, s, "b", 4, log)
    s.run()
    assert s.jobs["a"].state == FAILED and isinstance(s.jobs["a"].error, ValueError)
    assert s.jobs["b"].state == DONE and s.jobs["b"].result == "b"
    assert own_state_everywhere([r for r in log if r[1] != "closed"])
    assert ("a", "closed", "resolver-a") in log, "the failed request's cleanup ran without its own state"
    assert ex.shared._live == []


def test_a_cancelled_request_runs_its_cleanup_under_its_own_state_and_leaves():
    ex, log = Executor(), []
    s = TokenBudgetScheduler(token_budget=8)
    job(ex, s, "a", 6, log)
    job(ex, s, "b", 6, log)
    s.tick()
    s.cancel("a")
    s.run()
    assert ("a", "closed", "resolver-a") in log and s.jobs["b"].result == "b"
    assert ex.shared._live == []


def test_a_request_that_demands_to_be_alone_is_not_joined_and_does_not_join():
    ex = Executor()
    first = ex.shared.scope("served turn")
    steps = first.run(iter_steps(first, "needs the executor's one cache wrapper"))
    next(steps)
    second = ex.shared.scope("chat")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*served turn.*one cache wrapper"):
        next(second.run(iter_steps(second, None)))
    steps.close()
    next(ex.shared.scope("chat").run(iter_steps(None, None)))     # after it, the object is free again

    ex2 = Executor()
    running = ex2.shared.scope("chat")
    gen = running.run(iter_steps(running, None))
    next(gen)
    sampler = ex2.shared.scope("sampler")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*'sampler' needs the executor to itself \\(sampling\\).*'chat'"):
        next(sampler.run(iter_steps(sampler, "sampling")))
    gen.close()


def iter_steps(scope, reason):
    def steps():
        if reason is not None:
            scope.demand_alone(reason)
        yield 1
        yield 2
    return steps()


def ctx(**kw):
    base = dict(kv_session=None, speculative="none", scope=None, persistent_mode=True)
    base.update(kw)
    return SimpleNamespace(**base)


def session(recurrent=None, paged=True):
    return SimpleNamespace(recurrent_state=recurrent, kv_wrapper=SimpleNamespace(cache=SimpleNamespace(paged=paged)))


@pytest.mark.parametrize("make, why", [
    (lambda: (ctx(kv_session=object()), session(), SimpleNamespace(temperature=0.0)), "serving session"),
    (lambda: (ctx(speculative="ngram"), session(), SimpleNamespace(temperature=0.0)), "speculative decoding"),
    (lambda: (ctx(), session(), SimpleNamespace(temperature=0.7)), "sampling request"),
    (lambda: (ctx(), session(recurrent=object()), SimpleNamespace(temperature=0.0)), "recurrent state"),
    (lambda: (ctx(), session(paged=False), SimpleNamespace(temperature=0.0)), "not paged"),
    (lambda: (ctx(persistent_mode=False), session(), SimpleNamespace(temperature=0.0)), "non-persistent executor unloads"),
])
def test_a_request_the_executor_cannot_share_is_refused_by_name_while_another_runs(make, why):
    ex = Executor()
    other = ex.shared.scope("other")
    other_steps = other.run(iter_steps(other, None))
    next(other_steps)
    mine = ex.shared.scope("mine")
    next(mine.run(iter_steps(None, None)))      # admitted while `other` is alive: nothing demanded yet
    c, sess, gen = make()
    c.scope = mine
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{why}|ZERO FALLBACK.*{why}"):
        claim_the_executor(c, sess, gen)
    other_steps.close()


def test_a_greedy_request_with_a_paged_cache_shares_the_executor():
    ex = Executor()
    other = ex.shared.scope("other")
    other_steps = other.run(iter_steps(other, None))
    next(other_steps)
    mine = ex.shared.scope("mine")
    next(mine.run(iter_steps(None, None)))
    c = ctx(scope=mine)
    claim_the_executor(c, session(), SimpleNamespace(temperature=0.0))
    other_steps.close()


@pytest.mark.parametrize("path", ["pytorch/core/runtime/executor.py", "triton/core/runtime/executor.py"])
def test_an_executors_units_run_through_its_scope_on_both_branches(path):
    tree = ast.parse((ROOT / path).read_text())
    fns = {f.name: f for c in tree.body if isinstance(c, ast.ClassDef) for f in c.body if isinstance(f, ast.FunctionDef)}
    assert {"execute", "execute_steps", "_request_units", "_request_state", "_flow_context", "_end_of_request"} <= set(fns)
    units = fns["_request_units"]
    assert any(isinstance(n, ast.YieldFrom) for n in ast.walk(units)), "the request's units are not yielded"
    assert any(isinstance(n, ast.keyword) and n.arg == "scope" for n in ast.walk(fns["_flow_context"])), "the flow context has no scope"
    assert any(isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "run"
               for n in ast.walk(fns["execute_steps"])), "execute_steps does not run the units through the scope"
    assert any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "drain" for n in ast.walk(fns["execute"]))


def _chunk_loop(path, cls_fn):
    tree = ast.parse((ROOT / path).read_text())
    fn = next(f for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for f in c.body
              if isinstance(f, ast.FunctionDef) and f.name == cls_fn)
    return next(n for n in ast.walk(fn) if isinstance(n, ast.While))


@pytest.mark.parametrize("path, fn", [("pytorch/core/flow/autoregressive.py", "prefill_chunk_steps"),
                                      ("triton/session.py", "prefill_chunk_steps")])
def test_the_last_chunk_s_rows_are_read_before_the_unit_yields_on_both_branches(path, fn):
    """The executor keeps only its LAST run: a request that reads its last chunk's hidden states after the yield reads
    whatever another request ran in between (a 1-row decode, in the measured failure)."""
    loop = _chunk_loop(path, fn)
    body = loop.body
    reads = [i for i, st in enumerate(body) if any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_last_chunk_rows"
                                                    for n in ast.walk(st))]
    yields = [i for i, st in enumerate(body) if any(isinstance(n, ast.Yield) for n in ast.walk(st))]
    assert reads and yields and reads[0] < yields[0], "the last chunk's rows are not read inside its own unit"


def test_a_prefill_whose_last_chunk_is_followed_by_another_request_s_run_still_returns_its_own_rows():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed: this check drives the compiled branch's tensors")
    import torch
    from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession
    last_run = []
    s = GraphLMSession.__new__(GraphLMSession)
    cache = SimpleNamespace(page_tokens=4, host_spill=None, card_pages=0, spilled=0, truncate=lambda n: None)
    s.kv_wrapper = SimpleNamespace(cache=cache, set_decode_mode=lambda actual_seq_len: None)
    s.executor = SimpleNamespace(enable_hidden_states_capture=lambda: None,
                                 get_hidden_states=lambda **k: torch.zeros(1, last_run[-1], 3))
    s.hidden_dim, s.uses_embeds, s.uses_absolute_position, s.graph_inputs = 3, False, False, {"input_ids"}
    s._reset_sequence_state = lambda: None
    s._graph_device = lambda: "cpu"
    s._add_visual_stubs = lambda run_inputs: None
    s._run_prefill_chunk = lambda run_inputs, start_pos, real: last_run.append(int(run_inputs["input_ids"].shape[1]))
    steps = s.prefill_chunk_steps(list(range(13)), 1, 0, 8)
    next(steps)                       # the first chunk
    next(steps)                       # the last chunk (5 real rows, padded to 8)
    last_run.append(1)                # another request's decode step runs between the units
    with pytest.raises(StopIteration) as done:
        next(steps)
    assert tuple(done.value.value.shape) == (1, 5, 3)


def test_a_request_whose_cleanup_raises_still_leaves_the_executor():
    """`steps.close()` raising at the end of a request is seen, and the request no longer counts as alive: a later
    request is admitted, even one that demanded the executor to itself."""
    ex = Executor()

    def steps():
        try:
            yield 1
            yield 2
        finally:
            raise ValueError("cleanup failed")

    mine = ex.shared.scope("mine")
    run = mine.run(steps())
    next(run)
    mine.demand_alone("test")
    with pytest.raises(ValueError, match="cleanup failed"):
        run.close()
    assert ex.shared.others_live(ex.shared.scope("next")) == []
    next(ex.shared.scope("next").run(iter_steps(None, None)))       # admitted: nothing alive demands the executor


def test_a_decoder_cache_claims_the_executor_for_the_uid_hooks_it_registers():
    from neurobrix.core.flow.decoder_cache import claim_for_uid_hooks
    ex = Executor()
    other = ex.shared.scope("other")
    other_steps = other.run(iter_steps(other, None))
    next(other_steps)
    mine = ex.shared.scope("mine")
    next(mine.run(iter_steps(None, None)))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*decoder cache hooks the executor's ops by uid"):
        claim_for_uid_hooks(SimpleNamespace(scope=mine))
    claim_for_uid_hooks(SimpleNamespace(scope=None))                # no scope: nothing to share, nothing to refuse
    other_steps.close()


@pytest.mark.parametrize("path", ["src/neurobrix/core/flow/decoder_cache.py", "src/neurobrix/triton/flow/decoder_cache.py"])
def test_both_branches_claim_before_they_register_the_uid_hooks(path):
    """AST guard: in each branch's `open_decoder_cache` the claim precedes `register_op_uid_interceptors`."""
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "open_decoder_cache")
    calls = sorted((c.lineno, c.func.id if isinstance(c.func, ast.Name) else c.func.attr)
                   for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, (ast.Name, ast.Attribute)))
    names = [n for _, n in calls]
    claim = next(i for i, n in enumerate(names) if n in ("claim_for_uid_hooks", "_claim_for_uid_hooks"))
    assert claim < names.index("register_op_uid_interceptors")
