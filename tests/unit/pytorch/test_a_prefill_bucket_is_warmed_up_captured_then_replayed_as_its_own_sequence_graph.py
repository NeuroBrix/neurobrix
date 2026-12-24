"""A served request's prefill run of the compiled sequence is replayed per bucket as its own device sequence graph, with
the normal path's bytes (pytorch/core/runtime/graph/sequence_graph.SequenceGraph, phase PREFILL), and Prism prices the
prefill key it keeps beside the decode step's (pytorch/prism/sequence_graph_reserve.captured_reserve). A one-shot run,
in one pass or in chunks, never captures a prefill and Prism prices none for it.

No card is needed: the backend handed to the graph records every aten call of a capture and replays it on the tensors it
recorded (tests/unit/runtime/test_a_decode_step_replays_as_one_sequence_graph.py), what a device graph does with its
static addresses. The toy prefill: y = ((x @ w1) * k).view(rows, 4) + x) @ w2, the multiply an intercepted op whose
factor grows at every call, as the KV cache the prefill's attention writes grows: it runs eagerly between two segments.

What these tests would do if the code were wrong:
  * a prefill replayed at its second run, or never captured: red at the (captures, replays) ladder;
  * a key blind to a bound symbol, or to the rows: another bucket replays the first one's graph - red;
  * more keys kept than Prism prices, or the most recent released first: red at the kept keys;
  * a decode step's capture releasing the prefill's (one table for both phases): red;
  * a replay that reads a stale input or hands out graph memory: red at the bytes and the held output;
  * a decline skipped (switch, no backend, callback, calibration, invariant partition, deferred inputs, several
    devices, a per-op diagnostic, shapes that never repeat): the run is captured - red; said more than once - red;
  * the flow not marking its prefill run, or leaving the mark on: red at the wiring;
  * the kept prefill key left out of the reserve Prism prices beside the decode step's: red;
  * a one-shot run's prefill captured, or priced (its reserve not the decode step's alone): red; a served request's
    prefill never captured or never priced: red;
  * the end of a served request releasing the captured keys, or a replay over a weight that moved: red at the ladder
    across requests;
  * a held executor dropping its weight map at a request's end, or a one-shot one keeping it: red;
  * the daemon's unload of a held executor keeping a captured step, an arena weight or the weight map: red.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.dtype import calibration  # noqa: E402
from neurobrix.core.runtime.symbols import SymbolResolver  # noqa: E402
from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import compiled_sequence as cs  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import decode_steps  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import sequence_graph as cg  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402
from tests.unit.runtime.test_a_decode_step_replays_as_one_sequence_graph import (  # noqa: E402
    _dag, _Growing, _RecordingBackend)


def _sequence(w1, w2, backend=None, captured_phases=None, **backend_of):
    dag = _dag()
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.captured_phases = captured_phases
    seq.register_op_uid_interceptor("aten::mul::1", _Growing())
    seq.compile()
    seq.bind_weights({"param::w1": w1, "param::w2": w2})
    if backend is not None or backend_of:
        of = backend_of.get("backend_of") or (lambda _d: (backend, ""))
        seq._prefill_sequence_graph = cg.SequenceGraph(seq, cg.PREFILL, backend_of=of)
        seq._sequence_graph = cg.SequenceGraph(seq, cg.DECODE, backend_of=of)
    return seq, SymbolResolver(dag["symbolic_context"])


def _run(seq, resolver, x, prefill=True, decode=False, served=True, **kw):
    """One run of `seq` on `x`: a served request's prefill run by default."""
    resolver.bind_from_inputs({"x": x})
    seq.bind_symbols(resolver)
    seq.bind_inputs({"input::x": x})
    seq.run(prefill_step=prefill, decode_step=decode, served=served, **kw)
    return seq.gather_outputs(["t::y"])["t::y"]


@pytest.fixture
def weights():
    g = torch.Generator().manual_seed(0)
    return torch.randn(4, 4, generator=g), torch.randn(4, 4, generator=g)


def _prompts(rows_list, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(rows, 4, generator=g) for rows in rows_list]


def _rows_kept(graph):
    return [key[1][0][0][0] for key in graph._steps]       # the key's first input's shape: (rows, 4)


@pytest.fixture(autouse=True)
def _switch_unset(monkeypatch):
    monkeypatch.delenv(cg.DISABLE_SWITCH, raising=False)


# ---------------------------------------------------------------------------
# 1. the ladder: warm-up, capture, replay
# ---------------------------------------------------------------------------

def test_a_prefill_key_runs_normally_first_is_captured_second_and_replays_from_its_third_run(weights):
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    ref, rr = _sequence(*weights)
    ladder = []
    for i, x in enumerate(_prompts([3] * 6)):
        assert torch.equal(_run(seq, r, x), _run(ref, rr, x, prefill=False)), i
        graph = seq._prefill_sequence_graph
        ladder.append((graph.captures, graph.replays, backend.warmups, backend.captured))
    # run 1 normal (nothing reaches the backend), run 2 two segments warmed up and captured, runs 3+ replayed
    assert ladder == [(0, 0, 0, 0), (1, 0, 2, 2), (1, 1, 2, 2), (1, 2, 2, 2), (1, 3, 2, 2), (1, 4, 2, 2)]
    assert seq._sequence_graph.captures == 0             # the decode steps' graph saw none of it


def test_a_prefill_the_plan_gave_up_is_never_captured(weights):
    """The plan held its decoder whole without this capture (`ComponentAllocation.captured_phases`): its memory is not there."""
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend, captured_phases=(cg.DECODE,))
    ref, rr = _sequence(*weights)
    for x in _prompts([3] * 4):
        assert torch.equal(_run(seq, r, x), _run(ref, rr, x, prefill=False))
    graph = seq._prefill_sequence_graph
    assert (graph.captures, backend.warmups) == (0, 0) and "the plan" in graph._off
    assert not seq._sequence_graph._off, "the step it kept is captured as before"


# ---------------------------------------------------------------------------
# 2. one key per bucket; the kept keys bounded, the least recent released first
# ---------------------------------------------------------------------------

def test_another_bucket_never_replays_the_first_bucket_s_capture_and_its_capture_releases_the_kept_one(weights):
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    kept_at_pool = []

    def new_pool():
        kept_at_pool.append(len(seq._prefill_sequence_graph._steps))
        return object()
    backend.new_pool = new_pool
    ref, rr = _sequence(*weights)
    plan = [3, 3, 3, 5, 5, 5, 3]
    for i, x in enumerate(_prompts(plan)):
        assert torch.equal(_run(seq, r, x), _run(ref, rr, x, prefill=False)), i
    graph = seq._prefill_sequence_graph
    assert cg.PREFILL_KEYS_KEPT == 1 and graph.captures == 2 and _rows_kept(graph) == [5]
    assert kept_at_pool == [0, 0]            # no key kept while the next key's pool is made
    assert graph.replays == 2                # runs 3 and 6; run 7 warms 3 rows up again


def test_past_the_priced_count_the_least_recent_key_is_released(weights, monkeypatch):
    monkeypatch.setitem(cg.KEPT, cg.PREFILL, 2)
    seq, r = _sequence(*weights, _RecordingBackend())
    ref, rr = _sequence(*weights)
    plan = [3, 3, 5, 5, 3, 7, 7, 3, 5]
    for i, x in enumerate(_prompts(plan)):
        assert torch.equal(_run(seq, r, x), _run(ref, rr, x, prefill=False)), i
        assert len(seq._prefill_sequence_graph._steps) <= 2, i
    graph = seq._prefill_sequence_graph
    # 3 replayed at run 5 is more recent than 5: 7's capture releases 5; 5 at run 9 warms up again
    assert graph.captures == 3 and graph.replays == 2 and _rows_kept(graph) == [7, 3]


def test_the_key_holds_the_bound_symbols_beside_the_input_shapes(weights, monkeypatch):
    """Two runs with the same input shapes and another binding of a symbol are two buckets: a launch bakes the extents
    its symbols resolved to."""
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    binding = iter(range(100))
    monkeypatch.setattr(decode_steps.DecodeSteps, "binding_key", lambda self: (("s9", next(binding)),))
    for x in _prompts([3] * 4):
        _run(seq, r, x)
    assert seq._prefill_sequence_graph.captures == 0 and backend.warmups == 0


# ---------------------------------------------------------------------------
# 3. the bytes: the normal path's, a held output never overwritten, each phase its own keys
# ---------------------------------------------------------------------------

def test_a_replayed_prefill_gives_the_normal_path_s_bytes_and_a_decode_step_never_releases_it(weights):
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    ref, rr = _sequence(*weights)
    held = []
    prompts, tokens = _prompts([4] * 5, seed=7), _prompts([1] * 5, seed=8)
    for i, (x, t) in enumerate(zip(prompts, tokens)):
        y = _run(seq, r, x)
        want = _run(ref, rr, x, prefill=False)
        assert torch.equal(y, want), i
        held.append((y, want.clone()))
        assert torch.equal(_run(seq, r, t, prefill=False, decode=True), _run(ref, rr, t, prefill=False)), i
    assert all(torch.equal(y, want) for y, want in held)     # no later replay overwrote what a caller holds
    assert (seq._prefill_sequence_graph.captures, seq._prefill_sequence_graph.replays) == (1, 3)
    assert (seq._sequence_graph.captures, seq._sequence_graph.replays) == (1, 3)
    assert _rows_kept(seq._prefill_sequence_graph) == [4] and _rows_kept(seq._sequence_graph) == [1]


def test_releasing_the_weights_and_changing_the_interceptors_reach_the_prefill_graph(weights):
    seq, r = _sequence(*weights, _RecordingBackend())
    for x in _prompts([3] * 3):
        _run(seq, r, x)
    graph = seq._prefill_sequence_graph
    assert graph._steps and graph._part is not None
    seq.update_op_uid_interceptors({"aten::mul::1": _Growing()})
    assert graph._part is None
    seq.drop_slots(weights=True)
    assert not graph._steps


# ---------------------------------------------------------------------------
# 4. every decline named once, the run on the normal path
# ---------------------------------------------------------------------------

class _Census:
    def observe(self, uid, result):
        pass

    def pass_done(self, decode):
        pass


class _Invariant:
    def begin(self, arena):
        return False

    def end(self, arena):
        pass

    def release(self):
        pass


def _declined(case, seq, monkeypatch):
    """The state that declines `case`, set on `seq` once it is made; the run's keyword arguments."""
    if case == "calibration":
        monkeypatch.setattr(calibration, "active_census", lambda name: _Census())
    elif case == "invariant":
        seq._invariant = _Invariant()
    elif case == "several devices":
        seq._is_multi_device = True

        def on_one_card(self, arena, *rest):      # the cross-device loop needs cards: the ops run on the host here
            self._is_multi_device = False
            try:
                self.run_from(arena, 0, *rest)
            finally:
                self._is_multi_device = True
        monkeypatch.setattr(CompiledSequence, "_run_inner_multi_device", on_one_card)
    elif case == "per-op diagnostic":
        monkeypatch.setattr(cs, "_NAN_GUARD", True)
    elif case == "shapes never repeat":
        monkeypatch.setattr(cg, "KEYS_SEEN_MAX", 2)
    return {"pre_op_callback": lambda i, op: None} if case == "callback" else {}


DECLINES = {
    "switch": f"{cg.DISABLE_SWITCH}=1",
    "no backend": "this torch has no sequence-graph backend for cpu devices",
    "callback": "a per-op callback streams its weights",
    "calibration": "a precision calibration observes every op",
    "invariant": "it holds an invariant partition",
    "deferred inputs": "it binds deferred inputs at their readers",
    "several devices": "the sequence runs across devices",
    "per-op diagnostic": "the per-op diagnostic NBX_NAN_GUARD is on",
    "shapes never repeat": "2 prefill runs of 2 different shapes, none repeated",
}


@pytest.mark.parametrize("case", sorted(DECLINES))
def test_each_decline_is_said_once_by_name_and_the_prefill_keeps_the_normal_path(case, weights, monkeypatch, caplog):
    backend = _RecordingBackend()
    if case == "switch":
        monkeypatch.setenv(cg.DISABLE_SWITCH, "1")            # read when the graph is made
    seq, r = (_sequence(*weights, backend_of=lambda _d: (None, DECLINES[case])) if case == "no backend"
              else _sequence(*weights, backend))
    run_kw = _declined(case, seq, monkeypatch)
    ref, rr = _sequence(*weights)
    plan = [1, 2, 3, 4, 5] if case == "shapes never repeat" else [3] * 5
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for i, x in enumerate(_prompts(plan)):
            if case == "deferred inputs":
                seq.defer_inputs({"input::x": lambda x=x: x})
            assert torch.equal(_run(seq, r, x, **run_kw), _run(ref, rr, x, prefill=False)), i
    graph = seq._prefill_sequence_graph
    assert graph.captures == graph.replays == backend.warmups == backend.captured == 0
    said = [m for m in caplog.messages if m.startswith("[PrefillSequenceGraph]")]
    assert said == [f"[PrefillSequenceGraph] toy: prefill runs run eagerly - {DECLINES[case]}"]


def test_an_op_whose_capture_is_refused_is_named_once_and_runs_eagerly_with_the_normal_bytes(weights, caplog):
    backend = _RecordingBackend(refuse={torch.ops.aten.add})
    seq, r = _sequence(*weights, backend)
    ref, rr = _sequence(*weights)
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for i, x in enumerate(_prompts([3] * 5)):
            assert torch.equal(_run(seq, r, x), _run(ref, rr, x, prefill=False)), i
    named = [m for m in caplog.messages if "aten::add::3 (aten::add) runs eagerly - its capture failed" in m]
    assert len(named) == 1 and named[0].startswith("[PrefillSequenceGraph]")


# ---------------------------------------------------------------------------
# the flow marks its prefill run, and only for that run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fails", [False, True])
def test_the_flow_marks_a_prefill_chunk_a_prefill_run_for_the_run_and_unmarks_it_after(fails):
    seen = []

    def run(inputs):
        seen.append((executor.prefill_step, executor.decode_step))
        if fails:
            raise RuntimeError("out of memory")

    executor = SimpleNamespace(decode_step=False, prefill_step=False, run=run)
    session = object.__new__(GraphLMSession)
    session.executor, session.recurrent_state = executor, None
    session.kv_wrapper = SimpleNamespace(begin_chunk=lambda start, real, whole_pages: None)
    if fails:
        with pytest.raises(RuntimeError):
            session._run_prefill_chunk({"input_ids": torch.tensor([[7, 8]])}, 0, 2)
    else:
        session._run_prefill_chunk({"input_ids": torch.tensor([[7, 8]])}, 0, 2)
    assert seen == [(True, False)] and executor.prefill_step is False


# ---------------------------------------------------------------------------
# 5. Prism prices the kept prefill key where it prices the decode step's
# ---------------------------------------------------------------------------

_MB = 1024 * 1024
H, F = 1024, 2816


def _prefill_graph():
    """x [rows, H] -> mm(x, W^T) -> silu -> the output, rows the request's `seq_len`."""
    rows = {"type": "symbol", "id": "s0", "trace": 1}

    def t(shape, dtype="float16", **kw):
        dims = [rows if d == "S" else d for d in shape]
        return {"shape": [1 if d == "S" else d for d in shape], "dtype": dtype,
                "symbolic_shape": {"dims": dims}, **kw}

    def op(kind, inputs, outputs):
        return {"op_type": kind, "input_tensor_ids": inputs, "output_tensor_ids": outputs, "attributes": {"args": []}}
    ops = {"aten.t::0": op("aten::t", ["param::w"], ["wt"]), "aten.mm::0": op("aten::mm", ["input::x", "wt"], ["y"]),
           "aten.silu::0": op("aten::silu", ["y"], ["o"])}
    return {"tensors": {"input::x": t(["S", H], is_input=True), "param::w": t([F, H], is_parameter=True),
                        "wt": t([H, F]), "y": t(["S", F]), "o": t(["S", F])},
            "ops": ops, "execution_order": list(ops), "input_tensor_ids": ["input::x"], "output_tensor_ids": ["o"],
            "symbolic_context": {"symbols": {"s0": {"name": "seq_len", "trace_value": 1}}}}


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("pytorch")
def test_the_kept_prefill_key_is_priced_at_the_request_s_rows_beside_the_decode_step(monkeypatch):
    from neurobrix.pytorch.prism import attention_scratch, solver
    from neurobrix.pytorch.prism import sequence_graph_reserve as cgr
    from neurobrix.pytorch.prism.caching_pool_replay import reserved_bytes
    from neurobrix.pytorch.prism.profiler import ActivationProfiler, InputConfig
    from neurobrix.pytorch.prism.runtime_widths import ExecutedWidths
    from tests.unit.prism._pinned_machine import V100_16GB, profile

    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda device: {
        "compiled_allocator_settings": "expandable_segments:True", cgr.DRIVER_BASE_KEY: 22, cgr.DRIVER_NODE_KEY: 64})
    graph = _prefill_graph()
    widths = ExecutedWidths({tid: 2 for tid in graph["tensors"]})
    request = InputConfig(batch_size=1, seq_len=4096)
    args = (ActivationProfiler(graph), request, True, profile(V100_16GB), "compiled", widths)
    decode, prefill = cgr.decode_reserve(*args), cgr.prefill_reserve(*args)
    kept = cgr.captured_reserve(*args, served=True)
    pool, _, _, _ = cgr.step_events(ActivationProfiler(graph), replace(request, seq_len=1), widths, 4096)
    assert prefill.pool_bytes == reserved_bytes(pool, True) and prefill.pool_bytes > decode.pool_bytes
    assert kept.total_bytes == decode.total_bytes + prefill.total_bytes
    assert kept.note.startswith("captured decode step: ") and "; captured prefill run: " in kept.note
    monkeypatch.setattr(cg, "PREFILL_KEYS_KEPT", 2)           # each kept key is priced
    assert cgr.captured_reserve(*args, served=True).total_bytes == decode.total_bytes + 2 * prefill.total_bytes
    assert cgr.captured_reserve(*args[:2], False, *args[3:], served=True).total_bytes == 0   # not the stateful decoder
    # the planner prices the component's captured runs through this one function
    assert solver.captured_reserve is cgr.captured_reserve


# ---------------------------------------------------------------------------
# 6. one-shot never captures a prefill nor prices one; served does both
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("plan", [[3], [3, 3, 3, 3, 3]], ids=["one pass", "five chunks of one size"])
def test_a_one_shot_run_never_captures_its_prefill_and_says_so_once(plan, weights, caplog):
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    ref, rr = _sequence(*weights)
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for i, x in enumerate(_prompts(plan)):
            assert torch.equal(_run(seq, r, x, served=False), _run(ref, rr, x, prefill=False)), i
    graph = seq._prefill_sequence_graph
    assert graph.captures == graph.replays == backend.warmups == backend.captured == 0 and not graph._seen
    said = [m for m in caplog.messages if m.startswith("[PrefillSequenceGraph]")]
    assert said == [f"[PrefillSequenceGraph] toy: prefill runs run eagerly - {cg.ONE_SHOT}"]


def test_a_served_request_s_prefill_is_captured_where_a_one_shot_run_s_is_not(weights):
    one_shot, r1 = _sequence(*weights, _RecordingBackend())
    served, r2 = _sequence(*weights, _RecordingBackend())
    for x in _prompts([3] * 3):
        _run(one_shot, r1, x, served=False)
        _run(served, r2, x, served=True)
    assert (one_shot._prefill_sequence_graph.captures, one_shot._prefill_sequence_graph.replays) == (0, 0)
    assert (served._prefill_sequence_graph.captures, served._prefill_sequence_graph.replays) == (1, 1)


def test_the_executor_hands_the_sequence_its_served_flag_with_the_prefill_mark():
    """The run's served flag is the executor's warm hold (`GraphExecutor._persistent`, set by the serving daemon's
    `hold_components(True)`), read where the executor hands the run to its compiled sequence."""
    import inspect
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    source = inspect.getsource(GraphExecutor._execute_compiled_graph)
    assert "prefill_step=self.prefill_step, served=self._persistent)" in source


def _served_executor(weights):
    """The toy's compiled graph executor as a serving daemon holds it (`_persistent`: its executor held warm between
    requests), its multiply intercepted by uid as the KV cache's attention is."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    dag = _dag()
    dag.update(format="tensor_dag", version="0.1")
    rows = {"type": "symbol", "symbol_id": "s0", "trace_value": 1}
    declared = dag["tensors"]["input::x"]["shape"]
    dag["tensors"]["input::x"].update(is_input=True, input_name="x", symbolic_shape={"dims": [rows, *declared[1:]]})
    ex = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="compiled")
    ex.load_graph_from_dict(dag)
    ex._weights = {"w1": weights[0], "w2": weights[1]}
    ex._persistent = True
    ex.register_op_uid_interceptors({"aten::mul::1": _Growing()})
    return ex


def _served_request(ex, x, measure=False):
    """One served request on `ex` through the session's own steps: its prefill run marked by the session
    (`GraphLMSession._run_prefill_chunk`), then the session's end (`GraphLMSession.cleanup`, keeping the cache a
    serving session holds). `measure`: a range census observes the component, as on a daemon's first request."""
    outs = []
    run = ex.run
    ex.run = lambda inputs: outs.append(run(inputs)) or outs[-1]
    session = object.__new__(GraphLMSession)
    session.executor, session.recurrent_state = ex, None
    session.kv_wrapper = SimpleNamespace(begin_chunk=lambda start, real, whole_pages: None, end_request=lambda: None)
    if measure:
        assert calibration.enroll(None, "toy", ex._dag)
    try:
        session._run_prefill_chunk({"x": x}, 0, x.shape[0])
    finally:
        if measure:
            calibration.take_enrolled(None)
        del ex.run
    session.cleanup(keep_cache=True)
    return outs[0]["t::y"]


def _recorded_capture(monkeypatch):
    """Every sequence graph the compiled sequence makes captures on a recording backend (`_RecordingBackend`)."""
    backend = _RecordingBackend()
    monkeypatch.setattr(decode_steps, "SequenceGraph",
                        lambda seq, phase: cg.SequenceGraph(seq, phase, backend_of=lambda _d: (backend, "")))


@pytest.mark.parametrize("first_measures", [False, True], ids=["plain", "first_request_calibrates"])
def test_a_served_prefill_key_is_captured_and_replayed_across_requests(weights, first_measures, monkeypatch):
    """Three served requests of one prompt length: warm-up on the first, capture on the second, replay on the third,
    each with the bytes of the same executor's unmarked run. A daemon whose first request runs under a precision
    calibration declines that request only. A weight that moves between requests drops the captured run."""
    _recorded_capture(monkeypatch)
    ex, ref = _served_executor(weights), _served_executor(weights)
    prompts = _prompts([3] * (5 if first_measures else 4))
    ladder = []
    for i, x in enumerate(prompts):
        measure = first_measures and i == 0
        expected_bytes = ref.run({"x": x})["t::y"]          # an unmarked run: the normal path
        ref.cleanup()
        assert torch.equal(_served_request(ex, x, measure), expected_bytes), i
        graph = ex._compiled_seq._prefill_sequence_graph
        ladder.append((graph.captures, graph.replays))
        if len(ladder) == len(prompts) - 1:              # the weights move before the last request
            ex._weights = {"w1": weights[0].clone(), "w2": weights[1]}
    expected = [(0, 0), (1, 0), (1, 1), (1, 1)]
    assert ladder == ([(0, 0)] + expected if first_measures else expected)
    assert ref._compiled_seq.sequence_graphs() == ()


def test_a_served_executor_keeps_its_bound_weight_map_between_requests_and_a_one_shot_one_drops_it(weights,
                                                                                                   monkeypatch):
    """A held executor's arena keeps its weights bound across requests, and with them the weight map it bound them
    from (`graph_weight_map`); an executor that is not held drops both at its request's end."""
    _recorded_capture(monkeypatch)
    ex, one_shot = _served_executor(weights), _served_executor(weights)
    one_shot._persistent = False
    x = _prompts([3])[0]
    _served_request(ex, x)
    held = ex._weight_map_held
    assert held is not None
    ex.cleanup()
    assert ex._weight_map_held is held
    one_shot.run({"x": x})
    assert one_shot._weight_map_held is not None
    one_shot.cleanup()
    assert one_shot._weight_map_held is None


def test_a_held_executor_released_by_the_daemon_frees_its_weights_and_its_sequence_graphs(weights, monkeypatch):
    """The daemon's unload (`ServingEngine.unload`) clears the hold (`hold_components(False)`) and unloads each
    executor: the served executor's captured prefill graph, its arena's weights and its weight map go."""
    _recorded_capture(monkeypatch)
    ex = _served_executor(weights)
    for x in _prompts([3] * 3):
        _served_request(ex, x)
    seq = ex._compiled_seq
    assert seq._prefill_sequence_graph.replays == 1 and seq._prefill_sequence_graph._steps
    assert any(slot is not None for slot in seq._arena.memory)
    ex._persistent = False
    ex.unload_weights()
    assert ex._compiled_seq is None and ex._weight_map_held is None
    assert all(not graph._steps for graph in seq.sequence_graphs())
    assert all(slot is None for slot in seq._arena.memory)


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("pytorch")
def test_a_one_shot_plan_prices_the_decode_step_alone_and_a_served_one_adds_the_prefill_key(monkeypatch):
    """One-shot: the reserve is the decode step's price, field for field (the price before prefill keys were kept);
    served: the decode step's plus the prefill key's."""
    from neurobrix.pytorch.prism import attention_scratch
    from neurobrix.pytorch.prism import sequence_graph_reserve as cgr
    from neurobrix.pytorch.prism.profiler import ActivationProfiler, InputConfig
    from neurobrix.pytorch.prism.runtime_widths import ExecutedWidths
    from tests.unit.prism._pinned_machine import V100_16GB, profile

    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda device: {
        "compiled_allocator_settings": "expandable_segments:True"})
    graph = _prefill_graph()
    args = (ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=4096), True, profile(V100_16GB), "compiled",
            ExecutedWidths({tid: 2 for tid in graph["tensors"]}))
    decode = cgr.decode_reserve(*args)
    assert cgr.captured_reserve(*args) == cgr.captured_reserve(*args, served=False) == replace(decode, phases=("decode",))
    both = cgr.captured_reserve(*args, served=True)
    assert both.phases == ("decode", "prefill")
    # a run the plan gave up costs nothing, and is no longer among the ones it keeps
    assert cgr.captured_reserve(*args, served=True, captures=cgr.KeptCaptures(("decode",))) == replace(decode, phases=("decode",))
    assert cgr.captured_reserve(*args, served=True, captures=cgr.KeptCaptures(())) == cgr.CapturedStepPrice()
    served = cgr.captured_reserve(*args, served=True)
    assert served.total_bytes == decode.total_bytes + cgr.prefill_reserve(*args).total_bytes > decode.total_bytes
    # the planner's served flag is the request's serve intent (`_serve_requested`), never toggled by a cold re-plan
    import inspect
    from neurobrix.pytorch.prism.solver import PrismSolver
    assert 'widths, bool(getattr(self, "_serve_requested", False)), getattr(self, "captures", None), comp.name)' in inspect.getsource(
        PrismSolver._compute_memory)
