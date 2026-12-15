"""A decode step is captured once as a device sequence graph and replayed for every token after, with the eager path's
bytes (pytorch/core/runtime/graph/sequence_graph.DecodeSequenceGraph).

No card is needed: the backend handed to the graph here records every aten call of a capture under a dispatch mode
and replays it by recomputing each call on the very tensors it recorded and writing the result into the tensors the
capture produced - what a device graph does with its static addresses. A replay that read a fresh input instead of its
static buffer, or published a stale output, gives wrong bytes here as it would on a card.

The toy step: y = ((x @ w1) * k) .view(s0, 4) + x) @ w2, where the multiply is an intercepted op whose factor `k`
grows every step (Python state, like the KV cache's length): it must run eagerly between two captured segments.

What these tests would do if the code were wrong:
  * a segment's input not copied into its static buffer before the replay: every replayed token repeats the captured
    token's x - red at the second replay;
  * an intercepted op captured: its factor freezes at the capture's - red at the first replay;
  * an output handed out of graph memory: a token held across the next step changes - red at the held check;
  * a key blind to the step's shapes (its symbols and input shapes): the batch-2 step replays the batch-1 graph -
    red at the new batch;
  * a moved weight not noticed: the replay reads the old w2 - red after the rebind;
  * a verify step of n rows that evicts the one-token step, or a kept key that makes a pool of its own: red at the
    kept keys and at the pools made;
  * a refused capture not named, or its op not learnt: red at the log and at the partition.
"""
from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")

from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_flatten  # noqa: E402

from neurobrix.core.runtime.shape_resolver import SymbolicShapeResolver  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import sequence_graph as cg  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402


# ---------------------------------------------------------------------------
# A backend that records a capture and replays it on the recorded tensors
# ---------------------------------------------------------------------------

class _Recorder(TorchDispatchMode):
    def __init__(self, refuse=()):
        super().__init__()
        self.calls, self.refuse = [], refuse

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func.overloadpacket in self.refuse:
            raise RuntimeError("operation not permitted when stream is capturing")
        out = func(*args, **kwargs)
        self.calls.append((func, args, kwargs, out))
        return out


class _Graph:
    def __init__(self, calls):
        self.calls = calls

    def replay(self):
        for func, args, kwargs, out in self.calls:
            new = func(*args, **kwargs)
            for o, n in zip(tree_flatten(out)[0], tree_flatten(new)[0]):
                if isinstance(o, torch.Tensor) and o is not n:
                    o.copy_(n)


class _RecordingBackend:
    device = torch.device("cpu")

    def __init__(self, refuse=()):
        self.refuse = set(refuse)
        self.warmups = self.captured = 0

    def new_pool(self):
        return object()

    def run_on_side_stream(self, fn):
        self.warmups += 1
        fn()

    def capture(self, pool, fn):
        rec = _Recorder(self.refuse)
        with rec:
            fn()
        self.captured += 1
        return _Graph(rec.calls)

    @staticmethod
    def replay(graph):
        graph.replay()


# ---------------------------------------------------------------------------
# The toy decode step
# ---------------------------------------------------------------------------

def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _spec(shape, param=False, name=None):
    d = {"shape": list(shape), "dtype": "float32"}
    if param:
        d.update(is_parameter=True, weight_name=name)
    return d


def _dag():
    s0 = {"type": "symbol", "symbol_id": "s0", "trace_value": 1}
    ops = {
        "aten::mm::0": {"op_type": "aten::mm", "attributes": {"args": [_t("input::x"), _t("param::w1")]},
                        "output_tensor_ids": ["t::h"]},
        "aten::mul::1": {"op_type": "aten::mul", "attributes": {"args": [_t("t::h"), {"type": "scalar", "value": 2.0}]},
                         "output_tensor_ids": ["t::m"]},
        "aten::view::2": {"op_type": "aten::view",
                          "attributes": {"args": [_t("t::m"), {"type": "list", "value": [s0, 4]}]},
                          "output_tensor_ids": ["t::v"]},
        "aten::add::3": {"op_type": "aten::add", "attributes": {"args": [_t("t::v"), _t("input::x")]},
                         "output_tensor_ids": ["t::a"]},
        "aten::mm::4": {"op_type": "aten::mm", "attributes": {"args": [_t("t::a"), _t("param::w2")]},
                        "output_tensor_ids": ["t::y"]},
    }
    for op in ops.values():
        op["attributes"].setdefault("kwargs", {})
        op["input_tensor_ids"] = [a["tensor_id"] for a in op["attributes"]["args"] if a.get("type") == "tensor"]
    return {
        "component_name": "toy", "torch_dtype": "float32",
        "input_tensor_ids": ["input::x"], "output_tensor_ids": ["t::y"],
        "symbolic_context": {"symbols": {"s0": {"name": "batch", "trace_value": 1, "source": "input::x::dim_0"}}},
        "tensors": {"input::x": _spec((1, 4)), "param::w1": _spec((4, 4), True, "w1"),
                    "param::w2": _spec((4, 4), True, "w2"), "t::h": _spec((1, 4)), "t::m": _spec((1, 4)),
                    "t::v": _spec((1, 4)), "t::a": _spec((1, 4)), "t::y": _spec((1, 4))},
        "ops": ops,
        "execution_order": list(ops),
    }


class _Growing:
    """The intercepted multiply: its factor grows every call, as a KV cache's length does."""

    def __init__(self):
        self.n = 0

    def __call__(self, h, scale):
        self.n += 1
        return h * (scale + self.n)


def _sequence(w1, w2, backend=None):
    dag = _dag()
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.register_op_uid_interceptor("aten::mul::1", _Growing())
    seq.compile()
    seq.bind_weights({"param::w1": w1, "param::w2": w2})
    resolver = SymbolicShapeResolver(dag["symbolic_context"])
    if backend is not None:
        seq._sequence_graph = cg.DecodeSequenceGraph(seq, backend_of=lambda _d: (backend, ""))
    return seq, resolver


def _step(seq, resolver, x, decode):
    resolver.bind_from_inputs({"x": x}, seq.dag["tensors"])
    seq.bind_symbols(resolver)
    seq.bind_inputs({"input::x": x})
    seq.run(decode_step=decode)
    return seq.gather_outputs(["t::y"])["t::y"]


@pytest.fixture
def weights():
    g = torch.Generator().manual_seed(0)
    return torch.randn(4, 4, generator=g), torch.randn(4, 4, generator=g)


def _tokens(n, batch=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(batch, 4, generator=g) for _ in range(n)]


# ---------------------------------------------------------------------------
# The lifecycle
# ---------------------------------------------------------------------------

def test_the_first_step_warms_up_the_second_captures_and_every_later_one_replays_with_the_eager_bytes(weights):
    backend = _RecordingBackend()
    graph_seq, gr = _sequence(*weights, backend)
    eager_seq, er = _sequence(*weights)
    held = []
    for i, x in enumerate(_tokens(6)):
        y = _step(graph_seq, gr, x, decode=True)
        ref = _step(eager_seq, er, x, decode=False)
        assert torch.equal(y, ref), i
        held.append((y, ref.clone()))
        cgraph = graph_seq._sequence_graph
        assert (cgraph.captures, cgraph.replays) == ((0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4))[i], i
    assert backend.captured == 2            # two segments, around the eager multiply
    # a token's output is the caller's own: the replays after it never overwrote it
    assert all(torch.equal(y, ref) for y, ref in held)


def test_the_step_is_cut_around_its_intercepted_op_and_its_inputs_are_copied_into_static_buffers(weights):
    seq, r = _sequence(*weights, _RecordingBackend())
    for x in _tokens(3):
        _step(seq, r, x, decode=True)
    (step,) = seq._sequence_graph._steps.values()
    kinds = ["eager" if type(it) is int else "segment" for it in step.items]
    assert kinds == ["segment", "eager", "segment"]
    assert seq._ops[step.items[1]].op_uid == "aten::mul::1"
    slot = seq._tensor_id_to_slot
    first, second = step.items[0], step.items[2]
    assert [s for s, _ in first.copies] == [slot["input::x"]]
    assert sorted(s for s, _ in second.copies) == sorted([slot["t::m"], slot["input::x"]])
    assert [w[0] for w in second.weights] == [slot["param::w2"]]


def test_a_new_input_shape_is_a_new_key_that_releases_the_kept_one_before_its_capture(weights):
    """One step is kept per row count, the set Prism prices (`kept_step_rows`): batch 2's one-token capture releases
    batch 1's step (and the pool with the last step) before its pool is made, so batch 1 coming back is warmed up
    again."""
    backend = _RecordingBackend()
    kept_at_pool = []
    seq, r = _sequence(*weights, backend)

    def new_pool():
        kept_at_pool.append(len(seq._sequence_graph._steps))
        return object()
    backend.new_pool = new_pool
    ref_seq, rr = _sequence(*weights)
    plan = [1, 1, 1, 2, 2, 2, 1, 2]
    for i, (b, x) in enumerate(zip(plan, [t for b in plan for t in _tokens(1, b, seed=10 + b)])):
        y = _step(seq, r, x, decode=True)
        assert torch.equal(y, _step(ref_seq, rr, x, decode=False)), i
    cgraph = seq._sequence_graph
    assert cgraph.captures == 2 and len(cgraph._steps) == 1
    assert kept_at_pool == [0, 0]            # no step kept while the next key's pool is made
    assert cgraph.replays == 3               # steps 3, 6, 8; step 7 warms batch 1 up again


def test_a_moved_weight_drops_the_captured_step_names_it_and_keeps_the_eager_bytes(weights, caplog):
    w1, w2 = weights
    seq, r = _sequence(w1, w2, _RecordingBackend())
    ref_seq, rr = _sequence(w1, w2)
    xs = _tokens(7)
    for x in xs[:3]:
        _step(seq, r, x, decode=True)
        _step(ref_seq, rr, x, decode=False)
    w2b = w2 * 3.0
    seq.bind_weights({"param::w1": w1, "param::w2": w2b})
    ref_seq.bind_weights({"param::w1": w1, "param::w2": w2b})
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for i, x in enumerate(xs[3:]):
            assert torch.equal(_step(seq, r, x, decode=True), _step(ref_seq, rr, x, decode=False)), i
    assert any("was dropped" in m and "weight slot" in m for m in caplog.messages)
    assert seq._sequence_graph.captures == 2  # captured again over the new weight


def test_a_refused_capture_is_named_once_its_op_runs_eagerly_and_the_next_step_captures_without_it(weights, caplog):
    backend = _RecordingBackend(refuse={torch.ops.aten.add})
    seq, r = _sequence(*weights, backend)
    ref_seq, rr = _sequence(*weights)
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for i, x in enumerate(_tokens(6)):
            assert torch.equal(_step(seq, r, x, decode=True), _step(ref_seq, rr, x, decode=False)), i
            if i == 2:
                backend.refuse.clear()
    named = [m for m in caplog.messages if "aten::add::3 (aten::add) runs eagerly - its capture failed" in m]
    assert len(named) == 1
    (step,) = seq._sequence_graph._steps.values()
    eager = [seq._ops[it].op_uid for it in step.items if type(it) is int]
    assert eager == ["aten::mul::1", "aten::add::3"]


def test_a_device_without_a_sequence_graph_backend_is_named_once_and_runs_eagerly(weights, caplog):
    backend, why = cg.device_graph_backend(torch.device("cpu"))
    assert backend is None and why == "this torch has no sequence-graph backend for cpu devices"
    seq, r = _sequence(*weights)
    ref_seq, rr = _sequence(*weights)
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for x in _tokens(3):
            assert torch.equal(_step(seq, r, x, decode=True), _step(ref_seq, rr, x, decode=False))
    said = [m for m in caplog.messages if "decode steps run eagerly" in m]
    assert said == ["[DecodeSequenceGraph] toy: decode steps run eagerly - "
                    "this torch has no sequence-graph backend for cpu devices"]


def test_the_diagnostic_switch_keeps_every_step_eager(weights, monkeypatch, caplog):
    monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for x in _tokens(4):
            _step(seq, r, x, decode=True)
    assert backend.captured == 0 and seq._sequence_graph.captures == 0
    assert any(f"{cg.DISABLE_SWITCH}=1" in m for m in caplog.messages)


def test_a_run_that_is_not_a_decode_step_never_reaches_the_graph(weights):
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    for x in _tokens(4):
        _step(seq, r, x, decode=False)
    assert backend.warmups == 0 and seq._sequence_graph.captures == 0


def test_releasing_the_weights_releases_the_captured_steps(weights):
    seq, r = _sequence(*weights, _RecordingBackend())
    for x in _tokens(3):
        _step(seq, r, x, decode=True)
    assert seq._sequence_graph._steps
    seq.drop_slots(weights=True)
    assert not seq._sequence_graph._steps


def test_an_in_place_write_into_memory_the_step_does_not_own_is_eager():
    assert cg.writes_in_place("aten::index_put_") and cg.writes_in_place("aten::__iand__")
    assert not cg.writes_in_place("aten::index_put") and not cg.writes_in_place("aten::__and__")
    assert not cg.writes_in_place("aten::_to_copy")


def test_an_output_no_op_reads_is_released_before_the_next_op_of_a_capture_runs():
    """Op 0's output is read by no op (its slot is dropped right after it): the price frees it before op 1 allocates
    (pytorch/prism/sequence_graph_reserve.step_events), so the capture must hold it no longer either - op 1 finds it
    gone. Held in the loop's own name until the next op returned, its block could not serve op 1's allocation."""
    import gc
    import weakref
    from types import SimpleNamespace

    seen = {}

    def call_op(arena, op, args, kwargs):
        if op == 0:
            out = torch.ones(4)
            seen["op0"] = weakref.ref(out)
            return out
        gc.collect()
        seen["alive_at_op1"] = seen["op0"]() is not None
        return torch.zeros(1)

    seq = SimpleNamespace(ops=[0, 1], call_op=call_op, store_result=lambda arena, op, i, result, args: result)
    graph = SimpleNamespace(_seq=seq, _capturing=-1)
    seg = SimpleNamespace(start=0, end=2, kills=[[0], [1]])
    arena = SimpleNamespace(memory={0: None, 1: None})
    dispatch = [(lambda a: (), lambda a: {})] * 2
    cg.DecodeSequenceGraph._run_segment(graph, arena, seg, dispatch, None)
    assert seen["alive_at_op1"] is False


# ---------------------------------------------------------------------------
# Several step keys kept: a verify step of n rows beside the one-token step, one pool
# ---------------------------------------------------------------------------

def _counting_pools(seq, backend):
    made = []

    def new_pool():
        made.append(object())
        return made[-1]
    backend.new_pool = new_pool
    return made


def test_a_verify_key_is_kept_beside_the_one_token_key_and_both_replay_from_one_pool(weights):
    """The n-gram flow alternates one-token steps and verify steps of 3 rows (toy: 3 rows, x [3, 4]): each row count
    keeps its captured step, so neither evicts the other, both replay with the eager bytes, and both record into the
    one pool made at the first capture."""
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    made = _counting_pools(seq, backend)
    ref_seq, rr = _sequence(*weights)
    plan = [1, 1, 3, 3, 1, 3, 1, 3, 3, 1]
    for i, rows in enumerate(plan):
        (x,) = _tokens(1, rows, seed=20 + i)
        assert torch.equal(_step(seq, r, x, decode=rows), _step(ref_seq, rr, x, decode=False)), i
    cgraph = seq._sequence_graph
    assert sorted(s.rows for s in cgraph._steps.values()) == [1, 3]
    assert cgraph.captures == 2 and cgraph.replays == 6       # steps 5-10: no key warmed up twice
    assert len(made) == 1 and all(s.pool is made[0] for s in cgraph._steps.values())


def test_a_key_of_another_shape_releases_only_the_kept_step_of_its_rows(weights):
    """A one-token step of batch 2 (toy: x [2, 4] at one row) releases the kept one-token step of batch 1, never the
    verify step of 3 rows; the pool stays while a step is kept."""
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    made = _counting_pools(seq, backend)
    ref_seq, rr = _sequence(*weights)
    for i, (rows, batch) in enumerate([(1, 1), (1, 1), (3, 3), (3, 3), (1, 2), (1, 2), (3, 3)]):
        (x,) = _tokens(1, batch, seed=40 + i)
        assert torch.equal(_step(seq, r, x, decode=rows), _step(ref_seq, rr, x, decode=False)), i
    cgraph = seq._sequence_graph
    kept = sorted((s.rows, k[2][0][0][0]) for k, s in cgraph._steps.items())    # (rows, the input's first extent)
    assert kept == [(1, 2), (3, 3)] and cgraph.captures == 3 and cgraph.replays == 1
    assert len(made) == 1


def test_a_step_of_more_rows_than_a_verify_brings_is_named_once_and_runs_eagerly(weights, caplog):
    rows = cg.MAX_STEP_ROWS + 1
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    ref_seq, rr = _sequence(*weights)
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for i in range(3):
            (x,) = _tokens(1, rows, seed=60 + i)
            assert torch.equal(_step(seq, r, x, decode=rows), _step(ref_seq, rr, x, decode=False)), i
    assert backend.warmups == 0 and seq._sequence_graph.captures == 0
    said = [m for m in caplog.messages if f"a decode step of {rows} rows runs eagerly" in m]
    assert said == [f"[DecodeSequenceGraph] toy: a decode step of {rows} rows runs eagerly - no step of more than "
                    f"{cg.MAX_STEP_ROWS} rows is kept or priced"]


def test_releasing_the_kept_steps_releases_their_pool(weights):
    backend = _RecordingBackend()
    seq, r = _sequence(*weights, backend)
    made = _counting_pools(seq, backend)
    for i, rows in enumerate([1, 1, 2, 2]):
        (x,) = _tokens(1, rows, seed=80 + i)
        _step(seq, r, x, decode=rows)
    cgraph = seq._sequence_graph
    assert len(cgraph._steps) == 2 and cgraph._pool is made[0]
    cgraph.release()
    assert not cgraph._steps and cgraph._pool is None
    for i, rows in enumerate([1, 1]):
        (x,) = _tokens(1, rows, seed=90 + i)
        _step(seq, r, x, decode=rows)
    assert len(made) == 2 and cgraph._pool is made[1]          # a capture after the release makes a pool again


@pytest.mark.parametrize("speculative, rows", [(None, (1,)), ("none", (1,)), ("ngram", (1, 2, 3, 4, 5)),
                                               (" NGRAM ", (1, 2, 3, 4, 5))])     # read as the option's validator
def test_the_kept_rows_are_the_one_token_step_alone_or_with_every_verify_row_count(speculative, rows):
    assert cg.kept_step_rows(speculative) == rows
    assert max(cg.kept_step_rows("ngram")) == cg.MAX_STEP_ROWS


def test_a_speculative_mode_with_no_kept_set_is_refused_by_name(monkeypatch):
    with pytest.raises(ValueError, match="ZERO FALLBACK: unsupported --speculative='medusa'"):
        cg.kept_step_rows("medusa")
    import neurobrix.core.state.price as price      # a mode the validator would admit, with no kept set here
    monkeypatch.setattr(price, "validate_speculative_option", lambda mode: "medusa")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: no captured decode step set for --speculative 'medusa'"):
        cg.kept_step_rows("medusa")
