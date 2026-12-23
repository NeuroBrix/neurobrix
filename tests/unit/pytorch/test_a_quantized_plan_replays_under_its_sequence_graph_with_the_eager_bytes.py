"""A decode step whose linears read `--quantize-weights` weights (NBXQ1: int8, int4, int4_hadamard) replays under its
device sequence graph with the eager path's bytes (pytorch/core/runtime/graph/sequence_graph.SequenceGraph over
compiled_sequence.CompiledSequence).

No card is needed: the graph is handed the recording backend of
tests/unit/runtime/test_a_decode_step_replays_as_one_sequence_graph.py (a capture records every aten call under a
dispatch mode; a replay recomputes each call on the very tensors it recorded and writes the result into the tensors
the capture produced, as a device graph does with its static addresses). The weights are quantized and moved to their
device by the loader's own calls (`weight_quant.quantize_tensor`, then `QuantizedWeight.to`, which packs an int4 weight
for its device, as `runtime_quant.load_quantized_tensor(path, device=...)` does): on the host, int8 runs
`aten::_weight_int8pack_mm` and both int4 modes `aten::_weight_int4pack_mm_for_cpu`; a host whose torch registers no
int4 kernel refuses an int4 mode by name. The sequence resolves its linears as the executor makes it
(`op_resolver.use_quantized_weights`).

The toy step, in its built graph form (each weight read through `aten::t`, eliminated at compile into a pre-transposed
bind): a = (x @ w1.T) * k + x, y = a @ w2.T + a, where the multiply is an intercepted op whose factor grows every step
(Python state, as the KV cache's length): it runs eagerly between captured stretches, and the step's output is made
by a captured op, in graph memory.

What these tests would do if the code were wrong:
  * a replay that skipped the copy of the new token into its static buffer: every replayed token repeats the
    captured one - red at the first replayed step (seen, with the copy in `_feed` removed);
  * an output handed out of graph memory: a token held across the next step changes - red at the held check (seen,
    with the clone in `_finish` removed);
  * a weight quantized or packed again during the decode (the cost the NBXQ1 cache exists to remove): red at the spy;
    a slot holding other packed bytes than the ones the load bound: red at the slot check (seen, with
    `QuantizedWeight.with_pretransposed` copying its data);
  * an int4 mode run on a host with no int4 kernel instead of refused: red at the refusal's name;
  * a quantized weight rebound between two replays (new packed data or new scales only) replayed on its old bytes:
    red at the eager bytes and at the dropped step's name (seen, with
    `_placement` of a QuantizedWeight a constant, and with the replay skipping its placement check);
  * a segment op writing in place into a quantized weight's scales not refused as outside memory: red at the learnt
    op and its name (seen, with `_read_tensors` yielding the packed data alone).

The quantized GEMM itself replays inside the captured segment: a bound `QuantizedWeight` in a weight slot is read
where its packed data and scales are and checked there at every replay, like any weight. Were it refused as "not a
tensor" again, every op reading one would be learnt eager, one per attempt, each refusal resetting the warm-up, and
past `CAPTURE_ATTEMPTS` (24) refusals the whole decode would stay eager: red at the learnt list and at the chain of
`CAPTURE_ATTEMPTS + 1` linears (seen on main fe9dc8373).
"""
from __future__ import annotations

import logging
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

import neurobrix.pytorch.core.dtype.weight_quant as wq  # noqa: E402
from neurobrix.core.runtime.symbols import SymbolResolver  # noqa: E402
from neurobrix.pytorch.core.dtype.weight_quant import QuantizedWeight, quantize_tensor  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import sequence_graph as cg  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402
from tests.unit.runtime.test_a_decode_step_replays_as_one_sequence_graph import (  # noqa: E402
    _Growing,
    _RecordingBackend,
)

F32 = torch.float32
D = 64                       # one int4 group of 64 input columns; 64 output rows, a multiple of the CPU int4 pack
MODES = ("int8", "int4", "int4_hadamard")
KERNEL = {"int8": "_weight_int8pack_mm", "int4": "_weight_int4pack_mm_for_cpu",
          "int4_hadamard": "_weight_int4pack_mm_for_cpu"}
PACKED = {"int8": None, "int4": KERNEL["int4"], "int4_hadamard": KERNEL["int4_hadamard"]}   # `QuantizedWeight.kernel`


# ---------------------------------------------------------------------------
# The built step
# ---------------------------------------------------------------------------

def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _spec(shape, param=False, name=None):
    d = {"shape": list(shape), "dtype": "float32"}
    if param:
        d.update(is_parameter=True, weight_name=name)
    return d


def _dag(ops, n_weights, out):
    for op in ops.values():
        op["attributes"].setdefault("kwargs", {})
        op["input_tensor_ids"] = [a["tensor_id"] for a in op["attributes"]["args"] if a.get("type") == "tensor"]
    tensors = {"input::x": _spec((1, D))}
    for i in range(1, n_weights + 1):
        tensors[f"param::w{i}"] = _spec((D, D), True, f"w{i}")
    for op in ops.values():
        for tid in op["output_tensor_ids"]:
            tensors[tid] = _spec((D, D) if op["op_type"] == "aten::t" else (1, D))
    return {
        "component_name": "toy", "torch_dtype": "float32",
        "input_tensor_ids": ["input::x"], "output_tensor_ids": [out],
        "symbolic_context": {"symbols": {"s0": {"name": "batch", "trace_value": 1, "source": "input::x::dim_0"}}},
        "tensors": tensors, "ops": ops, "execution_order": list(ops),
    }


def _linear(ops, n, x, w, out):
    wt = "t::" + w.split("::")[1] + "t"
    ops[f"aten::t::{n}"] = {"op_type": "aten::t", "attributes": {"args": [_t(w)]}, "output_tensor_ids": [wt]}
    ops[f"aten::mm::{n + 1}"] = {"op_type": "aten::mm", "attributes": {"args": [_t(x), _t(wt)]},
                                 "output_tensor_ids": [out]}


def _toy_dag():
    ops = {}
    _linear(ops, 0, "input::x", "param::w1", "t::h")
    two = {"type": "scalar", "value": 2.0}
    ops["aten::mul::2"] = {"op_type": "aten::mul", "attributes": {"args": [_t("t::h"), two]},
                           "output_tensor_ids": ["t::m"]}
    ops["aten::add::3"] = {"op_type": "aten::add", "attributes": {"args": [_t("t::m"), _t("input::x")], "kwargs": {"alpha": 1}},
                           "output_tensor_ids": ["t::a"]}
    _linear(ops, 4, "t::a", "param::w2", "t::o")
    ops["aten::add::6"] = {"op_type": "aten::add", "attributes": {"args": [_t("t::o"), _t("t::a")], "kwargs": {"alpha": 1}},
                           "output_tensor_ids": ["t::y"]}
    return _dag(ops, 2, "t::y")


def _chain_dag(n):
    """n quantized linears in a row, no eager op: one segment once captured."""
    ops, x = {}, "input::x"
    for i in range(1, n + 1):
        _linear(ops, 2 * i, x, f"param::w{i}", f"t::h{i}")
        x = f"t::h{i}"
    return _dag(ops, n, x), x


def _quantized(mode, n, seed=0):
    """The loader's weights: quantized, then moved to the host (an int4 weight packed for its kernel there)."""
    g = torch.Generator().manual_seed(seed)
    return {f"param::w{i}": quantize_tensor(torch.randn(D, D, generator=g) / 8, mode).to("cpu") for i in range(1, n + 1)}


def _sequence(dag, weights, backend=None, interceptor=True):
    seq = CompiledSequence(dag, torch.device("cpu"), F32)
    seq.op_resolver.use_quantized_weights = True          # as graph_executor_torch sets it under --quantize-weights
    if interceptor:
        seq.register_op_uid_interceptor("aten::mul::2", _Growing())
    seq.compile()
    seq.bind_weights(weights)
    if backend is not None:
        seq._sequence_graph = cg.SequenceGraph(seq, cg.DECODE, backend_of=lambda _d: (backend, ""))
    return seq, SymbolResolver(dag["symbolic_context"])


def _step(seq, resolver, weights, x, decode, out="t::y"):
    seq.bind_weights(weights)                              # the decode loop binds the same map every token
    resolver.bind_from_inputs({"x": x})
    seq.bind_symbols(resolver)
    seq.bind_inputs({"input::x": x})
    seq.run(decode_step=decode)
    return seq.gather_outputs([out])[out]


def _tokens(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, D, generator=g) for _ in range(n)]


@pytest.fixture
def no_requantization(monkeypatch):
    """Arms a spy: once armed, any quantization or packing of a weight is red."""
    armed = []

    def spy(name, real):
        def call(*a, **k):
            if armed:
                raise AssertionError(f"{name} ran during a decode step: a weight was quantized or packed again")
            return real(*a, **k)
        return call
    for name in ("quantize_tensor", "_pack_int4"):
        monkeypatch.setattr(wq, name, spy(f"{wq.__name__}.{name}", getattr(wq, name)))
    return armed


def _no_host_kernel(monkeypatch):
    """A torch build that registers no host weight-only GEMM (`weight_quant._registered` reads the registration)."""
    monkeypatch.setattr(wq, "_registered", lambda _op, _device_type: False)
    wq.int8_gemm_route.cache_clear()


# ---------------------------------------------------------------------------
# The cells
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_a_quantized_decode_step_replays_under_its_sequence_graph_with_the_eager_bytes(mode, no_requantization):
    weights = _quantized(mode, 2)
    expected = PACKED[mode]
    assert all(isinstance(w, QuantizedWeight) and w.kernel == expected for w in weights.values())
    packed = {k: w.data.data_ptr() for k, w in weights.items()}
    backend = _RecordingBackend()
    graph_seq, gr = _sequence(_toy_dag(), weights, backend)
    eager_seq, er = _sequence(_toy_dag(), weights)
    no_requantization.append(True)
    held, replayed_at = [], []
    for i, x in enumerate(_tokens(10)):
        before = graph_seq._sequence_graph.replays
        y = _step(graph_seq, gr, weights, x, decode=True)
        ref = _step(eager_seq, er, weights, x, decode=False)
        assert torch.equal(y, ref), (mode, i)
        held.append((y, ref.clone()))
        if graph_seq._sequence_graph.replays > before:
            replayed_at.append(i)
    cgraph = graph_seq._sequence_graph
    assert cgraph.captures == 1 and backend.captured >= 1
    assert replayed_at and replayed_at == list(range(replayed_at[0], 10)), replayed_at   # every step after replays
    # a token's output is the caller's own: no replay after it overwrote it
    assert all(torch.equal(y, ref) for y, ref in held)
    # the slots still hold the packed bytes the load bound: nothing was quantized, bound or moved per token
    slot = graph_seq._tensor_id_to_slot
    for tid, ptr in packed.items():
        w = graph_seq._arena.memory[slot[tid]]
        assert isinstance(w, QuantizedWeight) and w.kernel == expected and w.data.data_ptr() == ptr, tid


@pytest.mark.parametrize("mode", MODES)
def test_the_quantized_gemm_itself_replays_inside_the_captured_segment(mode):
    weights = _quantized(mode, 2)
    backend = _RecordingBackend()
    seq, r = _sequence(_toy_dag(), weights, backend)
    for x in _tokens(4):
        _step(seq, r, weights, x, decode=True)
    cgraph = seq._sequence_graph
    learnt = sorted(seq._ops[i].op_uid for i in cgraph._learnt_eager)
    assert learnt == [], f"learnt eager: {learnt}"
    (step,) = cgraph._steps.values()
    recorded = {c[0].overloadpacket.__name__ for it in step.items if type(it) is not int for c in it.graph.calls}
    assert KERNEL[mode] in recorded, sorted(recorded)


def test_a_step_of_more_quantized_linears_than_capture_attempts_still_replays():
    n = cg.CAPTURE_ATTEMPTS + 1
    dag, out = _chain_dag(n)
    weights = _quantized("int8", n)
    seq, r = _sequence(dag, weights, _RecordingBackend(), interceptor=False)
    eager, er = _sequence(_chain_dag(n)[0], weights, interceptor=False)
    for i, x in enumerate(_tokens(2 * n + 4)):
        assert torch.equal(_step(seq, r, weights, x, True, out), _step(eager, er, weights, x, False, out)), i
    cgraph = seq._sequence_graph
    assert not cgraph._off, cgraph._off
    assert cgraph.replays > 0


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
def test_an_int4_mode_the_host_has_no_kernel_for_is_refused_by_name_when_it_moves_there(mode, monkeypatch):
    _no_host_kernel(monkeypatch)
    with pytest.raises(RuntimeError) as err:
        quantize_tensor(torch.randn(D, D), mode).to("cpu")
    assert str(err.value) == (
        "ZERO FALLBACK: this torch build registers no CPU kernel for aten::_convert_weight_to_int4pack_for_cpu")


# ---------------------------------------------------------------------------
# A slot rebound between two replays
# ---------------------------------------------------------------------------

def _replaying(mode, weights):
    """A graph sequence and two eager twins (one to go on with the rebound weight, one with the old: each holds its own
    growing factor), run until the graph replays every step."""
    graph_seq, gr = _sequence(_toy_dag(), weights, _RecordingBackend())
    eager_seq, er = _sequence(_toy_dag(), weights)
    stale_seq, sr = _sequence(_toy_dag(), weights)
    for i, x in enumerate(_tokens(6)):
        ref = _step(eager_seq, er, weights, x, False)
        assert torch.equal(_step(graph_seq, gr, weights, x, True), ref), (mode, i)
        assert torch.equal(_step(stale_seq, sr, weights, x, False), ref), (mode, i)
    assert graph_seq._sequence_graph.replays > 0
    return graph_seq, gr, eager_seq, er, stale_seq, sr


def _rebound_runs_eagerly_then_replays_the_new_bytes(mode, weights, swapped, caplog):
    """`swapped` bound in place of `weights` between two replays: the replay refuses the step (the slot moved or
    changed), the step runs eagerly with the new bytes, the next steps capture and replay them."""
    graph_seq, gr, eager_seq, er, stale_seq, sr = _replaying(mode, weights)
    cgraph = graph_seq._sequence_graph
    replays, captures = cgraph.replays, cgraph.captures
    xs = _tokens(6, seed=7)
    stale = _step(stale_seq, sr, weights, xs[0], False)          # what a replay of the old bytes would give
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        y = _step(graph_seq, gr, swapped, xs[0], True)
    ref = _step(eager_seq, er, swapped, xs[0], False)
    assert not torch.equal(ref, stale), "the rebound weight must change the step's bytes"
    assert torch.equal(y, ref), mode
    assert cgraph.replays == replays, "a step whose weight slot moved was replayed"
    assert any("was dropped" in m and "weight slot" in m and "moved or changed" in m for m in caplog.messages), \
        caplog.messages
    for i, x in enumerate(xs[1:]):
        assert torch.equal(_step(graph_seq, gr, swapped, x, True), _step(eager_seq, er, swapped, x, False)), (mode, i)
    assert cgraph.captures == captures + 1 and cgraph.replays > replays


@pytest.mark.parametrize("mode", MODES)
def test_a_quantized_weight_rebound_with_new_packed_data_is_refused_at_replay_and_runs_with_the_new_bytes(mode,
                                                                                                         caplog):
    weights = _quantized(mode, 2)
    other = _quantized(mode, 2, seed=5)["param::w1"]
    w1 = weights["param::w1"]
    assert other.data.shape == w1.data.shape and other.data.dtype == w1.data.dtype
    swapped = dict(weights, **{"param::w1": replace(w1, data=other.data)})
    _rebound_runs_eagerly_then_replays_the_new_bytes(mode, weights, swapped, caplog)


@pytest.mark.parametrize("mode", MODES)
def test_a_quantized_weight_rebound_with_new_scales_only_is_refused_at_replay_and_runs_with_the_new_bytes(mode,
                                                                                                         caplog):
    weights = _quantized(mode, 2)
    w1 = weights["param::w1"]
    swapped = dict(weights, **{"param::w1": replace(w1, scale=w1.scale * 2)})     # same packed data, new scales
    _rebound_runs_eagerly_then_replays_the_new_bytes(mode, weights, swapped, caplog)


def test_an_in_place_write_into_a_quantized_weight_s_scales_inside_a_segment_is_refused_as_outside_memory(caplog):
    """A segment op writes in place into the scales of the quantized weight the segment reads (a kernel hands the
    scales of `w2` on, `aten::add_` writes into them): the warm-up refuses it as memory the step does not own, the
    op runs eagerly from then on, and the step keeps the eager bytes."""
    ops = {}
    _linear(ops, 0, "input::x", "param::w1", "t::h")
    ops["aten::alias::2"] = {"op_type": "aten::alias", "attributes": {"args": [_t("param::w2")]},
                             "output_tensor_ids": ["t::s"]}
    ops["aten::add_::3"] = {"op_type": "aten::add_", "attributes": {"args": [_t("t::s"), {"type": "scalar",
                                                                                          "value": 0.0}]},
                            "output_tensor_ids": ["t::s2"]}
    ops["aten::add::4"] = {"op_type": "aten::add", "attributes": {"args": [_t("t::h"), _t("t::h")], "kwargs": {"alpha": 1}},
                           "output_tensor_ids": ["t::y"]}
    dag = _dag(ops, 2, "t::y")
    dag["output_tensor_ids"] = ["t::y", "t::s2"]
    dag["tensors"]["t::s"] = dag["tensors"]["t::s2"] = {"shape": [D], "dtype": "float32"}

    def scales_of(qw):          # the kernel that hands a bound weight's scales on
        return qw.scale.view(-1)[:D]

    def built(weights, backend=None):
        seq, r = _sequence(dag, weights, backend, interceptor=False)
        (alias,) = [op for op in seq._ops if op.op_uid == "aten::alias::2"]
        alias.func = scales_of
        return seq, r

    weights, eager_weights = _quantized("int8", 2), _quantized("int8", 2)
    seq, r = built(weights, _RecordingBackend())
    eager, er = built(eager_weights)
    with caplog.at_level(logging.INFO, logger=cg.__name__):
        for i, x in enumerate(_tokens(8)):
            y = _step(seq, r, weights, x, True)
            ref = _step(eager, er, eager_weights, x, False)
            assert torch.equal(y, ref), i
    cgraph = seq._sequence_graph
    learnt = sorted(seq._ops[i].op_uid for i in cgraph._learnt_eager)
    assert learnt == ["aten::add_::3"], learnt
    assert any("aten::add_::3" in m and "writes in place into memory the step does not own" in m
               for m in caplog.messages), caplog.messages
