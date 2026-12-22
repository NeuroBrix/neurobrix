"""A length only the computation gives (the tokens a duration predictor asks for, the rows a mask keeps) binds when the op
that makes it returned, in each engine and in each mode, and nothing serves a request with the length of another.

The container writes such a symbol as `<op>::out_<k>::dim_<n>` with `constraints` min 0 and a max that sizes the plan. The
graph below is a duration predictor's: `repeat_interleave(d)` lists each token as many times as its duration says, and
the ops after it take the sum of the durations as their length.

What these cells would do if the code were wrong: a symbol never bound refuses at the view that reads it, or answers the
length the graph was built at - red at the second request; a function swapped in after the compile that does not bind -
red at its cell; a pass that shares, drops or skips the op that makes the length - red at its cell; a recorded sequence
replayed with the first request's length - red at the replay cells; a piece past a cut that is not handed the tensor
giving the length - red at the pieces' run.
"""
from __future__ import annotations

import copy
import json
import types

import numpy as np
import pytest
import yaml

from neurobrix.core.optim.passes.cse import plan_cse
from neurobrix.core.optim.passes.dead_code import plan_dead_code
from neurobrix.core.runtime.symbols import (ShapeResolutionError, SymbolResolver, lengths_read, refuse_a_lost_length,
                                            refuse_unknown_sources, size_output_symbols, unbounded_lengths)

BRANCHES = ("pytorch", "triton")
MAKER = "aten::repeat_interleave::0"
W = np.arange(16, dtype=np.float32).reshape(4, 4)
#: two requests: the same input extents, two lengths born (6, then 9), then the first again
REQUESTS = ([1, 2, 3], [4, 0, 5], [1, 2, 3])


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _sym(sid, built):
    return {"type": "symbol", "symbol_id": sid, "id": sid, "trace_value": built}


T, M = _sym("s0", 3), _sym("s1", 6)


def _spec(shape, dims, dtype="float32", **extra):
    return {"shape": list(shape), "symbolic_shape": {"dims": list(dims)}, "dtype": dtype, **extra}


def _graph(most={"type": "mul", "left": {"type": "symbol", "id": "s0"}, "right": 5}):
    ops = {
        MAKER: ("aten::repeat_interleave", [_t("input::d")], "t::i"),
        "aten::index_select::1": ("aten::index_select", [_t("input::x"), {"type": "scalar", "value": 0}, _t("t::i")], "t::g"),
        "aten::mm::2": ("aten::mm", [_t("t::g"), _t("param::w")], "t::h"),
        "aten::view::3": ("aten::view", [_t("t::h"), {"type": "list", "value": [M, 2, 2]}], "t::y"),
    }
    built = {uid: {"op_type": kind, "attributes": {"args": args, "kwargs": {}}, "output_tensor_ids": [out],
                   "input_tensor_ids": [a["tensor_id"] for a in args if isinstance(a, dict) and a["type"] == "tensor"]}
             for uid, (kind, args, out) in ops.items()}
    return {
        "format": "tensor_dag", "version": "0.1", "component_name": "toy", "torch_dtype": "float32",
        "input_tensor_ids": ["input::x", "input::d"], "output_tensor_ids": ["t::y"],
        "symbolic_context": {"symbols": {
            "s0": {"name": "tokens", "trace_value": 3, "source": "input::x::dim_0"},
            "s1": {"name": "frames", "trace_value": 6, "source": f"{MAKER}::out_0::dim_0",
                   "constraints": {"min": 0, "max": most}}}},
        "tensors": {"input::x": _spec((3, 4), (T, 4), is_input=True, input_name="x"),
                    "input::d": _spec((3,), (T,), "int64", is_input=True, input_name="d"),
                    "param::w": _spec((4, 4), (4, 4), is_parameter=True, weight_name="w"),
                    "t::i": _spec((6,), (M,), "int64"), "t::g": _spec((6, 4), (M, 4)), "t::h": _spec((6, 4), (M, 4)),
                    "t::y": _spec((6, 2, 2), (M, 2, 2))},
        "ops": built, "execution_order": list(built),
    }


def _x():
    return np.arange(12, dtype=np.float32).reshape(3, 4) - 5


def _wanted(durations, x=None):
    return ((_x() if x is None else x)[np.repeat(np.arange(3), durations)] @ W).reshape(-1, 2, 2)


HOST_OPS = {"aten::repeat_interleave": lambda d, *a, **k: np.repeat(np.arange(len(d)), d),
            "aten::index_select": lambda x, dim, i, **k: np.take(x, i, axis=dim),
            "aten::mm": lambda a, b, **k: a @ b, "aten::view": lambda x, shape, **k: x.reshape(tuple(shape)),
            "aten::mul": lambda a, b, **k: a * b}


def _executor(dag, mode, weights=None):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor(family="tts", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode=mode)
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights, ex._component_name = weights or {}, "toy"
    return ex


# ───────────────────────── the PyTorch branch: compiled, op by op ─────────────────────────

def _compiled(dag):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    seq.bind_weights({"param::w": torch.from_numpy(W)})
    return seq, SymbolResolver(dag["symbolic_context"])


def _run_compiled(seq, resolver, durations):
    import torch
    x, d = torch.from_numpy(_x()), torch.tensor(durations)
    resolver.bind_from_inputs({"x": x, "d": d})
    seq.bind_symbols(resolver)
    seq.bind_inputs({"input::x": x, "input::d": d})
    seq.run()
    return seq.gather_outputs(["t::y"])["t::y"].numpy()


def test_the_compiled_sequence_binds_the_length_at_every_request():
    seq, resolver = _compiled(_graph())
    for durations in REQUESTS:
        np.testing.assert_array_equal(_run_compiled(seq, resolver, durations), _wanted(durations))


def test_an_op_by_op_run_binds_the_length_at_every_request():
    torch = pytest.importorskip("torch")
    ex = _executor(_graph(), "sequential", {"w": torch.from_numpy(W)})
    for durations in REQUESTS:
        out = ex.run({"x": torch.from_numpy(_x()), "d": torch.tensor(durations)})
        np.testing.assert_array_equal(np.asarray(next(iter(out.values()))), _wanted(durations))


@pytest.mark.parametrize("by", ["type", "uid"])
def test_a_function_given_to_the_compiled_op_afterwards_binds_the_length_it_makes(by):
    torch = pytest.importorskip("torch")
    seq, resolver = _compiled(_graph())
    given = lambda d, *a, **k: torch.repeat_interleave(d)          # noqa: E731
    seq.update_op_interceptors({"aten::repeat_interleave": given}) if by == "type" else \
        seq.update_op_uid_interceptors({MAKER: given})
    for durations in REQUESTS:
        np.testing.assert_array_equal(_run_compiled(seq, resolver, durations), _wanted(durations))


# ───────────────────────── the Triton branch: compiled, op by op ─────────────────────────

def _triton_steps(seq, durations):
    """The compiled sequence's own functions and resolvers, op after op, on host arrays: what `run` calls, without a card."""
    seq.bind_symbols({"input::x": _x(), "input::d": np.array(durations)})
    arena = seq._arena
    for tid, value in (("input::x", _x()), ("input::d", np.array(durations)), ("param::w", W)):
        arena[seq._tid_to_slot[tid]] = value
    for op in seq._ops:
        arena[op.output_slots[0]] = op.func(*op.args_resolver(arena))
    return arena[seq._tid_to_slot["t::y"]]


@pytest.mark.parametrize("given", ["before", "type", "uid", "swapped"])
def test_the_triton_sequence_binds_the_length_whoever_serves_the_op(given):
    from neurobrix.triton.sequence import TritonSequence
    seq = TritonSequence(_graph(), 0, stores_fp64=False)
    for kind, func in HOST_OPS.items():
        if given == "before" or kind != "aten::repeat_interleave":
            seq.register_op_interceptor(kind, func)
    seq.compile()
    maker = HOST_OPS["aten::repeat_interleave"]
    if given == "type":
        seq.register_op_interceptor("aten::repeat_interleave", maker)
    elif given == "uid":
        seq.register_op_uid_interceptor(MAKER, maker)
    elif given == "swapped":
        seq.update_op_uid_interceptors({MAKER: maker})
    for durations in REQUESTS:
        np.testing.assert_array_equal(_triton_steps(seq, durations), _wanted(durations))


class _HostDispatcher:
    """The op-by-op loop's dispatcher over host arrays."""

    def bind_inputs(self, inputs, tensors):
        return dict(inputs)

    def resolve_attr(self, attr):
        return attr["value"]

    def dispatch(self, op_type, args, attrs, op_uid=None, op_record=None):
        return HOST_OPS[op_type](*args)


def test_the_triton_loop_binds_the_length_at_every_request():
    ex = _executor(_graph(), "triton_sequential", {"w": W})
    for durations in REQUESTS:
        out = ex._run_triton_sequential_ops(_HostDispatcher(), {"input::x": _x(), "input::d": np.array(durations)}, 0)
        got = next(iter(out.values())) if isinstance(out, dict) else out
        np.testing.assert_array_equal(np.asarray(got), _wanted(durations))


def test_on_a_card_the_triton_sequence_answers_each_request_with_its_own_length(needs_device, declared_profile):
    pytest.importorskip("triton")
    from nbxtensor import DType, Tensor
    from nbxtensor.memory.allocator import DeviceAllocator
    DeviceAllocator.ensure_launch_device(0)
    from neurobrix.triton.sequence import TritonSequence
    seq = TritonSequence(_graph(), 0, DType.float32, stores_fp64=True)
    seq.register_op_interceptor("aten::repeat_interleave", lambda d, *a, **k: Tensor.from_numpy(
        np.repeat(np.arange(3), d.numpy())).to("cuda"))
    seq.compile()
    seq.bind_weights({"w": Tensor.from_numpy(W).to("cuda")})
    for durations in REQUESTS * 3:                       # enough runs of each length for a sequence to be recorded
        inputs = {"input::x": Tensor.from_numpy(_x()).to("cuda"), "input::d": Tensor.from_numpy(np.array(durations)).to("cuda")}
        seq.bind_symbols(inputs)
        seq.bind_inputs(inputs)
        seq.run()
        np.testing.assert_array_equal(seq.gather_outputs(["t::y"])["t::y"].numpy(), _wanted(durations))


# ───────────────────────── nothing replays, skips, shares or drops the op ─────────────────────────

def test_neither_branch_replays_a_recorded_sequence_whose_length_is_born_in_it(monkeypatch):
    from neurobrix.triton import replay
    from neurobrix.triton.sequence import TritonSequence
    seq, resolver = _compiled(_graph())
    _run_compiled(seq, resolver, REQUESTS[0])
    assert "known only when an op of the graph returned" in seq.eager_reason(None, None, None)
    said = []
    monkeypatch.setattr(replay, "_decline", lambda _seq, why: said.append(why))
    tri = TritonSequence(_graph(), 0, stores_fp64=False)
    tri.compile()
    assert replay.signature(tri) is None
    assert any("known only when an op of the graph returned" in why for why in said)


def test_the_invariant_partition_runs_the_op_that_makes_the_length():
    """`d` declared unchanged: the index of the kept tokens is computable once, and skipping it would leave the second
    run, whose symbols were cleared, without its length."""
    from neurobrix.core.optim.passes.invariant import DAG_KEY
    dag = _graph()
    dag[DAG_KEY] = ["input::d", "input::x"]
    seq, resolver = _compiled(dag)
    for durations in ([1, 2, 3], [1, 2, 3], [4, 0, 5]):
        np.testing.assert_array_equal(_run_compiled(seq, resolver, durations), _wanted(durations))


def _twin(dag, uid):
    """`dag` with a second op of the same work as the maker."""
    dag["ops"][uid] = copy.deepcopy(dag["ops"][MAKER])
    dag["ops"][uid]["output_tensor_ids"] = ["t::j"]
    dag["tensors"]["t::j"] = copy.deepcopy(dag["tensors"]["t::i"])
    return dag


def test_no_op_that_makes_a_length_is_shared_with_its_twin():
    dag = _twin(_graph(), "aten::repeat_interleave::9")
    dag["execution_order"].insert(0, "aten::repeat_interleave::9")
    dag["ops"]["aten::index_select::1"]["attributes"]["args"][2] = _t("t::j")
    dag["ops"]["aten::index_select::1"]["input_tensor_ids"][1] = "t::j"
    plan = plan_cse(dag)
    assert plan is None or MAKER not in str(plan), plan
    plain = copy.deepcopy(dag)                                  # the witness: the twins share where no length is made
    plain["symbolic_context"]["symbols"]["s1"]["source"] = "input::x::dim_0"
    assert MAKER in str(plan_cse(plain))


def test_an_op_whose_output_only_gives_a_length_is_not_dead():
    dag = _graph()
    dag["ops"]["aten::index_select::1"]["attributes"]["args"][2] = _t("input::k")
    dag["ops"]["aten::index_select::1"]["input_tensor_ids"][1] = "input::k"
    dag["tensors"]["input::k"] = copy.deepcopy(dag["tensors"]["t::i"])
    dag["input_tensor_ids"].append("input::k")
    assert plan_dead_code(dag) is None or MAKER not in str(plan_dead_code(dag))
    plain = copy.deepcopy(dag)
    plain["symbolic_context"]["symbols"]["s1"]["source"] = "input::x::dim_0"
    assert MAKER in str(plan_dead_code(plain))


def test_a_sequence_that_lost_the_op_is_refused_at_compile():
    dag = _graph()
    refuse_a_lost_length(dag, dag["execution_order"])
    with pytest.raises(ShapeResolutionError, match=r"'s1' \(frames\).*no longer runs that op"):
        refuse_a_lost_length(dag, dag["execution_order"][1:])
    from neurobrix.triton.sequence import TritonSequence
    lost = _graph()
    lost["execution_order"].remove(MAKER)
    with pytest.raises(ShapeResolutionError, match="no longer runs that op"):
        TritonSequence(copy.deepcopy(lost), 0, stores_fp64=False).compile()
    with pytest.raises(ShapeResolutionError, match="no longer runs that op"):
        _compiled(lost)


# ───────────────────────── what the resolver binds ─────────────────────────

def test_a_new_request_forgets_the_length_and_the_greatest_one_refuses_nothing():
    dag = _graph(most=4)
    r = SymbolResolver(dag["symbolic_context"])
    assert r.waits_for_an_op
    r.bind_from_inputs({"x": _x()})
    assert dict(r.bindings) == {"s0": 3}
    r.bind_from_output("aten::mm::2", np.zeros((8, 4)))         # another op's output binds nothing
    assert "s1" not in r.bindings
    r.bind_from_output(MAKER, np.zeros(9))                      # above the max the container sizes the plan with
    assert r.bindings["s1"] == 9
    r.bind_from_output(MAKER, (np.zeros(0),))                   # a mask that keeps nothing
    assert r.bindings["s1"] == 0
    r.bind_from_inputs({"x": _x()})
    assert "s1" not in r.bindings
    plain = SymbolResolver({"symbols": {"s0": dag["symbolic_context"]["symbols"]["s0"]}})
    assert not plain.waits_for_an_op


@pytest.mark.parametrize("result,said", [(None, "no tensor there"), ((), "no tensor there"), (np.float32(1), r"the shape \(\)")])
def test_an_output_without_the_axis_is_refused_by_name(result, said):
    r = SymbolResolver(_graph()["symbolic_context"])
    with pytest.raises(ShapeResolutionError, match=rf"'s1' \(frames\) is axis 0 of output 0 of '{MAKER}'.*{said}"):
        r.bind_from_output(MAKER, result)


# ───────────────────────── refused at load ─────────────────────────

def _symbol(dag, **kw):
    dag["symbolic_context"]["symbols"]["s1"].update(kw)


def _early(dag):
    dag["execution_order"].insert(0, dag["execution_order"].pop())


BAD = {
    "no source": (lambda g: _symbol(g, source=None), "neither an axis or a value of an input"),
    "another form": (lambda g: _symbol(g, source="t::i"), "neither an axis or a value of an input"),
    "a tensor that is no input": (lambda g: _symbol(g, source="t::i::dim_0"), "neither an axis or a value of an input"),
    "an absent input": (lambda g: _symbol(g, source="input::z::dim_0"), "the graph has no input 'input::z'"),
    "an absent op": (lambda g: _symbol(g, source="aten::nonzero::7::out_0::dim_0"), "runs no such op with an output 0"),
    "an op it does not run": (lambda g: g["execution_order"].remove(MAKER), "runs no such op with an output 0"),
    "an absent output": (lambda g: _symbol(g, source=f"{MAKER}::out_1::dim_0"), "runs no such op with an output 1"),
    "an axis that does not carry it": (lambda g: _symbol(g, source="aten::mm::2::out_0::dim_1"), "axis 1 of 't::h' does not carry it"),
    "an axis past the rank": (lambda g: _symbol(g, source=f"{MAKER}::out_0::dim_1"), "axis 1 of 't::i' does not carry it"),
    "no constraints": (lambda g: g["symbolic_context"]["symbols"]["s1"].pop("constraints"), "declares min = 0"),
    "no max": (lambda g: _symbol(g, constraints={"min": 0}), "declares min = 0"),
    "a min of one": (lambda g: _symbol(g, constraints={"min": 1, "max": None}), "declares min = 0"),
    "a max of its own length": (lambda g: _symbol(g, constraints={"min": 0, "max": {"type": "symbol", "id": "s1"}}),
                                "which the graph's inputs do not give"),
    "an extent of an input": (lambda g: g["tensors"]["input::x"]["symbolic_shape"].update(dims=[M, 4]), "is an extent of the input 'input::x'"),
    "read before it is made": (_early, "read by 'aten::view::3', which runs before"),
    "read by its own maker": (lambda g: g["ops"][MAKER]["attributes"]["args"].append(M), f"read by '{MAKER}', which runs before"),
}


@pytest.mark.parametrize("fault", BAD)
def test_a_length_nothing_can_give_is_refused_at_load(fault):
    refuse_unknown_sources(_graph(), "toy")
    dag = _graph()
    BAD[fault][0](dag)
    with pytest.raises(ShapeResolutionError, match="symbol 's1'.* of toy .*") as e:
        refuse_unknown_sources(dag, "toy")
    assert BAD[fault][1] in str(e.value)
    with pytest.raises(ShapeResolutionError, match="symbol 's1'"):
        _executor(dag, "triton_sequential")


# ───────────────────────── Prism: the plan, the pieces, the slices ─────────────────────────

def _prism(branch, module):
    import importlib
    return importlib.import_module(f"neurobrix.{branch}.prism.{module}")


def test_a_plan_is_sized_at_the_greatest_length_of_the_request():
    m = {"s0": 7}
    size_output_symbols(_graph(), m)
    assert m == {"s0": 7, "s1": 35}
    m = {"s0": 7}
    size_output_symbols(_graph(most=512), m)
    assert m["s1"] == 512 and unbounded_lengths({"toy": _graph(most=512)}) == ""
    m = {"s0": 7}
    size_output_symbols(_graph(most=None), m)
    assert m["s1"] == 6
    said = unbounded_lengths({"toy": _graph(most=None), "none": None})
    assert "s1 (frames) of toy" in said and MAKER in said and "planned at the 6" in said


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_profiler_sizes_the_length_from_the_request_s_own_extents(branch):
    P = _prism(branch, "profiler")
    for name in ("frames", "height"):                    # `height` is a field of a request, and this one gives none
        dag = _graph()
        _symbol(dag, name=name)
        symbol_map = P.ActivationProfiler(dag).build_symbol_map(P.InputConfig())
        assert symbol_map["s1"] == 5 * symbol_map["s0"]


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_piece_past_the_cut_is_handed_the_tensor_that_gives_the_length(branch):
    """The view alone in the last piece: it reads `t::h`, and its length from `t::i`, which no op of the piece reads."""
    LP = _prism(branch, "layer_partition")
    dag, order = _graph(), _graph()["execution_order"]
    first = LP.build_segment_graph(dag, LP.Segment(index=0, first_op=order[0], last_op=order[2], op_count=3, weight_bytes=0))
    last = LP.build_segment_graph(dag, LP.Segment(index=1, first_op=order[3], last_op=order[3], op_count=1, weight_bytes=0))
    assert set(first["output_tensor_ids"]) == {"t::i", "t::h"}
    assert set(last["input_tensor_ids"]) == {"input::t::h", "input::t::i"}
    assert first["symbolic_context"]["symbols"]["s1"]["source"] == f"{MAKER}::out_0::dim_0"
    table = last["symbolic_context"]["symbols"]
    assert table["s1"]["source"] == "input::t::i::dim_0" and table["s1"]["constraints"] == {"min": 0}
    refuse_unknown_sources(first)
    refuse_unknown_sources(last)
    assert dag == _graph()                                        # the graph it was cut from is untouched
    r = SymbolResolver(last["symbolic_context"])
    r.bind_from_inputs({"t::i": np.zeros(9), "t::h": np.zeros((9, 4))})
    assert r.bindings["s1"] == 9 and not r.waits_for_an_op


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_piece_that_reads_the_length_nowhere_does_not_carry_it(branch):
    LP = _prism(branch, "layer_partition")
    dag = _graph()
    dag["ops"]["aten::mul::4"] = {"op_type": "aten::mul", "attributes": {"args": [_t("input::x"), 2], "kwargs": {}},
                                  "input_tensor_ids": ["input::x"], "output_tensor_ids": ["t::z"]}
    dag["tensors"]["t::z"] = _spec((3, 4), (T, 4))
    dag["execution_order"].append("aten::mul::4")
    dag["output_tensor_ids"].append("t::z")
    seg = LP.build_segment_graph(dag, LP.Segment(index=1, first_op="aten::mul::4", last_op="aten::mul::4", op_count=1,
                                                 weight_bytes=0))
    assert set(seg["symbolic_context"]["symbols"]) == {"s0"} and seg["input_tensor_ids"] == ["input::x"]


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_tensor_that_gives_a_length_is_priced_alive_to_its_last_reader(branch):
    LP = _prism(branch, "layer_partition")
    dag = _graph()
    assert lengths_read(dag) == {uid: ["t::i"] for uid in dag["execution_order"][1:]}
    part = LP.LayerPartitioner(dag)
    assert part._last_use()["t::i"] == 3
    plain = copy.deepcopy(dag)
    plain["symbolic_context"]["symbols"]["s1"]["source"] = "input::x::dim_0"
    assert LP.LayerPartitioner(plain)._last_use()["t::i"] == 1
    held = 6 * 8                                                  # the index, int64, past its one tensor reader
    curve, without = part.live_activation_curve(), LP.LayerPartitioner(plain).live_activation_curve()
    assert (curve[2] - without[2], curve[3] - without[3]) == (held, 0)
    # parked between pieces: a piece holds it with the inputs its ops read, so the product alone holds 48 bytes more
    alone = 64 + 96 + 96                                           # its weight, its input, its output
    assert LP.LayerPartitioner(plain)._greedy_swapped(alone).fits
    assert "'aten::mm::2' holds" in part._greedy_swapped(alone + held - 1).refusal
    assert part._greedy_swapped(alone + held).fits


@pytest.mark.parametrize("branch", BRANCHES)
def test_no_stretch_slices_an_op_that_makes_or_reads_the_length(branch):
    CR = _prism(branch, "chunked_region")
    dag = _graph()
    waiting = CR.TokenAxis(dag, "s0").waiting
    assert waiting == set(dag["execution_order"])
    verdicts = CR.TokenAxis(dag, "s1").verdicts
    assert {v.kind for v in verdicts} == {CR.MIX}


@pytest.mark.parametrize("branch", BRANCHES)
def test_no_request_field_scales_a_length_the_graph_makes(branch):
    """`frames` is also what a video request calls its frame count: the length a duration predictor makes is not that."""
    S = _prism(branch, "solver")
    dag = _graph(most=None)
    asked = S.InputConfig(num_frames=60)
    assert S.PrismSolver()._scale_activations_to_request(types.SimpleNamespace(graph=dag, name="toy"), 1000, asked) == 1000
    dag["symbolic_context"]["symbols"]["s1"]["source"] = "input::x::dim_0"         # the witness: the request's own extent
    assert S.PrismSolver()._scale_activations_to_request(types.SimpleNamespace(graph=dag, name="toy"), 1000, asked) > 1000


def _container(root, dag):
    comp = root / "toy" / "components" / "model"
    (comp / "weights").mkdir(parents=True)
    (comp / "graph.json").write_text(json.dumps(dag))
    (comp / "profile.json").write_text(json.dumps({"config": {"creator_dtype": "float32"}}))
    (root / "toy" / "manifest.json").write_text(json.dumps({
        "nbx_container_version": "0.2", "model_name": "toy", "model_id": "toy/toy", "family": "audio",
        "flow": {"type": "forward_pass", "components": ["model"]}, "components": {"model": {"dtype": "float32"}}}))
    from neurobrix.nbx import NBXContainer
    return NBXContainer.load(str(root / "toy"))


def test_a_container_with_a_length_nothing_gives_is_refused_when_it_is_loaded(tmp_path):
    dag = _graph()
    _symbol(dag, constraints={"min": 0})
    with pytest.raises(ShapeResolutionError, match="symbol 's1' .* of model is made by"):
        _container(tmp_path, dag)


@pytest.mark.parametrize("most", [None, 512])
@pytest.mark.parametrize("branch", BRANCHES)
def test_a_plan_says_which_length_its_container_does_not_bound(branch, most, tmp_path, monkeypatch):
    import importlib
    from tests.unit.runtime.test_issue6_ada_windows_never_refused import _ada_12gb_profile_spec
    hm = importlib.import_module("nbxtensor.backend.host_memory" if branch == "triton" else "neurobrix.core.host_memory")
    S, loader, mb = _prism(branch, "solver"), _prism(branch, "loader"), _prism(branch, "memory_budget")
    spec = _ada_12gb_profile_spec()
    (tmp_path / f"{spec['id']}.yml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(loader, "HARDWARE_DIR", tmp_path)
    host = hm.MemoryState(total_mb=32768, available_mb=24576, source="injected: synthetic host")
    card = mb.DeviceReading(kind="device", capacity_mb=12000, free_mb=11694, own_context_mb=306, measured=True,
                            source="injected: synthetic card")
    monkeypatch.setattr(S, "memory_state", lambda: host)
    monkeypatch.setattr(hm, "memory_state", lambda: host)
    monkeypatch.setattr(_prism(branch, "host_footprint"), "process_footprint_now", lambda: 0)
    monkeypatch.setattr(S, "read_device_sharing", lambda _i: card)
    plan = S.PrismSolver().solve(_container(tmp_path, _graph(most=most)), loader.load_profile(spec["id"]), S.InputConfig(),
                                 mode="triton" if branch == "triton" else "compiled")
    assert ("s1 (frames) of model" in plan.selection_reason) == (most is None), plan.selection_reason
