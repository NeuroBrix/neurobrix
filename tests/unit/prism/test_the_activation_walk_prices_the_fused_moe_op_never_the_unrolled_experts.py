"""The activation walk reads a declared MoE as the engines run it: the fused op, never the build's unrolled experts.

A built MoE layer holds the vendor's per-expert unroll: the routed rows sorted by expert (`aten::index`), then one
slice per expert whose bounds are the build's routing - frozen by design, since the runtime's declared-MoE fusion
(`moe_fusion.detect_and_fuse_moe`) replaces the whole region with one `custom::moe_fused` op. The plan's activation
walk read the container's graph and evaluated those slices at the request: at one decode token the last expert's rows
(the routed rows less the build's start) are negative, and the compiled plan refused the model; the Triton plan priced
them at their build sizes. Both now walk the graph the solver fused (`_graph_as_executed`) - the activation walk, the
op-level tiling check and the tiled peak - and price the fused op's own intermediates as each branch's executor holds
them (`expert_residency.fused_op_transient_bytes` with each profiler's `fused_moe_live_bytes`: the PyTorch expert loop,
the library's grouped passes and their sum over top_k), at the experts' width (`runtime_widths`, `experts_dtype`), with
the hidden state's cast to the experts' dtype priced as the op's operand copy when it reaches the op at another dtype.

What would this file do if the walk read the container's graph again? The compiled plan refuses (ZERO FALLBACK on the
last expert's slice) and the Triton plan profiles the region's ops: both turn red, in each pass that walks. If the
fused op's intermediates were not priced, or priced by another executor's live set, the in-op figure and the pinned
figures below turn red; if the fused op's width followed its fp32 routing scores, the width cell turns red.

Run: PYTHONPATH=src python -m pytest tests/unit/prism/test_the_activation_walk_prices_the_fused_moe_op_never_the_unrolled_experts.py
"""
from __future__ import annotations

import importlib
import importlib.util
from types import SimpleNamespace

import pytest

from tests.unit.decoder_facts import decoding

H, F, E, K = 128, 256, 2, 2           # hidden, expert intermediate size, experts, top-k
B0, S0 = 3, 4                          # the build's batch and sequence: 12 tokens, 24 routed rows
SPLIT = 20                             # the build's routing: expert 0 took sorted rows 0..20, expert 1 20..24
ROLES = ("ffn_gate", "up", "down")
BRANCHES = [("pytorch", "compiled"), ("triton", "triton")]


def _sym(i):
    return {"type": "symbol", "id": i, "trace": {"s0": B0, "s1": S0}[i]}


TOKENS = {"type": "mul", "left": _sym("s0"), "right": _sym("s1"), "trace": B0 * S0}
ROUTED = {"type": "mul", "left": TOKENS, "right": K, "trace": B0 * S0 * K}


def _t(shape, dims=None, dtype="float16", **kw):
    meta = {"shape": list(shape), "dtype": dtype, **kw}
    if dims is not None:
        meta["symbolic_shape"] = {"dims": dims, "concrete": list(shape)}
    return meta


def _op(kind, ins, outs, parent="block.0.ffn", scalars=(), **attrs):
    args = [{"type": "tensor", "tensor_id": t} for t in ins] + [{"type": "scalar", "value": v} for v in scalars]
    return {"op_type": kind, "input_tensor_ids": list(ins), "output_tensor_ids": list(outs),
            "attributes": {"args": args, "kwargs": {}, **attrs}, "parent_module": parent}


def _unrolled_moe_layer():
    """One built MoE layer as the vendor's per-expert loop leaves it: router, top-k, sort, the routed rows gathered,
    one frozen slice and SwiGLU per expert, the scatter back and the weighted sum, then the residual add."""
    T, R = B0 * S0, B0 * S0 * K
    t = {"input::x": _t([B0, S0, H], [_sym("s0"), _sym("s1"), H], is_input=True),
         "x2": _t([T, H], [TOKENS, H]),
         "param::block.0.ffn.router.weight": _t([E, H], is_parameter=True),
         "rt": _t([H, E]), "logits": _t([T, E], [TOKENS, E]), "scores": _t([T, E], [TOKENS, E], "float32"),
         "w": _t([T, K], [TOKENS, K], "float32"), "idx": _t([T, K], [TOKENS, K], "int64"),
         "flat": _t([R], [ROUTED], "int64"), "sorted": _t([R], [ROUTED], "int64"),
         "perm": _t([R], [ROUTED], "int64"), "tok": _t([R], [ROUTED], "int64"), "xs": _t([R, H], [ROUTED, H]),
         "cat": _t([R, H], [ROUTED, H]), "empty": _t([R, H], [ROUTED, H]), "back": _t([R, H], [ROUTED, H]),
         "v3": _t([T, K, H], [TOKENS, K, H]), "wu": _t([T, K, 1], [TOKENS, K, 1], "float32"),
         "prod": _t([T, K, H], [TOKENS, K, H], "float32"), "summed": _t([T, H], [TOKENS, H], "float32"),
         "moe": _t([T, H], [TOKENS, H]), "moe2": _t([T, H], [TOKENS, H]), "y": _t([T, H], [TOKENS, H])}
    o = [("aten.view::0", _op("aten::view", ["input::x"], ["x2"], parent="block.0")),
         ("aten.t::0", _op("aten::t", ["param::block.0.ffn.router.weight"], ["rt"], parent="block.0.ffn.router")),
         ("aten.mm::0", _op("aten::mm", ["x2", "rt"], ["logits"], parent="block.0.ffn.router")),
         ("aten._softmax::0", _op("aten::_softmax", ["logits"], ["scores"], parent="block.0.ffn.router")),
         ("aten.topk::0", dict(_op("aten::topk", ["scores"], ["w", "idx"], parent="block.0.ffn.router",
                                   scalars=[K, -1, True, True]), input_shapes=[[T, E]])),
         ("aten.view::1", _op("aten::view", ["idx"], ["flat"])),
         ("aten.sort::0", _op("aten::sort", ["flat"], ["sorted", "perm"])),
         ("aten.floor_divide::0", _op("aten::floor_divide", ["perm"], ["tok"], scalars=[K])),
         ("aten.index::0", _op("aten::index", ["x2", "tok"], ["xs"]))]
    outs = []
    for e, (lo, hi) in enumerate(((0, SPLIT), (SPLIT, R))):
        rows = hi - lo
        # the build's routing: the last expert's extent is the routed rows less its start, negative at one token
        dim = rows if e == 0 else {"type": "sub", "left": ROUTED, "right": lo, "trace": rows}
        s = f"rows{e}"
        t[s] = _t([rows, H], [dim, H])
        o.append((f"aten.slice::{e}", _op("aten::slice", ["xs"], [s], scalars=[0, lo, hi], dim=0, start=lo, end=hi)))
        wt = {}
        for role, shape in zip(ROLES, ([F, H], [F, H], [H, F])):
            p = f"param::block.0.ffn.expert.{e}.{role}.weight"
            t[p], t[f"{p}.T"] = _t(shape, is_parameter=True), _t(shape[::-1])
            o.append((f"aten.t::{e}{role}", _op("aten::t", [p], [f"{p}.T"])))
            wt[role] = f"{p}.T"
        for name, width in (("g", F), ("a", F), ("u", F), ("m", F), ("d", H)):
            t[f"{name}{e}"] = _t([rows, width], [dim, width])
        o += [(f"aten.mm::{e}g", _op("aten::mm", [s, wt["ffn_gate"]], [f"g{e}"])),
              (f"aten.silu::{e}", _op("aten::silu", [f"g{e}"], [f"a{e}"])),
              (f"aten.mm::{e}u", _op("aten::mm", [s, wt["up"]], [f"u{e}"])),
              (f"aten.mul::{e}", _op("aten::mul", [f"a{e}", f"u{e}"], [f"m{e}"])),
              (f"aten.mm::{e}d", _op("aten::mm", [f"m{e}", wt["down"]], [f"d{e}"]))]
        outs.append(f"d{e}")
    o += [("aten.cat::0", _op("aten::cat", outs, ["cat"])),
          ("aten.empty_like::0", _op("aten::empty_like", ["cat"], ["empty"])),
          ("aten.index_put::0", _op("aten::index_put", ["empty", "perm", "cat"], ["back"])),
          ("aten.view::2", _op("aten::view", ["back"], ["v3"])),
          ("aten.unsqueeze::0", _op("aten::unsqueeze", ["w"], ["wu"], scalars=[-1])),
          ("aten.mul::9", _op("aten::mul", ["v3", "wu"], ["prod"])),
          ("aten.sum::0", _op("aten::sum", ["prod"], ["summed"], scalars=[1])),
          ("aten._to_copy::0", _op("aten::_to_copy", ["summed"], ["moe"])),
          ("aten.view::3", _op("aten::view", ["moe"], ["moe2"])),
          ("aten.add::0", _op("aten::add", ["x2", "moe2"], ["y"], parent="block.0", scalars=[1]))]
    for tid, meta in t.items():
        meta["tensor_id"] = tid
    return {"tensors": t, "ops": dict(o), "execution_order": [u for u, _ in o],
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"],
            "symbolic_context": {"symbols": {"s0": {"name": "batch", "trace_value": B0, "source": "input::x::dim_0"},
                                             "s1": {"name": "seq_len", "trace_value": S0,
                                                    "source": "input::x::dim_1"}}}}


REGION = {"aten.index::0", "aten.slice::0", "aten.slice::1", "aten.cat::0", "aten.index_put::0", "aten.sum::0"}


def _needs_torch(branch):
    """The PyTorch branch's cells need torch installed; an installed torch that fails to import fails them."""
    if branch == "pytorch" and importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed: the PyTorch branch's Prism is not importable on this host")


def _branch(branch):
    _needs_torch(branch)
    return (importlib.import_module(f"neurobrix.{branch}.prism.solver"),
            importlib.import_module(f"neurobrix.{branch}.prism.profiler"),
            importlib.import_module(f"neurobrix.{branch}.prism.loader"))


class _Container:
    cache_path = None

    def get_shard_sizes(self):
        return {}

    def get_manifest(self):
        return {"family": "multimodal"}


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_a_declared_moe_is_profiled_at_one_token_as_its_fused_op(branch, mode, monkeypatch):
    S, P, L = _branch(branch)
    walked = []                        # the op order of every activation walk the plan makes
    real_walk = P.ActivationProfiler.estimate_peak_memory
    monkeypatch.setattr(P.ActivationProfiler, "estimate_peak_memory",
                        lambda self, *a, **k: walked.append(list(self.execution_order)) or real_walk(self, *a, **k))
    graph = _unrolled_moe_layer()
    comp = SimpleNamespace(graph=graph, weights_index={"tensors": {}}, name="model")
    s = S.PrismSolver()
    s._mode, s._model_category, s._needs_kv_cache = mode, "llm", True
    # the decoder the flow decodes with: its captured step is priced too (compiled), at one token
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True, "component_name": "model"}
    kv = {"kind": "kv", "layers": 1, "kv_heads": 1, "k_dim": H, "v_dim": H, "window": 64}
    s._flow_topology = lambda container: {**decoding("vlm", "model"), "state": {"model": [kv]}}
    s._component_dtypes = {"model": "float16"}      # what solve() resolves before it prices the memory
    one_token = P.InputConfig(batch_size=1, seq_len=1, max_tokens=8)
    mem = s._compute_memory(_Container(), [comp], one_token, profile=L.load_profile("v100-32g"),
                            component_dtypes={"model": "float16"})["model"]
    assert mem.peak_op_uid == "moe_fused::block.0", mem.peak_op_uid
    if mode == "compiled":             # its captured decode step was priced, the fused op eager in it
        assert mem.sequence_graph_bytes > 0
    assert walked and not any(REGION & set(order) for order in walked), "an unrolled expert op was walked"
    assert "aten.slice::1" in graph["execution_order"], "the container's graph is never mutated by the plan"


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_the_fused_op_holds_what_its_branch_executor_holds(branch, mode):
    S, P, _ = _branch(branch)
    s = S.PrismSolver.__new__(S.PrismSolver)
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True}
    comp = SimpleNamespace(graph=_unrolled_moe_layer(), weights_index=None, name="model")
    fused = s._graph_as_executed(comp, _Container()).graph
    op = fused["ops"]["moe_fused::block.0"]
    request = P.InputConfig(batch_size=1, seq_len=64)
    prof = P.ActivationProfiler(fused)
    priced = prof.estimate_peak_memory(input_config=request, dtype_bytes=2)
    smap = prof.build_symbol_map(request)
    tokens = smap["s0"] * smap["s1"]
    held = prof.fused_moe_transient_bytes(op, smap, None)
    # the hidden state's rows at the request (the batch symbol as the walk binds it), at the output's width (float16)
    assert held == _live_set(P, branch)(tokens, K, E, H, F, 2)
    # its in-op figure: what is live before it, its output [tokens, H], and its own intermediates
    assert priced.peak_op_uid == "moe_fused::block.0"
    out_bytes = tokens * H * 2
    assert priced.peak_bytes == priced.live_before_op["moe_fused::block.0"] + out_bytes + held


def _live_set(P, branch):
    return P.fused_moe_live_bytes if branch == "pytorch" else (
        lambda *dims: P.fused_moe_live_bytes(*dims, dtype="float16"))


def _routing_bytes(tokens, top_k, experts):
    """The PyTorch loop's routing, held through it: scores fp32 and four int64 tables per routed row, the counts and
    boundaries [experts] int64, the compiled engine's fp32 router copy [tokens, experts]."""
    return tokens * top_k * 36 + 16 * experts + 4 * tokens * experts


@pytest.mark.parametrize("top_k, experts, rows", [
    # one routed expert per token: one expert takes every token, nothing of a previous expert beside it - the scatter
    # (input, gate, up, expert_out, the weighted product, the scores) peaks: tokens x (2F + 3H + 1)
    (1, 8, lambda T, Hd, Fd: T * (2 * Fd + 3 * Hd + 1)),
    # two experts, top-2: each takes every token; the down product of the second (input, gate, up, gate*up,
    # expert_out: 3F + 2H) beside the first's expert_out and scores (H + 1)
    (2, 2, lambda T, Hd, Fd: T * (3 * Fd + 2 * Hd) + T * (Hd + 1)),
])
def test_the_pytorch_expert_loop_holds_one_expert_and_the_previous_ones_rebound_tensors(top_k, experts, rows):
    _needs_torch("pytorch")
    P = importlib.import_module("neurobrix.pytorch.prism.profiler")
    # compiled_sequence.py `moe_fused` loop / graph_executor_torch.py `_run_experts`: fp32, 4096 tokens, H 4096, F 1024
    T, Hd, Fd = 4096, 4096, 1024
    got = P.fused_moe_live_bytes(T, top_k, experts, Hd, Fd, 4)
    assert got == rows(T, Hd, Fd) * 4 + _routing_bytes(T, top_k, experts)
    assert got >= T * (2 * Fd + 3 * Hd) * 4         # the scatter's own live set, 224 MiB: never under it


@pytest.mark.parametrize("tokens, top_k, experts, hidden, inter, dtype, width, padded", [
    # 64 tokens, top-2 of 2 experts: n = 128 routed rows, block 16: min(128 x 16, 128 + 2 x 15) = 158 -> 160 rows
    (64, 2, 2, 128, 256, "float32", 4, 160),
    # a layer of H 2048, F 1408, top-6 of 64 experts, bf16 at 1 024 tokens: n = 6 144, min(98 304, 6 144 + 64 x 15)
    # = 7 104 rows; its peak 136.18 MiB, the down product's moment alone 104.18
    (1024, 6, 64, 2048, 1408, "bfloat16", 2, 7104),
    # the same layer routed top-1: n = 1 024, min(16 384, 1 024 + 960) = 1 984 rows; the sum copies nothing
    (1024, 1, 64, 2048, 1408, "bfloat16", 2, 1984),
])
def test_the_triton_grouped_passes_hold_the_aligned_rows_four_intermediates_the_down_product_and_the_sum(
        tokens, top_k, experts, hidden, inter, dtype, width, padded):
    P = importlib.import_module("neurobrix.triton.prism.profiler")
    n = tokens * top_k
    # nbxtensor moe_fused.py `_three_passes`: gate_out, up_out [padded, F] (:388, :391), silu (:394), the SwiGLU
    # product (:395), down_out [padded, H] (:397) alive until it returns; its last step `sum_wrapper(result, dim=1)`
    # (:400-401, reduction_wrappers.py :400-403) copies the routed rows [n, H] contiguous when top_k > 1 and
    # allocates its fp32 accumulator [tokens, H] while the five live; moe_wrappers.py `moe_align_block_size`
    # (:416-427): sorted ids [padded], block experts [padded / 16], the padded count [1], int64; `_shape_and_route`:
    # the flat expert ids int64 and the scores in the experts' dtype, one per routed row
    passes = padded * (4 * inter + hidden) * width
    reduce = (n * hidden * width if top_k > 1 else 0) + 4 * tokens * hidden
    expected = passes + reduce + 8 * (padded + padded // 16 + 1) + n * (8 + width)
    assert P.fused_moe_live_bytes(tokens, top_k, experts, hidden, inter, width, dtype=dtype) == expected


def test_a_fused_op_with_no_dtype_at_the_request_is_refused_by_name():
    P = importlib.import_module("neurobrix.triton.prism.profiler")
    graph = _unrolled_moe_layer()
    op = {"op_type": "custom::moe_fused", "output_tensor_ids": ["nodtype"], "attributes": {}}
    graph["tensors"]["nodtype"] = {"shape": [1, H]}
    prof = P.ActivationProfiler(graph)
    with pytest.raises(ValueError, match=r"output 'nodtype' has no dtype at this request"):
        prof.fused_moe_transient_bytes(op, {}, {"nodtype": 2})


def test_an_expert_tensor_with_no_shape_is_refused_by_name():
    from neurobrix.core.runtime.expert_residency import fused_op_transient_bytes
    op = {"op_type": "custom::moe_fused", "attributes": {
        "hidden_states_tid": "x", "expert_up_weight_ids": ["w::stacked::up::0"], "top_k": 2, "num_experts": 2}}
    shapes = {"x": [8, H]}
    with pytest.raises(ValueError, match=r"first up projection 'w::stacked::up::0', which has no shape"):
        fused_op_transient_bytes(op, lambda t: shapes.get(t, []), 2, lambda *dims: 0)


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_the_fused_op_is_written_at_its_experts_width_not_its_routing_scores(branch, mode):
    S, P, L = _branch(branch)
    s = S.PrismSolver()
    s._mode = mode
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True}
    comp = s._graph_as_executed(SimpleNamespace(graph=_unrolled_moe_layer(), weights_index=None, name="model"),
                                _Container())
    op = comp.graph["ops"]["moe_fused::block.0"]
    assert any(comp.graph["tensors"][t]["dtype"] == "float32" for t in op["input_tensor_ids"]), "fp32 scores read"
    prof = P.ActivationProfiler(comp.graph)
    widths = s._activation_widths(comp, _Container(), prof, P.InputConfig(batch_size=1, seq_len=8), "float16",
                                  L.load_profile("v100-32g"))
    assert widths[op["output_tensor_ids"][0]] == 2


@pytest.mark.parametrize("hidden_dtype, cast", [("float32", 2), ("float16", None)], ids=["fp32-hidden", "at-experts"])
@pytest.mark.parametrize("branch, mode", BRANCHES + [("triton", "compiled")])     # the Triton Prism's ATen rules too
def test_a_hidden_state_at_another_dtype_than_the_experts_is_priced_as_its_cast_copy(branch, mode, hidden_dtype,
                                                                                    cast):
    S, P, L = _branch(branch)
    s = S.PrismSolver()
    s._mode = mode
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True}
    comp = s._graph_as_executed(SimpleNamespace(graph=_unrolled_moe_layer(), weights_index=None, name="model"),
                                _Container())
    op = comp.graph["ops"]["moe_fused::block.0"]
    hidden = op["attributes"]["hidden_states_tid"]
    for tid in ("input::x", hidden):                            # an fp32 residual stream into fp16 experts: the
        comp.graph["tensors"][tid]["dtype"] = hidden_dtype      # input enters at its built width, its view keeps it
    prof = P.ActivationProfiler(comp.graph)
    widths = s._activation_widths(comp, _Container(), prof, P.InputConfig(batch_size=1, seq_len=8), "float16",
                                  L.load_profile("v100-32g"))
    made = widths.casts.get("moe_fused::block.0", [])
    # the executors hold the hidden state cast to the experts' dtype through the op (library `_shape_and_route`,
    # the compiled closure and the sequential `_moe_fused` `.to(w_dtype)`): [tokens, H] at the experts' width
    assert made == ([(hidden, cast)] if cast else [])
    # the expert cards' reserve prices the op as the walk does: its activations at their runtime widths, its own
    # intermediates and that copy
    smap = prof.build_symbol_map(P.InputConfig(batch_size=1, seq_len=8))
    s._executed_graphs, s._request_sizing = {"model": comp.graph}, {"model": (smap, 2, widths)}
    tokens = smap["s0"] * smap["s1"]
    acts = [t for t in op["input_tensor_ids"] + op["output_tensor_ids"]
            if not comp.graph["tensors"][t].get("is_parameter")]
    numel = {t: tokens * (H if t in (hidden, op["output_tensor_ids"][0]) else E) for t in acts}
    expected = (sum(numel[t] * widths[t] for t in acts) + prof.fused_moe_transient_bytes(op, smap, widths)
                + (tokens * H * cast if cast else 0))
    assert s._moe_op_reserve_mb("model", [SimpleNamespace(op_uid="moe_fused::block.0")]) * 2 ** 20 == expected


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_an_expert_card_reserve_reads_the_fused_op_s_activations_at_their_runtime_widths(branch, mode):
    S, P, _ = _branch(branch)
    s = S.PrismSolver.__new__(S.PrismSolver)
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True}
    fused = s._graph_as_executed(SimpleNamespace(graph=_unrolled_moe_layer(), weights_index=None, name="model"),
                                 _Container()).graph
    op = fused["ops"]["moe_fused::block.0"]
    prof = P.ActivationProfiler(fused)
    smap = prof.build_symbol_map(P.InputConfig(batch_size=1, seq_len=64))
    tokens = smap["s0"] * smap["s1"]

    class _Widths(dict):            # experts run wider than built (fp32 compute over fp16 weights): output at 4 B
        casts = {}
    widths = _Widths({t: 4 for t in fused["tensors"]})
    acts = [t for t in op["input_tensor_ids"] + op["output_tensor_ids"] if not fused["tensors"][t].get("is_parameter")]
    io = sum(tokens * (E if fused["tensors"][t]["dtype"] == "float32" and t != op["output_tensor_ids"][0]
                       and t != op["attributes"]["hidden_states_tid"] else H) * 4 for t in acts)
    assert prof.fused_moe_reserve_bytes("moe_fused::block.0", smap, widths) == (
        io + prof.fused_moe_transient_bytes(op, smap, widths))


def _planned(branch, mode, monkeypatch):
    """A solver with the unrolled layer as its one component, and the op orders every activation walk reads."""
    S, P, L = _branch(branch)
    walked = []
    real_walk = P.ActivationProfiler.estimate_peak_memory
    monkeypatch.setattr(P.ActivationProfiler, "estimate_peak_memory",
                        lambda self, *a, **k: walked.append(list(self.execution_order)) or real_walk(self, *a, **k))
    comp = SimpleNamespace(graph=_unrolled_moe_layer(), weights_index={"tensors": {}}, name="model")
    s = S.PrismSolver()
    s._mode, s._model_category, s._needs_kv_cache = mode, "llm", True
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True, "component_name": "model"}
    s._neural_components = [comp]
    s._component_dtypes = {"model": "float16"}
    return s, comp, walked, P.InputConfig(batch_size=1, seq_len=1, max_tokens=8), \
        L.load_profile("v100-32g")


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_the_op_level_tiling_check_walks_the_fused_graph(branch, mode, monkeypatch):
    s, comp, walked, one_token, profile = _planned(branch, mode, monkeypatch)
    device = profile.devices[0].get_device_string()
    s._detect_op_level_tiling_pairs(_Container(), [comp], {"model": SimpleNamespace(device=device, memory_mb=64)},
                                    profile, one_token)
    assert walked and not any(REGION & set(order) for order in walked), "an unrolled expert op was walked"


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_the_tiled_peak_sits_at_the_fused_op(branch, mode, monkeypatch):
    s, comp, walked, one_token, profile = _planned(branch, mode, monkeypatch)
    plan = SimpleNamespace(fusion_pairs=[], tiled_ops=[], residual_chains=[], inplace_adds=[], conv3d_chunks=[])
    _bytes, at = s._tiled_peak_bytes(_Container(), "model", plan, profile, one_token)
    assert at == "moe_fused::block.0", at
    assert walked and not any(REGION & set(order) for order in walked), "an unrolled expert op was walked"


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_an_expert_card_reserves_its_branch_executor_s_live_set(branch, mode):
    S, P, _ = _branch(branch)
    s = S.PrismSolver.__new__(S.PrismSolver)
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True}
    fused = s._graph_as_executed(SimpleNamespace(graph=_unrolled_moe_layer(), weights_index=None, name="model"),
                                 _Container()).graph
    smap = P.ActivationProfiler(fused).build_symbol_map(P.InputConfig(batch_size=1, seq_len=64))
    s._executed_graphs, s._request_sizing = {"model": fused}, {"model": (smap, 2, {})}
    reserve = s._moe_op_reserve_mb("model", [SimpleNamespace(op_uid="moe_fused::block.0")])
    tokens = smap["s0"] * smap["s1"]
    # the op's activations as built (float16): the hidden state and the output [tokens, H], the fp32 routing scores
    # [tokens, E], beside what its executor holds
    io = tokens * H * 2 * 2 + tokens * E * 4
    assert reserve * 2 ** 20 == io + _live_set(P, branch)(tokens, K, E, H, F, 2)


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_every_later_size_of_the_plan_is_read_on_the_fused_graph(branch, mode, monkeypatch):
    """The list of components a solve keeps is the one its time estimate and its hand-over sizes read: on the unrolled
    graph the last expert's rows are negative at one token, and the plan of a good container was refused."""
    S, P, L = _branch(branch)
    work = importlib.import_module(f"neurobrix.{branch}.prism.work")

    class Listed(Exception):
        pass

    def stop(self, container):
        raise Listed
    monkeypatch.setattr(S.PrismSolver, "_declared_vae_scale", stop)       # the first step after the list is kept
    unrolled = _unrolled_moe_layer()
    container = _Container()
    container.get_neural_components = lambda: [SimpleNamespace(graph=unrolled, weights_index=None, name="model")]
    s = S.PrismSolver()
    s._mode = mode
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True, "component_name": "model"}
    request = P.InputConfig(batch_size=1, seq_len=1, max_tokens=8)
    with pytest.raises(Listed):
        s.solve(container, L.load_profile("v100-32g"), request)
    s._input_config = request
    smap = P.ActivationProfiler(unrolled).build_symbol_map(request)
    assert s._component_output_bytes("model") == smap["s0"] * smap["s1"] * H * 2
    works, runs, _prompt, err = work.build_estimate_works(
        s, container, request, {"model": ("once", 1)}, None, None, [], set(), P.ActivationProfiler,
        {"model": "float16"})
    assert err is None and runs == {"model": 1} and works["model"].flops > 0
    assert "aten.slice::1" in unrolled["execution_order"], "the container's graph is never mutated by the plan"
