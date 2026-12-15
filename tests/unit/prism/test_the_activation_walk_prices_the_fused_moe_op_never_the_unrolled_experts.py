"""The activation walk reads a declared MoE as the engines run it: the fused op, never the build's unrolled experts.

A traced MoE layer holds the vendor's per-expert unroll: the routed rows sorted by expert (`aten::index`), then one
slice per expert whose bounds are the build's routing - frozen by design, since the runtime's declared-MoE fusion
(`moe_fusion.detect_and_fuse_moe`) replaces the whole region with one `custom::moe_fused` op. The plan's activation
walk read the container's graph and evaluated those slices at the request: at one decode token the last expert's rows
(the routed rows less the build's start) are negative, and the compiled plan refused the model; the Triton plan priced
them at their build sizes. Both now walk the graph the solver fused (`_graph_as_executed`) and price the fused op's
own intermediates (`moe_fusion.fused_op_transient_bytes`).

What would this file do if the walk read the container's graph again? The compiled plan refuses (ZERO FALLBACK on the
last expert's slice) and the Triton plan profiles the region's ops: both turn red. If the fused op's intermediates
were not priced, the fused op's in-op figure below lacks them and turns red.

Run: PYTHONPATH=src python -m pytest tests/unit/prism/test_the_activation_walk_prices_the_fused_moe_op_never_the_unrolled_experts.py
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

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


def _traced_moe_layer():
    """One traced MoE layer as the vendor's per-expert loop leaves it: router, top-k, sort, the routed rows gathered,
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
                                   scalars=[K]), input_shapes=[[T, E]])),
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
          ("aten.add::0", _op("aten::add", ["x2", "moe2"], ["y"], parent="block.0"))]
    for tid, meta in t.items():
        meta["tensor_id"] = tid
    return {"tensors": t, "ops": dict(o), "execution_order": [u for u, _ in o],
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"],
            "symbolic_context": {"symbols": {"s0": {"name": "batch", "trace_value": B0, "source": "input::x::dim_0"},
                                             "s1": {"name": "seq_len", "trace_value": S0,
                                                    "source": "input::x::dim_1"}}}}


REGION = {"aten.index::0", "aten.slice::0", "aten.slice::1", "aten.cat::0", "aten.index_put::0", "aten.sum::0"}


def _branch(branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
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
    graph = _traced_moe_layer()
    comp = SimpleNamespace(graph=graph, weights_index={"tensors": {}}, name="model",
                           get_dominant_dtype=lambda: "float16")
    s = S.PrismSolver()
    s._mode, s._model_category, s._needs_kv_cache = mode, "llm", True
    # the decoder the flow decodes with: its captured step is priced too (compiled), at one token
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True, "component_name": "model"}
    one_token = P.InputConfig(batch_size=1, seq_len=1, dtype="float16", max_tokens=8)
    mem = s._compute_memory(_Container(), [comp], one_token, "float16", profile=L.load_profile("v100-32g"))["model"]
    assert mem.peak_op_uid == "moe_fused::block.0", mem.peak_op_uid
    if mode == "compiled":             # its captured decode step was priced, the fused op eager in it
        assert mem.sequence_graph_bytes > 0
    assert walked and not any(REGION & set(order) for order in walked), "an unrolled expert op was walked"
    assert "aten.slice::1" in graph["execution_order"], "the container's graph is never mutated by the plan"


@pytest.mark.parametrize("branch, mode", BRANCHES)
def test_the_fused_op_holds_its_routed_tokens_projections(branch, mode):
    S, P, _ = _branch(branch)
    from neurobrix.core.runtime.graph.moe_fusion import fused_op_transient_bytes
    s = S.PrismSolver.__new__(S.PrismSolver)
    s._read_lm_config = lambda container: {"num_experts": E, "norm_topk_prob": True}
    comp = SimpleNamespace(graph=_traced_moe_layer(), weights_index=None, name="model")
    fused = s._graph_as_executed(comp, _Container()).graph
    op = fused["ops"]["moe_fused::block.0"]
    request = P.InputConfig(batch_size=1, seq_len=64)
    prof = P.ActivationProfiler(fused)
    priced = prof.estimate_peak_memory(input_config=request, dtype_bytes=2)
    smap = prof.build_symbol_map(request)
    expected = fused_op_transient_bytes(op, lambda t: prof._resolve_shape(fused["tensors"][t], smap), 2)
    # the hidden state's rows at the request (the batch symbol as the walk binds it), at the output's width (float16)
    assert expected == smap["s0"] * smap["s1"] * K * (2 * F + H) * 2
    # its in-op figure: what is live before it, its output [tokens, H], and its own intermediates
    assert priced.peak_op_uid == "moe_fused::block.0"
    out_bytes = smap["s0"] * smap["s1"] * H * 2
    assert priced.peak_bytes == priced.live_before_op["moe_fused::block.0"] + out_bytes + expected
