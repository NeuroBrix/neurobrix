"""A routed layer that gathers its two stacked slabs by the routed ids, one `aten::bmm` per routed row, is the stacked
`custom::moe_fused` every dispatcher runs, and computes what its own ops computed.

If the rule were wrong, a layer whose ids are narrowed, whose rows are summed over the tokens or whose gated rows are
read elsewhere would be fused into another computation: each is refused by name here."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from neurobrix.core.runtime.expert_residency import routed_layers, stacked_layers
from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
from tests.unit.runtime.test_moe_grouped_mm_581_and_gelu import _MOE_TOKENS, _make_gemma_plain_router_581_dag

T, E, K, H, F = 5, 6, 2, 16, 12
N = T * K
GATE_UP, DOWN = "param::block.1.ffn.expert.ffn_gate_up", "param::block.1.ffn.expert.down"


def _s(value):
    return {"type": "scalar", "value": value}


def _l(value):
    return {"type": "list", "value": list(value)}


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _gathered(*, tokens=T, E=E, clamp=None, ids_as=None, w_shape=None, swap=False, sum_dim=1, act=("aten::gelu", "tanh"), escape=False,
              hidden="repeated", weights_turned=False, keepdim=False, wide_turned=False, down_gathered_first=False):
    """The layer as its container states it: the router of the grouped form, its experts gathered by index."""
    n, clamp = tokens * K, clamp or (0, E - 1)
    dag = _make_gemma_plain_router_581_dag(T=tokens, E=E, K=K, H=H, F_dim=F)
    last = dag["execution_order"].index("router.scale_mul") + 1
    order = dag["execution_order"] = dag["execution_order"][:last]
    ops = dag["ops"] = {u: dag["ops"][u] for u in order}
    made = {t for u in order for t in ops[u]["output_tensor_ids"]}
    tensors = dag["tensors"] = {t: m for t, m in dag["tensors"].items()
                                if t in made or t.startswith("param::") or t in ("hidden_in", "router_logits")}

    def add(uid, kind, inputs, shape, *rest, kwargs=None, dtype="float32", args=None, outputs=None):
        outs = outputs or [uid]
        for o in outs:
            tensors[o] = {"tensor_id": o, "shape": list(shape), "dtype": dtype, "is_parameter": False}
        ops[uid] = {
            "op_uid": uid, "op_type": kind, "input_tensor_ids": list(inputs), "output_tensor_ids": outs,
            "input_shapes": [tensors[i]["shape"] for i in inputs], "output_shapes": [list(shape)] * len(outs),
            "output_dtypes": [dtype] * len(outs), "parent_module": "block.1.ffn",
            "attributes": {"args": args or [*map(_t, inputs), *rest], "kwargs": kwargs or {}}}
        order.append(uid)
        return uid

    if hidden == "tiled":                       # the tokens in turn, k times, instead of each token k times
        add("lone", "aten::unsqueeze", ["hidden_in"], [1, tokens, H], _s(0))
        add("each", "aten::expand", ["lone"], [K, tokens, H], _l([K, tokens, H]))
        add("own", "aten::clone", ["each"], [K, tokens, H])
    else:
        add("lone", "aten::unsqueeze", ["hidden_in"], [tokens, 1, H], _s(1))
        add("each", "aten::expand", ["lone"], [tokens, K, H], _l([tokens, K, H]))
        add("own", "aten::clone", ["each"], [tokens, K, H])
    if hidden != "turned":
        add("rows", "aten::view", ["own"], [n, H], _l([n, H]))
    else:                                       # the k repeats of a token are no longer beside each other
        add("turned", "aten::transpose", ["own"], [K, tokens, H], _s(0), _s(1))
        add("rows", "aten::reshape", ["turned"], [n, H], _l([n, H]))
    if weights_turned:
        add("w_turned", "aten::transpose", ["w_scaled"], [K, tokens], _s(0), _s(1))
    add("w_flat", "aten::reshape", ["w_turned" if weights_turned else "w_scaled"], [n], _l([n]))
    add("i_flat", "aten::view", ["topk_i"], [n], _l([n]), dtype="int64")
    if ids_as:
        add("i_cast", "aten::_to_copy", ["i_flat"], [n], kwargs={"dtype": _s(f"torch.{ids_as}")}, dtype=ids_as)
    add("ids", "aten::clamp", ["i_cast" if ids_as else "i_flat"], [n], *map(_s, clamp), dtype=ids_as or "int64")
    first, second = (DOWN, GATE_UP) if swap else (GATE_UP, DOWN)

    def gather(uid, slab):
        add(uid, "aten::index", [slab, "ids"], [n, *tensors[slab]["shape"][1:]],
            args=[_t(slab), {"type": "tensor_tuple", "tensor_ids": ["ids"]}])
    if down_gathered_first:
        gather("out_sel", second)
    gather("in_sel", first)
    add("rows_col", "aten::unsqueeze", ["rows"], [n, H, 1], _s(-1))
    add("wide_col", "aten::bmm", ["in_sel", "rows_col"], [n, 2 * F, 1])
    half = [F, n] if wide_turned else [n, F]
    if wide_turned:                             # the halves of another reading of the same values
        add("wide", "aten::reshape", ["wide_col"], [2 * F, n], _l([2 * F, n]))
    else:
        add("wide", "aten::squeeze", ["wide_col"], [n, 2 * F], _s(-1))
    add("halves", "aten::split", ["wide"], half, _s(F), _s(0 if wide_turned else -1), outputs=["gate", "up"])
    kwargs = {"approximate": _s(act[1])} if act[1] else None
    add("acted", act[0], ["gate"], half, kwargs=kwargs)
    add("gated", "aten::mul", ["acted", "up"], half)
    if not down_gathered_first:
        gather("out_sel", second)
    if wide_turned:
        add("gated_col", "aten::reshape", ["gated"], [n, F, 1], _l([n, F, 1]))
    else:
        add("gated_col", "aten::unsqueeze", ["gated"], [n, F, 1], _s(-1))
    add("down_col", "aten::bmm", ["out_sel", "gated_col"], [n, H, 1])
    add("down_rows", "aten::squeeze", ["down_col"], [n, H], _s(-1))
    if w_shape:                                 # n values broadcast along the hidden axis
        add("w_col", "aten::view", ["w_flat"], w_shape, _l(w_shape))
    else:
        add("w_col", "aten::unsqueeze", ["w_flat"], [n, 1], _s(-1))
    add("scaled", "aten::mul", ["down_rows", "w_col"], [n, H])
    add("grouped", "aten::view", ["scaled"], [tokens, K, H], _l([tokens, K, H]))
    left = [tokens, H] if sum_dim in (1, -2) else [K, H]
    if keepdim:
        left.insert(1, 1)
    add("final_out", "aten::sum", ["grouped"], left, _l([sum_dim]), _s(keepdim))
    dag["output_tensor_ids"] = ["final_out"]
    if escape:
        add("elsewhere", "aten::neg", ["gated"], [n, F])
        dag["output_tensor_ids"].append("elsewhere")
    return dag


def test_the_slab_multiplied_first_is_the_gated_one_whichever_is_gathered_first():
    (plain,), (other,) = _fused(_gathered()), _fused(_gathered(down_gathered_first=True))
    assert other["attributes"]["stacked_experts"] == plain["attributes"]["stacked_experts"]


def _fused(dag, refusals=None):
    detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS, refusals=refusals)
    return [o for o in dag["ops"].values() if o["op_type"] == "custom::moe_fused"]


def test_the_gathered_layer_is_the_op_the_grouped_layer_is():
    dag = _gathered()
    grouped = _make_gemma_plain_router_581_dag(T=T, E=E, K=K, H=H, F_dim=F)
    (mine,), (other,) = _fused(dag), _fused(grouped)
    assert mine["attributes"]["stacked_experts"] == other["attributes"]["stacked_experts"]
    assert set(mine["attributes"]) == set(other["attributes"])
    for name in ("topk_indices_tid", "topk_weights_tid", "num_experts", "top_k"):
        assert mine["attributes"].get(name) == other["attributes"].get(name), name
    (key, _), = routed_layers(dag).items()
    assert not stacked_layers(dag)[key].transposed
    kinds = {o["op_type"] for o in dag["ops"].values()}
    assert not kinds & {"aten::bmm", "aten::index_select", "custom::indexed_bmm", "aten::split"}
    assert "router.scale_mul" in dag["ops"], "the graph's own final weights are still computed by it"


@pytest.mark.parametrize("act", [("aten::gelu", "tanh"), ("aten::silu", None)])
@pytest.mark.parametrize("sum_dim", [1, -2])
@pytest.mark.parametrize("tokens", [T, 1])
def test_the_fused_layer_computes_what_the_graph_computed(tokens, sum_dim, act):
    torch = pytest.importorskip("torch")
    from neurobrix.core.runtime.graph_weight_map import graph_weight_map
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    rng = np.random.default_rng(4053)
    plain = _gathered(tokens=tokens, sum_dim=sum_dim, act=act)
    fused = copy.deepcopy(plain)
    assert len(_fused(fused)) == 1
    weights = {t.split("::", 1)[1]: torch.from_numpy(rng.standard_normal(m["shape"]).astype(np.float32)) * 0.3
               for t, m in plain["tensors"].items() if t.startswith("param::")}
    fed = {"hidden_in": torch.from_numpy(rng.standard_normal((tokens, H)).astype(np.float32)),
           "router_logits": torch.from_numpy(rng.standard_normal((tokens, E)).astype(np.float32))}
    out = []
    for dag in (plain, fused):
        for tid, meta in dag["tensors"].items():
            if tid.startswith("param::"):
                meta.setdefault("weight_name", tid.split("::", 1)[1])
        seq = CompiledSequence(dag, torch.device("cpu"), torch.float32, amp_enabled=False)
        seq.compile()
        seq.bind_weights(graph_weight_map(weights, dag["tensors"], None)[0])
        seq.bind_inputs(fed)
        seq.run()
        out.append(seq.gather_outputs()["final_out"].clone())
    assert out[0].abs().max() > 0
    torch.testing.assert_close(out[1], out[0], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("change,reason", [
    (dict(clamp=(1, E - 1)), "do not gather exactly two stacked slabs"),
    (dict(clamp=(0, E - 2)), "do not gather exactly two stacked slabs"),
    (dict(hidden="turned"), "does not read each token's hidden state once per routed expert"),
    (dict(hidden="tiled"), "does not read each token's hidden state once per routed expert"),
    (dict(hidden="tiled", tokens=K), "does not read each token's hidden state once per routed expert"),
    (dict(sum_dim=0), "not weighted and summed over the k experts of each token"),
    (dict(sum_dim=0, tokens=K), "not weighted and summed over the k experts of each token"),
    (dict(keepdim=True), "not weighted and summed over the k experts of each token"),
    (dict(weights_turned=True), "not weighted and summed over the k experts of each token"),
    (dict(weights_turned=True, tokens=K), "do not reach the combine's weights"),
    (dict(wide_turned=True), "not split by one aten::split (found None)"),
    (dict(swap=True), "are not a gated pair of 6 experts"),
    (dict(escape=True), "gated escapes"),
    (dict(ids_as="float32"), "do not gather exactly two stacked slabs"),
    (dict(ids_as="int8", E=200), "do not gather exactly two stacked slabs"),
    (dict(tokens=H // K, w_shape=[1, H]), "not weighted and summed over the k experts of each token"),
])
def test_another_computation_is_refused_by_name(change, reason):
    assert reason in _refusal_of(_gathered(**change))


def test_slabs_that_are_not_a_gated_pair_are_refused_by_name():
    dag = _gathered()
    dag["tensors"][DOWN]["shape"] = [E, H, F + 1]
    assert "are not a gated pair of 6 experts" in _refusal_of(dag)


@pytest.mark.parametrize("held,experts", [("int64", E), ("int32", 200), ("int8", 128)])
def test_ids_cast_to_a_dtype_that_tells_every_expert_apart_are_the_same_ids(held, experts):
    assert len(_fused(_gathered(ids_as=held, E=experts))) == 1


def test_a_value_of_the_layer_that_the_graph_returns_is_refused_by_name():
    dag = _gathered()
    dag["output_tensor_ids"].append("gated")
    assert "gated escapes the grouped_mm block to the graph's outputs" in _refusal_of(dag)


@pytest.mark.parametrize("tid", ["w_flat", GATE_UP, DOWN])
def test_a_layer_of_two_dtypes_is_refused_by_name(tid):
    dag = _gathered()
    dag["tensors"][tid]["dtype"] = "float16"
    if tid == "w_flat":
        dag["tensors"]["w_scaled"]["dtype"] = "float16"
    assert "are not of one dtype" in _refusal_of(dag)


def _refusal_of(dag):
    said = {}
    try:
        assert not _fused(dag, said)
    except RuntimeError as refused:                         # a declared layer left unfused stops the load, by its name
        assert "do not gather" in str(refused) or "; gathered: " in str(refused)
    (reason,) = said.values()
    return reason.split("; gathered: ")[1]
