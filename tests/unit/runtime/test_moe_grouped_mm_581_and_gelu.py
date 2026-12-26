"""Tests for transformers 5.8.1 grouped_mm_experts_forward recognition, plain router
with per_expert_scale, and MoE gate activations (silu / gelu / gelu_tanh) on PyTorch and Triton.

Compatible with both `nbx_t214` (PyTorch + Triton) and `nbx_notorch` (zero Torch).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional
import pytest

from neurobrix.core.runtime.graph.moe_fusion import (
    detect_and_fuse_moe,
    read_moe_activation,
    unfused_routers,
)

_MOE_TOKENS = {
    "experts": "expert",
    "layers": "block",
    "mlp": "ffn",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}


def _add_grouped_mm_581_ops(
    ops: Dict[str, Any],
    tensors: Dict[str, Any],
    order: List[str],
    *,
    hidden_in_tid: str,
    indices_tid: str,
    weights_tid: str,
    w_in_tid: str,
    w_out_tid: str,
    T: int,
    E: int,
    K: int,
    H: int,
    F_dim: int,
    act_op: str = "aten::silu",
    act_approximate: Optional[str] = None,
    use_div_floor: bool = False,
    floor_divisor: Optional[int] = None,
    use_reshape_weight_col: bool = False,
    include_sentinel: bool = True,
    dtype: str = "float32",
    parent: str = "block.1.ffn",
) -> str:
    """Append the exact 29-op transformers 5.8.1 grouped_mm_experts_forward subgraph."""
    S = T * K
    div_k = K if floor_divisor is None else floor_divisor

    def add_tensor(tid, shape, dt=dtype, is_param=False):
        tensors[tid] = {"tensor_id": tid, "shape": list(shape), "dtype": dt, "is_parameter": is_param}

    def add_op(uid, op_type, inputs, outputs, out_shapes, out_dtypes=None, attrs=None):
        if out_dtypes is None:
            out_dtypes = [dtype] * len(outputs)
        for ot, sh, dt in zip(outputs, out_shapes, out_dtypes):
            add_tensor(ot, sh, dt)
        a = dict(attrs or {})
        if "args" not in a:
            a["args"] = [{"type": "tensor", "tensor_id": t} for t in inputs]
        a.setdefault("kwargs", {})
        ops[uid] = {
            "op_uid": uid,
            "op_type": op_type,
            "input_tensor_ids": list(inputs),
            "output_tensor_ids": list(outputs),
            "input_shapes": [tensors[t]["shape"] for t in inputs],
            "output_shapes": [list(s) for s in out_shapes],
            "output_dtypes": list(out_dtypes),
            "attributes": a,
            "parent_module": parent,
        }
        order.append(uid)

    # 1-2: flatten indices and weights
    add_op("gmm.view_idx", "aten::view", [indices_tid], ["flat_idx"], [[S]], ["int64"],
           attrs={"args": [{"type": "tensor", "tensor_id": indices_tid}, {"type": "list", "value": [-1]}]})
    add_op("gmm.view_w", "aten::view", [weights_tid], ["flat_w"], [[S]], [dtype],
           attrs={"args": [{"type": "tensor", "tensor_id": weights_tid}, {"type": "list", "value": [-1]}]})
    # 3: sort expert ids
    add_op("gmm.sort0", "aten::sort", ["flat_idx"], ["expert_ids_g", "perm"], [[S], [S]], ["int64", "int64"])
    # 4: perm // k
    if use_div_floor:
        add_op("gmm.floor_div", "aten::div", ["perm"], ["tok_ids"], [[S]], ["int64"],
               attrs={"args": [{"type": "tensor", "tensor_id": "perm"}, {"type": "scalar", "value": div_k}],
                      "kwargs": {"rounding_mode": "floor"}})
    else:
        add_op("gmm.floor_div", "aten::floor_divide", ["perm"], ["tok_ids"], [[S]], ["int64"],
               attrs={"args": [{"type": "tensor", "tensor_id": "perm"}, {"type": "scalar", "value": div_k}]})
    # 5-6: gather hidden states and weights
    add_op("gmm.idx_h", "aten::index", [hidden_in_tid, "tok_ids"], ["sel_h_g"], [[S, H]])
    add_op("gmm.idx_w", "aten::index", ["flat_w", "perm"], ["sel_w_g"], [[S]])
    # 7-9: histc + cumsum offsets
    add_op("gmm.to_copy", "aten::_to_copy", ["expert_ids_g"], ["ids_i32"], [[S]], ["int32"])
    add_op("gmm.histc", "aten::histc", ["ids_i32"], ["counts"], [[E]], ["int32"],
           attrs={"args": [{"type": "tensor", "tensor_id": "ids_i32"}, {"type": "scalar", "value": E},
                           {"type": "scalar", "value": 0}, {"type": "scalar", "value": E - 1}]})
    add_op("gmm.cumsum", "aten::cumsum", ["counts"], ["offsets"], [[E]], ["int32"],
           attrs={"args": [{"type": "tensor", "tensor_id": "counts"}, {"type": "scalar", "value": 0}]})

    gmm0_in_tid = "sel_h_g"
    if include_sentinel:
        # 10-13: EP sentinel guard
        add_op("gmm.ge", "aten::ge", ["expert_ids_g"], ["sent_raw"], [[S]], ["bool"],
               attrs={"args": [{"type": "tensor", "tensor_id": "expert_ids_g"}, {"type": "scalar", "value": E}]})
        add_op("gmm.unsq_sent", "aten::unsqueeze", ["sent_raw"], ["sent_mask"], [[S, 1]], ["bool"],
               attrs={"args": [{"type": "tensor", "tensor_id": "sent_raw"}, {"type": "scalar", "value": -1}], "dim": -1})
        add_op("gmm.clamp", "aten::clamp", ["expert_ids_g"], ["clamped_ids"], [[S]], ["int64"],
               attrs={"args": [{"type": "tensor", "tensor_id": "expert_ids_g"}], "kwargs": {"max": E - 1}})
        add_op("gmm.mf_in", "aten::masked_fill", ["sel_h_g", "sent_mask"], ["sel_h_masked"], [[S, H]],
               attrs={"args": [{"type": "tensor", "tensor_id": "sel_h_g"},
                               {"type": "tensor", "tensor_id": "sent_mask"},
                               {"type": "scalar", "value": 0.0}]})
        gmm0_in_tid = "sel_h_masked"

    # 14-15: transpose W_in + grouped_mm 0
    add_op("gmm.t_in", "aten::transpose", [w_in_tid], ["w_in_t"], [[E, H, 2 * F_dim]],
           attrs={"args": [{"type": "tensor", "tensor_id": w_in_tid}, {"type": "scalar", "value": -2}, {"type": "scalar", "value": -1}],
                  "dim0": -2, "dim1": -1})
    add_op("gmm.gmm0", "aten::_grouped_mm", [gmm0_in_tid, "w_in_t", "offsets"], ["gmm0_out"], [[S, 2 * F_dim]])
    # 16-18: split + activation + mul
    add_op("gmm.split", "aten::split", ["gmm0_out"], ["gate_h", "up_h"], [[S, F_dim], [S, F_dim]],
           attrs={"args": [{"type": "tensor", "tensor_id": "gmm0_out"}, {"type": "scalar", "value": F_dim}, {"type": "scalar", "value": -1}],
                  "split_size": F_dim, "dim": -1})
    act_attrs: Dict[str, Any] = {"args": [{"type": "tensor", "tensor_id": "gate_h"}], "kwargs": {}}
    if act_approximate is not None:
        act_attrs["kwargs"]["approximate"] = act_approximate
    add_op("gmm.act", act_op, ["gate_h"], ["act_gate"], [[S, F_dim]], attrs=act_attrs)
    add_op("gmm.mul_glu", "aten::mul", ["act_gate", "up_h"], ["glu_out"], [[S, F_dim]])
    # 19-20: transpose W_out + grouped_mm 1
    add_op("gmm.t_out", "aten::transpose", [w_out_tid], ["w_out_t"], [[E, F_dim, H]],
           attrs={"args": [{"type": "tensor", "tensor_id": w_out_tid}, {"type": "scalar", "value": -2}, {"type": "scalar", "value": -1}],
                  "dim0": -2, "dim1": -1})
    add_op("gmm.gmm1", "aten::_grouped_mm", ["glu_out", "w_out_t", "offsets"], ["gmm1_out"], [[S, H]])
    # 21-23: unsqueeze weight + mul + masked_fill
    if use_reshape_weight_col:
        add_op("gmm.w_col", "aten::view", ["sel_w_g"], ["sel_w_col"], [[S, 1]],
               attrs={"args": [{"type": "tensor", "tensor_id": "sel_w_g"}, {"type": "list", "value": [S, 1]}]})
    else:
        add_op("gmm.w_col", "aten::unsqueeze", ["sel_w_g"], ["sel_w_col"], [[S, 1]],
               attrs={"args": [{"type": "tensor", "tensor_id": "sel_w_g"}, {"type": "scalar", "value": -1}], "dim": -1})
    add_op("gmm.mul_w", "aten::mul", ["gmm1_out", "sel_w_col"], ["weighted_raw"], [[S, H]])
    unsort_in_tid = "weighted_raw"
    if include_sentinel:
        add_op("gmm.mf_out", "aten::masked_fill", ["weighted_raw", "sent_mask"], ["weighted_masked"], [[S, H]],
               attrs={"args": [{"type": "tensor", "tensor_id": "weighted_raw"},
                               {"type": "tensor", "tensor_id": "sent_mask"},
                               {"type": "scalar", "value": 0.0}]})
        unsort_in_tid = "weighted_masked"
    # 24-26: empty_like + arange + index_put for inv_perm
    add_op("gmm.empty_like", "aten::empty_like", ["perm"], ["inv_buf"], [[S]], ["int64"])
    add_op("gmm.arange", "aten::arange", [], ["ar_s"], [[S]], ["int64"],
           attrs={"args": [{"type": "scalar", "value": S}]})
    add_op("gmm.index_put", "aten::index_put", ["inv_buf", "perm", "ar_s"], ["inv_perm"], [[S]], ["int64"],
           attrs={"args": [{"type": "tensor", "tensor_id": "inv_buf"},
                           {"type": "tensor_tuple", "tensor_ids": ["perm"]},
                           {"type": "tensor", "tensor_id": "ar_s"}],
                  "kwargs": {"accumulate": False}})
    # 27-29: unsort + view + sum
    add_op("gmm.unsort", "aten::index", [unsort_in_tid, "inv_perm"], ["unsorted_out"], [[S, H]])
    add_op("gmm.unflat", "aten::view", ["unsorted_out"], ["unflat_out"], [[T, K, H]],
           attrs={"args": [{"type": "tensor", "tensor_id": "unsorted_out"}, {"type": "list", "value": [T, K, H]}]})
    add_op("gmm.sum", "aten::sum", ["unflat_out"], ["final_out"], [[T, H]],
           attrs={"args": [{"type": "tensor", "tensor_id": "unflat_out"}, {"type": "list", "value": [1]}], "dim": [1]})
    return "final_out"


def _make_gemma_plain_router_581_dag(
    *,
    T: int = 5,
    E: int = 6,
    K: int = 2,
    H: int = 16,
    F_dim: int = 12,
    act_op: str = "aten::gelu",
    act_approximate: Optional[str] = "tanh",
    use_div_floor: bool = False,
    floor_divisor: Optional[int] = None,
    use_reshape_weight_col: bool = False,
    include_sentinel: bool = True,
    dtype: str = "float32",
) -> Dict[str, Any]:
    """Build a Gemma4TextRouter (softmax -> topk -> div(sum) -> mul(per_expert_scale[idx])) + 5.8.1 grouped_mm DAG."""
    ops: Dict[str, Any] = {}
    tensors: Dict[str, Any] = {}
    order: List[str] = []

    def add_tensor(tid, shape, dt=dtype, is_param=False):
        tensors[tid] = {"tensor_id": tid, "shape": list(shape), "dtype": dt, "is_parameter": is_param}

    def add_op(uid, op_type, inputs, outputs, out_shapes, out_dtypes=None, attrs=None):
        if out_dtypes is None:
            out_dtypes = [dtype] * len(outputs)
        for ot, sh, dt in zip(outputs, out_shapes, out_dtypes):
            add_tensor(ot, sh, dt)
        a = dict(attrs or {})
        if "args" not in a:
            a["args"] = [{"type": "tensor", "tensor_id": t} for t in inputs]
        a.setdefault("kwargs", {})
        ops[uid] = {
            "op_uid": uid,
            "op_type": op_type,
            "input_tensor_ids": list(inputs),
            "output_tensor_ids": list(outputs),
            "input_shapes": [tensors[t]["shape"] for t in inputs],
            "output_shapes": [list(s) for s in out_shapes],
            "output_dtypes": list(out_dtypes),
            "attributes": a,
            "parent_module": "block.1.ffn",
        }
        order.append(uid)

    add_tensor("hidden_in", [T, H], dtype)
    add_tensor("router_logits", [T, E], dtype)
    add_tensor("param::block.1.ffn.router.per_expert_scale", [E], dtype, is_param=True)
    add_tensor("param::block.1.ffn.expert.ffn_gate_up", [E, 2 * F_dim, H], dtype, is_param=True)
    add_tensor("param::block.1.ffn.expert.down", [E, H, F_dim], dtype, is_param=True)

    # Gemma4TextRouter: softmax -> topk -> div(sum) -> mul(per_expert_scale[top_k_index])
    add_op("router.softmax", "aten::_softmax", ["router_logits"], ["router_probs"], [[T, E]],
           attrs={"args": [{"type": "tensor", "tensor_id": "router_logits"}, {"type": "scalar", "value": -1}, {"type": "scalar", "value": False}],
                  "dim": -1, "half_to_float": False})
    add_op("router.topk", "aten::topk", ["router_probs"], ["topk_w", "topk_i"], [[T, K], [T, K]], [dtype, "int64"],
           attrs={"args": [{"type": "tensor", "tensor_id": "router_probs"}, {"type": "scalar", "value": K}, {"type": "scalar", "value": -1},
                           {"type": "scalar", "value": True}, {"type": "scalar", "value": True}]})
    add_op("router.sum", "aten::sum", ["topk_w"], ["topk_sum"], [[T, 1]],
           attrs={"args": [{"type": "tensor", "tensor_id": "topk_w"}, {"type": "list", "value": [-1]}, {"type": "scalar", "value": True}],
                  "dim": [-1], "keepdim": True})
    add_op("router.div", "aten::div", ["topk_w", "topk_sum"], ["w_norm"], [[T, K]])
    add_op("router.scale_idx", "aten::index", ["param::block.1.ffn.router.per_expert_scale", "topk_i"], ["scale_sel"], [[T, K]],
           attrs={"args": [{"type": "tensor", "tensor_id": "param::block.1.ffn.router.per_expert_scale"},
                           {"type": "tensor_tuple", "tensor_ids": ["topk_i"]}]})
    add_op("router.scale_mul", "aten::mul", ["w_norm", "scale_sel"], ["w_scaled"], [[T, K]])

    exit_tid = _add_grouped_mm_581_ops(
        ops, tensors, order,
        hidden_in_tid="hidden_in", indices_tid="topk_i", weights_tid="w_scaled",
        w_in_tid="param::block.1.ffn.expert.ffn_gate_up",
        w_out_tid="param::block.1.ffn.expert.down",
        T=T, E=E, K=K, H=H, F_dim=F_dim,
        act_op=act_op, act_approximate=act_approximate,
        use_div_floor=use_div_floor, floor_divisor=floor_divisor,
        use_reshape_weight_col=use_reshape_weight_col, include_sentinel=include_sentinel,
        dtype=dtype,
    )
    return {
        "ops": ops,
        "tensors": tensors,
        "execution_order": order,
        "input_tensor_ids": ["hidden_in", "router_logits"],
        "output_tensor_ids": [exit_tid],
    }


def _make_choice_score_581_dag(
    *,
    T: int = 5,
    E: int = 8,
    K: int = 2,
    H: int = 16,
    F_dim: int = 12,
    act_op: str = "aten::silu",
    act_approximate: Optional[str] = None,
    dtype: str = "float32",
) -> Dict[str, Any]:
    """Build a choice_score router + 5.8.1 29-op grouped_mm_experts_forward DAG (GLM-4.7-Flash form)."""
    ops: Dict[str, Any] = {}
    tensors: Dict[str, Any] = {}
    order: List[str] = []

    def add_tensor(tid, shape, dt=dtype, is_param=False):
        tensors[tid] = {"tensor_id": tid, "shape": list(shape), "dtype": dt, "is_parameter": is_param}

    def add_op(uid, op_type, inputs, outputs, out_shapes, out_dtypes=None, attrs=None):
        if out_dtypes is None:
            out_dtypes = [dtype] * len(outputs)
        for ot, sh, dt in zip(outputs, out_shapes, out_dtypes):
            add_tensor(ot, sh, dt)
        a = dict(attrs or {})
        if "args" not in a:
            a["args"] = [{"type": "tensor", "tensor_id": t} for t in inputs]
        a.setdefault("kwargs", {})
        ops[uid] = {
            "op_uid": uid,
            "op_type": op_type,
            "input_tensor_ids": list(inputs),
            "output_tensor_ids": list(outputs),
            "input_shapes": [tensors[t]["shape"] for t in inputs],
            "output_shapes": [list(s) for s in out_shapes],
            "output_dtypes": list(out_dtypes),
            "attributes": a,
            "parent_module": "block.1.ffn",
        }
        order.append(uid)

    add_tensor("hidden_in", [T, H], dtype)
    add_tensor("router_logits", [T, E], dtype)
    add_tensor("param::block.1.ffn.router.e_score_correction_bias", [E], dtype, is_param=True)
    add_tensor("param::block.1.ffn.expert.ffn_gate_up", [E, 2 * F_dim, H], dtype, is_param=True)
    add_tensor("param::block.1.ffn.expert.down", [E, H, F_dim], dtype, is_param=True)

    add_op("c.sig", "aten::sigmoid", ["router_logits"], ["sig_out"], [[T, E]])
    add_op("c.add", "aten::add", ["sig_out", "param::block.1.ffn.router.e_score_correction_bias"], ["biased"], [[T, E]],
           attrs={"kwargs": {"alpha": 1}})
    add_op("c.topk", "aten::topk", ["biased"], ["tk_v", "tk_i"], [[T, K], [T, K]], [dtype, "int64"],
           attrs={"args": [{"type": "tensor", "tensor_id": "biased"}, {"type": "scalar", "value": K}, {"type": "scalar", "value": -1},
                           {"type": "scalar", "value": True}, {"type": "scalar", "value": False}]})
    add_op("c.gather", "aten::gather", ["sig_out", "tk_i"], ["gathered_w"], [[T, K]],
           attrs={"args": [{"type": "tensor", "tensor_id": "sig_out"}, {"type": "scalar", "value": 1}, {"type": "tensor", "tensor_id": "tk_i"}],
                  "dim": 1})
    add_op("c.sum", "aten::sum", ["gathered_w"], ["w_sum"], [[T, 1]],
           attrs={"args": [{"type": "tensor", "tensor_id": "gathered_w"}, {"type": "list", "value": [-1]}, {"type": "scalar", "value": True}],
                  "dim": [-1], "keepdim": True})
    add_op("c.div", "aten::div", ["gathered_w", "w_sum"], ["w_renorm"], [[T, K]])
    add_op("c.scale", "aten::mul", ["w_renorm"], ["w_scaled"], [[T, K]],
           attrs={"args": [{"type": "tensor", "tensor_id": "w_renorm"}, {"type": "scalar", "value": 1.5}]})

    exit_tid = _add_grouped_mm_581_ops(
        ops, tensors, order,
        hidden_in_tid="hidden_in", indices_tid="tk_i", weights_tid="w_scaled",
        w_in_tid="param::block.1.ffn.expert.ffn_gate_up",
        w_out_tid="param::block.1.ffn.expert.down",
        T=T, E=E, K=K, H=H, F_dim=F_dim,
        act_op=act_op, act_approximate=act_approximate, dtype=dtype,
    )
    return {
        "ops": ops,
        "tensors": tensors,
        "execution_order": order,
        "input_tensor_ids": ["hidden_in", "router_logits"],
        "output_tensor_ids": [exit_tid],
    }


# ---------------------------------------------------------------------------
# 1. Pure graph fusion tests (zero Torch: run in nbx_t214 AND nbx_notorch)
# ---------------------------------------------------------------------------

def test_case_a_choice_score_581_silu_fuses_cleanly():
    dag = _make_choice_score_581_dag(act_op="aten::silu")
    assert len(dag["execution_order"]) == 7 + 29
    detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)
    assert unfused_routers(dag) == []
    moe_ops = [dag["ops"][u] for u in dag["execution_order"] if dag["ops"][u]["op_type"] == "custom::moe_fused"]
    assert len(moe_ops) == 1
    attrs = moe_ops[0]["attributes"]
    assert attrs["activation"] == "silu"
    assert attrs["routing_from_graph"] == "choice_score"
    assert attrs["choice_routing"]["routed_scaling_factor"] == pytest.approx(1.5)
    assert len(dag["execution_order"]) == 1


@pytest.mark.parametrize("approx,expected_act", [("tanh", "gelu_tanh"), ("none", "gelu"), (None, "gelu")])
@pytest.mark.parametrize("use_div_floor,use_reshape_col", [(False, False), (True, True)])
def test_case_b_gemma_plain_router_581_gelu_fuses_and_keeps_per_expert_scale(
    approx, expected_act, use_div_floor, use_reshape_col
):
    dag = _make_gemma_plain_router_581_dag(
        act_op="aten::gelu",
        act_approximate=approx,
        use_div_floor=use_div_floor,
        use_reshape_weight_col=use_reshape_col,
    )
    detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)
    assert unfused_routers(dag) == []
    moe_uids = [u for u in dag["execution_order"] if dag["ops"][u]["op_type"] == "custom::moe_fused"]
    assert len(moe_uids) == 1
    attrs = dag["ops"][moe_uids[0]]["attributes"]
    assert attrs["activation"] == expected_act
    assert attrs["gate_scores_tid"] is None
    assert attrs["norm_topk_prob"] is False
    assert attrs["topk_indices_tid"] == "topk_i"
    assert attrs["topk_weights_tid"] == "w_scaled"
    # Router ops (including per_expert_scale indexing and mul) MUST remain in graph before custom::moe_fused
    for kept in ("router.softmax", "router.topk", "router.sum", "router.div", "router.scale_idx", "router.scale_mul"):
        assert kept in dag["ops"]
        assert dag["execution_order"].index(kept) < dag["execution_order"].index(moe_uids[0])
    # All 29 grouped_mm ops are absorbed
    assert not any(u.startswith("gmm.") for u in dag["ops"])


def test_wrong_floor_divide_divisor_is_refused():
    dag = _make_gemma_plain_router_581_dag(K=2, floor_divisor=3)
    with pytest.raises(RuntimeError, match="floor_divide"):
        detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)


def test_sentinel_mask_refused_when_indices_not_bounded_by_topk_over_E():
    from neurobrix.core.runtime.graph.moe_choice_fusion import _verify_indices_bounded_by_topk
    from neurobrix.core.runtime.graph.moe_fusion import Declined

    # External input (no topk producer) -> refused
    err = _verify_indices_bounded_by_topk({}, {"ext_idx": {"shape": [4, 2]}}, {}, "ext_idx", E=6, declined_cls=Declined)
    assert isinstance(err, Declined) and "sentinel mask" in err.reason

    # topk over wrong expert dim (E_scores=8 != E=6) -> refused
    ops = {
        "tk": {
            "op_type": "aten::topk",
            "input_tensor_ids": ["scores"],
            "output_tensor_ids": ["tk_v", "tk_i"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": "scores"}, {"type": "scalar", "value": 2}, {"type": "scalar", "value": -1}]},
        }
    }
    tensors = {"scores": {"shape": [4, 8]}, "tk_i": {"shape": [4, 2]}}
    err2 = _verify_indices_bounded_by_topk(ops, tensors, {"tk_i": "tk"}, "tk_i", E=6, declined_cls=Declined)
    assert isinstance(err2, Declined) and "does not bound ids" in err2.reason


def test_unsupported_graph_activation_and_strict_reader_refusals():
    # aten::relu in grouped_mm split -> refused by name
    dag_relu = _make_gemma_plain_router_581_dag(act_op="aten::relu", act_approximate=None)
    with pytest.raises(RuntimeError, match="aten::relu"):
        detect_and_fuse_moe(dag_relu, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)

    # aten::gelu with unknown approximate -> refused by name
    dag_bad_gelu = _make_gemma_plain_router_581_dag(act_op="aten::gelu", act_approximate="bogus_approx")
    with pytest.raises(RuntimeError, match="bogus_approx"):
        detect_and_fuse_moe(dag_bad_gelu, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)

    # Strict attribute reader: missing or unknown activation -> ValueError
    with pytest.raises(ValueError, match="activation"):
        read_moe_activation({}, "moe_fused::block.0")
    with pytest.raises(ValueError, match="unknown"):
        read_moe_activation({"activation": "unknown"}, "moe_fused::block.0")


# ---------------------------------------------------------------------------
# 2. Triton branch delegation & strict activation checks (zero Torch)
# ---------------------------------------------------------------------------

def test_triton_execute_moe_fused_and_held_forward_activation_without_torch(monkeypatch):
    import neurobrix.triton.moe as tr_moe

    seen = []

    def fake_fused_moe(*args, **kwargs):
        seen.append(kwargs)
        return "TRITON_OK"

    monkeypatch.setattr(tr_moe, "fused_moe", fake_fused_moe)
    for act in ("silu", "gelu", "gelu_tanh"):
        res = tr_moe.execute_moe_fused(
            None, "hs", [], [], [], 2, 4,
            norm_topk_prob=False, topk_indices="idx", topk_weights="w",
            activation=act,
        )
        assert res == "TRITON_OK"
    assert [c["activation"] for c in seen] == ["silu", "gelu", "gelu_tanh"]

    with pytest.raises(ValueError, match="unknown"):
        tr_moe.execute_moe_fused(None, "hs", [], [], [], 2, 4, activation="unknown")


def test_triton_sequential_and_compiled_require_activation_and_forward_it(monkeypatch):
    from neurobrix.triton.core.runtime.graph_executor_triton import _execute_moe_fused_triton_sequential
    from neurobrix.triton.sequence import TritonSequence
    import neurobrix.triton.moe as tr_moe

    # Missing activation -> ValueError in triton sequential
    with pytest.raises(ValueError, match="activation"):
        _execute_moe_fused_triton_sequential(SimpleNamespace(_expert_cards=None, _expert_store=None), {
            "gate_scores_tid": None, "topk_indices_tid": "i", "topk_weights_tid": "w",
            "hidden_states_tid": "h", "expert_gate_weight_ids": ["g0"], "expert_up_weight_ids": ["u0"],
            "expert_down_weight_ids": ["d0"], "top_k": 2, "num_experts": 1, "norm_topk_prob": False,
        }, {})

    # Forwarding activation in triton sequential
    captured = {}
    monkeypatch.setattr(tr_moe, "execute_moe_fused", lambda **kw: captured.update(kw) or "SEQ_OK")
    res = _execute_moe_fused_triton_sequential(
        SimpleNamespace(_expert_cards=None, _expert_store=None),
        {
            "gate_scores_tid": None, "topk_indices_tid": "i", "topk_weights_tid": "w",
            "hidden_states_tid": "h", "expert_gate_weight_ids": ["g0"], "expert_up_weight_ids": ["u0"],
            "expert_down_weight_ids": ["d0"], "top_k": 2, "num_experts": 1, "norm_topk_prob": False,
            "activation": "gelu_tanh",
        },
        {"i": "ti", "w": "tw", "h": "th", "g0": "wg", "u0": "wu", "d0": "wd"},
    )
    assert res == "SEQ_OK" and captured["activation"] == "gelu_tanh"

    # Missing activation -> ValueError in TritonSequence._compile_moe_fused_op
    seq = TritonSequence.__new__(TritonSequence)
    seq._tid_to_slot = {"h": 0, "i": 1, "w": 2, "g0": 3, "u0": 4, "d0": 5}
    with pytest.raises(ValueError, match="activation"):
        seq._compile_moe_fused_op("moe_fused::block.0", {
            "op_type": "custom::moe_fused",
            "output_tensor_ids": ["out"],
            "attributes": {
                "gate_scores_tid": None, "topk_indices_tid": "i", "topk_weights_tid": "w",
                "hidden_states_tid": "h", "expert_gate_weight_ids": ["g0"], "expert_up_weight_ids": ["u0"],
                "expert_down_weight_ids": ["d0"], "top_k": 2, "num_experts": 1, "norm_topk_prob": False,
            },
        }, ())


# ---------------------------------------------------------------------------
# 3. PyTorch numerical parity vs vendor grouped_mm_experts_forward oracle
# ---------------------------------------------------------------------------

def _vendor_grouped_mm_experts_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, activation: str):
    """Exact CPU reference matching transformers 5.8.1 grouped_mm_experts_forward."""
    import torch
    import torch.nn.functional as F

    T, H = hidden_states.shape
    K = top_k_index.shape[-1]
    E = gate_up_proj.shape[0]
    F_dim = down_proj.shape[-1]

    flat_idx = top_k_index.view(-1)
    flat_w = top_k_weights.view(-1)
    expert_ids_g, perm = flat_idx.sort()
    token_ids = perm // K
    sel_h = hidden_states[token_ids]
    sel_w = flat_w[perm]

    # EP sentinel guard (no-op for valid topk ids in [0, E))
    sentinel_mask = (expert_ids_g >= E).unsqueeze(-1)
    sel_h = sel_h.masked_fill(sentinel_mask, 0.0)

    out_g = torch.zeros_like(sel_h)
    for e in range(E):
        m = expert_ids_g == e
        if not m.any():
            continue
        x = sel_h[m]
        gu = x @ gate_up_proj[e].t()
        gate, up = gu.split(F_dim, dim=-1)
        if activation == "silu":
            act = F.silu(gate)
        elif activation == "gelu":
            act = F.gelu(gate, approximate="none")
        elif activation == "gelu_tanh":
            act = F.gelu(gate, approximate="tanh")
        else:
            raise ValueError(activation)
        out_g[m] = (act * up) @ down_proj[e].t()

    weighted = (out_g * sel_w.unsqueeze(-1)).masked_fill(sentinel_mask, 0.0)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=perm.device)
    unsorted = weighted[inv_perm]
    return unsorted.view(T, K, H).sum(dim=1)


@pytest.mark.parametrize("T", [1, 5])
@pytest.mark.parametrize("act_op,approx,act_name", [
    ("aten::silu", None, "silu"),
    ("aten::gelu", "none", "gelu"),
    ("aten::gelu", "tanh", "gelu_tanh"),
])
def test_pytorch_gemma_plain_router_compiled_sequential_and_host_match_vendor_oracle(T, act_op, approx, act_name):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore
    from neurobrix.pytorch.core.runtime.graph_executor_torch import execute_moe_fused

    torch.manual_seed(1234 + T)
    E, K, H, F_dim = 6, 2, 16, 12
    hidden = torch.randn(T, H, dtype=torch.float32)
    logits = torch.randn(T, E, dtype=torch.float32)
    # Deliberately non-uniform per_expert_scale so losing it causes a large error
    per_expert_scale = torch.tensor([0.25, 2.40, 0.40, 3.10, 0.75, 1.85], dtype=torch.float32)
    w_in = torch.randn(E, 2 * F_dim, H, dtype=torch.float32) * 0.2
    w_out = torch.randn(E, H, F_dim, dtype=torch.float32) * 0.2

    # Vendor Gemma4TextRouter + grouped_mm_experts_forward oracle
    probs = F.softmax(logits, dim=-1)
    tk_w, tk_i = torch.topk(probs, k=K, dim=-1)
    tk_w_norm = tk_w / tk_w.sum(dim=-1, keepdim=True)
    tk_w_scaled = tk_w_norm * per_expert_scale[tk_i]
    oracle = _vendor_grouped_mm_experts_forward(hidden, tk_i, tk_w_scaled, w_in, w_out, act_name)

    # Confirm non-uniform per_expert_scale actually changes output significantly
    oracle_unscaled = _vendor_grouped_mm_experts_forward(hidden, tk_i, tk_w_norm, w_in, w_out, act_name)
    assert (oracle - oracle_unscaled).abs().max().item() > 1e-2

    # Fuse the full 5.8.1 DAG
    dag = _make_gemma_plain_router_581_dag(
        T=T, E=E, K=K, H=H, F_dim=F_dim, act_op=act_op, act_approximate=approx, dtype="float32",
    )
    detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)
    moe_uid = next(u for u in dag["execution_order"] if dag["ops"][u]["op_type"] == "custom::moe_fused")
    moe_op = dag["ops"][moe_uid]

    weights_dict = {
        "param::block.1.ffn.router.per_expert_scale": per_expert_scale,
        "param::block.1.ffn.expert.ffn_gate_up": w_in,
        "param::block.1.ffn.expert.down": w_out,
    }

    # 1. PyTorch CompiledSequence execution of the fused DAG (router ops + custom::moe_fused)
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32, amp_enabled=False)
    seq.compile()
    seq.bind_weights(weights_dict)
    seq.bind_inputs({"hidden_in": hidden, "router_logits": logits})
    seq.run()
    compiled_out = seq.gather_outputs()["final_out"]
    torch.testing.assert_close(compiled_out, oracle, atol=1e-5, rtol=1e-5)

    # 2. PyTorch sequential execute_moe_fused
    fake_self = SimpleNamespace(
        _ctx=SimpleNamespace(
            tensor_store={
                "hidden_in": hidden,
                "topk_i": tk_i,
                "w_scaled": tk_w_scaled,
                **weights_dict,
            },
            tensors_metadata=dag["tensors"],
            weights=weights_dict,
        )
    )
    seq_out = execute_moe_fused(fake_self, moe_op)
    torch.testing.assert_close(seq_out, oracle, atol=1e-5, rtol=1e-5)

    # 3. TorchExpertStore.run_host_expert (CPU host expert path)
    host_store = TorchExpertStore.__new__(TorchExpertStore)
    host_store._release = None
    host_store.cpu_experts = 0
    host_store.host_compute_max_tokens = 8
    host_out = torch.zeros_like(hidden)
    flat_i = tk_i.flatten()
    sorted_e, perm = flat_i.sort()
    tok_ids = perm // K
    for e in range(E):
        m = sorted_e == e
        if not m.any():
            continue
        pos = m.nonzero(as_tuple=False).squeeze(-1)
        triple = (w_in[e, :F_dim], w_in[e, F_dim:], w_out[e])
        host_store.run_host_expert(
            triple, hidden, tok_ids[pos], tk_w_scaled.flatten()[perm[pos]].unsqueeze(-1),
            torch.float32, torch.device("cpu"), host_out, lambda t, _d: t, act_name,
        )
    torch.testing.assert_close(host_out, oracle, atol=1e-5, rtol=1e-5)


def test_pytorch_choice_score_581_matches_vendor_oracle():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    from neurobrix.pytorch.core.runtime.graph_executor_torch import execute_moe_fused

    torch.manual_seed(99)
    T, E, K, H, F_dim = 4, 8, 2, 16, 12
    hidden = torch.randn(T, H, dtype=torch.float32)
    logits = torch.randn(T, E, dtype=torch.float32)
    bias = torch.randn(E, dtype=torch.float32) * 0.3
    w_in = torch.randn(E, 2 * F_dim, H, dtype=torch.float32) * 0.2
    w_out = torch.randn(E, H, F_dim, dtype=torch.float32) * 0.2

    sig = torch.sigmoid(logits)
    _, tk_i = torch.topk(sig + bias, k=K, dim=-1, largest=True, sorted=False)
    gw = torch.gather(sig, 1, tk_i)
    gw = (gw / gw.sum(dim=-1, keepdim=True)) * 1.5
    oracle = _vendor_grouped_mm_experts_forward(hidden, tk_i, gw, w_in, w_out, "silu")

    dag = _make_choice_score_581_dag(T=T, E=E, K=K, H=H, F_dim=F_dim, act_op="aten::silu", dtype="float32")
    detect_and_fuse_moe(dag, family="llm", norm_topk_prob=True, declared=True, tokens=_MOE_TOKENS)
    moe_uid = next(u for u in dag["execution_order"] if dag["ops"][u]["op_type"] == "custom::moe_fused")

    weights_dict = {
        "param::block.1.ffn.router.e_score_correction_bias": bias,
        "param::block.1.ffn.expert.ffn_gate_up": w_in,
        "param::block.1.ffn.expert.down": w_out,
    }
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32, amp_enabled=False)
    seq.compile()
    seq.bind_weights(weights_dict)
    seq.bind_inputs({"hidden_in": hidden, "router_logits": logits})
    seq.run()
    compiled_out = seq.gather_outputs()["final_out"]
    torch.testing.assert_close(compiled_out, oracle, atol=1e-5, rtol=1e-5)

    fake_self = SimpleNamespace(
        _ctx=SimpleNamespace(
            tensor_store={"hidden_in": hidden, "router_logits": logits, **weights_dict},
            tensors_metadata=dag["tensors"],
            weights=weights_dict,
        )
    )
    seq_out = execute_moe_fused(fake_self, dag["ops"][moe_uid])
    torch.testing.assert_close(seq_out, oracle, atol=1e-5, rtol=1e-5)


def test_pytorch_executors_refuse_missing_or_unknown_activation_and_single_drop_uid_owner():
    torch = pytest.importorskip("torch")
    import neurobrix.pytorch.core.runtime.executor as pt_exec
    from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore, apply_moe_activation
    from neurobrix.pytorch.core.runtime.graph_executor_torch import execute_moe_fused

    # ORCH 4037 QA due: duplicate _drop_pytorch_uid_owner removed
    assert not hasattr(pt_exec, "_drop_pytorch_uid_owner")

    with pytest.raises(ValueError, match="unknown"):
        apply_moe_activation(torch.zeros(2, 4), "unknown")

    host_store = TorchExpertStore.__new__(TorchExpertStore)
    host_store._release = None
    host_store.cpu_experts = 0
    host_store.host_compute_max_tokens = 4
    w = (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4))
    with pytest.raises(ValueError, match="unknown"):
        host_store.run_host_expert(
            w, torch.zeros(2, 4), torch.tensor([0]), torch.ones(1, 1),
            torch.float32, torch.device("cpu"), torch.zeros(2, 4), lambda t, _d: t, "unknown",
        )

    fake_self = SimpleNamespace(_ctx=SimpleNamespace(tensor_store={}, tensors_metadata={}, weights={}))
    with pytest.raises(ValueError, match="activation"):
        execute_moe_fused(fake_self, {
            "op_uid": "moe_fused::block.0",
            "attributes": {
                "gate_scores_tid": "g", "hidden_states_tid": "h",
                "top_k": 2, "num_experts": 4, "norm_topk_prob": True,
            },
        })
