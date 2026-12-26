"""Triton calibration census disables fusion_vertical and rope_fusion, honours fp32/interceptor
blockers, keeps plan-time normalize_for_branch in lockstep with TritonSequence.compile, and guards
fuse_rope_ops against non-[B, H, S, D] layouts.

Zero Torch imports: runs identically in nbx_t214 and nbx_notorch on CPU.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import pytest

from nbxtensor import DType
from neurobrix.core.dtype import calibration as _cal
from neurobrix.core.optim.passes.fusion_vertical import PLAN_KEY, plan_fusion_vertical
from neurobrix.core.optim.passes.rope_fusion import fuse_rope_ops
from neurobrix.triton.core.optim.passes.normalize import (
    _TRITON_INTERCEPTED_OPS,
    normalize_for_branch,
)
from neurobrix.triton.fusion_store import (
    apply_sequence_fusion_passes,
    apply_sequence_rope_fusion,
)
from neurobrix.triton.fusion_vertical_lower import lower_fusion_vertical_groups
from neurobrix.triton.sequence import TritonSequence


def _t(tid: str) -> Dict[str, Any]:
    return {"type": "tensor", "tensor_id": tid}


def _s(val: Any) -> Dict[str, Any]:
    return {"type": "scalar", "value": val}


def _op(op_type: str, ins: List[str], out: str, extra_args: List[Dict[str, Any]] | None = None,
        kwargs: Dict[str, Any] | None = None) -> Dict[str, Any]:
    args = [_t(i) for i in ins] + list(extra_args or ())
    return {
        "op_type": op_type,
        "input_tensor_ids": list(ins),
        "output_tensor_ids": [out],
        "attributes": {"args": args, "kwargs": dict(kwargs or {})},
    }


def _rope_branch(ops: Dict[str, Any], order: List[str], tensors: Dict[str, Any],
                 side: str, x_tid: str, cos_tid: str, sin_tid: str,
                 shape: List[int], dtype: str = "float32") -> str:
    half = shape[-1] // 2
    full = shape[-1]
    p = f"t::{side}"
    for name in (f"{p}_xc", f"{p}_l", f"{p}_r", f"{p}_nr", f"{p}_rot", f"{p}_rs", f"{p}_out"):
        s = list(shape)
        if name.endswith(("_l", "_r", "_nr")):
            s[-1] = half
        tensors[name] = {"shape": s, "dtype": dtype}

    entries = [
        (f"aten.mul::{side}_c", _op("aten::mul", [x_tid, cos_tid], f"{p}_xc")),
        (f"aten.slice::{side}_l", _op("aten::slice", [x_tid], f"{p}_l", [_s(-1), _s(0), _s(half), _s(1)])),
        (f"aten.slice::{side}_r", _op("aten::slice", [x_tid], f"{p}_r", [_s(-1), _s(half), _s(full), _s(1)])),
        (f"aten.neg::{side}_nr", _op("aten::neg", [f"{p}_r"], f"{p}_nr")),
        (f"aten.cat::{side}_rot", {
            "op_type": "aten::cat",
            "input_tensor_ids": [f"{p}_nr", f"{p}_l"],
            "output_tensor_ids": [f"{p}_rot"],
            "attributes": {"args": [{"type": "list", "value": [_t(f"{p}_nr"), _t(f"{p}_l")]}, _s(-1)], "kwargs": {}},
        }),
        (f"aten.mul::{side}_s", _op("aten::mul", [f"{p}_rot", sin_tid], f"{p}_rs")),
        (f"aten.add::{side}_out", _op("aten::add", [f"{p}_xc", f"{p}_rs"], f"{p}_out", kwargs={"alpha": _s(1)})),
    ]
    for uid, od in entries:
        od["op_uid"] = uid
        ops[uid] = od
        order.append(uid)
    return f"{p}_out"


def _make_rope_dag(
    q_shape: List[int],
    k_shape: List[int],
    cos_shape: List[int],
    sin_shape: Optional[List[int]] = None,
    *,
    q_sym: Optional[List[Any]] = None,
    k_sym: Optional[List[Any]] = None,
    cos_sym: Optional[List[Any]] = None,
    sin_sym: Optional[List[Any]] = None,
    component_name: str = "language_model",
) -> Dict[str, Any]:
    sin_shape = list(cos_shape if sin_shape is None else sin_shape)
    tensors: Dict[str, Any] = {
        "input::q": {"shape": list(q_shape), "dtype": "float32"},
        "input::k": {"shape": list(k_shape), "dtype": "float32"},
        "input::cos": {"shape": list(cos_shape), "dtype": "float32"},
        "input::sin": {"shape": list(sin_shape), "dtype": "float32"},
    }
    if q_sym is not None:
        tensors["input::q"]["symbolic_shape"] = {"dims": list(q_sym)}
    if k_sym is not None:
        tensors["input::k"]["symbolic_shape"] = {"dims": list(k_sym)}
    if cos_sym is not None:
        tensors["input::cos"]["symbolic_shape"] = {"dims": list(cos_sym)}
    if sin_sym is not None:
        tensors["input::sin"]["symbolic_shape"] = {"dims": list(sin_sym)}

    ops: Dict[str, Any] = {}
    order: List[str] = []
    q_rot = _rope_branch(ops, order, tensors, "q", "input::q", "input::cos", "input::sin", q_shape)
    k_rot = _rope_branch(ops, order, tensors, "k", "input::k", "input::cos", "input::sin", k_shape)

    tensors["t::q_end"] = {"shape": list(q_shape), "dtype": "float32", "is_output": True}
    tensors["t::k_end"] = {"shape": list(k_shape), "dtype": "float32", "is_output": True}
    ops["aten.neg::q_end"] = {"op_uid": "aten.neg::q_end", **_op("aten::neg", [q_rot], "t::q_end")}
    ops["aten.neg::k_end"] = {"op_uid": "aten.neg::k_end", **_op("aten::neg", [k_rot], "t::k_end")}
    order.extend(["aten.neg::q_end", "aten.neg::k_end"])
    return {
        "component_name": component_name,
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
        "input_tensor_ids": ["input::q", "input::k", "input::cos", "input::sin"],
        "output_tensor_ids": ["t::q_end", "t::k_end"],
    }


def _make_vertical_dag(with_hop: bool = True, component_name: str = "audio_tower") -> Dict[str, Any]:
    tensors: Dict[str, Any] = {
        "input::a": {"shape": [4, 8], "dtype": "float32"},
        "input::b": {"shape": [8, 8], "dtype": "float32"},
        "t::m": {"shape": [4, 8], "dtype": "float32"},
        "t::e": {"shape": [4, 8], "dtype": "float32"},
        "t::out": {"shape": [4, 8], "dtype": "float32", "is_output": True},
    }
    ops: Dict[str, Any] = {
        "aten.mm::0": {"op_uid": "aten.mm::0", **_op("aten::mm", ["input::a", "input::b"], "t::m")},
    }
    order = ["aten.mm::0"]
    ep_in = "t::m"
    if with_hop:
        tensors["t::v"] = {"shape": [4, 8], "dtype": "float32"}
        ops["aten.view::0"] = {
            "op_uid": "aten.view::0",
            **_op("aten::view", ["t::m"], "t::v", [{"type": "list", "value": [_s(4), _s(8)]}]),
        }
        order.append("aten.view::0")
        ep_in = "t::v"
    ops["aten.silu::0"] = {"op_uid": "aten.silu::0", **_op("aten::silu", [ep_in], "t::e")}
    ops["aten.neg::0"] = {"op_uid": "aten.neg::0", **_op("aten::neg", ["t::e"], "t::out")}
    order.extend(["aten.silu::0", "aten.neg::0"])
    dag: Dict[str, Any] = {
        "component_name": component_name,
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
        "input_tensor_ids": ["input::a", "input::b"],
        "output_tensor_ids": ["t::out"],
    }
    plan = plan_fusion_vertical(dag)
    assert plan is not None and len(plan["groups"]) == 1
    dag[PLAN_KEY] = plan
    return dag


def _make_combined_dag(component_name: str = "language_model") -> Dict[str, Any]:
    rope = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16], component_name=component_name)
    vert = _make_vertical_dag(with_hop=True, component_name=component_name)
    dag = copy.deepcopy(rope)
    dag["tensors"].update(copy.deepcopy(vert["tensors"]))
    dag["ops"].update(copy.deepcopy(vert["ops"]))
    dag["execution_order"] = list(vert["execution_order"]) + list(rope["execution_order"])
    dag["input_tensor_ids"] = list(vert["input_tensor_ids"]) + list(rope["input_tensor_ids"])
    dag["output_tensor_ids"] = list(vert["output_tensor_ids"]) + list(rope["output_tensor_ids"])
    dag[PLAN_KEY] = copy.deepcopy(vert[PLAN_KEY])
    return dag


def _make_swiglu_dag(component_name: str = "language_model") -> Dict[str, Any]:
    tensors = {
        "input::gate": {"shape": [2, 8], "dtype": "float32"},
        "input::up": {"shape": [2, 8], "dtype": "float32"},
        "t::silu": {"shape": [2, 8], "dtype": "float32"},
        "t::out": {"shape": [2, 8], "dtype": "float32", "is_output": True},
    }
    ops = {
        "aten.silu::g": {"op_uid": "aten.silu::g", **_op("aten::silu", ["input::gate"], "t::silu")},
        "aten.mul::g": {"op_uid": "aten.mul::g", **_op("aten::mul", ["t::silu", "input::up"], "t::out")},
    }
    return {
        "component_name": component_name,
        "tensors": tensors,
        "ops": ops,
        "execution_order": ["aten.silu::g", "aten.mul::g"],
        "input_tensor_ids": ["input::gate", "input::up"],
        "output_tensor_ids": ["t::out"],
    }


def test_apply_sequence_fusion_passes_uses_census_exists_without_installing_census():
    dag = _make_swiglu_dag("comp_no_stray")
    _cal.begin_calibration()
    try:
        assert _cal.current_census("comp_no_stray") is None
        apply_sequence_fusion_passes(dag, dag["tensors"], dag["ops"], dag["execution_order"], set())
        assert dag["execution_order"] == ["aten.silu::g", "aten.mul::g"]
        assert _cal.current_census("comp_no_stray") is None  # no stray RangeCensus installed
    finally:
        _cal.end_calibration()


def test_apply_sequence_rope_fusion_gates_and_blockers(monkeypatch):
    # Normal: fuses 1 pair.
    dag = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16])
    n = apply_sequence_rope_fusion("language_model", dag["tensors"], dag["ops"], dag["execution_order"])
    assert n == 1
    assert any(u.startswith("custom.rope_fused::") for u in dag["execution_order"])

    # Env gate.
    monkeypatch.setenv("NBX_DISABLE_ROPE_FUSION", "1")
    dag_env = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16])
    assert apply_sequence_rope_fusion("language_model", dag_env["tensors"], dag_env["ops"], dag_env["execution_order"]) == 0
    monkeypatch.delenv("NBX_DISABLE_ROPE_FUSION", raising=False)

    # skip_fusion_store=True.
    dag_skip = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16])
    assert apply_sequence_rope_fusion(None, dag_skip["tensors"], dag_skip["ops"], dag_skip["execution_order"],
                                      skip_fusion_store=True) == 0

    # Active enrolled census.
    dag_enr = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16], component_name="comp_enr")
    assert _cal.enroll(None, "comp_enr", dag_enr)
    try:
        assert apply_sequence_rope_fusion("comp_enr", dag_enr["tensors"], dag_enr["ops"], dag_enr["execution_order"]) == 0
    finally:
        _cal.discard_component_measurement(None, "comp_enr")

    # Active begin_calibration().
    dag_cal = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16], component_name="comp_cal")
    _cal.begin_calibration()
    try:
        assert apply_sequence_rope_fusion("comp_cal", dag_cal["tensors"], dag_cal["ops"], dag_cal["execution_order"]) == 0
        assert _cal.current_census("comp_cal") is None
    finally:
        _cal.end_calibration()

    # fp32_op_uids blocker.
    dag_fp32 = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16])
    assert apply_sequence_rope_fusion("language_model", dag_fp32["tensors"], dag_fp32["ops"],
                                      dag_fp32["execution_order"], fp32_op_uids={"aten.mul::q_c"}) == 0

    # op_uid_interceptors blocker.
    dag_uid = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16])
    assert apply_sequence_rope_fusion("language_model", dag_uid["tensors"], dag_uid["ops"],
                                      dag_uid["execution_order"], op_uid_interceptors=["aten.slice::k_l"]) == 0

    # op_interceptors (by op_type) blocker.
    dag_type = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16])
    assert apply_sequence_rope_fusion("language_model", dag_type["tensors"], dag_type["ops"],
                                      dag_type["execution_order"], op_interceptors=["aten::mul"]) == 0


def test_lower_fusion_vertical_groups_respects_blocked_uids_and_optional_arg():
    # Optional 5-arg positional call still fuses.
    dag_ok = _make_vertical_dag(with_hop=True)
    _, drops, fused, skipped = lower_fusion_vertical_groups(
        dag_ok[PLAN_KEY], {"t::out"}, dag_ok["tensors"], dag_ok["ops"], dag_ok["execution_order"]
    )
    assert (fused, skipped, drops) == (1, 0, {"aten.silu::0"})
    assert dag_ok["ops"]["aten.mm::0"]["op_type"] == "custom::mm_epilogue"

    # Blocking anchor, intermediate hop, or epilogue each skips the group cleanly.
    for blocked_uid in ("aten.mm::0", "aten.view::0", "aten.silu::0"):
        dag = _make_vertical_dag(with_hop=True)
        rewire, drops, fused, skipped = lower_fusion_vertical_groups(
            dag[PLAN_KEY], {"t::out"}, dag["tensors"], dag["ops"], dag["execution_order"],
            blocked_uids={blocked_uid},
        )
        assert (fused, skipped, rewire, drops) == (0, 1, {}, set())
        assert dag["ops"]["aten.mm::0"]["op_type"] == "aten::mm"


def test_triton_sequence_compile_skips_vertical_and_rope_under_calibration_and_blockers():
    def _compile_ops(dag: Dict[str, Any], *, fp32=frozenset(), uid_itc=None, type_itc=None) -> List[str]:
        seq = TritonSequence(dag, device_idx=0, compute_dtype=DType.float32, stores_fp64=True)
        if fp32:
            seq._dtype_engine.set_precision_contract(True, frozenset(fp32), frozenset())
        for u, fn in (uid_itc or {}).items():
            seq.register_op_uid_interceptor(u, fn)
        for t, fn in (type_itc or {}).items():
            seq.register_op_interceptor(t, fn)
        seq.compile()
        return [op.op_type for op in seq._ops]

    # Outside calibration without blockers: BOTH vertical and rope fuse.
    types_normal = _compile_ops(_make_combined_dag("lm_normal"))
    assert "custom::mm_epilogue" in types_normal
    assert "custom::rope_fused" in types_normal

    # Active enrolled census: NEITHER fuses.
    dag_enr = _make_combined_dag("lm_enrolled")
    assert _cal.enroll(None, "lm_enrolled", dag_enr)
    try:
        types_enr = _compile_ops(dag_enr)
        assert "custom::mm_epilogue" not in types_enr
        assert "custom::rope_fused" not in types_enr
        assert "aten::mm" in types_enr and "aten::silu" in types_enr
    finally:
        _cal.discard_component_measurement(None, "lm_enrolled")

    # Active begin_calibration(): NEITHER fuses.
    _cal.begin_calibration()
    try:
        types_cal = _compile_ops(_make_combined_dag("lm_cal"))
        assert "custom::mm_epilogue" not in types_cal
        assert "custom::rope_fused" not in types_cal
        assert _cal.current_census("lm_cal") is None
    finally:
        _cal.end_calibration()

    # fp32_op_uids blocks both vertical epilogue and RoPE chain.
    types_fp32 = _compile_ops(_make_combined_dag("lm_fp32"), fp32={"aten.silu::0", "aten.mul::q_c"})
    assert "custom::mm_epilogue" not in types_fp32
    assert "custom::rope_fused" not in types_fp32

    # op_uid_interceptors blocks both vertical anchor and RoPE chain.
    noop = lambda *a, **kw: None
    types_uid = _compile_ops(_make_combined_dag("lm_uid"),
                             uid_itc={"aten.mm::0": noop, "aten.slice::k_l": noop})
    assert "custom::mm_epilogue" not in types_uid
    assert "custom::rope_fused" not in types_uid

    # op_interceptors (by op_type) blocks both vertical epilogue and RoPE chain.
    types_type = _compile_ops(_make_combined_dag("lm_type"),
                              type_itc={"aten::silu": noop, "aten::cat": noop})
    assert "custom::mm_epilogue" not in types_type
    assert "custom::rope_fused" not in types_type


def test_normalize_for_branch_matches_triton_sequence_order_in_all_regimes():
    """Amendment B: plan-time normalize_for_branch and TritonSequence.compile must agree on
    execution_order under calibration, with an fp32-pinned RoPE op, and with KV cache interceptors."""
    assert "aten::arange" in _TRITON_INTERCEPTED_OPS
    assert "aten::scaled_dot_product_attention" in _TRITON_INTERCEPTED_OPS

    def _base_dag(comp: str) -> Dict[str, Any]:
        dag = _make_rope_dag([1, 4, 8, 16], [1, 2, 8, 16], [1, 1, 8, 16], component_name=comp)
        sw = _make_swiglu_dag(comp)
        dag["tensors"].update(sw["tensors"])
        dag["ops"].update(sw["ops"])
        dag["tensors"]["t::pos"] = {"shape": [8], "dtype": "int64"}
        dag["ops"]["aten.arange::0"] = {
            "op_uid": "aten.arange::0",
            "op_type": "aten::arange",
            "input_tensor_ids": [],
            "output_tensor_ids": ["t::pos"],
            "attributes": {"args": [_s(8)], "kwargs": {}},
        }
        dag["execution_order"] = ["aten.arange::0"] + sw["execution_order"] + dag["execution_order"]
        dag["input_tensor_ids"] = sw["input_tensor_ids"] + dag["input_tensor_ids"]
        return dag

    def _seq_order(dag: Dict[str, Any], *, fp32=frozenset(), kv_interceptors=False) -> List[str]:
        seq = TritonSequence(copy.deepcopy(dag), device_idx=0, compute_dtype=DType.float32, stores_fp64=True)
        if fp32:
            seq._dtype_engine.set_precision_contract(True, frozenset(fp32), frozenset())
        if kv_interceptors:
            noop = lambda *a, **kw: None
            for op_type in _TRITON_INTERCEPTED_OPS:
                seq.register_op_interceptor(op_type, noop)
        seq.compile()
        return [op.op_uid for op in seq._ops]

    # 1. Under calibration (skip_fusion_store=True vs enrolled census).
    dag1 = _base_dag("lm_parity_cal")
    norm1 = normalize_for_branch(dag1, "triton", skip_fusion_store=True)
    assert _cal.enroll(None, "lm_parity_cal", dag1)
    try:
        seq1 = _seq_order(dag1)
    finally:
        _cal.discard_component_measurement(None, "lm_parity_cal")
    assert norm1["execution_order"] == seq1
    assert not any(u.startswith("custom.rope_fused::") for u in seq1)
    assert not any(u.startswith("custom.swiglu_fused::") for u in seq1)

    # 2. With a RoPE op pinned in fp32_op_uids.
    dag2 = _base_dag("lm_parity_fp32")
    fp32_pin = {"aten.mul::q_c"}
    norm2 = normalize_for_branch(dag2, "triton", fp32_op_uids=fp32_pin)
    seq2 = _seq_order(dag2, fp32=fp32_pin)
    assert norm2["execution_order"] == seq2
    assert not any(u.startswith("custom.rope_fused::") for u in seq2)
    assert any(u.startswith("custom.swiglu_fused::") for u in seq2)

    # 3. With a KV cache registered (type interceptors).
    dag3 = _base_dag("lm_parity_kv")
    norm3 = normalize_for_branch(dag3, "triton")
    seq3 = _seq_order(dag3, kv_interceptors=True)
    assert norm3["execution_order"] == seq3
    assert any(u.startswith("custom.rope_fused::") for u in seq3)
    assert any(u.startswith("custom.swiglu_fused::") for u in seq3)


def test_fuse_rope_ops_bhsd_layout_guard():
    # 1. Valid 4D [B, H, S, D] with 4D cos/sin [1, 1, S, D] -> fused.
    dag_4d = _make_rope_dag([2, 16, 47, 64], [2, 4, 47, 64], [1, 1, 47, 64])
    assert fuse_rope_ops(dag_4d["tensors"], dag_4d["ops"], dag_4d["execution_order"]) == 1

    # 2. Valid 4D [B, H, S, D] with 4D cos/sin [B, 1, S, D] -> fused.
    dag_4d_b = _make_rope_dag([2, 16, 47, 64], [2, 4, 47, 64], [2, 1, 47, 64])
    assert fuse_rope_ops(dag_4d_b["tensors"], dag_4d_b["ops"], dag_4d_b["execution_order"]) == 1

    # 3. Valid 4D [B, H, S, D] with 3D cos/sin [1, S, D] (Devstral vision_tower) -> fused.
    dag_3d_cos = _make_rope_dag([1, 16, 456, 64], [1, 16, 456, 64], [1, 456, 64])
    assert fuse_rope_ops(dag_3d_cos["tensors"], dag_3d_cos["ops"], dag_3d_cos["execution_order"]) == 1

    # 4. Rejected 4D [B, S, H, D] with cos/sin [1, S, 1, D] (chatterbox/s3gen_tokenizer, MiniCPM-o).
    dag_bshd = _make_rope_dag([11, 47, 20, 64], [11, 47, 20, 64], [1, 47, 1, 64])
    assert fuse_rope_ops(dag_bshd["tensors"], dag_bshd["ops"], dag_bshd["execution_order"]) == 0

    # 5. Rejected S=1 graph with symbolic s1 on axis 1 (ambiguous concretely [1, 1, 20, 64] / [1, 1, 1, 64]).
    s1 = {"type": "symbol", "id": "s1"}
    dag_sym_bshd = _make_rope_dag(
        [1, 1, 20, 64], [1, 1, 20, 64], [1, 1, 1, 64],
        q_sym=[1, s1, 20, 64], k_sym=[1, s1, 20, 64],
        cos_sym=[1, s1, 1, 64], sin_sym=[1, s1, 1, 64],
    )
    assert fuse_rope_ops(dag_sym_bshd["tensors"], dag_sym_bshd["ops"], dag_sym_bshd["execution_order"]) == 0

    # 6. Accepted S=1 graph with symbolic s1 on axis 2 (genuine [B, H, S=1, D]).
    dag_sym_bhsd = _make_rope_dag(
        [1, 20, 1, 64], [1, 20, 1, 64], [1, 1, 1, 64],
        q_sym=[1, 20, s1, 64], k_sym=[1, 20, s1, 64],
        cos_sym=[1, 1, s1, 64], sin_sym=[1, 1, s1, 64],
    )
    assert fuse_rope_ops(dag_sym_bhsd["tensors"], dag_sym_bhsd["ops"], dag_sym_bhsd["execution_order"]) == 1

    # 7. Rejected cos_shape != sin_shape or mismatched q/k/cos dimensions.
    dag_bad_sin = _make_rope_dag([1, 4, 8, 16], [1, 4, 8, 16], [1, 1, 8, 16], [1, 8, 16])
    assert fuse_rope_ops(dag_bad_sin["tensors"], dag_bad_sin["ops"], dag_bad_sin["execution_order"]) == 0
    dag_bad_d = _make_rope_dag([1, 4, 8, 16], [1, 4, 8, 16], [1, 1, 8, 8])
    assert fuse_rope_ops(dag_bad_d["tensors"], dag_bad_d["ops"], dag_bad_d["execution_order"]) == 0
    dag_bad_s = _make_rope_dag([1, 4, 8, 16], [1, 4, 7, 16], [1, 1, 8, 16])
    assert fuse_rope_ops(dag_bad_s["tensors"], dag_bad_s["ops"], dag_bad_s["execution_order"]) == 0
