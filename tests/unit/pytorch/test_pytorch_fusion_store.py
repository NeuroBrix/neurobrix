"""Card-less unit tests for the PyTorch Kernel Fusion Store and native F.rms_norm."""
from __future__ import annotations

import copy
import torch

from neurobrix.pytorch.core.dtype.engine import rms_norm_fp32
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
import torch.nn.functional as F
from neurobrix.pytorch.kernels.ops.fusion_store_torch import (
    apply_pytorch_fusion_store,
    fused_geglu,
    fused_swiglu,
)


def _make_base_dag(ops, execution_order, tensors, input_ids, output_ids):
    return {
        "ops": ops,
        "execution_order": list(execution_order),
        "tensors": tensors,
        "input_tensor_ids": list(input_ids),
        "output_tensor_ids": list(output_ids),
    }


def _run_compiled(dag, inputs, weights=None):
    seq = CompiledSequence(copy.deepcopy(dag), torch.device("cpu"), torch.float32, amp_enabled=False)
    seq.compile()
    seq.bind_weights(weights or {})
    seq.bind_inputs(inputs)
    seq.run()
    out = {tid: seq._arena[seq._tensor_id_to_slot[tid]] for tid in dag["output_tensor_ids"]}
    return out, seq


def test_rms_norm_fp32_native_and_mixed_dtype():
    torch.manual_seed(0)
    # Large magnitude fp16 (|x| > 256 overflows naive fp16 square, must stay finite and match fp32)
    x_f16 = torch.randn(2, 8, 64, dtype=torch.float16) * 20.0
    w_f16 = torch.randn(64, dtype=torch.float16)
    ref = (x_f16.float() * torch.rsqrt(x_f16.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(w_f16.dtype).mul_(w_f16)
    got = rms_norm_fp32(x_f16, w_f16, 1e-6)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    # Mixed dtype fallback (x fp32, weight fp16)
    x_f32 = x_f16.float()
    got_mixed = rms_norm_fp32(x_f32, w_f16, 1e-6)
    assert got_mixed.dtype == torch.float16
    torch.testing.assert_close(got_mixed, ref, rtol=1e-2, atol=1e-2)


def test_compiled_sequence_swiglu_and_geglu_parity(monkeypatch):
    torch.manual_seed(1)
    gate = torch.randn(2, 16)
    up = torch.randn(2, 16)

    # SwiGLU (both argument orders: silu*up and up*silu)
    for mul_inputs in (["s_out", "up"], ["up", "s_out"]):
        dag = _make_base_dag(
            ops={
                "op_silu": {"op_type": "aten::silu", "input_tensor_ids": ["gate"], "output_tensor_ids": ["s_out"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "gate"}]}},
                "op_mul": {"op_type": "aten::mul", "input_tensor_ids": mul_inputs, "output_tensor_ids": ["y"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": mul_inputs[0]}, {"type": "tensor", "tensor_id": mul_inputs[1]}]}},
            },
            execution_order=["op_silu", "op_mul"],
            tensors={
                "gate": {"shape": [2, 16], "dtype": "float32", "is_input": True},
                "up": {"shape": [2, 16], "dtype": "float32", "is_input": True},
                "s_out": {"shape": [2, 16], "dtype": "float32"},
                "y": {"shape": [2, 16], "dtype": "float32", "is_output": True},
            },
            input_ids=["gate", "up"],
            output_ids=["y"],
        )
        monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
        ref, seq_off = _run_compiled(dag, {"gate": gate, "up": up})
        monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
        got, seq_on = _run_compiled(dag, {"gate": gate, "up": up})
        assert len(seq_off._ops) == 2
        assert len(seq_on._ops) == 1
        torch.testing.assert_close(got["y"], ref["y"], rtol=0, atol=0)

    # GeGLU (approximate="tanh" and "none")
    for approx in ("tanh", "none"):
        dag_g = _make_base_dag(
            ops={
                "op_gelu": {"op_type": "aten::gelu", "input_tensor_ids": ["gate"], "output_tensor_ids": ["g_out"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "gate"}], "kwargs": {"approximate": approx}}},
                "op_mul": {"op_type": "aten::mul", "input_tensor_ids": ["g_out", "up"], "output_tensor_ids": ["y"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "g_out"}, {"type": "tensor", "tensor_id": "up"}]}},
            },
            execution_order=["op_gelu", "op_mul"],
            tensors={
                "gate": {"shape": [2, 16], "dtype": "float32", "is_input": True},
                "up": {"shape": [2, 16], "dtype": "float32", "is_input": True},
                "g_out": {"shape": [2, 16], "dtype": "float32"},
                "y": {"shape": [2, 16], "dtype": "float32", "is_output": True},
            },
            input_ids=["gate", "up"],
            output_ids=["y"],
        )
        monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
        ref_g, seq_off = _run_compiled(dag_g, {"gate": gate, "up": up})
        monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
        got_g, seq_on = _run_compiled(dag_g, {"gate": gate, "up": up})
        assert len(seq_off._ops) == 2
        assert len(seq_on._ops) == 1
        torch.testing.assert_close(got_g["y"], ref_g["y"], rtol=0, atol=0)


def test_compiled_sequence_residual_rms_norm_multi_consumer(monkeypatch):
    torch.manual_seed(2)
    x = torch.randn(2, 8, 16)
    res = torch.randn(2, 8, 16)
    w = torch.randn(16)

    # add(x, res) -> res_next, consumed by custom::rms_norm AND downstream add(res_next, normed)
    dag = _make_base_dag(
        ops={
            "op_add": {"op_type": "aten::add", "input_tensor_ids": ["x", "res"], "output_tensor_ids": ["res_next"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "tensor", "tensor_id": "res"}], "kwargs": {"alpha": 1}}},
            "op_norm": {"op_type": "custom::rms_norm", "input_tensor_ids": ["res_next", "param::w"], "output_tensor_ids": ["normed"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "res_next"}, {"type": "tensor", "tensor_id": "param::w"}], "epsilon": 1e-5}},
            "op_out": {"op_type": "aten::add", "input_tensor_ids": ["res_next", "normed"], "output_tensor_ids": ["y"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "res_next"}, {"type": "tensor", "tensor_id": "normed"}], "kwargs": {"alpha": 1}}},
        },
        execution_order=["op_add", "op_norm", "op_out"],
        tensors={
            "x": {"shape": [2, 8, 16], "dtype": "float32", "is_input": True},
            "res": {"shape": [2, 8, 16], "dtype": "float32", "is_input": True},
            "param::w": {"shape": [16], "dtype": "float32", "is_weight": True},
            "res_next": {"shape": [2, 8, 16], "dtype": "float32"},
            "normed": {"shape": [2, 8, 16], "dtype": "float32"},
            "y": {"shape": [2, 8, 16], "dtype": "float32", "is_output": True},
        },
        input_ids=["x", "res"],
        output_ids=["y"],
    )
    monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
    ref, seq_off = _run_compiled(dag, {"x": x, "res": res}, weights={"param::w": w})
    monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
    got, seq_on = _run_compiled(dag, {"x": x, "res": res}, weights={"param::w": w})
    assert len(seq_off._ops) == 3
    assert len(seq_on._ops) == 2
    torch.testing.assert_close(got["y"], ref["y"], rtol=1e-6, atol=1e-6)


def test_fusion_store_safety_guards(monkeypatch):
    # 1. Multi-consumer silu_out must NOT fuse; graph-output silu_out must NOT fuse; fp32_op_uids must NOT fuse
    dag = _make_base_dag(
        ops={
            "op_silu": {"op_type": "aten::silu", "input_tensor_ids": ["gate"], "output_tensor_ids": ["s_out"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "gate"}]}},
            "op_mul1": {"op_type": "aten::mul", "input_tensor_ids": ["s_out", "up"], "output_tensor_ids": ["y1"], "args": [], "attributes": {}},
            "op_mul2": {"op_type": "aten::mul", "input_tensor_ids": ["s_out", "up"], "output_tensor_ids": ["y2"], "args": [], "attributes": {}},
        },
        execution_order=["op_silu", "op_mul1", "op_mul2"],
        tensors={
            "gate": {"shape": [2, 4], "dtype": "float32", "is_input": True},
            "up": {"shape": [2, 4], "dtype": "float32", "is_input": True},
            "s_out": {"shape": [2, 4], "dtype": "float32"},
            "y1": {"shape": [2, 4], "dtype": "float32", "is_output": True},
            "y2": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        input_ids=["gate", "up"],
        output_ids=["y1", "y2"],
    )
    c1 = apply_pytorch_fusion_store(dag["tensors"], dag["ops"], dag["execution_order"], {"y1", "y2"})
    assert c1 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0, "adaln_modulate": 0}

    # Single consumer but fp32_op_uids blocks fusion
    dag_fp32 = copy.deepcopy(dag)
    dag_fp32["execution_order"] = ["op_silu", "op_mul1"]
    c2 = apply_pytorch_fusion_store(dag_fp32["tensors"], dag_fp32["ops"], dag_fp32["execution_order"], {"y1"},
        fp32_op_uids=frozenset({"op_silu"}),
    )
    assert c2 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0, "adaln_modulate": 0}

    # Graph output blocks fusion
    c3 = apply_pytorch_fusion_store(dag_fp32["tensors"], dag_fp32["ops"], dag_fp32["execution_order"], {"s_out", "y1"},
    )
    assert c3 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0, "adaln_modulate": 0}

    # NBX_DISABLE_FUSION=1 blocks fusion
    monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
    c4 = apply_pytorch_fusion_store(dag_fp32["tensors"], dag_fp32["ops"], dag_fp32["execution_order"], {"y1"},
    )
    assert c4 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0, "adaln_modulate": 0}


def test_compiled_sequence_norm_cast_elision_and_residual_rms_norm(monkeypatch):
    torch.manual_seed(3)
    x = torch.randn(2, 8, 16, dtype=torch.float16) * 15.0
    res = torch.randn(2, 8, 16, dtype=torch.float16) * 15.0
    w = torch.randn(16, dtype=torch.float16)

    # 1. aten::add -> aten::_to_copy(fp32) -> custom::rms_norm (3 ops -> 1 fused op)
    dag = _make_base_dag(
        ops={
            "op_add": {
                "op_type": "aten::add",
                "input_tensor_ids": ["x", "res"],
                "output_tensor_ids": ["res_next"],
                "args": [],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "tensor", "tensor_id": "res"}], "kwargs": {"alpha": 1}},
            },
            "op_cast": {
                "op_type": "aten::_to_copy",
                "input_tensor_ids": ["res_next"],
                "output_tensor_ids": ["res_fp32"],
                "args": [],
                "attributes": {
                    "args": [{"type": "tensor", "tensor_id": "res_next"}],
                    "kwargs": {"dtype": {"type": "dtype", "value": "torch.float32"}},
                },
            },
            "op_norm": {
                "op_type": "custom::rms_norm",
                "input_tensor_ids": ["res_fp32", "param::w"],
                "output_tensor_ids": ["normed"],
                "args": [],
                "attributes": {
                    "args": [{"type": "tensor", "tensor_id": "res_fp32"}, {"type": "tensor", "tensor_id": "param::w"}],
                    "epsilon": 1e-5,
                },
            },
            "op_out": {
                "op_type": "aten::add",
                "input_tensor_ids": ["res_next", "normed"],
                "output_tensor_ids": ["y"],
                "args": [],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "res_next"}, {"type": "tensor", "tensor_id": "normed"}], "kwargs": {"alpha": 1}},
            },
        },
        execution_order=["op_add", "op_cast", "op_norm", "op_out"],
        tensors={
            "x": {"shape": [2, 8, 16], "dtype": "float16", "is_input": True},
            "res": {"shape": [2, 8, 16], "dtype": "float16", "is_input": True},
            "param::w": {"shape": [16], "dtype": "float16", "is_weight": True},
            "res_next": {"shape": [2, 8, 16], "dtype": "float16"},
            "res_fp32": {"shape": [2, 8, 16], "dtype": "float32"},
            "normed": {"shape": [2, 8, 16], "dtype": "float16"},
            "y": {"shape": [2, 8, 16], "dtype": "float16", "is_output": True},
        },
        input_ids=["x", "res"],
        output_ids=["y"],
    )
    monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
    ref, seq_off = _run_compiled(dag, {"x": x, "res": res}, weights={"param::w": w})
    monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
    got, seq_on = _run_compiled(dag, {"x": x, "res": res}, weights={"param::w": w})
    assert len(seq_off._ops) == 4
    assert len(seq_on._ops) == 2
    assert torch.isfinite(got["y"]).all()
    torch.testing.assert_close(got["y"], ref["y"], rtol=1e-2, atol=1e-2)

    # 2. Standalone aten::_to_copy(fp32) -> custom::rms_norm (2 ops -> 1 op)
    dag_cast_only = _make_base_dag(
        ops={
            "op_cast": dict(dag["ops"]["op_cast"], input_tensor_ids=["x"], attributes={"args": [{"type": "tensor", "tensor_id": "x"}], "kwargs": {"dtype": {"type": "dtype", "value": "torch.float32"}}}),
            "op_norm": dict(dag["ops"]["op_norm"], output_tensor_ids=["y"]),
        },
        execution_order=["op_cast", "op_norm"],
        tensors={
            "x": {"shape": [2, 8, 16], "dtype": "float16", "is_input": True},
            "param::w": {"shape": [16], "dtype": "float16", "is_weight": True},
            "res_fp32": {"shape": [2, 8, 16], "dtype": "float32"},
            "y": {"shape": [2, 8, 16], "dtype": "float16", "is_output": True},
        },
        input_ids=["x"],
        output_ids=["y"],
    )
    monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
    ref2, seq_off2 = _run_compiled(dag_cast_only, {"x": x}, weights={"param::w": w})
    monkeypatch.delenv("NBX_DISABLE_FUSION", raising=False)
    got2, seq_on2 = _run_compiled(dag_cast_only, {"x": x}, weights={"param::w": w})
    assert len(seq_off2._ops) == 2
    assert len(seq_on2._ops) == 1
    torch.testing.assert_close(got2["y"], ref2["y"], rtol=1e-2, atol=1e-2)

    # 3. _to_copy with device kwarg must NOT be elided
    dag_dev = copy.deepcopy(dag_cast_only)
    dag_dev["ops"]["op_cast"]["attributes"]["kwargs"]["device"] = "cuda:0"
    c_dev = apply_pytorch_fusion_store(dag_dev["tensors"], dag_dev["ops"], dag_dev["execution_order"], {"y"})
    assert c_dev["norm_cast"] == 0
def test_rms_norm_fp32_non_contiguous(monkeypatch):
    torch.manual_seed(0)
    base = torch.randn(8, 4, dtype=torch.float32)
    x_nc = base.t()  # non-contiguous (4, 8)
    x_c = x_nc.contiguous()
    w = torch.randn(8, dtype=torch.float32)
    ref = F.rms_norm(x_c, (8,), w, 1e-6)

    calls = []
    orig_rms_norm = F.rms_norm

    def spy_rms_norm(*args, **kwargs):
        calls.append(args[0].dtype)
        return orig_rms_norm(*args, **kwargs)

    monkeypatch.setattr(F, "rms_norm", spy_rms_norm)

    assert not x_nc.is_contiguous()
    got_nc = rms_norm_fp32(x_nc, w, 1e-6)
    assert calls == []
    torch.testing.assert_close(got_nc, ref, rtol=1e-5, atol=1e-5)

    got_c = rms_norm_fp32(x_c, w, 1e-6)
    assert calls == [torch.float32]
    torch.testing.assert_close(got_c, ref, rtol=1e-5, atol=1e-5)

    x_f16 = x_nc.to(torch.float16)
    w_f16 = w.to(torch.float16)
    rms_norm_fp32(x_f16, w_f16, 1e-6)
    assert calls == [torch.float32, torch.float16]


def test_fused_glu_broadcast_and_scalar_promotion():
    torch.manual_seed(0)
    # 1. Broadcasting where up expands gate (1, 4) * (2, 4) and reverse (2, 4) * (1, 4)
    gate_small = torch.randn(1, 4, dtype=torch.float16)
    up_big = torch.randn(2, 4, dtype=torch.float16)
    torch.testing.assert_close(fused_swiglu(gate_small, up_big), F.silu(gate_small) * up_big)
    torch.testing.assert_close(fused_geglu(gate_small, up_big, "tanh"), F.gelu(gate_small, approximate="tanh") * up_big)
    torch.testing.assert_close(fused_swiglu(up_big, gate_small), F.silu(up_big) * gate_small)

    # 2. 0-D scalar fp32 up with fp16 gate preserves fp16 via torch.result_type
    scalar_up = torch.tensor(2.0, dtype=torch.float32)
    out_scalar = fused_swiglu(up_big, scalar_up)
    assert out_scalar.dtype == (F.silu(up_big) * scalar_up).dtype
    torch.testing.assert_close(out_scalar, F.silu(up_big) * scalar_up)

    # 3. Non-scalar mixed-dtype activation-before-promotion matches unfused F.silu(gate) * up
    up_fp32 = torch.randn(2, 4, dtype=torch.float32)
    out_mixed = fused_swiglu(up_big, up_fp32)
    ref_mixed = F.silu(up_big) * up_fp32
    assert out_mixed.dtype == ref_mixed.dtype
    torch.testing.assert_close(out_mixed, ref_mixed)


def test_fusion_store_respects_interceptors_and_intervening_mutation():
    base_dag = _make_base_dag(
        ops={
            "op_silu": {
                "op_type": "aten::silu",
                "input_tensor_ids": ["g"],
                "output_tensor_ids": ["s"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "g"}]},
            },
            "op_mul": {
                "op_type": "aten::mul",
                "input_tensor_ids": ["s", "u"],
                "output_tensor_ids": ["y"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "s"}, {"type": "tensor", "tensor_id": "u"}]},
            },
        },
        execution_order=["op_silu", "op_mul"],
        tensors={
            "g": {"shape": [2, 4], "dtype": "float16", "is_input": True},
            "u": {"shape": [2, 4], "dtype": "float16", "is_input": True},
            "s": {"shape": [2, 4], "dtype": "float16"},
            "y": {"shape": [2, 4], "dtype": "float16", "is_output": True},
        },
        input_ids=["g", "u"],
        output_ids=["y"],
    )

    d_uid = copy.deepcopy(base_dag)
    c_uid = apply_pytorch_fusion_store(d_uid["tensors"], d_uid["ops"], d_uid["execution_order"], {"y"},
        excluded_op_uids=frozenset({"op_mul"}),
    )
    assert c_uid["swiglu"] == 0

    d_type = copy.deepcopy(base_dag)
    c_type = apply_pytorch_fusion_store(d_type["tensors"], d_type["ops"], d_type["execution_order"], {"y"},
        excluded_op_types=frozenset({"aten::silu"}),
    )
    assert c_type["swiglu"] == 0

    d_mut = copy.deepcopy(base_dag)
    d_mut["ops"]["op_mut"] = {
        "op_type": "aten::copy_",
        "input_tensor_ids": ["u", "g"],
        "output_tensor_ids": ["u"],
        "attributes": {"args": [{"type": "tensor", "tensor_id": "u"}, {"type": "tensor", "tensor_id": "g"}]},
    }
    d_mut["execution_order"] = ["op_silu", "op_mut", "op_mul"]
    c_mut = apply_pytorch_fusion_store(d_mut["tensors"], d_mut["ops"], d_mut["execution_order"], {"y"},
    )
    assert c_mut["swiglu"] == 0


def test_compiled_sequence_fusion_wiring_guards():
    # 1. fp32_op_uids passed to CompiledSequence must block SwiGLU fusion
    swiglu_dag = _make_base_dag(
        ops={
            "op_silu": {
                "op_type": "aten::silu",
                "input_tensor_ids": ["g"],
                "output_tensor_ids": ["s"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "g"}]},
            },
            "op_mul": {
                "op_type": "aten::mul",
                "input_tensor_ids": ["s", "u"],
                "output_tensor_ids": ["y"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "s"}, {"type": "tensor", "tensor_id": "u"}]},
            },
        },
        execution_order=["op_silu", "op_mul"],
        tensors={
            "g": {"shape": [2, 4], "dtype": "float32", "is_input": True},
            "u": {"shape": [2, 4], "dtype": "float32", "is_input": True},
            "s": {"shape": [2, 4], "dtype": "float32"},
            "y": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        input_ids=["g", "u"],
        output_ids=["y"],
    )
    seq_default = CompiledSequence(copy.deepcopy(swiglu_dag), torch.device("cpu"), torch.float32, amp_enabled=False)
    seq_default.compile()
    assert [op.op_type for op in seq_default._ops] == ["custom::swiglu"]

    seq_fp32 = CompiledSequence(
        copy.deepcopy(swiglu_dag), torch.device("cpu"), torch.float32,
        amp_enabled=False, fp32_op_uids={"op_silu"},
    )
    seq_fp32.compile()
    assert [op.op_type for op in seq_fp32._ops] == ["aten::silu", "aten::mul"]

    # 2. register_op_uid_interceptor and register_op_interceptor must block residual_rms_norm fusion
    res_dag = _make_base_dag(
        ops={
            "op_add": {
                "op_type": "aten::add",
                "input_tensor_ids": ["x", "res"],
                "output_tensor_ids": ["sum"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "tensor", "tensor_id": "res"}], "kwargs": {"alpha": 1}},
            },
            "op_norm": {
                "op_type": "custom::rms_norm",
                "input_tensor_ids": ["sum", "param::w"],
                "output_tensor_ids": ["y"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "sum"}, {"type": "tensor", "tensor_id": "param::w"}], "epsilon": 1e-6},
            },
        },
        execution_order=["op_add", "op_norm"],
        tensors={
            "x": {"shape": [2, 4], "dtype": "float32", "is_input": True},
            "res": {"shape": [2, 4], "dtype": "float32", "is_input": True},
            "param::w": {"shape": [4], "dtype": "float32", "is_weight": True},
            "sum": {"shape": [2, 4], "dtype": "float32"},
            "y": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        input_ids=["x", "res"],
        output_ids=["y"],
    )
    seq_res_default = CompiledSequence(copy.deepcopy(res_dag), torch.device("cpu"), torch.float32, amp_enabled=False)
    seq_res_default.compile()
    assert [op.op_type for op in seq_res_default._ops] == ["custom::residual_rms_norm"]

    seq_uid_int = CompiledSequence(copy.deepcopy(res_dag), torch.device("cpu"), torch.float32, amp_enabled=False)
    seq_uid_int.register_op_uid_interceptor("op_add", lambda x, y: x + y)
    seq_uid_int.compile()
    assert [op.op_type for op in seq_uid_int._ops] == ["aten::add", "custom::rms_norm"]

    seq_type_int = CompiledSequence(copy.deepcopy(res_dag), torch.device("cpu"), torch.float32, amp_enabled=False)
    seq_type_int.register_op_interceptor("aten::add", lambda x, y: x + y)
    seq_type_int.compile()
    assert [op.op_type for op in seq_type_int._ops] == ["aten::add", "custom::rms_norm"]


def test_norm_cast_excluded_op_types():
    dag = _make_base_dag(
        ops={
            "op_cast": {
                "op_type": "aten::_to_copy",
                "input_tensor_ids": ["x"],
                "output_tensor_ids": ["x_fp32"],
                "attributes": {
                    "args": [{"type": "tensor", "tensor_id": "x"}],
                    "kwargs": {"dtype": {"type": "dtype", "value": "torch.float32"}},
                },
            },
            "op_norm": {
                "op_type": "custom::rms_norm",
                "input_tensor_ids": ["x_fp32", "param::w"],
                "output_tensor_ids": ["y"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x_fp32"}, {"type": "tensor", "tensor_id": "param::w"}], "epsilon": 1e-6},
            },
        },
        execution_order=["op_cast", "op_norm"],
        tensors={
            "x": {"shape": [2, 4], "dtype": "float16", "is_input": True},
            "param::w": {"shape": [4], "dtype": "float16", "is_weight": True},
            "x_fp32": {"shape": [2, 4], "dtype": "float32"},
            "y": {"shape": [2, 4], "dtype": "float16", "is_output": True},
        },
        input_ids=["x"],
        output_ids=["y"],
    )
    counts = apply_pytorch_fusion_store(dag["tensors"], dag["ops"], dag["execution_order"], {"y"},
        excluded_op_types=frozenset({"aten::_to_copy"}),
    )
    assert counts["norm_cast"] == 0


def test_compiled_sequence_skips_fusion_store_during_active_calibration():
    import copy
    import torch
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

    base_dag = _make_base_dag(
        ops={
            "op_add": {
                "op_type": "aten::add",
                "input_tensor_ids": ["x", "r"],
                "output_tensor_ids": ["h"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "tensor", "tensor_id": "r"}], "kwargs": {"alpha": 1}},
            },
            "op_norm": {
                "op_type": "custom::rms_norm",
                "input_tensor_ids": ["h", "param::w"],
                "output_tensor_ids": ["n"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "h"}, {"type": "tensor", "tensor_id": "param::w"}], "epsilon": 1e-6},
            },
            "op_silu": {
                "op_type": "aten::silu",
                "input_tensor_ids": ["n"],
                "output_tensor_ids": ["s"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "n"}]},
            },
            "op_mul": {
                "op_type": "aten::mul",
                "input_tensor_ids": ["s", "n"],
                "output_tensor_ids": ["y"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "s"}, {"type": "tensor", "tensor_id": "n"}]},
            },
        },
        execution_order=["op_add", "op_norm", "op_silu", "op_mul"],
        tensors={
            "x": {"shape": [2, 4], "dtype": "float16", "is_input": True},
            "r": {"shape": [2, 4], "dtype": "float16", "is_input": True},
            "param::w": {"shape": [4], "dtype": "float16", "is_weight": True},
            "h": {"shape": [2, 4], "dtype": "float16"},
            "n": {"shape": [2, 4], "dtype": "float16"},
            "s": {"shape": [2, 4], "dtype": "float16"},
            "y": {"shape": [2, 4], "dtype": "float16", "is_output": True},
        },
        input_ids=["x", "r"],
        output_ids=["y"],
    )
    base_dag["component_name"] = "model"
    weights = {"param::w": torch.ones(4, dtype=torch.float16)}

    # Active calibration: fusion store skipped so all 4 constituent ops run and are observed.
    dag_cal = copy.deepcopy(base_dag)
    cal.begin_calibration()
    try:
        seq_cal = CompiledSequence(dag_cal, torch.device("cpu"), torch.float32, amp_enabled=False)
        seq_cal.compile()
        assert dag_cal["execution_order"] == ["op_add", "op_norm", "op_silu", "op_mul"]
        seq_cal.bind_weights(weights)
        seq_cal.bind_inputs({"x": torch.ones(2, 4, dtype=torch.float16), "r": torch.ones(2, 4, dtype=torch.float16)})
        seq_cal.run()
        census = cal.active_census("model")
        observed = census.finalize()
        assert set(observed.keys()) == {"op_add", "op_norm", "op_silu", "op_mul"}
    finally:
        cal.end_calibration()

    # Outside calibration: fusion store still fuses residual+RMSNorm and SwiGLU.
    dag_run = copy.deepcopy(base_dag)
    seq_run = CompiledSequence(dag_run, torch.device("cpu"), torch.float32, amp_enabled=False)
    seq_run.compile()
    assert len(dag_run["execution_order"]) == 2
