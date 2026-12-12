"""Card-less unit tests for the PyTorch Kernel Fusion Store and native F.rms_norm."""
from __future__ import annotations

import copy
import torch

from neurobrix.pytorch.core.dtype.engine import rms_norm_fp32
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
from neurobrix.pytorch.kernels.ops.fusion_store_torch import apply_pytorch_fusion_store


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
            "op_add": {"op_type": "aten::add", "input_tensor_ids": ["x", "res"], "output_tensor_ids": ["res_next"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "tensor", "tensor_id": "res"}]}},
            "op_norm": {"op_type": "custom::rms_norm", "input_tensor_ids": ["res_next", "param::w"], "output_tensor_ids": ["normed"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "res_next"}, {"type": "tensor", "tensor_id": "param::w"}], "epsilon": 1e-5}},
            "op_out": {"op_type": "aten::add", "input_tensor_ids": ["res_next", "normed"], "output_tensor_ids": ["y"], "args": [], "attributes": {"args": [{"type": "tensor", "tensor_id": "res_next"}, {"type": "tensor", "tensor_id": "normed"}]}},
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
    c1 = apply_pytorch_fusion_store(dag, dag["tensors"], dag["ops"], dag["execution_order"], {"y1", "y2"})
    assert c1 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0}

    # Single consumer but fp32_op_uids blocks fusion
    dag_fp32 = copy.deepcopy(dag)
    dag_fp32["execution_order"] = ["op_silu", "op_mul1"]
    c2 = apply_pytorch_fusion_store(
        dag_fp32, dag_fp32["tensors"], dag_fp32["ops"], dag_fp32["execution_order"], {"y1"},
        fp32_op_uids=frozenset({"op_silu"}),
    )
    assert c2 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0}

    # Graph output blocks fusion
    c3 = apply_pytorch_fusion_store(
        dag_fp32, dag_fp32["tensors"], dag_fp32["ops"], dag_fp32["execution_order"], {"s_out", "y1"},
    )
    assert c3 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0}

    # NBX_DISABLE_FUSION=1 blocks fusion
    monkeypatch.setenv("NBX_DISABLE_FUSION", "1")
    c4 = apply_pytorch_fusion_store(
        dag_fp32, dag_fp32["tensors"], dag_fp32["ops"], dag_fp32["execution_order"], {"y1"},
    )
    assert c4 == {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0}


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
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "tensor", "tensor_id": "res"}]},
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
                "attributes": {"args": [{"type": "tensor", "tensor_id": "res_next"}, {"type": "tensor", "tensor_id": "normed"}]},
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
    c_dev = apply_pytorch_fusion_store(dag_dev, dag_dev["tensors"], dag_dev["ops"], dag_dev["execution_order"], {"y"})
    assert c_dev["norm_cast"] == 0
