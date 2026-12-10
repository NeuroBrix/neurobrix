"""PyTorch-branch contract tests for `neurobrix.pytorch.fusion.PyTorchFusionEngine`."""
from __future__ import annotations

import importlib.util
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch branch test requires torch")


def test_pytorch_fusion_engine_lowers_and_matches_unfused_numerics():
    import torch
    import torch.nn.functional as F
    from neurobrix.core.fusion import FusionEngine
    from neurobrix.pytorch.fusion import PyTorchFusionEngine

    dag = {
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float32"},
            "w": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "res": {"shape": [2, 4], "dtype": "float32"},
            "h": {"shape": [2, 4], "dtype": "float32"},
            "s": {"shape": [2, 4], "dtype": "float32"},
            "mm2_out": {"shape": [2, 4], "dtype": "float32"},
            "out": {"shape": [2, 4], "dtype": "float32"},
            "final_out": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "mm1": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["h"], "attributes": {}},
            "silu1": {"op_type": "aten::silu", "input_tensor_ids": ["h"], "output_tensor_ids": ["s"], "attributes": {}},
            "mm2": {"op_type": "aten::mm", "input_tensor_ids": ["s", "w"], "output_tensor_ids": ["mm2_out"], "attributes": {}},
            "add1": {"op_type": "aten::add", "input_tensor_ids": ["mm2_out", "res"], "output_tensor_ids": ["out"], "attributes": {}},
            "tail": {"op_type": "aten::clone", "input_tensor_ids": ["out"], "output_tensor_ids": ["final_out"], "attributes": {}},
        },
        "execution_order": ["mm1", "silu1", "mm2", "add1", "tail"],
        "output_tensor_ids": ["final_out"],
    }
    FusionEngine().plan(dag, env={}, apply_horizontal=False)
    stats = PyTorchFusionEngine().apply_to_dag(dag)
    assert stats["vertical_fused"] == 2
    assert dag["execution_order"] == ["mm1", "mm2", "tail"]
    assert dag["ops"]["mm1"]["op_type"] == "custom::torch_mm_epilogue"
    assert dag["ops"]["mm2"]["op_type"] == "custom::torch_mm_epilogue"

    x = torch.randn(2, 4)
    w = torch.randn(4, 4)
    res = torch.randn(2, 4)
    fn1 = PyTorchFusionEngine.resolve_epilogue_fn("custom::torch_mm_epilogue", "silu")
    fn2 = PyTorchFusionEngine.resolve_epilogue_fn("custom::torch_mm_epilogue", "add")
    got = fn2(fn1(x, w), w, res)
    ref = torch.mm(F.silu(torch.mm(x, w)), w) + res
    assert torch.allclose(got, ref)
