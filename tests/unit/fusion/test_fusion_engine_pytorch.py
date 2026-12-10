"""PyTorch-branch contract tests for `neurobrix.pytorch.fusion.PyTorchFusionEngine`."""
from __future__ import annotations

import importlib.util
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch branch test requires torch")


def test_pytorch_fusion_engine_reads_plan_without_wrapping_vertical_ops():
    from neurobrix.core.fusion import FusionEngine
    from neurobrix.pytorch.fusion import PyTorchFusionEngine

    dag = {
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float32"},
            "w": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "h": {"shape": [2, 4], "dtype": "float32"},
            "s": {"shape": [2, 4], "dtype": "float32"},
            "final_out": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "mm1": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["h"], "attributes": {}},
            "silu1": {"op_type": "aten::silu", "input_tensor_ids": ["h"], "output_tensor_ids": ["s"], "attributes": {}},
            "tail": {"op_type": "aten::clone", "input_tensor_ids": ["s"], "output_tensor_ids": ["final_out"], "attributes": {}},
        },
        "execution_order": ["mm1", "silu1", "tail"],
        "output_tensor_ids": ["final_out"],
    }
    FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_VERTICAL": "1"}, apply_horizontal=False)
    stats = PyTorchFusionEngine().apply_to_dag(dag)
    assert stats["vertical_planned"] == 1
    assert dag["execution_order"] == ["mm1", "silu1", "tail"]
