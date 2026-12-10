"""Torch-free contract tests for `neurobrix.triton.fusion.TritonFusionEngine`."""
from __future__ import annotations

import sys

from neurobrix.core.fusion import FusionEngine
from neurobrix.triton.fusion import TritonFusionEngine


def test_triton_fusion_engine_consumes_plan_without_torch():
    dag = {
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float32"},
            "w": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "h": {"shape": [2, 4], "dtype": "float32"},
            "out": {"shape": [2, 4], "dtype": "float32"},
            "final_out": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "mm0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["h"], "attributes": {}},
            "relu0": {"op_type": "aten::relu", "input_tensor_ids": ["h"], "output_tensor_ids": ["out"], "attributes": {}},
            "tail": {"op_type": "aten::clone", "input_tensor_ids": ["out"], "output_tensor_ids": ["final_out"], "attributes": {}},
        },
        "execution_order": ["mm0", "relu0", "tail"],
        "output_tensor_ids": ["final_out"],
    }
    had_torch = "torch" in sys.modules
    FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_VERTICAL": "1"}, apply_horizontal=False)
    stats = TritonFusionEngine().apply_to_dag(dag)
    assert stats["vertical_planned"] == 1
    if not had_torch:
        assert "torch" not in sys.modules
