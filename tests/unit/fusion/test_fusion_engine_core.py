"""Pure-Python contract tests for `neurobrix.core.fusion` (torch-free)."""
from __future__ import annotations

import copy

from neurobrix.core.fusion import FUSION_REGISTRY, FusionEngine, FusionRunSummary


def _sibling_mm_dag():
    return {
        "tensors": {
            "x": {"shape": [4, 8], "dtype": "float16"},
            "w1": {"shape": [8, 8], "dtype": "float16", "is_parameter": True},
            "w2": {"shape": [8, 8], "dtype": "float16", "is_parameter": True},
            "y1": {"shape": [4, 8], "dtype": "float16"},
            "y2": {"shape": [4, 8], "dtype": "float16"},
            "out": {"shape": [4, 8], "dtype": "float16", "is_output": True},
        },
        "ops": {
            "mm1": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w1"], "output_tensor_ids": ["y1"]},
            "mm2": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w2"], "output_tensor_ids": ["y2"]},
            "tail": {"op_type": "aten::add", "input_tensor_ids": ["y1", "y2"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["mm1", "mm2", "tail"],
        "output_tensor_ids": ["out"],
    }


def _vertical_dag():
    return {
        "tensors": {
            "a": {"shape": [4, 8]},
            "b": {"shape": [8, 8], "is_parameter": True},
            "m_out": {"shape": [4, 8]},
            "g_out": {"shape": [4, 8]},
            "final": {"shape": [4, 8], "is_output": True},
        },
        "ops": {
            "op_mm": {"op_type": "aten::mm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["m_out"]},
            "op_silu": {"op_type": "aten::silu", "input_tensor_ids": ["m_out"], "output_tensor_ids": ["g_out"]},
            "op_tail": {"op_type": "aten::neg", "input_tensor_ids": ["g_out"], "output_tensor_ids": ["final"]},
        },
        "execution_order": ["op_mm", "op_silu", "op_tail"],
        "output_tensor_ids": ["final"],
    }


def test_registry_defaults_and_opt_in():
    assert not FUSION_REGISTRY.is_enabled("fusion_horizontal", {})
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {})
    assert FUSION_REGISTRY.is_enabled("fusion_horizontal", {"NBX_OPTIM_FUSION_HORIZONTAL": "1"})
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1"})
    assert not FUSION_REGISTRY.is_enabled(
        "fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1", "NBX_DISABLE_FUSION": "1"}
    )
    assert not FUSION_REGISTRY.is_enabled(
        "fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1", "NBX_DISABLE_FUSION_VERTICAL": "1"}
    )


def test_fusion_engine_default_off_and_clears_stale_keys():
    dag = _vertical_dag()
    dag["_optim_fusion_vertical"] = {"stale": True}
    dag["_optim_fusion_horizontal"] = {"stale": True}
    res = FusionEngine().plan(dag, env={}, apply_horizontal=False)
    assert isinstance(res, FusionRunSummary)
    assert res.vertical_groups == 0
    assert res.horizontal_groups == 0
    assert "_optim_fusion_vertical" not in dag
    assert "_optim_fusion_horizontal" not in dag


def test_fusion_engine_horizontal_opt_in():
    dag = _sibling_mm_dag()
    res = FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_HORIZONTAL": "1"}, apply_horizontal=False)
    assert res.horizontal_groups == 1
    assert "_optim_fusion_horizontal" in dag
    res_applied = FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_HORIZONTAL": "1"}, apply_horizontal=True)
    assert res_applied.applied_horizontal_removed >= 1


def test_fusion_engine_vertical_parses_gelu_kwargs_and_rejects_unknown():
    dag_tanh = _vertical_dag()
    dag_tanh["ops"]["op_silu"] = {
        "op_type": "aten::gelu",
        "input_tensor_ids": ["m_out"],
        "output_tensor_ids": ["g_out"],
        "attributes": {"kwargs": {"approximate": {"value": "tanh"}}},
    }
    res = FusionEngine().plan(dag_tanh, env={"NBX_OPTIM_FUSION_VERTICAL": "1"}, apply_horizontal=False)
    assert res.vertical_groups == 1
    assert dag_tanh["_optim_fusion_vertical"]["groups"][0]["gelu_tanh"] is True

    dag_bad = copy.deepcopy(dag_tanh)
    dag_bad["ops"]["op_silu"]["attributes"] = {"kwargs": {"approximate": {"value": "bogus"}}}
    res_bad = FusionEngine().plan(dag_bad, env={"NBX_OPTIM_FUSION_VERTICAL": "1"}, apply_horizontal=False)
    assert res_bad.vertical_groups == 0
    assert "_optim_fusion_vertical" not in dag_bad


def test_fusion_engine_vertical_refuses_inplace_mutated_epilogue_output():
    dag = {
        "tensors": {
            "a": {"shape": [4, 8]},
            "b": {"shape": [8, 8], "is_parameter": True},
            "c": {"shape": [4, 8]},
            "m_out": {"shape": [4, 8]},
            "g_out": {"shape": [4, 8]},
            "mut_out": {"shape": [4, 8], "is_output": True},
        },
        "ops": {
            "op_mm": {"op_type": "aten::mm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["m_out"]},
            "op_gelu": {"op_type": "aten::gelu", "input_tensor_ids": ["m_out"], "output_tensor_ids": ["g_out"]},
            "op_inplace": {"op_type": "aten::add_", "input_tensor_ids": ["g_out", "c"], "output_tensor_ids": ["mut_out"]},
        },
        "execution_order": ["op_mm", "op_gelu", "op_inplace"],
        "output_tensor_ids": ["mut_out"],
    }
    res = FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_VERTICAL": "1"}, apply_horizontal=False)
    assert res.vertical_groups == 0
    assert "_optim_fusion_vertical" not in dag
