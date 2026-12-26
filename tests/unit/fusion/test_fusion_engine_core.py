"""Pure-Python contract tests for `neurobrix.core.fusion` (torch-free)."""
from __future__ import annotations

import copy

from neurobrix.core.fusion import FUSION_REGISTRY, FusionEngine, FusionRunSummary
from neurobrix.core.optim.passes.fusion_horizontal import plan_fusion_horizontal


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
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {})
    assert not FUSION_REGISTRY.is_enabled("swiglu", {})
    assert FUSION_REGISTRY.is_enabled("fusion_horizontal", {"NBX_OPTIM_FUSION_HORIZONTAL": "1"})
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1"})
    assert not FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "0"})
    assert not FUSION_REGISTRY.is_enabled(
        "fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1", "NBX_DISABLE_FUSION": "1"}
    )
    assert not FUSION_REGISTRY.is_enabled(
        "fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1", "NBX_DISABLE_FUSION_VERTICAL": "1"}
    )


def test_fusion_engine_defaults_and_clears_stale_keys():
    dag = _vertical_dag()
    dag["_optim_fusion_vertical"] = {"stale": True}
    dag["_optim_fusion_horizontal"] = {"stale": True}
    # Default env: fusion_vertical (EXACT, default_on=True) plans the vertical group,
    # while fusion_horizontal (FLOATING, opt-in) stays off and clears its stale key.
    res = FusionEngine().plan(dag, env={})
    assert isinstance(res, FusionRunSummary)
    assert res.vertical_groups == 1
    assert res.horizontal_groups == 0
    assert "_optim_fusion_vertical" in dag
    assert "_optim_fusion_horizontal" not in dag

    # Explicit disable clears stale vertical key too.
    dag_off = _vertical_dag()
    dag_off["_optim_fusion_vertical"] = {"stale": True}
    res_off = FusionEngine().plan(dag_off, env={"NBX_OPTIM_FUSION_VERTICAL": "0"})
    assert res_off.vertical_groups == 0
    assert "_optim_fusion_vertical" not in dag_off


def test_fusion_engine_horizontal_opt_in():
    dag = _sibling_mm_dag()
    mm_plan = plan_fusion_horizontal(dag)
    assert mm_plan is not None and len(mm_plan["groups"]) == 1

    res = FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_HORIZONTAL": "1"})
    assert res.horizontal_groups == 1
    assert res.applied_horizontal_removed >= 1
    assert "_optim_fusion_horizontal" in dag


def test_fusion_engine_vertical_parses_gelu_kwargs_and_rejects_unknown():
    dag_tanh = _vertical_dag()
    dag_tanh["ops"]["op_silu"] = {
        "op_type": "aten::gelu",
        "input_tensor_ids": ["m_out"],
        "output_tensor_ids": ["g_out"],
        "attributes": {"kwargs": {"approximate": {"type": "scalar", "value": "tanh"}}},
    }
    res = FusionEngine().plan(dag_tanh, env={"NBX_OPTIM_FUSION_VERTICAL": "1"})
    assert res.vertical_groups == 1
    assert dag_tanh["_optim_fusion_vertical"]["groups"][0]["gelu_tanh"] is True

    dag_bad = copy.deepcopy(dag_tanh)
    dag_bad["ops"]["op_silu"]["attributes"] = {"kwargs": {"approximate": {"type": "scalar", "value": "bogus"}}}
    res_bad = FusionEngine().plan(dag_bad, env={"NBX_OPTIM_FUSION_VERTICAL": "1"})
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
    res = FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_VERTICAL": "1"})
    assert res.vertical_groups == 0
    assert "_optim_fusion_vertical" not in dag
