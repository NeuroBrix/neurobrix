"""Pure-Python contract tests for `neurobrix.core.fusion` (torch-free)."""
from __future__ import annotations

from neurobrix.core.fusion import FUSION_PLAN_KEY, FUSION_REGISTRY, FusionEngine, FusionPlan


def _sample_dag():
    return {
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float32"},
            "w1": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "w2": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "b1": {"shape": [4], "dtype": "float32", "is_parameter": True},
            "res": {"shape": [2, 4], "dtype": "float32"},
            "h1": {"shape": [2, 4], "dtype": "float32"},
            "h2": {"shape": [2, 4], "dtype": "float32"},
            "act1": {"shape": [2, 4], "dtype": "float32"},
            "out": {"shape": [2, 4], "dtype": "float32"},
            "final_out": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "mm1": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w1"], "output_tensor_ids": ["h1"], "attributes": {}},
            "silu1": {"op_type": "aten::silu", "input_tensor_ids": ["h1"], "output_tensor_ids": ["act1"], "attributes": {}},
            "addmm1": {"op_type": "aten::addmm", "input_tensor_ids": ["b1", "act1", "w2"], "output_tensor_ids": ["h2"], "attributes": {}},
            "add1": {"op_type": "aten::add", "input_tensor_ids": ["h2", "res"], "output_tensor_ids": ["out"], "attributes": {}},
            "tail": {"op_type": "aten::clone", "input_tensor_ids": ["out"], "output_tensor_ids": ["final_out"], "attributes": {}},
        },
        "execution_order": ["mm1", "silu1", "addmm1", "add1", "tail"],
        "output_tensor_ids": ["final_out"],
    }


def test_opt_in_and_disable_env_controls():
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {}) is False
    assert FUSION_REGISTRY.is_enabled("fusion_horizontal", {}) is False
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1"}) is True
    assert FUSION_REGISTRY.is_enabled("fusion_horizontal", {"NBX_OPTIM_FUSION_HORIZONTAL": "1"}) is True
    assert FUSION_REGISTRY.is_enabled("fusion_vertical", {"NBX_OPTIM_FUSION_VERTICAL": "1", "NBX_DISABLE_FUSION": "1"}) is False


def test_fusion_engine_plans_vertical_unary_and_binary_and_roundtrips():
    dag = _sample_dag()
    env = {"NBX_OPTIM_FUSION_VERTICAL": "1"}
    fp = FusionEngine().plan(dag, env=env, apply_horizontal=False)
    assert len(fp.vertical) == 2
    assert (fp.vertical[0].anchor_uid, fp.vertical[0].epilogue) == ("mm1", "silu")
    assert (fp.vertical[1].anchor_uid, fp.vertical[1].epilogue, fp.vertical[1].other_input_tid) == ("addmm1", "add", "res")
    roundtrip = FusionPlan.from_dict(dag[FUSION_PLAN_KEY])
    assert roundtrip is not None and roundtrip.to_dict() == fp.to_dict()


def test_vertical_planner_refuses_binary_across_layout_hops_and_non_unit_alpha():
    env = {"NBX_OPTIM_FUSION_VERTICAL": "1"}
    dag_hop = {
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float32"},
            "w": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "res": {"shape": [2, 4], "dtype": "float32"},
            "h": {"shape": [2, 4], "dtype": "float32"},
            "r": {"shape": [2, 4], "dtype": "float32"},
            "out": {"shape": [2, 4], "dtype": "float32"},
            "final": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "mm0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["h"], "attributes": {}},
            "res0": {"op_type": "aten::reshape", "input_tensor_ids": ["h"], "output_tensor_ids": ["r"], "attributes": {}},
            "add0": {"op_type": "aten::add", "input_tensor_ids": ["r", "res"], "output_tensor_ids": ["out"], "attributes": {}},
            "tail": {"op_type": "aten::clone", "input_tensor_ids": ["out"], "output_tensor_ids": ["final"], "attributes": {}},
        },
        "execution_order": ["mm0", "res0", "add0", "tail"],
        "output_tensor_ids": ["final"],
    }
    assert FusionEngine().plan(dag_hop, env=env, apply_horizontal=False).vertical == []

    dag_alpha = {
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float32"},
            "w": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "res": {"shape": [2, 4], "dtype": "float32"},
            "h": {"shape": [2, 4], "dtype": "float32"},
            "out": {"shape": [2, 4], "dtype": "float32"},
            "final": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "mm0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["h"], "attributes": {}},
            "add0": {"op_type": "aten::add", "input_tensor_ids": ["h", "res"], "output_tensor_ids": ["out"], "attributes": {"alpha": 2}},
            "tail": {"op_type": "aten::clone", "input_tensor_ids": ["out"], "output_tensor_ids": ["final"], "attributes": {}},
        },
        "execution_order": ["mm0", "add0", "tail"],
        "output_tensor_ids": ["final"],
    }
    assert FusionEngine().plan(dag_alpha, env=env, apply_horizontal=False).vertical == []


def test_fusion_engine_plans_horizontal_addmm_siblings():
    dag = {
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float32"},
            "b1": {"shape": [4], "dtype": "float32", "is_parameter": True},
            "b2": {"shape": [4], "dtype": "float32", "is_parameter": True},
            "w1": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "w2": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "o1": {"shape": [2, 4], "dtype": "float32", "is_output": True},
            "o2": {"shape": [2, 4], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "a1": {"op_type": "aten::addmm", "input_tensor_ids": ["b1", "x", "w1"], "output_tensor_ids": ["o1"], "attributes": {}},
            "a2": {"op_type": "aten::addmm", "input_tensor_ids": ["b2", "x", "w2"], "output_tensor_ids": ["o2"], "attributes": {}},
        },
        "execution_order": ["a1", "a2"],
        "output_tensor_ids": ["o1", "o2"],
    }
    fp = FusionEngine().plan(dag, env={"NBX_OPTIM_FUSION_HORIZONTAL": "1"}, apply_horizontal=False)
    assert len(fp.horizontal) == 1
    assert fp.horizontal[0].op_type == "aten::addmm"
    assert fp.horizontal[0].op_uids == ("a1", "a2")
