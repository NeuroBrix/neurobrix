"""Unit tests for Task #2327: direct is_rng_graph_capturable() replay gate & expanded vertical epilogues."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import nbxtensor

from neurobrix.core.optim.passes.fusion_vertical import (
    lower_fusion_vertical_groups,
    plan_fusion_vertical,
)
from neurobrix.triton import replay


def test_replay_reads_is_rng_graph_capturable_directly(monkeypatch):
    seq = SimpleNamespace(_ops=[SimpleNamespace(op_type="aten::randn")])
    monkeypatch.setattr(nbxtensor, "is_rng_graph_capturable", lambda: True, raising=False)
    assert replay._has_uncapturable_rng(seq) is False
    monkeypatch.setattr(nbxtensor, "is_rng_graph_capturable", lambda: False, raising=False)
    assert replay._has_uncapturable_rng(seq) is True


def test_vertical_unary_relu_tanh_sigmoid_and_lowering():
    for op_type, name in (("aten::relu", "relu"), ("aten::tanh", "tanh"), ("aten::sigmoid", "sigmoid")):
        dag = {
            "tensors": {
                "a": {"shape": [4, 8]},
                "b": {"shape": [8, 8], "is_parameter": True},
                "m": {"shape": [4, 8]},
                "e": {"shape": [4, 8]},
                "out": {"shape": [4, 8], "is_output": True},
            },
            "ops": {
                "mm": {"op_type": "aten::mm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["m"]},
                "ep": {"op_type": op_type, "input_tensor_ids": ["m"], "output_tensor_ids": ["e"]},
                "tail": {"op_type": "aten::neg", "input_tensor_ids": ["e"], "output_tensor_ids": ["out"]},
            },
            "execution_order": ["mm", "ep", "tail"],
            "output_tensor_ids": ["out"],
        }
        plan = plan_fusion_vertical(dag)
        assert plan is not None and len(plan["groups"]) == 1
        assert plan["groups"][0]["epilogue"] == name
        rewire, drops, fused, skipped = lower_fusion_vertical_groups(
            plan, {"out"}, dag["tensors"], dag["ops"], dag["execution_order"]
        )
        assert fused == 1 and skipped == 0
        assert drops == {"ep"} and rewire == {"e": "m"}
        assert dag["ops"]["mm"]["op_type"] == "custom::mm_epilogue"
        assert dag["ops"]["mm"]["attributes"]["kwargs"]["epilogue"]["value"] == name


def test_vertical_binary_add_mul_hops0_and_guards():
    base_dag = {
        "tensors": {
            "res": {"shape": [4, 8]},
            "a": {"shape": [4, 8]},
            "b": {"shape": [8, 8], "is_parameter": True},
            "m": {"shape": [4, 8]},
            "e": {"shape": [4, 8]},
            "out": {"shape": [4, 8], "is_output": True},
        },
        "ops": {
            "mm": {"op_type": "aten::mm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["m"]},
            "add": {
                "op_type": "aten::add",
                "input_tensor_ids": ["m", "res"],
                "output_tensor_ids": ["e"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "m"}, {"type": "tensor", "tensor_id": "res"}]},
            },
            "tail": {"op_type": "aten::neg", "input_tensor_ids": ["e"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["mm", "add", "tail"],
        "output_tensor_ids": ["out"],
    }
    plan = plan_fusion_vertical(base_dag)
    assert plan is not None and plan["groups"][0]["epilogue"] == "add"
    assert plan["groups"][0]["other_tid"] == "res"
    rewire, drops, fused, skipped = lower_fusion_vertical_groups(
        plan, {"out"}, base_dag["tensors"], base_dag["ops"], base_dag["execution_order"]
    )
    assert fused == 1 and skipped == 0 and drops == {"add"} and rewire == {"e": "m"}
    assert base_dag["ops"]["mm"]["attributes"]["kwargs"]["other"] == {"type": "tensor", "tensor_id": "res"}
    assert "res" in base_dag["ops"]["mm"]["input_tensor_ids"]

    # Refuse alpha != 1
    bad_alpha = copy.deepcopy(base_dag)
    bad_alpha["ops"]["add"]["attributes"]["kwargs"] = {"alpha": {"value": 2}}
    assert plan_fusion_vertical(bad_alpha) is None

    # Refuse hops > 0
    hop_dag = {
        "tensors": {
            "res": {"shape": [4, 8]},
            "a": {"shape": [4, 8]},
            "b": {"shape": [8, 8], "is_parameter": True},
            "m": {"shape": [4, 8]},
            "v": {"shape": [4, 8]},
            "e": {"shape": [4, 8]},
            "out": {"shape": [4, 8], "is_output": True},
        },
        "ops": {
            "mm": {"op_type": "aten::mm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["m"]},
            "view": {"op_type": "aten::view", "input_tensor_ids": ["m"], "output_tensor_ids": ["v"]},
            "add": {"op_type": "aten::add", "input_tensor_ids": ["v", "res"], "output_tensor_ids": ["e"]},
            "tail": {"op_type": "aten::neg", "input_tensor_ids": ["e"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["mm", "view", "add", "tail"],
        "output_tensor_ids": ["out"],
    }
    assert plan_fusion_vertical(hop_dag) is None

    # Refuse other produced AFTER anchor
    late_other = {
        "tensors": {
            "x": {"shape": [4, 8]},
            "res": {"shape": [4, 8]},
            "a": {"shape": [4, 8]},
            "b": {"shape": [8, 8], "is_parameter": True},
            "m": {"shape": [4, 8]},
            "e": {"shape": [4, 8]},
            "out": {"shape": [4, 8], "is_output": True},
        },
        "ops": {
            "mm": {"op_type": "aten::mm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["m"]},
            "mk_res": {"op_type": "aten::silu", "input_tensor_ids": ["x"], "output_tensor_ids": ["res"]},
            "add": {"op_type": "aten::add", "input_tensor_ids": ["m", "res"], "output_tensor_ids": ["e"]},
            "tail": {"op_type": "aten::neg", "input_tensor_ids": ["e"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["mm", "mk_res", "add", "tail"],
        "output_tensor_ids": ["out"],
    }
    assert plan_fusion_vertical(late_other) is None
