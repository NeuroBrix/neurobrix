"""Unit tests for the Triton Kernel Fusion Store and graph fusion passes."""
from __future__ import annotations

import nbxtensor

from neurobrix.kernels.classification import ATEN_CLASSIFICATION, OpExecution
from neurobrix.triton.fusion_store import (
    apply_fusion_store_passes,
    fuse_geglu_ops,
    fuse_residual_rms_norm_ops,
    fuse_swiglu_ops,
    resolve_fused_kernel,
)
from neurobrix.triton.kernels.classification import kernel_for


def test_fusion_store_resolves_public_nbxtensor_kernels():
    assert ATEN_CLASSIFICATION["custom::swiglu_fused"] == OpExecution.TRITON
    assert ATEN_CLASSIFICATION["custom::geglu_fused"] == OpExecution.TRITON
    assert ATEN_CLASSIFICATION["custom::residual_rms_norm_fused"] == OpExecution.TRITON

    for op_type, expected_fn in (
        ("custom::swiglu_fused", nbxtensor.fused_swiglu),
        ("custom::geglu_fused", nbxtensor.fused_geglu),
        ("custom::residual_rms_norm_fused", nbxtensor.fused_residual_rms_norm),
    ):
        resolved = resolve_fused_kernel(op_type)
        assert resolved is not None
        assert kernel_for(op_type) is resolved
        assert expected_fn.__name__ in resolved.__name__


def test_fuse_swiglu_and_geglu_ops_and_safety_guards():
    tensors = {
        "g": {"shape": [2, 8], "dtype": "float16"},
        "u": {"shape": [2, 8], "dtype": "float16"},
        "g_out": {"shape": [2, 8], "dtype": "float16"},
        "out": {"shape": [2, 8], "dtype": "float16"},
        "u_bad": {"shape": [2, 4], "dtype": "float16"},
        "g2_out": {"shape": [2, 8], "dtype": "float16"},
        "out2": {"shape": [2, 8], "dtype": "float16"},
    }
    ops = {
        "gelu0": {
            "op_uid": "gelu0",
            "op_type": "aten::gelu",
            "input_tensor_ids": ["g"],
            "output_tensor_ids": ["g_out"],
            "attributes": {"kwargs": {"approximate": {"type": "scalar", "value": "tanh"}}},
        },
        "mul0": {
            "op_uid": "mul0",
            "op_type": "aten::mul",
            "input_tensor_ids": ["g_out", "u"],
            "output_tensor_ids": ["out"],
            "output_shapes": [[2, 8]],
            "output_dtypes": ["float16"],
        },
        "gelu1": {
            "op_uid": "gelu1",
            "op_type": "aten::gelu",
            "input_tensor_ids": ["g"],
            "output_tensor_ids": ["g2_out"],
            "attributes": {"kwargs": {"approximate": "none"}},
        },
        "mul1": {
            "op_uid": "mul1",
            "op_type": "aten::mul",
            "input_tensor_ids": ["g2_out", "u_bad"],
            "output_tensor_ids": ["out2"],
            "output_shapes": [[2, 8]],
            "output_dtypes": ["float16"],
        },
    }
    order = ["gelu0", "mul0", "gelu1", "mul1"]
    count = fuse_geglu_ops(tensors, ops, order)
    assert count == 1
    assert order == ["custom.geglu_fused::0", "gelu1", "mul1"]
    fused = ops["custom.geglu_fused::0"]
    assert fused["op_type"] == "custom::geglu_fused"
    assert fused["input_tensor_ids"] == ["g", "u"]
    assert fused["output_tensor_ids"] == ["out"]
    assert fused["attributes"]["kwargs"]["approximate"]["value"] == "tanh"


def test_fuse_residual_rms_norm_ops_preserves_skip_and_respects_fp32_pins():
    tensors = {
        "x": {"shape": [2, 16], "dtype": "float16"},
        "r": {"shape": [2, 16], "dtype": "float16"},
        "w": {"shape": [16], "dtype": "float16"},
        "sum0": {"shape": [2, 16], "dtype": "float16"},
        "norm0": {"shape": [2, 16], "dtype": "float16"},
        "sum1": {"shape": [2, 16], "dtype": "float16"},
        "norm1": {"shape": [2, 16], "dtype": "float16"},
    }
    ops = {
        "add0": {
            "op_uid": "add0",
            "op_type": "aten::add",
            "input_tensor_ids": ["x", "r"],
            "output_tensor_ids": ["sum0"],
            "output_shapes": [[2, 16]],
            "attributes": {"kwargs": {"alpha": 1}},
            "output_dtypes": ["float16"],
        },
        "rms0": {
            "op_uid": "rms0",
            "op_type": "custom::rms_norm",
            "input_tensor_ids": ["sum0", "w"],
            "output_tensor_ids": ["norm0"],
            "output_shapes": [[2, 16]],
            "output_dtypes": ["float16"],
            "attributes": {"kwargs": {"epsilon": {"type": "scalar", "value": 1e-5}}},
        },
        "add1": {
            "op_uid": "add1",
            "op_type": "aten::add",
            "input_tensor_ids": ["sum0", "norm0"],
            "output_tensor_ids": ["sum1"],
            "output_shapes": [[2, 16]],
            "attributes": {"kwargs": {"alpha": 1}},
            "output_dtypes": ["float16"],
        },
        "rms1": {
            "op_uid": "rms1",
            "op_type": "custom::rms_norm",
            "input_tensor_ids": ["sum1", "w"],
            "output_tensor_ids": ["norm1"],
            "output_shapes": [[2, 16]],
            "output_dtypes": ["float16"],
            "attributes": {"kwargs": {"epsilon": {"type": "scalar", "value": 1e-5}}},
        },
    }
    order = ["add0", "rms0", "add1", "rms1"]
    count = fuse_residual_rms_norm_ops(tensors, ops, order, fp32_op_uids={"rms1"})
    assert count == 1
    assert order == ["custom.residual_rms_norm_fused::0", "add1", "rms1"]
    fused = ops["custom.residual_rms_norm_fused::0"]
    assert fused["op_type"] == "custom::residual_rms_norm_fused"
    assert fused["input_tensor_ids"] == ["x", "r", "w"]
    assert fused["output_tensor_ids"] == ["norm0", "sum0"]
    assert fused["attributes"]["kwargs"]["epsilon"]["value"] == 1e-5


def test_apply_fusion_store_passes_honors_disable_gates(monkeypatch):
    monkeypatch.setenv("NBX_DISABLE_GEGLU_FUSION", "1")
    monkeypatch.setenv("NBX_DISABLE_RESIDUAL_RMSNORM_FUSION", "1")
    tensors = {"g": {"shape": [2, 8], "dtype": "float16"}, "u": {"shape": [2, 8], "dtype": "float16"}}
    ops = {
        "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["g_out"], "attributes": {"kwargs": {"approximate": "none"}}},
        "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["g_out", "u"], "output_tensor_ids": ["out"]},
    }
    order = ["gelu0", "mul0"]
    apply_fusion_store_passes(tensors, ops, order)
    assert order == ["gelu0", "mul0"]
    assert fuse_swiglu_ops(tensors, ops, order) == 0

def test_fuse_residual_rms_norm_elides_intervening_fp32_to_copy(caplog):
    import logging

    tensors = {
        "x": {"shape": [2, 16], "dtype": "float16"},
        "r": {"shape": [2, 16], "dtype": "float16"},
        "w": {"shape": [16], "dtype": "float16"},
        "sum0": {"shape": [2, 16], "dtype": "float16"},
        "sum0_f32": {"shape": [2, 16], "dtype": "float32"},
        "norm0": {"shape": [2, 16], "dtype": "float16"},
    }
    ops = {
        "add0": {
            "op_uid": "add0",
            "op_type": "aten::add",
            "input_tensor_ids": ["x", "r"],
            "output_tensor_ids": ["sum0"],
            "output_shapes": [[2, 16]],
            "attributes": {"kwargs": {"alpha": 1}},
            "output_dtypes": ["float16"],
        },
        "cast0": {
            "op_uid": "cast0",
            "op_type": "aten::_to_copy",
            "input_tensor_ids": ["sum0"],
            "output_tensor_ids": ["sum0_f32"],
            "attributes": {"kwargs": {"dtype": {"type": "scalar", "value": "torch.float32"}}},
        },
        "rms0": {
            "op_uid": "rms0",
            "op_type": "custom::rms_norm",
            "input_tensor_ids": ["sum0_f32", "w"],
            "output_tensor_ids": ["norm0"],
            "output_shapes": [[2, 16]],
            "output_dtypes": ["float16"],
            "attributes": {
                "args": [{"type": "tensor", "tensor_id": "sum0_f32"}, {"type": "tensor", "tensor_id": "w"}],
                "kwargs": {"epsilon": {"type": "scalar", "value": 1e-5}},
            },
        },
    }
    order = ["add0", "cast0", "rms0"]
    with caplog.at_level(logging.INFO):
        apply_fusion_store_passes(tensors, ops, order)
    assert order == ["custom.residual_rms_norm_fused::0"]
    assert "cast0" not in ops and "rms0" not in ops and "add0" not in ops
    assert "[FusionStore] triton: swiglu=0 geglu=0 residual_rms_norm=1 elided_norm_casts=1" in caplog.text

def test_all_fusion_store_passes_respect_fp32_pins_on_every_removed_op():
    from neurobrix.triton.fusion_store import elide_norm_casts

    # 1. SwiGLU: silu pinned vs mul pinned
    sw_tensors = {"g": {"shape": [2, 8], "dtype": "float16"}, "u": {"shape": [2, 8], "dtype": "float16"}}
    for pin in ("silu0", "mul0"):
        ops = {
            "silu0": {"op_uid": "silu0", "op_type": "aten::silu", "input_tensor_ids": ["g"], "output_tensor_ids": ["s_out"]},
            "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["s_out", "u"], "output_tensor_ids": ["out"]},
        }
        order = ["silu0", "mul0"]
        assert fuse_swiglu_ops(sw_tensors, ops, order, fp32_op_uids={pin}) == 0
        assert order == ["silu0", "mul0"]

    # 2. GeGLU: gelu pinned vs mul pinned
    for pin in ("gelu0", "mul0"):
        ops = {
            "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["g_out"], "attributes": {"kwargs": {"approximate": "none"}}},
            "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["g_out", "u"], "output_tensor_ids": ["out"]},
        }
        order = ["gelu0", "mul0"]
        assert fuse_geglu_ops(sw_tensors, ops, order, fp32_op_uids={pin}) == 0
        assert order == ["gelu0", "mul0"]

    # 3. elide_norm_casts: cast pinned vs rms_norm consumer pinned
    c_tensors = {"sum0": {"shape": [2, 16], "dtype": "float16"}, "w": {"shape": [16], "dtype": "float16"}}
    for pin in ("cast0", "rms0"):
        ops = {
            "cast0": {"op_uid": "cast0", "op_type": "aten::_to_copy", "input_tensor_ids": ["sum0"], "output_tensor_ids": ["sum_f32"], "attributes": {"kwargs": {"dtype": {"type": "scalar", "value": "torch.float32"}}}},
            "rms0": {"op_uid": "rms0", "op_type": "custom::rms_norm", "input_tensor_ids": ["sum_f32", "w"], "output_tensor_ids": ["norm0"], "attributes": {"kwargs": {"epsilon": 1e-6}}},
        }
        order = ["cast0", "rms0"]
        assert elide_norm_casts(c_tensors, ops, order, fp32_op_uids={pin}) == 0
        assert order == ["cast0", "rms0"]

    # 4. residual_rms_norm: add pinned vs rms_norm pinned
    r_tensors = {"x": {"shape": [2, 16], "dtype": "float16"}, "r": {"shape": [2, 16], "dtype": "float16"}, "w": {"shape": [16], "dtype": "float16"}}
    for pin in ("add0", "rms0"):
        ops = {
            "add0": {"op_uid": "add0", "op_type": "aten::add", "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["sum0"], "attributes": {"kwargs": {"alpha": 1}}},
            "rms0": {"op_uid": "rms0", "op_type": "custom::rms_norm", "input_tensor_ids": ["sum0", "w"], "output_tensor_ids": ["norm0"], "attributes": {"kwargs": {"epsilon": 1e-6}}},
        }
        order = ["add0", "rms0"]
        assert fuse_residual_rms_norm_ops(r_tensors, ops, order, fp32_op_uids={pin}) == 0
        assert order == ["add0", "rms0"]


def test_normalize_for_branch_matches_compiled_fusion_with_fp32_island():
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_branch

    graph = {
        "tensors": {
            "x": {"shape": [2, 16], "dtype": "float16"},
            "r": {"shape": [2, 16], "dtype": "float16"},
            "w": {"shape": [16], "dtype": "float16"},
            "sum0": {"shape": [2, 16], "dtype": "float16"},
            "norm0": {"shape": [2, 16], "dtype": "float16"},
            "g": {"shape": [2, 8], "dtype": "float16"},
            "u": {"shape": [2, 8], "dtype": "float16"},
            "g_out": {"shape": [2, 8], "dtype": "float16"},
            "out": {"shape": [2, 8], "dtype": "float16"},
        },
        "ops": {
            "add0": {"op_uid": "add0", "op_type": "aten::add", "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["sum0"], "attributes": {"kwargs": {"alpha": 1}}},
            "rms0": {"op_uid": "rms0", "op_type": "custom::rms_norm", "input_tensor_ids": ["sum0", "w"], "output_tensor_ids": ["norm0"], "attributes": {"kwargs": {"epsilon": 1e-6}}},
            "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["g_out"], "attributes": {"kwargs": {"approximate": "none"}}},
            "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["g_out", "u"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["add0", "rms0", "gelu0", "mul0"],
    }
    pins = {"add0"}
    planned = normalize_for_branch(graph, "triton", fp32_op_uids=pins)

    import copy
    run_g = copy.deepcopy(graph)
    fuse_swiglu_ops(run_g["tensors"], run_g["ops"], run_g["execution_order"], fp32_op_uids=pins)
    apply_fusion_store_passes(run_g["tensors"], run_g["ops"], run_g["execution_order"], fp32_op_uids=pins)

    assert planned["execution_order"] == run_g["execution_order"] == ["add0", "rms0", "custom.geglu_fused::0"]
    assert set(planned["ops"].keys()) == set(run_g["ops"].keys())



def test_normalize_for_container_matches_compiled_for_fp16_and_non_fp16(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_container
    from neurobrix.triton.prism.runtime_widths import plan_time_contract

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    monkeypatch.delenv("NBX_ACTIVATIONS_FP16_SAFE", raising=False)
    cache_path = str(tmp_path / "ModelX")
    graph = {
        "tensors": {
            "x": {"shape": [2, 16], "dtype": "float16"},
            "r": {"shape": [2, 16], "dtype": "float16"},
            "w": {"shape": [16], "dtype": "float16"},
            "sum0": {"shape": [2, 16], "dtype": "float16"},
            "norm0": {"shape": [2, 16], "dtype": "float16"},
            "g": {"shape": [2, 8], "dtype": "float16"},
            "u": {"shape": [2, 8], "dtype": "float16"},
            "g_out": {"shape": [2, 8], "dtype": "float16"},
            "out": {"shape": [2, 8], "dtype": "float16"},
        },
        "ops": {
            "add0": {"op_uid": "add0", "op_type": "aten::add", "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["sum0"], "attributes": {"kwargs": {"alpha": 1}}},
            "rms0": {"op_uid": "rms0", "op_type": "custom::rms_norm", "input_tensor_ids": ["sum0", "w"], "output_tensor_ids": ["norm0"], "attributes": {"kwargs": {"epsilon": 1e-6}}},
            "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["g_out"], "attributes": {"kwargs": {"approximate": "none"}}},
            "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["g_out", "u"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["add0", "rms0", "gelu0", "mul0"],
    }
    rec = cal.CalibrationRecord.build(
        "ModelX",
        "lm",
        graph,
        {"add0": 1.41e5, "rms0": 4.0, "gelu0": 4.0, "mul0": 4.0},
        stimulus={"prompt": "p"},
        passes=2,
        reference="fp16",
    )
    rec.save(cal.store_path("ModelX", "lm"))
    container = SimpleNamespace(cache_path=cache_path)

    import copy
    for dt, expected_order in (
        ("float16", ["add0", "rms0", "custom.geglu_fused::0"]),
        ("bfloat16", ["custom.residual_rms_norm_fused::0", "custom.geglu_fused::0"]),
    ):
        planned = normalize_for_container(graph, "triton", "", container, "lm", compute_dtype=dt)
        pins = plan_time_contract(cache_path, "lm", graph, dt).fp32_op_uids
        compiled = copy.deepcopy(graph)
        fuse_swiglu_ops(compiled["tensors"], compiled["ops"], compiled["execution_order"], fp32_op_uids=pins)
        apply_fusion_store_passes(compiled["tensors"], compiled["ops"], compiled["execution_order"], fp32_op_uids=pins)
        assert planned["execution_order"] == compiled["execution_order"] == expected_order
        assert set(planned["ops"].keys()) == set(compiled["ops"].keys())



def test_geglu_reserves_mul_and_blocks_intervening_mutation():
    tensors = {
        "g": {"shape": [2, 8], "dtype": "float16"},
        "u": {"shape": [2, 8], "dtype": "float16"},
        "ga": {"shape": [2, 8], "dtype": "float16"},
        "gb": {"shape": [2, 8], "dtype": "float16"},
        "out": {"shape": [2, 8], "dtype": "float16"},
    }
    ops = {
        "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["ga"], "attributes": {"kwargs": {"approximate": "none"}}},
        "gelu1": {"op_uid": "gelu1", "op_type": "aten::gelu", "input_tensor_ids": ["u"], "output_tensor_ids": ["gb"], "attributes": {"kwargs": {"approximate": "none"}}},
        "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["ga", "gb"], "output_tensor_ids": ["out"]},
    }
    order = ["gelu0", "gelu1", "mul0"]
    assert fuse_geglu_ops(tensors, ops, order) == 1
    assert order == ["gelu1", "custom.geglu_fused::0"]
    assert "gelu1" in ops and "gelu0" not in ops

    # Intervening in-place mutation blocks fusion
    ops_mut = {
        "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["ga"], "attributes": {"kwargs": {"approximate": "none"}}},
        "mut0": {"op_uid": "mut0", "op_type": "aten::add_", "input_tensor_ids": ["u", "g"], "output_tensor_ids": ["u"]},
        "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["ga", "u"], "output_tensor_ids": ["out"]},
    }
    order_mut = ["gelu0", "mut0", "mul0"]
    assert fuse_geglu_ops(tensors, ops_mut, order_mut) == 0
    assert order_mut == ["gelu0", "mut0", "mul0"]


def test_residual_rms_norm_preserves_explicit_zero_epsilon():
    tensors = {"x": {"shape": [2, 16], "dtype": "float16"}, "r": {"shape": [2, 16], "dtype": "float16"}, "w": {"shape": [16], "dtype": "float16"}}
    ops = {
        "add0": {"op_uid": "add0", "op_type": "aten::add", "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["sum0"], "attributes": {"kwargs": {"alpha": 1}}},
        "rms0": {
            "op_uid": "rms0",
            "op_type": "custom::rms_norm",
            "input_tensor_ids": ["sum0", "w"],
            "output_tensor_ids": ["norm0"],
            "attributes": {"kwargs": {"epsilon": {"type": "scalar", "value": 0.0}}},
        },
    }
    order = ["add0", "rms0"]
    assert fuse_residual_rms_norm_ops(tensors, ops, order) == 1
    fused = ops["custom.residual_rms_norm_fused::0"]
    assert fused["attributes"]["kwargs"]["epsilon"]["value"] == 0.0


def test_triton_sequence_skips_fusion_store_during_active_calibration():
    import copy
    import inspect
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.triton.fusion_store import apply_sequence_fusion_passes
    from neurobrix.triton.sequence import TritonSequence

    assert "apply_sequence_fusion_passes(" in inspect.getsource(TritonSequence.compile)

    base_dag = {
        "component_name": "model",
        "ops": {
            "op_add": {
                "op_uid": "op_add",
                "op_type": "aten::add",
                "input_tensor_ids": ["x", "r"],
                "output_tensor_ids": ["h"],
                "attributes": {"kwargs": {"alpha": 1}},
            },
            "op_norm": {
                "op_uid": "op_norm",
                "op_type": "custom::rms_norm",
                "input_tensor_ids": ["h", "param::w"],
                "output_tensor_ids": ["n"],
                "attributes": {"kwargs": {"epsilon": {"type": "scalar", "value": 1e-6}}},
            },
            "op_silu": {
                "op_uid": "op_silu",
                "op_type": "aten::silu",
                "input_tensor_ids": ["n"],
                "output_tensor_ids": ["s"],
            },
            "op_mul": {
                "op_uid": "op_mul",
                "op_type": "aten::mul",
                "input_tensor_ids": ["s", "n"],
                "output_tensor_ids": ["y"],
            },
        },
        "execution_order": ["op_add", "op_norm", "op_silu", "op_mul"],
        "tensors": {
            "x": {"shape": [2, 4], "dtype": "float16", "is_input": True},
            "r": {"shape": [2, 4], "dtype": "float16", "is_input": True},
            "param::w": {"shape": [4], "dtype": "float16", "is_weight": True},
            "h": {"shape": [2, 4], "dtype": "float16"},
            "n": {"shape": [2, 4], "dtype": "float16"},
            "s": {"shape": [2, 4], "dtype": "float16"},
            "y": {"shape": [2, 4], "dtype": "float16", "is_output": True},
        },
        "input_tensor_ids": ["x", "r"],
        "output_tensor_ids": ["y"],
    }

    # Active calibration: swiglu + fusion store skipped so all 4 ops remain and can be observed.
    dag_cal = copy.deepcopy(base_dag)
    cal.begin_calibration()
    try:
        apply_sequence_fusion_passes(dag_cal, dag_cal["tensors"], dag_cal["ops"], dag_cal["execution_order"], set())
        assert dag_cal["execution_order"] == ["op_add", "op_norm", "op_silu", "op_mul"]
        census = cal.active_census("model")
        for uid in dag_cal["execution_order"]:
            census.observe_host(uid, 1.0, False)
        observed = census.finalize()
        assert set(observed.keys()) == {"op_add", "op_norm", "op_silu", "op_mul"}
    finally:
        cal.end_calibration()

    # Outside calibration: both residual_rms_norm and swiglu fuse.
    dag_run = copy.deepcopy(base_dag)
    apply_sequence_fusion_passes(dag_run, dag_run["tensors"], dag_run["ops"], dag_run["execution_order"], set())
    assert len(dag_run["execution_order"]) == 2


def test_normalize_for_container_skips_fusion_store_during_active_calibration(tmp_path):
    from types import SimpleNamespace
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_container

    graph = {
        "tensors": {
            "x": {"shape": [2, 16], "dtype": "float16"},
            "r": {"shape": [2, 16], "dtype": "float16"},
            "w": {"shape": [16], "dtype": "float16"},
            "sum0": {"shape": [2, 16], "dtype": "float16"},
            "norm0": {"shape": [2, 16], "dtype": "float16"},
            "g": {"shape": [2, 8], "dtype": "float16"},
            "u": {"shape": [2, 8], "dtype": "float16"},
            "g_out": {"shape": [2, 8], "dtype": "float16"},
            "out": {"shape": [2, 8], "dtype": "float16"},
        },
        "ops": {
            "add0": {"op_uid": "add0", "op_type": "aten::add", "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["sum0"], "attributes": {"kwargs": {"alpha": 1}}},
            "rms0": {"op_uid": "rms0", "op_type": "custom::rms_norm", "input_tensor_ids": ["sum0", "w"], "output_tensor_ids": ["norm0"], "attributes": {"kwargs": {"epsilon": 1e-6}}},
            "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["g_out"], "attributes": {"kwargs": {"approximate": "none"}}},
            "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["g_out", "u"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["add0", "rms0", "gelu0", "mul0"],
    }
    container = SimpleNamespace(cache_path=tmp_path)

    cal.begin_calibration()
    try:
        active = normalize_for_container(graph, "triton", "", container, "lm", compute_dtype="bfloat16")
        assert active["execution_order"] == ["add0", "rms0", "gelu0", "mul0"]
    finally:
        cal.end_calibration()

    inactive = normalize_for_container(graph, "triton", "", container, "lm", compute_dtype="bfloat16")
    assert inactive["execution_order"] == ["custom.residual_rms_norm_fused::0", "custom.geglu_fused::0"]


def test_layer_streaming_normalize_matches_plan_normalize_under_active_calibration(tmp_path):
    import copy
    from types import SimpleNamespace
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.core.optim.passes.normalize import graph_fingerprint
    from neurobrix.triton.core.optim.passes.normalize import normalize_for_container
    from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy

    graph = {
        "tensors": {
            "x": {"shape": [2, 16], "dtype": "float16"},
            "r": {"shape": [2, 16], "dtype": "float16"},
            "w": {"shape": [16], "dtype": "float16"},
            "sum0": {"shape": [2, 16], "dtype": "float16"},
            "norm0": {"shape": [2, 16], "dtype": "float16"},
            "g": {"shape": [2, 8], "dtype": "float16"},
            "u": {"shape": [2, 8], "dtype": "float16"},
            "g_out": {"shape": [2, 8], "dtype": "float16"},
            "out": {"shape": [2, 8], "dtype": "float16"},
        },
        "ops": {
            "add0": {"op_uid": "add0", "op_type": "aten::add", "input_tensor_ids": ["x", "r"], "output_tensor_ids": ["sum0"], "attributes": {"kwargs": {"alpha": 1}}},
            "rms0": {"op_uid": "rms0", "op_type": "custom::rms_norm", "input_tensor_ids": ["sum0", "w"], "output_tensor_ids": ["norm0"], "attributes": {"kwargs": {"epsilon": 1e-6}}},
            "gelu0": {"op_uid": "gelu0", "op_type": "aten::gelu", "input_tensor_ids": ["g"], "output_tensor_ids": ["g_out"], "attributes": {"kwargs": {"approximate": "none"}}},
            "mul0": {"op_uid": "mul0", "op_type": "aten::mul", "input_tensor_ids": ["g_out", "u"], "output_tensor_ids": ["out"]},
        },
        "execution_order": ["add0", "rms0", "gelu0", "mul0"],
    }
    container = SimpleNamespace(cache_path=tmp_path)

    cal.begin_calibration()
    try:
        plan_dag = normalize_for_container(graph, "triton", "", container, "lm", compute_dtype="bfloat16")
        me = SimpleNamespace(context=SimpleNamespace(
            layer_moe={},
            layer_graphs={"lm": graph_fingerprint(plan_dag)},
        ))
        base = SimpleNamespace(
            _dag=copy.deepcopy(graph),
            mode="triton",
            family="",
            _dtype_engine=SimpleNamespace(fp32_op_uids=set()),
        )
        cut_dag = LayerStreamingStrategy._graph_prism_cut(me, "lm", base)
        assert cut_dag["execution_order"] == ["add0", "rms0", "gelu0", "mul0"]
        assert graph_fingerprint(cut_dag) == graph_fingerprint(plan_dag)
    finally:
        cal.end_calibration()
def test_residual_rms_norm_fused_chain_passes_declared_weight_dtype_to_nbxtensor(monkeypatch):
    from nbxtensor import DType
    from neurobrix.triton.dtype import TritonDtypeEngine

    calls = []

    def _fake_fused(x, residual, weight, eps=1e-6, **kwargs):
        calls.append({"eps": eps, "weight_dtype": kwargs.get("weight_dtype")})
        return x, residual

    monkeypatch.setattr(nbxtensor, "fused_residual_rms_norm", _fake_fused)

    # Case 1: weight dtype declared in tensors[w]["dtype"] only
    tensors1 = {
        "x": {"shape": [2, 16], "dtype": "float16"},
        "r": {"shape": [2, 16], "dtype": "float16"},
        "w": {"shape": [16], "dtype": "bfloat16"},
    }
    ops1 = {
        "add0": {
            "op_uid": "add0",
            "op_type": "aten::add",
            "input_tensor_ids": ["x", "r"],
            "output_tensor_ids": ["sum0"],
            "attributes": {"kwargs": {"alpha": 1}},
        },
        "rms0": {
            "op_uid": "rms0",
            "op_type": "custom::rms_norm",
            "input_tensor_ids": ["sum0", "w"],
            "output_tensor_ids": ["norm0"],
            "attributes": {"kwargs": {"epsilon": {"type": "scalar", "value": 1e-6}}},
        },
    }
    order1 = ["add0", "rms0"]
    assert fuse_residual_rms_norm_ops(tensors1, ops1, order1) == 1
    fused1 = ops1["custom.residual_rms_norm_fused::0"]
    assert fused1["input_dtypes"] == ["float16", "float16", "bfloat16"]

    eng = TritonDtypeEngine(DType.float16, stores_fp64=False)
    kernel = resolve_fused_kernel("custom::residual_rms_norm_fused")
    wrapped1 = eng.wrap_op("residual_rms_norm_fused", kernel, op_uid=fused1["op_uid"], op_record=fused1)
    wrapped1("x", "r", "w", 1e-6)
    assert calls[-1] == {"eps": 1e-6, "weight_dtype": DType.bfloat16}

    # Case 2: weight dtype declared on rms_op["input_dtypes"][1] alone (and res_dt on add_op["input_dtypes"][1])
    tensors2 = {
        "x": {"shape": [2, 16], "dtype": "float16"},
        "r": {"shape": [2, 16], "dtype": "float16"},
        "w": {"shape": [16], "dtype": "float32"},
    }
    ops2 = {
        "add0": {
            "op_uid": "add0",
            "op_type": "aten::add",
            "input_tensor_ids": ["x", "r"],
            "input_dtypes": ["float16", "bfloat16"],
            "output_tensor_ids": ["sum0"],
            "attributes": {"kwargs": {"alpha": 1}},
        },
        "rms0": {
            "op_uid": "rms0",
            "op_type": "custom::rms_norm",
            "input_tensor_ids": ["sum0", "w"],
            "input_dtypes": ["float16", "bfloat16"],
            "output_tensor_ids": ["norm0"],
            "attributes": {"kwargs": {"epsilon": {"type": "scalar", "value": 1e-5}}},
        },
    }
    order2 = ["add0", "rms0"]
    assert fuse_residual_rms_norm_ops(tensors2, ops2, order2) == 1
    fused2 = ops2["custom.residual_rms_norm_fused::0"]
    assert fused2["input_dtypes"] == ["float16", "bfloat16", "bfloat16"]

    wrapped2 = eng.wrap_op("residual_rms_norm_fused", kernel, op_uid=fused2["op_uid"], op_record=fused2)
    wrapped2("x", "r", "w", 1e-5)
    assert calls[-1] == {"eps": 1e-5, "weight_dtype": DType.bfloat16}

    # Case 3: direct kernel call without weight_dtype forwards None cleanly
    kernel("x", "r", "w", 1e-6)
    assert calls[-1] == {"eps": 1e-6, "weight_dtype": None}
