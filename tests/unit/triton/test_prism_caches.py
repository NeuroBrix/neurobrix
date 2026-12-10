"""Unit tests for plan-identical Triton Prism solver caches."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from neurobrix.triton.prism import autodetect, memory_budget
from neurobrix.triton.prism.plan_cache import (
    _MEMORY_CACHE_ATTRS, _SOLVE_CACHE_ATTRS,
    clear_solve_caches,
    init_solve_caches,
)
from neurobrix.triton.prism.profiler import ActivationProfiler, InputConfig, dag_last_uses
from neurobrix.triton.prism.runtime_widths import _cached_itemsize, _cached_storage_dtype
from neurobrix.triton.prism.solver import PrismSolver, order_candidates


def _make_simple_dag(shape=(2, 8)):
    return {
        "inputs": ["x"],
        "outputs": ["z"],
        "execution_order": ["op1", "op2"],
        "tensors": {
            "x": {"shape": list(shape), "dtype": "float16", "is_parameter": False},
            "w": {"shape": [8, 8], "dtype": "float16", "is_parameter": True},
            "y": {"shape": list(shape), "dtype": "float16", "is_parameter": False},
            "z": {"shape": list(shape), "dtype": "float16", "is_parameter": False},
        },
        "ops": {
            "op1": {
                "op_type": "aten::linear",
                "input_tensor_ids": ["x", "w"],
                "output_tensor_ids": ["y"],
                "attributes": {},
            },
            "op2": {
                "op_type": "aten::relu",
                "input_tensor_ids": ["y"],
                "output_tensor_ids": ["z"],
                "attributes": {},
            },
        },
    }


def _make_container(dag):
    comp = SimpleNamespace(
        name="dit",
        graph=dag,
        get_dominant_dtype=lambda: "float16",
    )
    container = MagicMock()
    container.cache_path = None
    container.get_shard_sizes.return_value = {}
    container.get_manifest.return_value = {
        "model_name": "test-model",
        "family": "diffusion",
        "components": {"dit": {"role": "diffusion"}},
    }
    container.get_components.return_value = [comp]
    return container


def _make_profile():
    dev = SimpleNamespace(index=0, name="GPU0", memory_mb=16384, measured=False, has_native_bf16=True, brand="nvidia", architecture="ampere")
    return SimpleNamespace(devices=[dev], topology=None, host=None, has_native_bf16=True, stores_fp64=True, attention_operands=None, conv3d_workspace=None, op_workspace=None, pool_rules=None)


def test_compute_memory_cache_hit_restores_full_solver_dict():
    from neurobrix.branch_door import choose
    choose("triton")
    """Running _compute_memory twice through a cache hit restores identical solver __dict__ state."""
    dag = _make_simple_dag()
    container = _make_container(dag)
    profile = _make_profile()
    cfg = InputConfig(batch_size=1, seq_len=2)

    ref_solver = PrismSolver()
    ref_solver._mode = "compiled"
    ref_out = ref_solver._compute_memory(container, container.get_components(), cfg, "float16", profile)
    ref_dict = {k: v for k, v in ref_solver.__dict__.items() if k not in _SOLVE_CACHE_ATTRS}

    cached_solver = PrismSolver()
    cached_solver._mode = "compiled"
    init_solve_caches(cached_solver)
    out1 = cached_solver._compute_memory(container, container.get_components(), cfg, "float16", profile)
    dict_after_first = {k: v for k, v in cached_solver.__dict__.items() if k not in _SOLVE_CACHE_ATTRS}

    # Wipe every cached side-effect attribute before the 2nd (cache-hit) call
    for attr in _MEMORY_CACHE_ATTRS:
        cached_solver.__dict__.pop(attr, None)

    with patch.object(ActivationProfiler, "estimate_peak_memory", side_effect=AssertionError("must hit cache")):
        out2 = cached_solver._compute_memory(container, container.get_components(), cfg, "float16", profile)

    dict_after_second = {k: v for k, v in cached_solver.__dict__.items() if k not in _SOLVE_CACHE_ATTRS}

    assert out1 == ref_out
    assert out2 == ref_out
    assert dict_after_first == ref_dict
    assert dict_after_second == ref_dict


def test_memory_budget_has_no_nvidia_smi_or_global_ttl_cache():
    """nvidia-smi queries live only in autodetect.py; memory_budget has no process-global TTL cache."""
    mb_src = inspect.getsource(memory_budget)
    assert "nvidia-smi" not in mb_src
    assert "subprocess" not in mb_src
    assert not hasattr(memory_budget, "_SHARING_SNAPSHOT_CACHE")
    assert not hasattr(memory_budget, "_SHARING_SNAPSHOT_TTL_S")
    assert not hasattr(memory_budget, "clear_device_sharing_cache")


def test_autodetect_snapshot_and_read_all_device_sharing():
    """autodetect.device_sharing_snapshot queries nvidia-smi once and feeds memory_budget."""
    gpu_csv = "0, GPU-AAA, Disabled, 1000, 16384\n1, GPU-BBB, Enabled, 2000, 16384\n"
    apps_csv = "GPU-AAA, 999999, 500\n"
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        if "--query-gpu=" in cmd[1]:
            return SimpleNamespace(returncode=0, stdout=gpu_csv)
        return SimpleNamespace(returncode=0, stdout=apps_csv)

    with patch.object(autodetect, "_device_mask", return_value=None), \
         patch.object(autodetect.subprocess, "run", side_effect=fake_run):
        snap = autodetect.device_sharing_snapshot()
        readings = memory_budget.read_all_device_sharing(num_gpus=2, sharing_snapshot=snap)

    assert len(calls) == 2
    assert set(readings.keys()) == {0, 1}
    assert readings[0].held_by_others_mb == 500.0
    assert readings[0].free_mb == 15384.0
    assert readings[1].display_active is True
    assert readings[1].free_mb == 14384.0


def test_per_solve_device_sharing_cache_refreshes_across_solves():
    """cached_device_sharing reuses readings within one solve and refreshes on the next solve."""
    from neurobrix.triton.prism.plan_cache import cached_device_sharing

    solver = PrismSolver()
    readings = iter([
        memory_budget.DeviceReading(kind="device", capacity_mb=16384, free_mb=10000, measured=True),
        memory_budget.DeviceReading(kind="device", capacity_mb=16384, free_mb=8000, measured=True),
    ])
    calls = []

    def reader(idx):
        calls.append(idx)
        return next(readings)

    init_solve_caches(solver)
    r1 = cached_device_sharing(solver, 0, reader)
    r2 = cached_device_sharing(solver, 0, reader)
    assert r1.free_mb == 10000
    assert r2.free_mb == 10000
    assert calls == [0]
    clear_solve_caches(solver)

    # New solve (e.g. OOM replan within <2s) gets fresh reading
    init_solve_caches(solver)
    r3 = cached_device_sharing(solver, 0, reader)
    assert r3.free_mb == 8000
    assert calls == [0, 0]
    clear_solve_caches(solver)


def test_zero_plan_difference_and_helper_caches():
    """Helper caches (dag_last_uses, runtime_widths, order_candidates) preserve exact outputs."""
    dag = _make_simple_dag()
    lu1 = dag_last_uses(dag)
    lu2 = dag_last_uses(dag)
    assert lu1 == lu2 == {"y": "op1", "z": "op2"}

    assert _cached_itemsize("float16") == 2
    assert _cached_storage_dtype("float16", False) == "float16"

    cands = [
        (90.0, "component_placement", {"a": ("cpu", {}), "b": ("cuda:0", {})}),
        (80.0, "single_gpu", {"a": ("cuda:0", {})}),
    ]
    ordered = order_candidates(cands, {})
    assert [c[1] for c in ordered] == ["single_gpu", "component_placement"]

    ap = ActivationProfiler(dag)
    smap = ap.build_symbol_map(InputConfig(batch_size=1, seq_len=2))
    cfg = InputConfig(batch_size=1, seq_len=2, dtype="float16")
    res_no_ov = ap.estimate_peak_memory(cfg)
    res_with_ov = ap.estimate_peak_memory(cfg, vram_per_gpu_bytes=1024 * 1024 * 1024)
    assert res_no_ov.peak_bytes == res_with_ov.peak_bytes
    assert res_with_ov.overflow_ops == []
