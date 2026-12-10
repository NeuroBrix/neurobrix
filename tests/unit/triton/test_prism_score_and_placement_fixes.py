"""Unit tests for Prism score, placement, time-estimate, and solver-overhead fixes."""
from __future__ import annotations

import types
from unittest.mock import MagicMock, patch

import pytest

from neurobrix.triton.prism import time_estimate as TE
from neurobrix.triton.prism.memory_budget import DeviceReading
from neurobrix.triton.prism.profiler import ActivationProfiler
from neurobrix.triton.prism.solver import (
    InputConfig,
    ComponentMemory,
    DeviceState,
    PrismSolver,
    _effective_rank,
    order_candidates,
)
from neurobrix.triton.prism.work import Work, component_work


def _dev_facts(matmul_fp16=1e14, matmul_fp32=1e13, mem_bps=9e11, h2d_bps=1e10):
    return TE.DeviceFacts(
        matmul_flops={"float16": matmul_fp16, "float32": matmul_fp32},
        memory_bps=mem_bps,
        h2d_bps=h2d_bps,
        load_rates={"triton": {"BF16": {"device": {"cold": 5.0, "warm": 10.0}, "host": {"cold": 5.0, "warm": 10.0}}}},
        gemv_rates={"triton": {"float16": 500.0, "float32": 250.0}},
    )


def test_partial_cpu_placement_ranks_below_gpu_compute_strategies():
    """Partial-CPU component_placement / lazy_sequential must rank below op_level_tiling & layer_streaming."""
    cp_cpu = (10.5, "component_placement", {"transformer": ("cuda:0", {}), "vae": ("cpu", {})}, [])
    ls_cpu = (10.5, "lazy_sequential", {"transformer": ("cuda:0", {}), "vae": ("cpu", {})}, [])
    tiling = (60.0, "op_level_tiling", {"transformer": ("cuda:0", {}), "vae": ("cuda:0", {})}, [])
    streaming = (50.0, "layer_streaming", {"transformer": ("cuda:0", {}), "vae": ("cuda:0", {})}, [])
    cpu_exec = (10.0, "cpu_execution", {"transformer": ("cpu", {}), "vae": ("cpu", {})}, [])

    assert _effective_rank(cp_cpu) == 5
    assert _effective_rank(ls_cpu) == 5

    ranked = order_candidates(
        [cp_cpu, cpu_exec, streaming, ls_cpu, tiling],
        estimates={"op_level_tiling": 20.0, "layer_streaming": 30.0, "component_placement": 5.0, "lazy_sequential": 4.0},
    )
    names = [c[1] for c in ranked]
    assert names.index("op_level_tiling") < names.index("layer_streaming")
    assert names.index("layer_streaming") < names.index("component_placement")
    assert names.index("layer_streaming") < names.index("lazy_sequential")
    assert names.index("component_placement") < names.index("cpu_execution")
    assert names.index("lazy_sequential") < names.index("cpu_execution")


def test_component_level_dtype_and_widths_in_work_and_estimate_times():
    """_estimate_times uses component_dtypes[comp] and passes weight_dtype/widths to component_work."""
    graph = {
        "tensors": {
            "x": {"shape": [1, 16], "dtype": "float32"},
            "w": {"shape": [16, 16], "dtype": "float32", "is_parameter": True},
            "y": {"shape": [1, 16], "dtype": "float32"},
        },
        "ops": {
            "mm0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["y"], "attributes": {}},
        },
        "execution_order": ["mm0"],
        "output_tensor_ids": ["y"],
    }
    prof = ActivationProfiler(graph)
    w_fp32 = component_work(prof, {})
    w_fp16 = component_work(prof, {}, widths={"x": 2, "y": 2}, weight_dtype="float16")
    assert w_fp32.weight_bytes == 16 * 16 * 4
    assert w_fp16.weight_bytes == 16 * 16 * 2
    assert w_fp16.activation_bytes == (16 + 16) * 2

    # plan_seconds uses component_dtypes[comp] instead of model-wide dtype
    f = _dev_facts(matmul_fp16=1e14, matmul_fp32=1e13)
    works = {"transformer": Work(flops=1e13, weight_bytes=1024, activation_bytes=1024)}
    allocs = {"transformer": ("cuda:0", {})}
    t_fp16 = TE.plan_seconds(
        "single_gpu", allocs, works, {"transformer": 1}, {"cuda:0": f}, None, "float32",
        engine="triton", stored={"transformer": "BF16"}, component_dtypes={"transformer": "float16"},
    )
    t_fp32 = TE.plan_seconds(
        "single_gpu", allocs, works, {"transformer": 1}, {"cuda:0": f}, None, "float32",
        engine="triton", stored={"transformer": "BF16"},
    )
    assert t_fp16 < t_fp32

    # _estimate_times integration with component_dtypes and _request_sizing
    solver = PrismSolver()
    solver._mode = "triton"
    solver._component_dtypes = {"transformer": "float16"}
    solver._request_sizing = {"transformer": ({}, 2, {"x": 2, "y": 2})}
    comp = types.SimpleNamespace(name="transformer", graph=graph)
    solver._neural_components = [comp]
    solver._flow_topology = lambda _c: {"flow": {"order": ["transformer"]}}
    solver._model_category = "llm"
    solver._unloaded_by_request = lambda _c: set()
    solver._read_defaults = lambda _c: {}
    solver._stored_dtype_major = lambda _c: {"transformer": "BF16"}
    solver._flow_phases = lambda _c: [{"transformer"}]
    profile = types.SimpleNamespace(
        devices=[types.SimpleNamespace(
            index=0,
            has_unified_memory=False,
            measured={
                "matmul_tflops": {"float16": 100.0, "float32": 10.0},
                "memory_gbps": 900.0,
                "h2d_gbps": 10.0,
                "weight_load_gbps": {"triton": {"BF16": {"device": {"cold": 5.0, "warm": 10.0}}}},
            },
        )],
        host_measured=None,
        topology=None,
    )
    ic = InputConfig(steps=1, seq_len=1)
    est = solver._estimate_times([(1000.0, "single_gpu", {"transformer": ("cuda:0", {})}, [])],
                                types.SimpleNamespace(cache_path=None), ic, profile, "float32")
    assert isinstance(est["single_gpu"], float)


def test_link_seconds_follows_flow_order():
    """link_seconds traverses flow/execution order instead of size-descending allocations order."""
    allocs = {
        "transformer": ("cuda:1", {}),
        "text_encoder": ("cuda:0", {}),
        "vae": ("cuda:0", {}),
    }
    works = {
        "text_encoder": Work(output_bytes=1000),
        "transformer": Work(output_bytes=2000),
        "vae": Work(output_bytes=4000),
    }
    uses = {"text_encoder": 1, "transformer": 1, "vae": 1}
    links = {("cuda:0", "cuda:1"): 1000.0, ("cuda:1", "cuda:0"): 1000.0}
    # Execution order: text_encoder (cuda:0) -> transformer (cuda:1) -> vae (cuda:0)
    # Crossings: text_encoder.output (1000) + transformer.output (2000) = 3000 bytes -> 3.0 s
    sec = TE.link_seconds("component_placement", allocs, works, uses, links,
                          flow={"order": ["text_encoder", "transformer", "vae"]})
    assert sec == pytest.approx(3.0)


def test_triton_cpu_execution_priced_without_host_matmul_gflops():
    """Triton cpu_execution/cpu_streaming prices on GPU + H2D without host_matmul_gflops."""
    f = _dev_facts(matmul_fp16=1e14, mem_bps=1e12, h2d_bps=1e10)
    works = {"comp": Work(flops=1e12, weight_bytes=10**9, activation_bytes=10**6)}
    allocs = {"comp": ("cpu", {})}
    host_no_gemm = TE.HostFacts(matmul_flops=None, memory_bps=None, storage_bps=5e9)

    sec_exec = TE.plan_seconds("cpu_execution", allocs, works, {"comp": 2}, {"cuda:0": f}, host_no_gemm, "float16", engine="triton")
    sec_stream = TE.plan_seconds("cpu_streaming", allocs, works, {"comp": 2}, {"cuda:0": f}, host_no_gemm, "float16", engine="triton")
    assert sec_exec > 0.0
    assert sec_stream > sec_exec


def test_try_component_placement_no_20000mb_floor():
    """Smaller transformers/DiTs fit on 2x16GB cards without the hardcoded 20000 MB floor."""
    solver = PrismSolver()
    dev0 = DeviceState("cuda:0", capacity_mb=15500.0, budget_mb=15500.0)
    dev1 = DeviceState("cuda:1", capacity_mb=15500.0, budget_mb=15500.0)
    comp_mem = {
        "transformer": ComponentMemory("transformer", weight_bytes=9000 * 1024**2, activation_bytes=1000 * 1024**2, overhead_bytes=0),
        "vae": ComponentMemory("vae", weight_bytes=6000 * 1024**2, activation_bytes=500 * 1024**2, overhead_bytes=0),
    }
    sorted_comps = sorted(comp_mem.items(), key=lambda x: -x[1].total_bytes)
    prof_stub = types.SimpleNamespace(topology=types.SimpleNamespace(devices_have_fast_interconnect=lambda _ids: False))
    res = solver._try_component_placement(sorted_comps, comp_mem, [dev0, dev1], {}, prof_stub, None)
    assert res is not None
    allocs, _ = res
    assert allocs["transformer"][0] != allocs["vae"][0]


def test_classify_lifecycle_audio_and_reuses_flow_topology():
    """_classify_lifecycle supports audio branch and reuses _flow_topology without disk I/O."""
    solver = PrismSolver()
    solver._model_category = "audio"
    container = MagicMock()
    container.cache_path = None
    container.get_manifest.return_value = {"components": {"encoder": {}, "decoder": {}, "predictor": {}}}
    solver._flow_topology = MagicMock(return_value={"flow": {}})

    persistent, transient = solver._classify_lifecycle(container)
    solver._flow_topology.assert_called_once_with(container)
    assert persistent == {"decoder", "predictor"}
    assert transient == {"encoder"}


def test_try_single_gpu_lifecycle_serve_mode_overhead_and_max_act():
    """_try_single_gpu_lifecycle declines in serve_mode, adds 5% overhead, and uses max persistent activation."""
    solver = PrismSolver()
    solver._model_category = "diffusion"
    solver._needs_kv_cache = False
    solver._classify_lifecycle = lambda _c: ({"t1", "t2"}, {"vae"})
    dev = DeviceState("cuda:0", capacity_mb=10000.0, budget_mb=10000.0)
    comp_mem = {
        "t1": ComponentMemory("t1", weight_bytes=3000 * 1024**2, activation_bytes=1000 * 1024**2, overhead_bytes=0),
        "t2": ComponentMemory("t2", weight_bytes=2000 * 1024**2, activation_bytes=1500 * 1024**2, overhead_bytes=0),
        "vae": ComponentMemory("vae", weight_bytes=1000 * 1024**2, activation_bytes=500 * 1024**2, overhead_bytes=0),
    }
    sorted_comps = list(comp_mem.items())

    # serve_mode=True -> declines
    solver._serve_mode = True
    assert solver._try_single_gpu_lifecycle(sorted_comps, comp_mem, [dev], {}, None, None) is None

    # serve_mode=False -> persistent = (3000+2000) + max(1000,1500) = 6500; transient = 1500; total = 8000 * 1.05 = 8400
    solver._serve_mode = False
    solver._arena_over_allocation = lambda *a, **kw: None
    res = solver._try_single_gpu_lifecycle(sorted_comps, comp_mem, [dev], {}, None, None)
    assert res is not None

    # Tight budget: 8300 MB < 8400 MB (with 5% overhead) -> declines
    tight = DeviceState("cuda:0", capacity_mb=8300.0, budget_mb=8300.0)
    assert solver._try_single_gpu_lifecycle(sorted_comps, comp_mem, [tight], {}, None, None) is None


def test_try_component_placement_lazy_requires_two_devices():
    """_try_component_placement_lazy returns None if all components fit on one GPU."""
    solver = PrismSolver()
    solver._whole_component_mb = lambda _c, _n, mem, _d: mem.weight_mb + mem.activation_mb
    solver._whole_usable_mb = lambda d: d.capacity_mb
    solver._arena_over_allocation = lambda *a, **kw: None

    dev0 = DeviceState("cuda:0", capacity_mb=16000.0, budget_mb=16000.0)
    dev1 = DeviceState("cuda:1", capacity_mb=16000.0, budget_mb=16000.0)
    comp_mem = {
        "a": ComponentMemory("a", weight_bytes=4000 * 1024**2, activation_bytes=1000 * 1024**2, overhead_bytes=0),
        "b": ComponentMemory("b", weight_bytes=3000 * 1024**2, activation_bytes=1000 * 1024**2, overhead_bytes=0),
    }
    assert solver._try_component_placement_lazy(list(comp_mem.items()), comp_mem, [dev0, dev1], {}, None, None) is None


def test_solve_smart_caches_compute_memory_and_device_sharing():
    """solve_smart reuses _compute_memory across busy re-plan and caches device_sharing across _prepare_devices."""
    solver = PrismSolver()
    solver._memory_cache = {}
    solver._device_sharing_cache = {}

    # 1. Verify _compute_memory cache hit
    container = MagicMock()
    container.get_shard_sizes.return_value = {}
    container.get_manifest.return_value = {"model_name": "m", "family": "image"}
    comp = types.SimpleNamespace(name="comp", graph=None, get_dominant_dtype=lambda: "float16", attributes={})
    solver._model_category = "llm"
    solver._unloaded_by_request = lambda _c: set()
    solver._graph_as_executed = lambda c, _ctr: c

    with patch("neurobrix.triton.prism.solver._consumed_weight_bytes", return_value=1024) as mock_cwb:
        r1 = solver._compute_memory(container, [comp], None, "float16", profile=None, component_dtypes={"comp": "float16"})
        r2 = solver._compute_memory(container, [comp], None, "float16", profile=None, component_dtypes={"comp": "float16"})
        assert r1 is r2
        assert mock_cwb.call_count == 1

    # 2. Verify _device_reading caches read_device_sharing per device index
    dev = types.SimpleNamespace(
        index=0, has_unified_memory=False, memory_mb=16384.0,
        runtime_context_mb=300.0, runtime_total_mb=16384.0,
        get_device_string=lambda: "cuda:0",
    )
    reading = DeviceReading(kind="device", capacity_mb=16384.0, free_mb=16000.0, own_context_mb=300.0, measured=True)
    with patch("neurobrix.triton.prism.solver.read_device_sharing", return_value=reading) as mock_rds:
        solver._device_reading(dev, 16384.0, None)
        solver._device_reading(dev, 16384.0, None)
        assert mock_rds.call_count == 1
