"""Unit tests for Triton Prism planning fixes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from neurobrix.triton.prism.solver import ComponentMemory, DeviceState, PrismSolver
from neurobrix.triton.prism.time_estimate import execution_order_for, link_seconds
from neurobrix.triton.prism.work import Work, component_work


def test_component_placement_removes_20000_mb_floor():
    """Attention components smaller than 20000 MB fit on cards below 20000 MB without hitting a 20000 MB floor."""
    solver = PrismSolver()
    solver._declined = {}
    solver._whole_component_mb = lambda _c, _n, m, _d: (m.weight_bytes + m.activation_bytes) / 1024**2
    solver._whole_usable_mb = lambda d: d.budget_mb
    solver._arena_over_allocation = lambda *_a, **_k: None

    # 8000 MB * 1.20 = 9600 MB < 12000 MB card budget (would fail under old max(req*1.2, 20000))
    comp_mem = {
        "transformer": ComponentMemory("transformer", weight_bytes=7000 * 1024**2, activation_bytes=1000 * 1024**2, overhead_bytes=0),
        "vae": ComponentMemory("vae", weight_bytes=4500 * 1024**2, activation_bytes=500 * 1024**2, overhead_bytes=0),
    }
    devices = [
        DeviceState("cuda:0", capacity_mb=12000.0, budget_mb=12000.0),
        DeviceState("cuda:1", capacity_mb=12000.0, budget_mb=12000.0),
    ]
    container = MagicMock()
    container.get_manifest.return_value = {"model_name": "m", "family": "diffusion", "components": {"transformer": {}, "vae": {}}}
    profile = SimpleNamespace(devices=[SimpleNamespace(index=0), SimpleNamespace(index=1)], topology=SimpleNamespace(devices_have_fast_interconnect=lambda _idxs: False))

    res = solver._try_component_placement(
        [("transformer", comp_mem["transformer"]), ("vae", comp_mem["vae"])],
        comp_mem, devices, {}, profile, container,
    )
    assert res is not None
    allocs, _ = res
    assert "transformer" in allocs and "vae" in allocs


def test_component_placement_declines_explicitly_when_fewer_than_two_devices():
    """Component placement records an explicit _decline reason when all components land on one device."""
    solver = PrismSolver()
    solver._declined = {}
    solver._whole_component_mb = lambda _c, _n, m, _d: (m.weight_bytes + m.activation_bytes) / 1024**2
    solver._whole_usable_mb = lambda d: d.budget_mb
    solver._arena_over_allocation = lambda *_a, **_k: None

    comp_mem = {
        "transformer": ComponentMemory("transformer", weight_bytes=2000 * 1024**2, activation_bytes=500 * 1024**2, overhead_bytes=0),
        "vae": ComponentMemory("vae", weight_bytes=1000 * 1024**2, activation_bytes=500 * 1024**2, overhead_bytes=0),
    }
    devices = [
        DeviceState("cuda:0", capacity_mb=16000.0, budget_mb=16000.0),
        DeviceState("cuda:1", capacity_mb=16000.0, budget_mb=16000.0),
    ]
    container = MagicMock()
    container.get_manifest.return_value = {"model_name": "m", "family": "diffusion", "components": {"transformer": {}, "vae": {}}}
    profile = SimpleNamespace(devices=[SimpleNamespace(index=0), SimpleNamespace(index=1)], topology=SimpleNamespace(devices_have_fast_interconnect=lambda _idxs: False))

    res = solver._try_component_placement_lazy(
        [("transformer", comp_mem["transformer"]), ("vae", comp_mem["vae"])],
        comp_mem, devices, {}, profile, container,
    )
    assert res is None
    assert "component_placement" in solver._declined
    assert "fewer than 2 devices" in solver._declined["component_placement"]


def test_lifecycle_persistent_activation_uses_max_not_sum():
    """_try_single_gpu_lifecycle sums persistent weights and takes max of persistent activations."""
    solver = PrismSolver()
    solver._model_category = "diffusion"
    solver._needs_kv_cache = False
    solver._classify_lifecycle = lambda _c: ({"t1", "t2"}, {"vae"})
    solver._effective_capacity_mb = lambda d: d.budget_mb
    solver._arena_over_allocation = lambda *_a, **_k: None

    # weights: 3000 + 3000 = 6000; max(act): max(1000, 1000) = 1000; transient: 1500 -> peak = 8500 <= 9000
    # Under sum(act), peak would be 6000 + 2000 + 1500 = 9500 > 9000 (would fail).
    dev = DeviceState("cuda:0", capacity_mb=9000.0, budget_mb=9000.0)
    comp_mem = {
        "t1": ComponentMemory("t1", weight_bytes=3000 * 1024**2, activation_bytes=1000 * 1024**2, overhead_bytes=0),
        "t2": ComponentMemory("t2", weight_bytes=3000 * 1024**2, activation_bytes=1000 * 1024**2, overhead_bytes=0),
        "vae": ComponentMemory("vae", weight_bytes=1000 * 1024**2, activation_bytes=500 * 1024**2, overhead_bytes=0),
    }
    container = MagicMock()
    container.get_manifest.return_value = {"components": {"t1": {}, "t2": {}, "vae": {}}}
    profile = SimpleNamespace(devices=[SimpleNamespace(index=0)])

    res = solver._try_single_gpu_lifecycle(list(comp_mem.items()), comp_mem, [dev], {}, profile, container)
    assert res is not None


def test_kv_dtype_and_work_use_decoder_component_dtype(tmp_path):
    """_kv_cache_for_component and component_work use per-component runtime dtype."""
    solver = PrismSolver()
    solver._component_dtypes = {"decoder": "float16"}
    solver._read_defaults = lambda _c: {"max_tokens": 16}
    solver._max_context = lambda: 2048
    solver._kv_token_bytes = lambda _c, dt: 1024 if dt == "float16" else 2048

    container = MagicMock()
    container.cache_path = tmp_path
    container.topology = {"flow": {}}                # a model that reads no image: no places in the margin
    container.get_manifest.return_value = {"model_name": "m", "family": "llm", "components": {"decoder": {}}}
    solver._read_lm_config = lambda _c: {
        "component_name": "decoder", "layers": 1, "kv_heads": 1, "k_dim": 64, "v_dim": 64,
    }
    # Force declared entry path via _declared_kv_entry
    solver._kv_declared = lambda _c: ("decoder", {
        "layers": 1, "kv_heads": 1, "k_dim": 64, "v_dim": 64,
    })

    solver._serve_mode = False

    kv = solver._compute_kv_cache_plan(container, remaining_vram_bytes=10 * 1024**2, growth_reserve_bytes=0)
    assert kv is not None
    assert kv.dtype == "float16"
    assert kv.per_token_bytes == 1024

    dag = {
        "inputs": ["x"],
        "outputs": ["y"],
        "execution_order": ["op1"],
        "tensors": {
            "x": {"shape": [1, 4], "dtype": "float32", "is_parameter": False},
            "w": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "y": {"shape": [1, 4], "dtype": "float32", "is_parameter": False},
        },
        "ops": {"op1": {"op_type": "aten::linear", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["y"], "attributes": {}}},
    }
    from neurobrix.triton.prism.profiler import ActivationProfiler
    prof = ActivationProfiler(dag)
    w_fp16 = component_work(prof, {}, weight_dtype="float16")
    w_fp32 = component_work(prof, {}, weight_dtype="float32")
    assert w_fp16.weight_bytes == 16 * 2
    assert w_fp32.weight_bytes == 16 * 4


def test_link_seconds_follows_flow_execution_order():
    """link_seconds crosses boundaries in flow execution order, not dict insertion order."""
    allocs = {
        "post": ("cuda:1", {}),
        "enc": ("cuda:0", {}),
        "mid": ("cuda:0", {}),
    }
    flow = {"order": ["enc", "mid", "post"]}
    assert execution_order_for(allocs, flow=flow) == ["enc", "mid", "post"]

    works = {
        "enc": Work(flops=0, weight_bytes=0, activation_bytes=0, output_bytes=1000),
        "mid": Work(flops=0, weight_bytes=0, activation_bytes=0, output_bytes=2000),
        "post": Work(flops=0, weight_bytes=0, activation_bytes=0, output_bytes=4000),
    }
    uses = {"enc": 1, "mid": 1, "post": 1}
    links = {("cuda:0", "cuda:1"): 1000.0, ("cuda:1", "cuda:0"): 1000.0}

    # In flow order (enc->mid on cuda:0, mid->post crosses cuda:0->cuda:1): only mid.output_bytes (2000) crosses -> 2.0s
    sec_flow = link_seconds("component_placement", allocs, works, uses, links, flow=flow)
    # In dict order (post on cuda:1 -> enc on cuda:0): post.output_bytes (4000) crosses -> 4.0s
    sec_dict = link_seconds("component_placement", allocs, works, uses, links)
    assert sec_flow == 2.0
    assert sec_dict == 4.0


def test_build_estimate_works_and_estimate_times_arity():
    """build_estimate_works accepts the 11 arguments passed by PrismSolver._estimate_times."""
    from neurobrix.triton.prism.work import build_estimate_works
    from neurobrix.triton.prism.profiler import ActivationProfiler

    solver = PrismSolver()
    comp = SimpleNamespace(
        name="enc",
        graph={
            "inputs": ["x"],
            "outputs": ["y"],
            "execution_order": ["op1"],
            "tensors": {
                "x": {"shape": [1, 4], "dtype": "float32", "is_parameter": False},
                "w": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
                "y": {"shape": [1, 4], "dtype": "float32", "is_parameter": False},
            },
            "ops": {"op1": {"op_type": "aten::linear", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["y"], "attributes": {}}},
        },
    )
    solver._neural_components = [comp]
    solver._component_dtypes = {"enc": "float16"}
    solver._flow_topology = lambda _c: {}
    solver._read_defaults = lambda _c: {}
    solver._unloaded_by_request = lambda _c: set()

    container = MagicMock()
    container.get_manifest.return_value = {"model_name": "m", "family": "llm", "components": {"enc": {}}}
    ranked = [(100.0, "single_gpu", {"enc": ("cuda:0", {})}, ["cuda:0"])]

    works, runs, prompt, err = build_estimate_works(
        solver, container, SimpleNamespace(steps=None, decode_tokens=None, max_tokens=None), {"enc": ("once", 1)},
        {}, {}, ranked, set(), ActivationProfiler, solver._component_dtypes,
    )
    assert err is None
    assert "enc" in works
    assert works["enc"].weight_bytes == 16 * 2
    assert runs["enc"] == 1
    assert prompt == {}

    profile = SimpleNamespace(
        devices=[
            SimpleNamespace(
                index=0, has_unified_memory=False,
                measured={
                    "matmul_tflops": {"float16": 100.0, "float32": 50.0},
                    "memory_gbps": 900.0,
                    "h2d_gbps": 16.0,
                },
            )
        ],
        topology=None,
        host_measured=None,
    )
    est = solver._estimate_times(ranked, container, SimpleNamespace(steps=None, decode_tokens=None, max_tokens=None), profile)
    assert isinstance(est, dict)
    assert "single_gpu" in est


def test_the_execution_order_names_each_allocated_component_once():
    from neurobrix.pytorch.prism import time_estimate as compiled
    from neurobrix.triton.prism import time_estimate as triton
    flow = {"order": ["enc", "enc", "gone", "lm"], "generation": {"lm_component": "lm", "head_component": "head"}}
    for branch in (compiled, triton):
        assert branch.execution_order_for(dict.fromkeys(("other", "head", "lm", "enc")), flow=flow) == ["enc", "lm", "head", "other"]
