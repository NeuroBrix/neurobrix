"""Unit tests for PyTorch Prism decoder-dtype KV cache sizing and flow-order plan_seconds."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from neurobrix.pytorch.prism.solver import PrismSolver  # noqa: E402
from neurobrix.pytorch.prism.time_estimate import DeviceFacts, plan_seconds  # noqa: E402
from neurobrix.pytorch.prism.work import Work  # noqa: E402


def test_kv_cache_plan_uses_decoder_component_dtype(monkeypatch):
    """_compute_kv_cache_plan sizes KV cache at the decoder component dtype, not global target_dtype."""
    solver = PrismSolver.__new__(PrismSolver)
    solver._mode = "compiled"
    solver._serve_mode = False
    solver._component_dtypes = {"language_model": "fp16"}
    solver._request_max_tokens = lambda _d: 64
    solver._max_context = lambda: None
    solver._read_defaults = lambda _c: {"max_tokens": 64, "prompt_margin": 32}
    solver._kv_declared = lambda _c: (
        "language_model",
        {"layers": 2, "kv_heads": 4, "k_dim": 64, "v_dim": 64, "max_context": 512, "min_context": 128},
    )

    seen_dtypes = []

    def _fake_kv_bytes(_c, dt):
        seen_dtypes.append(dt)
        return 1024 if dt == "fp16" else 2048

    monkeypatch.setattr(solver, "_kv_token_bytes", _fake_kv_bytes)
    plan = solver._compute_kv_cache_plan(SimpleNamespace(), target_dtype="fp32", remaining_vram_bytes=10_000_000)
    assert plan is not None
    assert seen_dtypes == ["fp16"]
    assert plan.dtype == "fp16"


def test_plan_seconds_link_order_and_component_dtypes():
    """plan_seconds threads flow execution order into link_seconds and uses per-component dtypes."""
    allocs = {"comp_a": "cuda:0", "comp_c": "cuda:0", "comp_b": "cuda:1"}
    works = {
        "comp_a": Work(flops=1e9, weight_bytes=0, activation_bytes=0, output_bytes=1_000_000),
        "comp_b": Work(flops=1e9, weight_bytes=0, activation_bytes=0, output_bytes=1_000_000),
        "comp_c": Work(flops=1e9, weight_bytes=0, activation_bytes=0, output_bytes=1_000_000),
    }
    uses = {"comp_a": 1, "comp_b": 1, "comp_c": 1}
    links = {("cuda:0", "cuda:1"): 1_000_000.0, ("cuda:1", "cuda:0"): 1_000_000.0}
    dev = DeviceFacts(
        matmul_flops={"float16": 1e12, "float32": 1e9},
        memory_bps=1e12,
        h2d_bps=1e12,
        load_rates={"compiled": {"F16": {"device": {"cold": 1e3, "warm": 1e3}}}},
    )
    devices = {"cuda:0": dev, "cuda:1": dev}
    flow = {"order": ["comp_a", "comp_b", "comp_c"]}
    stored = {"comp_a": "float16", "comp_b": "float16", "comp_c": "float16"}

    # Flow order: 0->1->0 = 2.0 s link transfer; comp_b in float32 adds 1.0 s compute (vs 0.001 s in float16).
    sec = plan_seconds(
        "component_placement",
        allocs,
        works,
        uses,
        devices,
        host=None,
        dtype="float16",
        links=links,
        stored=stored,
        component_dtypes={"comp_b": "float32"},
        flow=flow,
    )
    assert sec == pytest.approx(3.002, abs=1e-3)


def test_solver_estimate_times_threads_flow_and_component_dtypes(monkeypatch):
    """Calling real PrismSolver._estimate_times passes flow topology and _component_dtypes without AttributeError."""
    from neurobrix.pytorch.prism import time_estimate as TE

    solver = PrismSolver.__new__(PrismSolver)
    solver._mode = "compiled"
    solver._component_dtypes = {"comp_b": "float32"}
    solver._neural_components = [SimpleNamespace(name="comp_a", graph={"ops": {}, "tensors": {}}), SimpleNamespace(name="comp_b", graph={"ops": {}, "tensors": {}})]
    solver._flow_topology = lambda _c: {"flow": {"order": ["comp_a", "comp_b"]}}
    solver._unloaded_by_request = lambda _c: set()
    solver._stored_dtype_major = lambda _c: {"comp_a": "float16", "comp_b": "float16"}
    solver._residency_priced = lambda *a, **kw: None

    monkeypatch.setattr(TE, "uses_per_request", lambda *a, **kw: {"comp_a": ("once", 1), "comp_b": ("once", 1)})

    class _FakeProf:
        def __init__(self, _g):
            pass

        def build_symbol_map(self, _ic):
            return {}

    import neurobrix.pytorch.prism.profiler as prof_mod
    import neurobrix.pytorch.prism.work as work_mod

    monkeypatch.setattr(prof_mod, "ActivationProfiler", _FakeProf)
    monkeypatch.setattr(work_mod, "component_work", lambda *a, **kw: Work(flops=1e9, weight_bytes=0, activation_bytes=0, output_bytes=1024))

    seen = {}

    def _fake_plan_seconds(*args, **kwargs):
        seen["flow"] = kwargs.get("flow")
        seen["component_dtypes"] = kwargs.get("component_dtypes")
        return 1.25

    monkeypatch.setattr(TE, "plan_seconds", _fake_plan_seconds)

    dev = SimpleNamespace(
        device_string="cuda:0",
        index=0,
        measured={
            "matmul_tflops": {"float16": 1000.0},
            "memory_gbps": 100.0,
            "h2d_gbps": 10.0,
        },
        interconnect={},
        has_unified_memory=False,
    )
    profile = SimpleNamespace(devices=[dev], host=None, pcie_fallback_gbps=10.0)
    ranked = [(1000.0, "single_gpu", {"comp_a": "cuda:0", "comp_b": "cuda:0"}, [dev])]

    out = solver._estimate_times(ranked, SimpleNamespace(cache_path=None), SimpleNamespace(steps=1, positional_symbol_map=lambda: {}), profile, "float16")
    assert out == {"single_gpu": 1.25}
    assert seen["flow"] == {"order": ["comp_a", "comp_b"]}
    assert seen["component_dtypes"] == {"comp_b": "float32"}


def test_build_estimate_works_prices_float_weights_at_component_dtype_and_keeps_int_weights():
    """build_estimate_works prices float weights at component_dtypes[comp] and leaves int weights at built width."""
    from neurobrix.pytorch.prism.profiler import ActivationProfiler
    from neurobrix.pytorch.prism.work import build_estimate_works

    graph = {
        "ops": {
            "op0": {
                "op_type": "aten::linear",
                "input_tensor_ids": ["x", "w_f32", "w_i64"],
                "output_tensor_ids": ["y"],
                "attributes": {},
            }
        },
        "tensors": {
            "x": {"shape": [1, 4], "dtype": "float16"},
            "w_f32": {"shape": [4, 4], "dtype": "float32", "is_parameter": True},
            "w_i64": {"shape": [8], "dtype": "int64", "is_parameter": True},
            "y": {"shape": [1, 4], "dtype": "float16"},
        },
        "execution_order": ["op0"],
        "output_tensor_ids": ["y"],
    }
    solver = PrismSolver()
    solver._neural_components = [SimpleNamespace(name="comp", graph=graph)]
    solver._expert_topology = {}
    works, runs, prompt, err = build_estimate_works(
        solver,
        SimpleNamespace(cache_path=None),
        SimpleNamespace(steps=1, positional_symbol_map=lambda: {}),
        dtype="float32",
        uses={"comp": ("once", 1)},
        held_blocks=None,
        store_cache_mb=None,
        ranked=[],
        unloaded=set(),
        profiler_cls=ActivationProfiler,
        component_dtypes={"comp": "float16"},
    )
    assert err is None
    assert runs == {"comp": 1}
    assert prompt == {}
    # 16 float32-built elements repriced to float16 (2 B) + 8 int64 elements kept at 8 B = 32 + 64 = 96 B.
    assert works["comp"].weight_bytes == 16 * 2 + 8 * 8
