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
