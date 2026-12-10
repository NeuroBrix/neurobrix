"""Unit tests for PyTorch Prism decoder-dtype KV cache sizing and flow-order link_seconds."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from neurobrix.pytorch.prism.solver import PrismSolver  # noqa: E402
from neurobrix.pytorch.prism.time_estimate import link_seconds  # noqa: E402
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


def test_link_seconds_traverses_in_flow_execution_order():
    """link_seconds counts crossings in flow execution order, not dict insertion order."""
    # Dict insertion order: comp_a (cuda:0) -> comp_c (cuda:0) -> comp_b (cuda:1) => 1 crossing (0->1)
    # Flow execution order: comp_a (cuda:0) -> comp_b (cuda:1) -> comp_c (cuda:0) => 2 crossings (0->1, 1->0)
    allocs = {"comp_a": "cuda:0", "comp_c": "cuda:0", "comp_b": "cuda:1"}
    works = {
        "comp_a": Work(flops=1.0, weight_bytes=1024, activation_bytes=0, output_bytes=1_000_000),
        "comp_b": Work(flops=1.0, weight_bytes=1024, activation_bytes=0, output_bytes=1_000_000),
        "comp_c": Work(flops=1.0, weight_bytes=1024, activation_bytes=0, output_bytes=1_000_000),
    }
    uses = {"comp_a": 1, "comp_b": 1, "comp_c": 1}
    links = {("cuda:0", "cuda:1"): 1_000_000.0, ("cuda:1", "cuda:0"): 1_000_000.0}
    flow = {"order": ["comp_a", "comp_b", "comp_c"]}

    sec = link_seconds("component_placement", allocs, works, uses, links, flow=flow)
    assert sec == pytest.approx(2.0)
