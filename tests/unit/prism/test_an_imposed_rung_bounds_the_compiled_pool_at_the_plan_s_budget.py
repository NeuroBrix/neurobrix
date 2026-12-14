"""Under an imposed rung (`NBX_PRISM_BUDGET_MB`) the compiled engine's torch pool is bounded at the budget the plan was
sized against: the rung itself, never the rung less the runtime's context a second time.

Prism budgets a device behind the door at the door (`prism.memory_budget.budget_mb`: a dedicated card's budget is its
capacity less the runtime's context, and the door stands in for that budget), and the Triton branch limits its
allocator at the same figure (`triton.prism.memory_budget.apply_imposed_rung`). The compiled runtime took the context
off again (`torch_allocator.bound_to_imposed_rung`), so its pool was one context smaller than the plan.

Seen on a V100-16GB (real CLI, NBX_FORCE_STRATEGY=layer_streaming, NBX_PRISM_BUDGET_MB=2048, 2026-12-14): Prism held
8 of TinyLlama's 11 pieces between tokens (`layer_stream_resident`) in a 1 814 MB window, the pool was bounded at
2 048 - 309 = 1 739 MB, and the run ran out of memory loading the ninth piece; each held piece read as a ~200 MB step
that never came down, which is the residency the plan chose, not a leak. The same at the 1 024 MB rung (885 MB window,
715 MB pool). No card: the plan is the pinned V100-16GB's, the device backend is a stand-in that records the fraction.

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=src:. python -m pytest -q \\
     tests/unit/prism/test_an_imposed_rung_bounds_the_compiled_pool_at_the_plan_s_budget.py
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.nbx import NBXContainer
from neurobrix.pytorch.prism import PrismSolver
from tests.unit.prism._pinned_machine import (V100_16GB, container_root, impose_rung, pin_dedicated_card, pin_host,
                                              pin_no_calibration, profile)

MB = 1 << 20
DRIVER_TOTAL_MB = 16151       # the V100-16GB's runtime total (the profile's `runtime_total_mb`)
CONTEXT_MB = 309              # the runtime's context the run measured on that card at the bound


class _Card:
    """A stand-in for `torch.cuda` on one card: the driver's figures, and the fraction the bound sets."""

    def __init__(self):
        self.fraction = None

    def mem_get_info(self, _device=None):
        return (DRIVER_TOTAL_MB - CONTEXT_MB) * MB, DRIVER_TOTAL_MB * MB

    def memory_reserved(self, _device=None):
        return 0

    def set_per_process_memory_fraction(self, fraction, device=None):
        self.fraction = fraction


def _pool_mb(monkeypatch, plan) -> float:
    """The torch pool the compiled runtime grants `plan` under the imposed rung, in MB."""
    import torch
    from neurobrix.pytorch.core.runtime.torch_allocator import bound_to_imposed_rung
    card = _Card()
    monkeypatch.setattr(torch, "cuda", card)
    bound_to_imposed_rung(plan)
    assert card.fraction is not None, "the imposed rung bounded no pool"
    return card.fraction * DRIVER_TOTAL_MB


@pytest.mark.parametrize("rung", [1024, 2048])
def test_the_pool_is_the_rung_the_plan_was_budgeted_against(monkeypatch, rung):
    impose_rung(monkeypatch, rung)
    plan = SimpleNamespace(components={"model": SimpleNamespace(devices=["cuda:0"])})
    assert _pool_mb(monkeypatch, plan) == pytest.approx(rung)


@pytest.mark.parametrize("rung", [1024, 2048])
def test_a_streamed_language_model_s_window_fits_the_pool_it_runs_in(monkeypatch, rung):
    model = "TinyLlama-1.1B-Chat-v1.0"
    root = container_root(model)
    pin_host(monkeypatch, 257530, 200000, "the rack's host, idle")
    pin_dedicated_card(monkeypatch, DRIVER_TOTAL_MB, CONTEXT_MB, "a dedicated V100-16GB with the run's context")
    pin_no_calibration(monkeypatch)
    impose_rung(monkeypatch, rung)
    monkeypatch.setenv("NBX_FORCE_STRATEGY", "layer_streaming")
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    c = NBXContainer.load(str(root))
    args = create_parser().parse_args(["run", "--model", model, "--prompt",
                                       "Explain what a GPU is in one sentence and why it is fast.",
                                       "--temperature", "0", "--max-tokens", "48", "--compiled"])
    man = c.get_manifest() or {}
    p = PrismSolver().solve_smart(c, profile(V100_16GB), request_input_config(args, man, man.get("family"),
                                                                              c.cache_path), mode="compiled")
    assert p.strategy == "layer_streaming", p.strategy
    assert (p.layer_stream_resident or {}).get("model"), (
        "the language model holds no piece between tokens: the window below would not be the one this cell guards",
        p.selection_reason[:400])
    pool = _pool_mb(monkeypatch, p)
    assert p.device_window_mb <= pool, (
        f"the plan holds {p.device_window_mb:,.0f} MB on the card at its worst moment and the compiled pool "
        f"grants {pool:,.0f} MB at the {rung} MB rung")
