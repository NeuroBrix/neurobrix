"""Unit tests for PyTorch spatial tiling multi-input forwarding and strategy routing."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor  # noqa: E402


class _DummyTiling:
    def should_tile(self, tensor):
        return True

    def tiled_execute(self, tensor, fn):
        return fn(tensor)


def test_spatial_tiling_forwards_all_comp_inputs_and_routes_through_strategy():
    """Tiled execution forwards conditioning inputs, preserves non-first spatial key, and uses strategy."""
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    ex._vendor_cuts = {"decoder": None}                      # its container declares no vendor tiling
    ex._component_tiling = {"decoder": _DummyTiling()}
    ex.plan = SimpleNamespace(components={}, allocations=[], strategy="zero3")
    seen_strategy = []
    ex.strategy = SimpleNamespace(
        execute_component=lambda comp, phase, inputs: seen_strategy.append((comp, phase, dict(inputs))) or inputs["sample"]
    )
    ex._is_tp_component = lambda _c: False
    ex._component_manages_own_residency = lambda _c: True
    ex._is_hybrid_strategy = lambda: False

    dummy_executor = SimpleNamespace(
        run=lambda inputs: (_ for _ in ()).throw(AssertionError("should route through strategy, not executor.run"))
    )

    sample = torch.zeros(1, 4, 32, 32)
    timestep = torch.tensor([10])
    cond = torch.ones(1, 77, 16)
    out = ex._run_component_once(
        "decoder",
        "post_loop",
        dummy_executor,
        {"timestep": timestep, "sample": sample, "encoder_hidden_states": cond},
    )
    assert out is sample
    assert len(seen_strategy) == 1
    _, _, forwarded = seen_strategy[0]
    assert set(forwarded.keys()) == {"timestep", "sample", "encoder_hidden_states"}
    assert forwarded["timestep"] is timestep
    assert forwarded["encoder_hidden_states"] is cond


def test_spatial_tiling_refuses_secondary_matching_spatial_tensor():
    """ZERO FALLBACK: refuse silent whole-tensor pass when another input matches tiled (H, W)."""
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    ex._vendor_cuts = {"vae": None}
    ex._component_tiling = {"vae": _DummyTiling()}
    ex.plan = SimpleNamespace(components={}, allocations=[], strategy="single_gpu")
    ex.strategy = None
    ex._is_tp_component = lambda _c: False
    ex._component_manages_own_residency = lambda _c: False
    ex._is_hybrid_strategy = lambda: False

    sample = torch.zeros(1, 4, 32, 32)
    mask = torch.ones(1, 1, 32, 32)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        ex._run_component_once(
            "vae",
            "post_loop",
            SimpleNamespace(run=lambda inputs: inputs),
            {"sample": sample, "mask": mask},
        )
