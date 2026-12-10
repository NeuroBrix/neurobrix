"""Unit tests for PyTorch Prism lifecycle max-activation budget and component placement."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from neurobrix.pytorch.prism.solver import ComponentMemory, DeviceState, PrismSolver  # noqa: E402

MB = 1024 * 1024


def _make_device(device_string: str = "cuda:0", capacity_mb: float = 16000.0) -> DeviceState:
    return DeviceState(device_string=device_string, capacity_mb=capacity_mb)


def _make_mem(name: str, weight_mb: float, activation_mb: float) -> ComponentMemory:
    return ComponentMemory(
        component_name=name,
        weight_bytes=int(weight_mb * MB),
        activation_bytes=int(activation_mb * MB),
        overhead_bytes=0,
    )


def test_single_gpu_lifecycle_uses_max_persistent_activation(monkeypatch):
    """Persistent components run sequentially: peak is sum(weights) + max(activation)."""
    solver = PrismSolver.__new__(PrismSolver)
    solver._mode = "compiled"
    solver._lifecycle_transient = []
    solver._decline_reasons = {}

    # Persistent: comp_a (4000w + 3000a), comp_b (4000w + 3000a)
    # Sum-of-activations bug gives: (4000+3000) + (4000+3000) + 1000 = 15000 MB (> 13000 cap -> None!)
    # Correct max-of-activations gives: (4000+4000) + max(3000, 3000) + 1000 = 12000 MB (<= 13000 cap -> fits!)
    comp_mem = {
        "comp_a": _make_mem("comp_a", 4000.0, 3000.0),
        "comp_b": _make_mem("comp_b", 4000.0, 3000.0),
        "comp_t": _make_mem("comp_t", 500.0, 500.0),
    }
    sorted_comps = [(k, v) for k, v in comp_mem.items()]
    devices = [_make_device("cuda:0", capacity_mb=13000.0)]
    shard_sizes = {k: {"s0": v.weight_mb} for k, v in comp_mem.items()}

    monkeypatch.setattr(solver, "_classify_lifecycle", lambda _c: ({"comp_a", "comp_b"}, {"comp_t"}))
    monkeypatch.setattr(solver, "_effective_capacity_mb", lambda d: d.capacity_mb)
    monkeypatch.setattr(solver, "_arena_over_allocation", lambda *a, **kw: False)

    res = solver._try_single_gpu_lifecycle(
        sorted_comps, comp_mem, devices, shard_sizes, profile=SimpleNamespace(), container=SimpleNamespace()
    )
    assert res is not None, "Expected single_gpu_lifecycle to fit when using max persistent activation"


def test_component_placement_attention_has_no_20000mb_hardcoded_floor(monkeypatch):
    """Attention components use 1.20 * required without an artificial 20000 MB floor."""
    solver = PrismSolver.__new__(PrismSolver)
    solver._mode = "compiled"
    solver._decline_reasons = {}

    # Two 16 GB cards; transformer needs 8000 MB -> 8000 * 1.20 = 9600 MB (fits 16000 MB, fails 20000 MB floor).
    comp_mem = {
        "transformer": _make_mem("transformer", 6000.0, 2000.0),
        "vae": _make_mem("vae", 1000.0, 500.0),
    }
    sorted_comps = [(k, v) for k, v in comp_mem.items()]
    devices = [_make_device("cuda:0", 16000.0), _make_device("cuda:1", 16000.0)]
    shard_sizes = {k: {"s0": v.weight_mb} for k, v in comp_mem.items()}

    seen_reqs = []

    def _fake_find(min_req, fresh, last_device, profile):
        seen_reqs.append(min_req)
        for d in fresh:
            if d is not last_device and (d.capacity_mb - d.used_mb) >= min_req:
                return d
        return fresh[0] if (fresh[0].capacity_mb - fresh[0].used_mb) >= min_req else None

    monkeypatch.setattr(solver, "_find_pipeline_device", _fake_find)
    monkeypatch.setattr(solver, "_arena_over_allocation", lambda *a, **kw: False)

    res = solver._try_component_placement(
        sorted_comps, comp_mem, devices, shard_sizes, profile=SimpleNamespace(), container=SimpleNamespace()
    )
    assert res is not None, f"Expected component_placement to succeed without 20000 MB floor; seen_reqs={seen_reqs}"
    assert seen_reqs[0] == pytest.approx(8000.0 * 1.20)
