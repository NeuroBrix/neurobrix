"""Windows WDDM (GeForce RTX 4070 / Ada): NVML reports per-process usedGpuMemory as
NVML_VALUE_NOT_AVAILABLE (None). runtime_card_facts() must still populate both
runtime_total_mb and runtime_context_mb via device-level NVML used-memory delta around
CUDA context creation so PrismSolver never raises ProfileFactMissing on WDDM.
"""
from __future__ import annotations

import pytest

MiB = 1024 * 1024


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_runtime_card_facts_populates_total_and_context_on_wddm(monkeypatch, branch):
    import importlib
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")

    total_b = 12000 * MiB
    delta_b = 280 * MiB
    readings = iter([
        (12288 * MiB, 11000 * MiB, 1288 * MiB),
        (12288 * MiB, 11000 * MiB - delta_b, 1288 * MiB + delta_b),
    ])
    monkeypatch.setattr(pm, "device_memory_info", lambda d: next(readings))
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (10720 * MiB, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    facts = autodetect.runtime_card_facts(0)
    assert facts == {"runtime_total_mb": 12000, "runtime_context_mb": 280}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_runtime_card_facts_wddm_non_positive_delta_records_zero_not_empty(monkeypatch, branch):
    import importlib
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")

    total_b = 12000 * MiB
    readings = iter([
        (12288 * MiB, 10000 * MiB, 2288 * MiB),
        (12288 * MiB, 10040 * MiB, 2248 * MiB),
    ])
    monkeypatch.setattr(pm, "device_memory_info", lambda d: next(readings))
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (10040 * MiB, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    facts = autodetect.runtime_card_facts(0)
    assert facts == {"runtime_total_mb": 12000, "runtime_context_mb": 0}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_runtime_card_facts_returns_empty_when_device_nvml_unavailable(monkeypatch, branch):
    import importlib
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")

    monkeypatch.setattr(pm, "device_memory_info", lambda d: None)
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (11000 * MiB, 12000 * MiB)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    assert autodetect.runtime_card_facts(0) == {}


def test_ada_12gb_wddm_profile_avoids_profile_fact_missing_in_prism_solver(monkeypatch):
    """End-to-end: WDDM runtime_card_facts -> complete_runtime_card_facts -> DeviceSpec -> PrismSolver._read_device_memory."""
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator
    from neurobrix.pytorch.prism import autodetect, facts_probe
    from neurobrix.pytorch.prism.memory_budget import DeviceReading
    from neurobrix.pytorch.prism.solver import PrismSolver
    from neurobrix.pytorch.prism.structure import DeviceSpec, PrismProfile

    total_b = 12000 * MiB
    delta_b = 280 * MiB
    readings = iter([
        (12288 * MiB, 11000 * MiB, 1288 * MiB),
        (12288 * MiB, 11000 * MiB - delta_b, 1288 * MiB + delta_b),
    ])
    monkeypatch.setattr(pm, "device_memory_info", lambda d: next(readings))
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (10720 * MiB, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    dev_dict = {"index": 0, "type": "cuda", "model": "NVIDIA GeForce RTX 4070", "memory_mb": 12282}
    added = facts_probe.complete_runtime_card_facts([dev_dict], autodetect.runtime_card_facts)
    assert added == {"runtime_card_facts": [0]}
    assert dev_dict["runtime_total_mb"] == 12000
    assert dev_dict["runtime_context_mb"] == 280

    dev = DeviceSpec(
        index=0,
        name="NVIDIA GeForce RTX 4070",
        memory_mb=12282,
        compute_capability="8.9",
        supports_dtypes=["float32", "float16", "bfloat16"],
        architecture="ada",
        runtime_total_mb=dev_dict["runtime_total_mb"],
        runtime_context_mb=dev_dict["runtime_context_mb"],
    )
    profile = PrismProfile(
        id="default-rtx4070-wddm",
        vendor="nvidia",
        preferred_dtype="bfloat16",
        devices=[dev],
        cpu=None,
    )

    import neurobrix.pytorch.prism.solver as solver_mod
    monkeypatch.setattr(
        solver_mod,
        "read_device_sharing",
        lambda idx: DeviceReading(
            kind="device",
            capacity_mb=12000.0,
            free_mb=10720.0,
            own_context_mb=0.0,
            measured=True,
            source="wddm test",
        ),
    )

    solver = PrismSolver()
    reading = solver._device_reading(dev, 12282.0, host=None, profile=profile)
    assert reading.measured is True
    assert reading.capacity_mb == 12000.0
    assert reading.own_context_mb == 280.0
    assert reading.free_mb == pytest.approx(10720.0 - 280.0)
