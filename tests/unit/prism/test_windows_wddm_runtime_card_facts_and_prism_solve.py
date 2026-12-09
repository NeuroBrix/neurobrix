"""Windows WDDM (GeForce RTX 4070 / Ada): NVML reports per-process usedGpuMemory as
NVML_VALUE_NOT_AVAILABLE (None). runtime_card_facts() must populate both runtime_total_mb and
runtime_context_mb when measure_runtime_context() returns a positive WDDM delta (measured in a
fresh child process), and must NEVER accept or write runtime_context_mb: 0 when the reading
is 0, negative, or None. The Triton twin reads through the library (nbxtensor.backend.process_memory), the PyTorch
twin through torch and NVML (neurobrix.pytorch.torch_device_memory, R34).
"""
from __future__ import annotations

import importlib
import json
import subprocess

import pytest

MiB = 1024 * 1024


def _wddm_card(monkeypatch, branch, free_b, total_b, child_out, device_nvml=True):
    """A WDDM card: NVML gives no per-process figure; the fresh child prints `child_out` (its total and the card's
    used-memory rise); `device_nvml` False: NVML cannot read the card at all. Through the library for the Triton
    twin, through torch and NVML for the PyTorch twin."""
    def fake_run(argv, **kw):
        return subprocess.CompletedProcess(argv, 0, f"NBX_WDDM_CTX {json.dumps(child_out)}\n", "")
    used = (lambda d: (12288 * MiB, 11000 * MiB, 1288 * MiB)) if device_nvml else (lambda d: None)
    if branch == "triton":
        from nbxtensor.backend import process_memory as pm
        from nbxtensor.memory.allocator import DeviceAllocator
        monkeypatch.setattr(pm.subprocess, "run", fake_run)
        monkeypatch.setattr(pm, "device_memory_info", used)
        monkeypatch.setattr(DeviceAllocator, "_mem_get_info", classmethod(lambda cls, d=None: (free_b, total_b)))
        monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)
        return
    import torch
    from types import SimpleNamespace
    from neurobrix.core.runtime import nvidia_nvml
    from neurobrix.pytorch import torch_device_memory as tdm
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (free_b, total_b))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda d: SimpleNamespace(pci_domain_id=0, pci_bus_id=1, pci_device_id=0))
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(tdm.subprocess, "run", fake_run)
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: None)
    monkeypatch.setattr(nvidia_nvml, "device_used_bytes", lambda bus: used(bus) and used(bus)[2])


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_runtime_card_facts_populates_total_and_context_on_wddm(monkeypatch, branch):
    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")
    _wddm_card(monkeypatch, branch, 10720 * MiB, 12000 * MiB, [12000 * MiB, 280 * MiB])
    assert autodetect.runtime_card_facts(0) == {"runtime_total_mb": 12000, "runtime_context_mb": 280}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("bad_reading", [None, [12000 * MiB, 0], [12000 * MiB, -16 * MiB]])
def test_runtime_card_facts_rejects_zero_negative_or_none_context(monkeypatch, branch, bad_reading):
    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")
    if branch == "triton":                    # the library's reading handed to the twin as it is
        from nbxtensor.backend import process_memory as pm
        monkeypatch.setattr(pm, "measure_runtime_context", lambda d: bad_reading and tuple(bad_reading))
    else:                                     # torch's: the WDDM child's rise, every attempt alike
        _wddm_card(monkeypatch, branch, 10720 * MiB, 12000 * MiB, bad_reading)
    assert autodetect.runtime_card_facts(0) == {}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_runtime_card_facts_returns_empty_when_device_nvml_unavailable(monkeypatch, branch):
    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")
    _wddm_card(monkeypatch, branch, 11000 * MiB, 12000 * MiB, [12000 * MiB, 280 * MiB], device_nvml=False)
    assert autodetect.runtime_card_facts(0) == {}


def test_ada_12gb_wddm_profile_avoids_profile_fact_missing_in_prism_solver(monkeypatch):
    """End-to-end: WDDM runtime_card_facts -> complete_runtime_card_facts -> DeviceSpec -> PrismSolver._device_reading."""
    from neurobrix.core.config import engine_facts
    from neurobrix.pytorch.prism import autodetect
    from neurobrix.pytorch.prism.memory_budget import DeviceReading
    from neurobrix.pytorch.prism.solver import PrismSolver
    from neurobrix.pytorch.prism.structure import DeviceSpec, PrismProfile

    _wddm_card(monkeypatch, "pytorch", 10720 * MiB, 12000 * MiB, [12000 * MiB, 280 * MiB])

    dev_dict = {"index": 0, "type": "cuda", "model": "NVIDIA GeForce RTX 4070", "memory_mb": 12282}
    added = engine_facts.complete_runtime_card_facts([dev_dict], autodetect.runtime_card_facts, "compiled")
    assert added == {"runtime_card_facts": [0]}
    assert dev_dict["runtime_total_mb"] == 12000
    assert dev_dict["runtime_context_mb"] == {"compiled": 280}

    dev = DeviceSpec(
        index=0,
        name="NVIDIA GeForce RTX 4070",
        memory_mb=12282,
        compute_capability="8.9",
        supports_dtypes=["float32", "float16", "bfloat16"],
        architecture="ada",
        runtime_total_mb=dev_dict["runtime_total_mb"],
        runtime_context_mb=dev_dict["runtime_context_mb"]["compiled"],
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
