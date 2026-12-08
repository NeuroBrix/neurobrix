"""A dedicated card the driver refuses to read refuses the plan: Prism never plans it as the profile's card,
unmeasured. Only a host with no GPU runtime at all (planning for a target profile, the machine elsewhere) plans the
profile's card, and the reading says so.

Before (qa, 2026-11-13): `_device_reading` caught every exception and returned the profile's capacity, unmeasured;
with the runtime raising for a driver that refuses (rc=700), that catch turned the refusal back into a card of the
profile's size. The PyTorch Prism reads the card through torch (R34): the refusal is torch's error, the host with no
device torch's `NoTorchDevice` (neurobrix.pytorch.torch_device_memory).

What this test does if the code is wrong: a refusing driver yields a reading (red), or a host with no GPU runtime is
refused, or its reading does not say it is the profile's declared card (red). No card."""
from __future__ import annotations

import pytest

from neurobrix.pytorch.prism import solver as solver_mod

PROFILE = "c4140-4xv100-16GB-nvlink"


def _card():
    from neurobrix.pytorch.prism.loader import load_profile
    prof = load_profile(PROFILE)
    return prof, prof.devices[1]


def test_a_driver_that_refuses_refuses_the_plan(monkeypatch):
    def refused(_i):
        raise RuntimeError("CUDA error: an illegal memory access was encountered (error 700) on device 1")
    monkeypatch.setattr(solver_mod, "read_device_sharing", refused)
    prof, dev = _card()
    with pytest.raises(RuntimeError, match="error 700"):
        solver_mod.PrismSolver()._device_reading(dev, float(dev.memory_mb), None, prof)


@pytest.mark.cardless     # its subject is a host without a GPU runtime, mocked: never converted into the skip
def test_a_host_with_no_gpu_runtime_plans_the_profiles_card_and_says_so(monkeypatch):
    from neurobrix.pytorch.torch_device_memory import NoTorchDevice

    def absent(_i):
        raise NoTorchDevice("torch has no accelerator on this host")
    monkeypatch.setattr(solver_mod, "read_device_sharing", absent)
    prof, dev = _card()
    r = solver_mod.PrismSolver()._device_reading(dev, float(dev.memory_mb), None, prof)
    # the profile declares the card's runtime total and context: the card as a run reads it (an offline plan's reading,
    # test_an_offline_plan_reads_the_cards_declared_runtime_facts.py)
    assert (r.capacity_mb, r.own_context_mb) == (float(dev.runtime_total_mb), float(dev.runtime_context_mb))
    assert r.source == "no GPU runtime on this host: the profile's declared runtime total and runtime context"
