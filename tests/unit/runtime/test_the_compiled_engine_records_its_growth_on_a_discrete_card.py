"""The PyTorch engine records what its runtime grows to outside torch's allocator on a discrete card, as the Triton
engine does, so Prism takes that figure off the budget instead of a share of the card (2026-12-24).

What each cell does if the code is wrong: the reader cell fails when torch's cached blocks are counted as growth, or
when a driver that does not see this process reads as no growth; the store cells when either compiled method is refused
at reading, or one is read for the Triton engine; the serving cell when a daemon records after every request, or never.
"""
from types import SimpleNamespace as NS

import pytest

from neurobrix.core.runtime import runtime_growth as RG
from neurobrix.pytorch.core.runtime import runtime_growth as reader

MIB = 2 ** 20


@pytest.fixture
def store(tmp_path, monkeypatch):
    from neurobrix.core.dtype import calibration
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)


@pytest.mark.parametrize("held,want", [(1000 * MIB, {0: 300.0}), (0, None), (None, None)])
def test_the_growth_is_the_process_s_memory_less_what_torch_reserved(monkeypatch, held, want):
    import torch
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 700 * MIB)
    monkeypatch.setattr(reader._cards, "card_memory", lambda d: None)
    monkeypatch.setattr(reader._cards, "_pci_bus_id", lambda d: "0000:3B:00.0")
    monkeypatch.setattr(reader.nvidia_nvml, "process_held_bytes", lambda bus, pid: held)
    assert reader.untracked_mb([0]) == want


def test_no_cuda_no_reading(monkeypatch):
    import torch
    monkeypatch.setattr(torch.version, "cuda", None)
    assert reader.untracked_mb([0]) is None


@pytest.mark.parametrize("method", RG.READ_METHODS["compiled"])
def test_either_compiled_method_is_read_for_the_compiled_engine_only(store, method):
    assert RG.record("M", "compiled", "volta", {0: 306.0}, {0: 548.0}, method=method) == 242.0
    assert RG.load("M", "compiled", "volta") == 242.0 and RG.load("M", "triton", "volta") is None


def test_the_run_s_recorder_writes_the_reader_s_method(store, tmp_path):
    import json
    from neurobrix.cli.commands.run import record_process_growth
    hw = NS(devices=[NS(architecture="volta")])
    fake = NS(METHOD=reader.METHOD, untracked_mb=lambda devices: {0: 462.0})
    assert record_process_growth(("compiled", fake, [0], {0: 306.0}), tmp_path / "M", hw) == 156.0
    assert json.loads(RG.path("M", "compiled").read_text())["volta"]["method"] == reader.METHOD
    assert record_process_growth(None, tmp_path / "M", hw) is None


def test_a_daemon_records_once_per_plan(monkeypatch):
    from neurobrix.cli.commands import run
    from neurobrix.serving.engine import InferenceEngine
    seen = []
    monkeypatch.setattr(run, "record_process_growth", lambda growth, path, hw: seen.append(growth))
    e = InferenceEngine.__new__(InferenceEngine)
    e._growth, e._container, e._hw_profile, e._executor = "baseline", NS(_cache_path="M"), None, NS(plan=object())
    e._record_growth(), e._record_growth()
    assert seen == ["baseline"]
    e._executor.plan = object()
    e._record_growth()
    assert len(seen) == 2
    e._growth = None
    e._executor.plan = object()
    e._record_growth()
    assert len(seen) == 2
