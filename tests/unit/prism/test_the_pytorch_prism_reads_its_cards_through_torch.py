"""Red line R34: the PyTorch Prism reads a card through torch, never through nbxtensor — the card's free and total memory
when no driver tool answers (`memory_budget.read_device_sharing`), the host with no device (`NoTorchDevice`: the
profile's card planned unmeasured) and the runtime's own context written to a generated profile
(`autodetect.runtime_card_facts`: torch's total and NVIDIA's per-process accounting, or the WDDM rise in a child).

What each test does if the code is wrong: a card read through the library (red: the torch reading injected here is
not seen, the library finds no card); a host without a device refused, or a driver that refuses read as a card
(red); the PyTorch memory budget importing nbxtensor in a process that refuses it (red). No card: torch is
monkeypatched."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from neurobrix.core.runtime import nvidia_nvml
from neurobrix.pytorch import torch_device_memory as TDM
from neurobrix.pytorch.prism import autodetect as A
from neurobrix.pytorch.prism import memory_budget as B
from neurobrix.pytorch.prism import solver as solver_mod

MiB = 1 << 20
SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
PROPS = SimpleNamespace(pci_domain_id=0, pci_bus_id=0x3B, pci_device_id=0)


def _torch_cards(monkeypatch, free_b, total_b, *, refused=None, cuda="12.6"):
    """torch as a host with CUDA cards answers: `mem_get_info` gives (free_b, total_b), or raises `refused`."""
    def mem_get_info(index):
        if refused is not None:
            raise refused
        return free_b, total_b
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: PROPS)
    monkeypatch.setattr(torch.version, "cuda", cuda)


def _no_tool(monkeypatch):
    monkeypatch.setattr(A, "device_sharing", lambda index: None)


@pytest.mark.cardless
def test_a_host_where_torch_has_no_device_plans_the_profiles_card_unmeasured(monkeypatch):
    _no_tool(monkeypatch)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    with pytest.raises(TDM.NoTorchDevice):
        B.read_device_sharing(1)
    from neurobrix.pytorch.prism.loader import load_profile
    prof = load_profile("c4140-4xv100-16GB-nvlink")
    dev = prof.devices[1]
    r = solver_mod.PrismSolver()._device_reading(dev, float(dev.memory_mb), None, prof)
    # the profile declares the card's runtime total and context: the card as a run reads it (an offline plan's reading,
    # test_an_offline_plan_reads_the_cards_declared_runtime_facts.py)
    assert (r.capacity_mb, r.own_context_mb) == (float(dev.runtime_total_mb), float(dev.runtime_context_mb))
    assert r.source == "no GPU runtime on this host: the profile's declared runtime total and runtime context"


def test_the_runtime_card_facts_are_torch_s_total_and_nvml_s_per_process_context(monkeypatch):
    _torch_cards(monkeypatch, 15845 * MiB, 16151 * MiB)
    asked = []
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: asked.append(bus) or 306 * MiB)
    assert A.runtime_card_facts(0) == {"runtime_total_mb": 16151, "runtime_context_mb": 306}
    assert asked == ["0000:3b:00.0"]


@pytest.mark.parametrize("held", [None, 0])
def test_no_per_process_figure_above_0_gives_no_facts(monkeypatch, held):
    _torch_cards(monkeypatch, 15845 * MiB, 16151 * MiB)
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: held)
    monkeypatch.setattr(nvidia_nvml, "device_used_bytes", lambda bus: None)     # no device-level NVML either
    assert A.runtime_card_facts(0) == {}


def test_a_backend_without_nvml_gives_no_facts(monkeypatch):
    _torch_cards(monkeypatch, 15845 * MiB, 16151 * MiB, cuda=None)              # a ROCm or Intel build of torch
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: pytest.fail("NVML asked off NVIDIA"))
    assert A.runtime_card_facts(0) == {}


@pytest.mark.cardless
def test_a_host_where_torch_has_no_device_gives_no_facts(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    assert A.runtime_card_facts(0) == {}


def test_a_wddm_rise_not_above_0_is_measured_again_in_a_fresh_child(monkeypatch):
    _torch_cards(monkeypatch, 10720 * MiB, 12000 * MiB)
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: None)   # NVML_VALUE_NOT_AVAILABLE
    monkeypatch.setattr(nvidia_nvml, "device_used_bytes", lambda bus: 1288 * MiB)
    rises, runs = [[12000 * MiB, 0], [12000 * MiB, -16 * MiB], [12000 * MiB, 280 * MiB]], []

    def run(argv, **kw):
        runs.append(argv)
        return subprocess.CompletedProcess(argv, 0, f"NBX_WDDM_CTX {json.dumps(rises[len(runs) - 1])}\n", "")
    monkeypatch.setattr(TDM.subprocess, "run", run)
    assert A.runtime_card_facts(0) == {"runtime_total_mb": 12000, "runtime_context_mb": 280}
    assert len(runs) == TDM.WDDM_ATTEMPTS and all(a[0] == sys.executable and "context_rise" in a[2] for a in runs)


def test_the_wddm_child_reads_the_rise_around_torch_s_context(monkeypatch):
    _torch_cards(monkeypatch, 10720 * MiB, 12000 * MiB)
    used = iter([1000 * MiB, 1280 * MiB])
    monkeypatch.setattr(nvidia_nvml, "device_used_bytes", lambda bus: next(used))
    assert TDM.context_rise(0) == (12000 * MiB, 280 * MiB)


def _imports_nbxtensor(node) -> bool:
    return any((isinstance(n, ast.Import) and any(a.name.split(".")[0] == "nbxtensor" for a in n.names))
               or (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "nbxtensor")
               for n in ast.walk(node))


def test_the_runtime_card_facts_and_the_no_device_catch_import_no_nbxtensor():
    tree = ast.parse((SRC / "pytorch" / "prism" / "autodetect.py").read_text(encoding="utf-8"))
    assert not _imports_nbxtensor(ast.Module(body=[n for n in tree.body if not isinstance(
        n, (ast.FunctionDef, ast.ClassDef))], type_ignores=[])), "autodetect imports nbxtensor at module level"
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "runtime_card_facts"]
    assert not _imports_nbxtensor(fn)
    tree = ast.parse((SRC / "pytorch" / "prism" / "solver.py").read_text(encoding="utf-8"))
    reading, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_device_reading"]
    assert not _imports_nbxtensor(reading)


_CHILD = r"""
import json, sys, types
from pathlib import Path
SRC = Path(sys.argv[1])

class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "nbxtensor" or name == "neurobrix.triton" or name.startswith("neurobrix.triton."):
            raise ImportError("refused R34: " + name)
sys.meta_path.insert(0, Refuse())

def package(name, path):          # a package without its __init__: the module's own imports are this row,
                                  # the packages' (core/config/loader, the engine's start) are other rows
    m = types.ModuleType(name); m.__path__ = [str(path)]; sys.modules[name] = m; return m
for name in ("", ".core", ".core.config", ".core.runtime", ".pytorch"):
    package("neurobrix" + name, SRC.joinpath(*name.split(".")[1:]))
prism = package("neurobrix.pytorch.prism", SRC / "pytorch" / "prism")
prism.autodetect = sys.modules["neurobrix.pytorch.prism.autodetect"] = types.SimpleNamespace(device_sharing=lambda i: None)

import torch
torch.accelerator.is_available = lambda: True
torch.accelerator.current_accelerator = lambda: torch.device("cuda")
torch.cuda.mem_get_info = lambda index: (9 << 30, 32 << 30)
from neurobrix.pytorch.prism import memory_budget as B
r = B.read_device_sharing(1)
print(json.dumps({"nbxtensor": sorted(m for m in sys.modules if m.split(".")[0] == "nbxtensor"),
                  "reading": [r.capacity_mb, r.free_mb, r.measured]}))
"""


def test_the_pytorch_memory_budget_reads_a_card_with_nbxtensor_refused():
    res = subprocess.run([sys.executable, "-c", _CHILD, str(SRC)], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, f"R34: the PyTorch memory budget failed with nbxtensor refused:\n{res.stderr[-2000:]}"
    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert data == {"nbxtensor": [], "reading": [32768.0, 9216.0, False]}, data


class _FailingNvml:
    """An NVML library that loads and refuses to start with a status other than "no driver" (999: NVML_ERROR_UNKNOWN)."""
    def __init__(self, _name):
        pass

    def nvmlInit_v2(self):
        return 999


def test_an_nvml_that_cannot_start_rises_by_name_into_the_launch(monkeypatch):
    """A broken NVML is no "no reading": its status rises as NvidiaProbeFailed through the per-process reading and the
    runtime card facts, never read as a card with no context figure."""
    _torch_cards(monkeypatch, 15845 * MiB, 16151 * MiB)
    monkeypatch.setattr(nvidia_nvml.ctypes, "CDLL", _FailingNvml)
    with pytest.raises(nvidia_nvml.NvidiaProbeFailed, match="status 999"):
        nvidia_nvml.process_held_bytes("0000:3b:00.0", 1)
    with pytest.raises(nvidia_nvml.NvidiaProbeFailed, match="status 999"):
        nvidia_nvml.device_used_bytes("0000:3b:00.0")
    with pytest.raises(nvidia_nvml.NvidiaProbeFailed, match="status 999"):
        A.runtime_card_facts(0)
