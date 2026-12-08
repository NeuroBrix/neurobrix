"""The PyTorch side reads an Intel GPU through torch alone (red line R34; ORCH order for card 1877, 0.7.11).

`pytorch/prism/autodetect._parse_xpu` asked the library's Level Zero binding for each Intel GPU's facts
(`nbxtensor.backend.level_zero.gpu_facts`) and the library's device files for the architecture of its PCI id
(`device_files.for_pci_id`). It now asks torch (`torch.xpu.get_device_properties`: device_id, name, total_memory,
is_integrated_gpu) and the engine's own table (`config/vendors/pci_platforms.yml`, `intel.targets`), held equal to the
library's `pci_device_ids` and `compute_capability` here. A Level Zero refusal is a refusal of the Triton kernels, which
torch XPU never builds: the PyTorch side neither applies nor drops the records the Triton side writes.

What this test does if the code is wrong: the PyTorch parse loads nbxtensor or neurobrix.triton (red), names another
architecture than the library's for a PCI id (red), or plans without a chip, or deletes its record, because the Triton
side refused its kernels (red)."""
from __future__ import annotations

import json
import subprocess
import sys
import types

import pytest

from neurobrix.pytorch.prism import autodetect

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)
GIB = 1 << 30
METEOR_LAKE = {"vendor_id": 0x8086, "device_id": 0x7D55, "bus": "0000:00:02.0",
               "name": "Intel Corporation Meteor Lake-P [Intel Arc Graphics]"}
_CHILD = r"""
import json, sys, types
class Refuse:
    def find_spec(self, name, path=None, target=None):
        for blocked in ("nbxtensor", "neurobrix.triton"):
            if name == blocked or name.startswith(blocked + "."):
                raise ImportError("refused R34: " + name)
sys.meta_path.insert(0, Refuse())
import torch
from neurobrix import branch_door
branch_door.choose("compiled")
from neurobrix.pytorch.prism import autodetect
autodetect._listed_gpus = lambda: [GPU]
props = types.SimpleNamespace(name="Intel(R) Arc(TM) Graphics", device_id=0x7D55, total_memory=29 << 30,
                              is_integrated_gpu=True)
torch.xpu.is_available = lambda: True
torch.xpu.device_count = lambda: 1
torch.xpu.get_device_properties = lambda index=None: props
devices = autodetect._parse_xpu()
loaded = sorted(m for m in sys.modules if m.split(".")[0] == "nbxtensor" or m.startswith("neurobrix.triton"))
print("RESULT " + json.dumps({"devices": devices, "loaded": loaded}))
"""


def _fake_xpu(monkeypatch, props):
    """torch.xpu answering `props` (one per device), as an XPU build of torch does."""
    import torch
    monkeypatch.setattr(torch.xpu, "is_available", lambda: bool(props))
    monkeypatch.setattr(torch.xpu, "device_count", lambda: len(props))
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda index=None: props[int(index or 0)])


def _arc(device_id=0x7D55, integrated=True):
    return types.SimpleNamespace(name="Intel(R) Arc(TM) Graphics", device_id=device_id, total_memory=29 * GIB,
                                 is_integrated_gpu=integrated)


def test_the_pytorch_parse_reads_torch_xpu_with_nbxtensor_and_the_triton_side_blocked():
    child = _CHILD.replace("GPU]", f"{METEOR_LAKE!r}]")
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"R34: the PyTorch Intel parse failed with nbxtensor and neurobrix.triton blocked:\n" \
                              f"{r.stderr[-3000:]}"
    out = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert out["loaded"] == [], f"R34 violation: {out['loaded']}"
    (dev,) = out["devices"]
    assert "refused" not in dev
    assert (dev["architecture"], dev["compute_capability"], dev["pci_id"]) == ("mtl", "mtl", "8086:7d55")
    assert (dev["model"], dev["memory_mb"], dev["unified_memory"]) == ("Intel(R) Arc(TM) Graphics", 29 * 1024, True)
    assert dev["supports_dtypes"] == ["float32", "float16"]          # mtl.yml, the engine's half: no bf16 declared


def test_the_engine_pci_table_is_the_librarys():
    """Every Intel device file of the library and the engine's table name the same PCI ids and the same compiler
    target, file by file: a device file added, an id moved or a target renamed on one side only is red."""
    from nbxtensor.backend import device_files
    library = {}
    for vendor, name, _path in device_files.names():
        if vendor == "intel":
            desc = device_files.read(vendor, name)
            library[name] = (str(desc["compute_capability"]), sorted(int(str(i), 0) for i in desc["pci_device_ids"]))
    engine: dict = {}
    for device_id, row in autodetect._pci_platforms()[0x8086].items():
        if row.get("target"):
            cc, ids = engine.setdefault(row["target"], (row["compute_capability"], []))
            assert cc == row["compute_capability"], (row["target"], hex(device_id))
            ids.append(device_id)
    assert library and {k: (cc, sorted(ids)) for k, (cc, ids) in engine.items()} == library
    assert all(r["no_target"] is None for r in autodetect._pci_platforms()[0x8086].values() if r.get("target"))


def test_a_chip_the_triton_side_refused_is_planned_on_the_pytorch_side_and_its_record_kept(monkeypatch, tmp_path):
    from neurobrix.pytorch.prism import intel_refusal as P
    from neurobrix.triton.prism import intel_refusal as T
    monkeypatch.setattr(autodetect, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(T, "_record_dir", lambda: tmp_path / "intel_runtime_refusals")
    monkeypatch.setattr(P, "_record_dir", lambda: tmp_path / "intel_runtime_refusals")
    monkeypatch.setattr(T, "_versions", lambda: {"driver": "1.6.31294", "nbxtensor": "0.1.0"})
    T.record([{"pci_id": "8086:7d55"}], "refused at run time: zeModuleCreate: ZE_RESULT_ERROR_MODULE_BUILD_FAILURE",
             None)
    monkeypatch.setattr(autodetect, "_listed_gpus", lambda: [dict(METEOR_LAKE)])
    _fake_xpu(monkeypatch, [_arc()])
    (dev,) = autodetect._parse_xpu()
    assert "refused" not in dev and dev["architecture"] == "mtl"
    assert (tmp_path / "intel_runtime_refusals" / "8086_7d55.json").is_file()       # the Triton side's to drop
    assert any("ZE_RESULT_ERROR_MODULE_BUILD_FAILURE" in line for line in P.doctor_lines())


def test_a_torch_without_xpu_refuses_the_chip_by_name(monkeypatch):
    monkeypatch.setattr(autodetect, "_listed_gpus", lambda: [dict(METEOR_LAKE)])
    _fake_xpu(monkeypatch, [])
    (refused,) = autodetect._parse_xpu()
    assert "torch.xpu" in refused["refused"] and refused["platform"] == "Meteor Lake (Xe-LPG)"


def test_a_chip_torch_does_not_report_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(autodetect, "_listed_gpus", lambda: [dict(METEOR_LAKE)])
    _fake_xpu(monkeypatch, [_arc(device_id=0x56A0, integrated=False)])
    (refused,) = autodetect._parse_xpu()
    assert "torch.xpu reports no such GPU" in refused["refused"]
