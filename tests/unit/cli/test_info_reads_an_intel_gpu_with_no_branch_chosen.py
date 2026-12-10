"""`neurobrix info` on an Intel machine, in a process that chose no branch: discovery is a start-up call that loads no
model and picks no mode, so nothing has called `branch_door.choose`. An Intel GPU's precision is read from its vendor
file (`autodetect._intel_device`), and a vendor file is refused by name to a process that chose no side
(`core/config/loader._side`). Each autodetect twin knows its own side and says it (`get_vendor_config(..., side=)`):
the PyTorch twin reads the engine's half (`supports_fp16`/`supports_bf16` are stated there for every Intel file), the
Triton twin the device whole.

What it would do if the code were wrong: `info` on a Meteor Lake laptop dies with NO BRANCH CHOSEN (red), or a twin
reads its precision on the other side (red: the side asked is recorded)."""
import functools
import importlib

import pytest
from nbxtensor.backend import install_help

from neurobrix import branch_door
from neurobrix.cli.commands import info
from neurobrix.core.config import loader
from neurobrix.core.runtime import pci
from tests.unit.prism.test_an_integrated_gpu_is_detected_from_what_the_os_ships import METEOR_LAKE, _machine, _ze

pytestmark = pytest.mark.usefixtures("_branch_door_unchosen")


def _meteor_lake(monkeypatch, tmp_path):
    """A Meteor Lake laptop with its Level Zero loader, the same sysfs bus to both twins' readers (the Triton twin's is
    the library's `install_help.pci_display_devices`)."""
    _machine(monkeypatch, tmp_path, lspci=METEOR_LAKE, level_zero=_ze(0x7D55, "Intel(R) Arc(TM) Graphics"))
    monkeypatch.setattr(install_help, "pci_display_devices", functools.partial(install_help.pci_display_devices,
                                                                               pci.pci_display_devices.args[0]))


def test_info_lists_an_intel_gpu_without_a_branch_chosen(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    _meteor_lake(monkeypatch, tmp_path)
    (gpu,) = info._devices()
    assert (gpu["brand"], gpu["architecture"], gpu["unified_memory"]) == ("intel", "mtl", True)
    assert branch_door.chosen() is None                       # discovery chose nothing on the way


@pytest.mark.parametrize("side", ["pytorch", "triton"])
def test_each_autodetect_twin_reads_the_intel_precision_on_its_own_side(monkeypatch, tmp_path, side):
    pytest.importorskip("torch")
    _meteor_lake(monkeypatch, tmp_path)
    asked = []
    real = loader._vendor_file_in_force
    monkeypatch.setattr(loader, "_vendor_file_in_force", lambda path, side=None: asked.append(side) or real(path, side))
    devices, _brand = importlib.import_module(f"neurobrix.{side}.prism.autodetect").detect_devices()
    assert [d["supports_dtypes"] for d in devices] == [["float32", "float16"]]   # mtl.yml: fp16 yes, bf16 no
    assert asked == [side]
