"""THE PYTORCH BRANCH's hardware facts (pytorch/prism/hardware_facts.py): read with torch's own calls only, never
through nbxtensor (architecture boundary), and resolved stated > read > measured once > launch > policy by the
PyTorch twin of the rule (red line 8: the Triton twin's tests are
test_hardware_facts_are_read_once_and_resolve_after_the_stated.py). No card: torch's answers are stand-ins, the V100
ones recorded on the rack's cards (cudaDeviceProp: sharedMemPerBlock 49152, sharedMemPerBlockOptin 98304, 80 SMs,
16 GB and 32 GB).

What each test would do if the code were wrong:
- the PyTorch hardware-facts path imports or calls the library (its reader, in process or in a child): the sys.modules
  guard is red (it is red on 589b81ef8, where both autodetect twins called the library's reader);
- the reader takes the default 48 KiB for the opt-in shared memory, or writes a fact torch did not answer: red;
- the resolver prefers a read to a stated value, takes a read where devices disagree, or skips the policy: red;
- the Apple memory is not torch.mps.recommended_max_memory: red.

Injection: in `pytorch/prism/hardware_facts.device_memory_budget_bytes`, read through
`neurobrix.triton.prism.hardware_facts.device_memory_budget_bytes` -> the guard and the Apple test are red."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from urllib.parse import urlparse

import pytest

pytest.importorskip("torch")

from neurobrix.core.config.loader import get_vendor_config, vendor_profile_for_device
from neurobrix.pytorch.prism import hardware_facts as hf

TWIN = Path(hf.__file__).resolve()


def _props(**over):
    """torch.cuda.get_device_properties of a V100-SXM2 (recorded), with `over` replacing fields."""
    base = dict(name="Tesla V100-SXM2-16GB", shared_memory_per_block=49152, shared_memory_per_block_optin=98304,
                multi_processor_count=80, total_memory=16945512448, is_integrated=0, major=7, minor=0)
    base.update(over)
    return types.SimpleNamespace(**base)


V100_16 = _props()
V100_32 = _props(name="Tesla V100-SXM2-32GB", total_memory=34089730048)

#: what the PyTorch reader writes for a V100 16 GB
V100_FACTS = {
    "unified_memory": {"value": False, "source": "torch.cuda.get_device_properties.is_integrated"},
    "shared_memory_per_block_bytes": {"value": 98304,
                                      "source": "torch.cuda.get_device_properties.shared_memory_per_block_optin"},
    "compute_units": {"value": 80, "source": "torch.cuda.get_device_properties.multi_processor_count"},
    "device_memory_budget_bytes": {"value": 16945512448, "source": "torch.cuda.get_device_properties.total_memory"},
}


def _stand_in_cuda(monkeypatch, *cards, hip=None):
    """torch answers as a machine with `cards` (CUDA, or ROCm when `hip` names a version)."""
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: cards[int(i)])
    monkeypatch.setattr(torch.version, "hip", hip)


def _stand_in_mps(monkeypatch, working_set=19069665280):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: working_set)


@pytest.fixture(autouse=True)
def _pytorch_branch():
    from neurobrix import branch_door
    branch_door._CHOSEN[0] = "pytorch"       # the PyTorch branch's process (the door's choice, without its probe)
    hf.forget()
    hf._SAID.clear()
    yield
    hf.forget()


# ---------------------------------------------------------------------------------------------------------------------
# The guard: the PyTorch hardware-facts path reaches no nbxtensor
# ---------------------------------------------------------------------------------------------------------------------

_GUARD = r"""
import importlib.util, json, subprocess, sys, tempfile, types
from pathlib import Path
import torch                                         # the branch's own library, loaded before the baseline
import neurobrix                                     # loads what the package's own __init__ loads (reported apart)

def library():
    return {m for m in sys.modules if m == "nbxtensor" or m.startswith("nbxtensor.")}

seen = {"new": [], "calls": [], "children": []}

class Watch:
    def find_spec(self, name, path=None, target=None):
        if name == "nbxtensor" or name.startswith("nbxtensor."):
            seen["new"].append(name)
        return None

def watch_calls(module):
    for name in ("read", "launch_facts", "facts_from", "host_shares_memory_with_device"):
        real = getattr(module, name, None)
        if callable(real):
            setattr(module, name, lambda *a, _n=name, _r=real, **k: seen["calls"].append(_n) or _r(*a, **k))

real_run = subprocess.run
def run(argv, *a, **k):
    seen["children"].append(list(map(str, argv)))
    return real_run(argv, *a, **k)
subprocess.run = run

V100 = types.SimpleNamespace(shared_memory_per_block=49152, shared_memory_per_block_optin=98304,
                             multi_processor_count=80, total_memory=16945512448, is_integrated=0)
torch.cuda.is_available = lambda: True
torch.cuda.get_device_properties = lambda i: V100
torch.version.hip = None

def stub_file_of(vendor, architecture, compute_capability, model=None):
    return architecture

def exercise(h):
    profile = {"devices": [{"brand": "nvidia", "architecture": "volta", "compute_capability": "7.0"}] * 2}
    profile["devices"] = [dict(d) for d in profile["devices"]]
    h.read_here(2)
    try:
        h.stamp(profile)                               # the real reading child (it sees the host's own torch)
    except RuntimeError as refused:                    # a host without a card: the refusal's path is guarded too
        assert "no hardware profile is written" in str(refused), refused
    h._read_in_child = h.read_here                     # and in this process, on the stand-in
    h.complete({"devices": [dict(d) for d in profile["devices"]]})
    h.declare([dict(d, torch_facts=h.read_here(1)[0]["facts"]) for d in profile["devices"][:1]], stub_file_of)
    h.resolve("nvidia", "volta", {"memory": {}}, "cuda")
    h.device_memory_budget_bytes(0)

# 1. the PyTorch twin alone, loaded by its path: what it imports and runs
before = library()
sys.meta_path.insert(0, Watch())
spec = importlib.util.spec_from_file_location("_nbx_torch_facts_guard", sys.argv[1])
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
exercise(h)
alone = sorted(library() - before)

# 2. the twin as the PyTorch autodetect calls it, after the PyTorch Prism package is loaded
import neurobrix.pytorch.prism.autodetect as A
if "nbxtensor.backend.device_facts" in sys.modules:
    watch_calls(sys.modules["nbxtensor.backend.device_facts"])
before = library()
seen["new"].clear()
exercise(A.hardware_facts)
d = Path(tempfile.mkdtemp())
(d / "p.yml").write_text("cpu: {runtime_base_mb: 1, performance_cores: 1}\n"
                        "devices:\n- {brand: nvidia, architecture: volta}\n")
A._complete_measured_fields(d / "p.yml")
torch.cuda.is_available = lambda: False
torch.backends.mps.is_available = lambda: True
torch.mps.recommended_max_memory = lambda: 19069665280
apple_mb = A._detect_apple_memory_mb()
print("GUARD " + json.dumps({"alone": alone, "autodetect": sorted(library() - before), "imports": seen["new"],
                             "calls": seen["calls"], "children": seen["children"], "apple_mb": apple_mb,
                             "twin": A.hardware_facts.__name__}))
"""


def test_the_pytorch_hardware_facts_path_loads_and_calls_no_nbxtensor(tmp_path):
    """In a child: after `import neurobrix` (which loads the library's host hooks: reported apart, unchanged here), the
    PyTorch twin alone and the twin as the PyTorch autodetect calls it (first-launch stamp, completion of an older
    profile, the Apple memory) load no new nbxtensor module, call no library facts function, and start no child that
    imports the engine or the library."""
    r = subprocess.run([sys.executable, "-c", _GUARD, str(TWIN)], capture_output=True, text=True, timeout=300,
                       cwd=tmp_path)
    lines = [line for line in r.stdout.splitlines() if line.startswith("GUARD ")]
    assert r.returncode == 0 and lines, r.stderr[-3000:]
    said = json.loads(lines[-1][len("GUARD "):])
    assert said["twin"] == "neurobrix.pytorch.prism.hardware_facts"
    assert said["alone"] == [] and said["autodetect"] == [] and said["imports"] == [], said
    assert said["calls"] == [], said
    for argv in said["children"]:
        code = " ".join(argv)
        assert "nbxtensor" not in code and "import neurobrix" not in code and "from neurobrix" not in code, argv
        assert "-I" in argv, argv                       # isolated: the engine's source path is not even on sys.path
    assert said["apple_mb"] == 19069665280 // (1 << 20) == 18186


def test_the_reading_child_loads_only_the_twin_and_torch(tmp_path):
    """The child's own code (`_CHILD`), run with a stand-in torch: it answers the devices and has loaded no module of
    the engine or the library."""
    prelude = ("import sys, types\n"
               "t = types.ModuleType('torch'); t.__version__ = 'stand-in'\n"
               "p = types.SimpleNamespace(shared_memory_per_block=49152, shared_memory_per_block_optin=98304,"
               " multi_processor_count=80, total_memory=34089730048, is_integrated=0)\n"
               "t.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_properties=lambda i: p)\n"
               "t.version = types.SimpleNamespace(hip=None)\n"
               "sys.modules['torch'] = t\n")
    after = ("\nprint('LOADED ' + json.dumps(sorted(m for m in sys.modules "
             "if m.split('.')[0] in ('nbxtensor', 'neurobrix'))))\n")
    r = subprocess.run([sys.executable, "-I", "-c", prelude + hf._CHILD + after, str(TWIN), "2"],
                       capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    answer = json.loads([line for line in r.stdout.splitlines() if line.startswith("{")][-1])
    assert [d["facts"]["device_memory_budget_bytes"]["value"] for d in answer["devices"]] == [34089730048] * 2
    assert "LOADED []" in r.stdout, r.stdout


def test_the_reading_child_is_started_isolated(monkeypatch):
    argvs = []

    def run(argv, **_):
        argvs.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"devices": []}), stderr="")
    monkeypatch.setattr(hf.subprocess, "run", run)
    assert hf._read_in_child(1) == []
    (argv,) = argvs
    assert argv[:3] == [sys.executable, "-I", "-c"] and argv[4] == str(TWIN)


# ---------------------------------------------------------------------------------------------------------------------
# The torch reader
# ---------------------------------------------------------------------------------------------------------------------

def test_a_v100_answer_gives_its_facts_with_the_torch_call_named():
    assert hf._props_facts("cuda", V100_16) == {"facts": V100_FACTS, "unread": {}}
    facts32 = hf._props_facts("cuda", V100_32)["facts"]
    assert facts32["device_memory_budget_bytes"]["value"] == 34089730048
    # the opt-in maximum, the figure volta.yml states, never the 48 KiB default
    assert facts32["shared_memory_per_block_bytes"]["value"] == 98304 != V100_16.shared_memory_per_block


def test_a_first_launch_writes_each_devices_torch_facts_stamped_and_logs_each_once(monkeypatch, caplog):
    _stand_in_cuda(monkeypatch, V100_16, V100_32)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)
    profile = {"devices": [{"model": "Tesla V100-SXM2-16GB"}, {"model": "Tesla V100-SXM2-32GB"}]}
    with caplog.at_level(logging.INFO, logger=hf.__name__):
        hf.stamp(profile)
    assert profile["torch_facts_read"] == hf._engine_version()
    assert profile["devices"][0]["torch_facts"] == V100_FACTS
    assert profile["devices"][1]["torch_facts"]["device_memory_budget_bytes"]["value"] == 34089730048
    lines = [r.getMessage() for r in caplog.records if "device 0:" in r.getMessage()]
    assert len(lines) == len(V100_FACTS) and all("<- torch." in line for line in lines)
    for absent in hf.NOT_IN_TORCH:                     # no torch call: absent, never a default
        assert all(absent not in d["torch_facts"] for d in profile["devices"])


def test_a_field_torch_does_not_answer_is_said_and_not_written(monkeypatch, caplog):
    odd = _props(shared_memory_per_block_optin=0)
    _stand_in_cuda(monkeypatch, odd)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)
    profile = {"devices": [{"model": "x"}]}
    with caplog.at_level(logging.WARNING, logger=hf.__name__):
        hf.stamp(profile)
    assert "shared_memory_per_block_bytes" not in profile["devices"][0]["torch_facts"]
    assert "shared_memory_per_block_bytes not read: torch.cuda.get_device_properties.shared_memory_per_block_optin " \
           "answered 0" in caplog.text


def test_rocm_xpu_and_mps_are_read_with_their_own_torch_calls(monkeypatch):
    mi300x = _props(shared_memory_per_block=65536, shared_memory_per_block_optin=0, multi_processor_count=304,
                    total_memory=206141652992)
    _stand_in_cuda(monkeypatch, mi300x, hip="6.4")
    (rocm,) = hf.read_here(1)
    assert rocm["facts"]["shared_memory_per_block_bytes"] == {
        "value": 65536, "source": "torch.cuda.get_device_properties.shared_memory_per_block"}
    b580 = types.SimpleNamespace(local_mem_size=131072, gpu_subslice_count=20, total_memory=12868124672,
                                 is_integrated_gpu=False)
    assert hf._props_facts("xpu", b580)["facts"] == {
        "unified_memory": {"value": False, "source": "torch.xpu.get_device_properties.is_integrated_gpu"},
        "shared_memory_per_block_bytes": {"value": 131072, "source": "torch.xpu.get_device_properties.local_mem_size"},
        "compute_units": {"value": 20, "source": "torch.xpu.get_device_properties.gpu_subslice_count"},
        "device_memory_budget_bytes": {"value": 12868124672, "source": "torch.xpu.get_device_properties.total_memory"}}
    _stand_in_mps(monkeypatch)
    (mps,) = hf.read_here(1)
    assert mps["facts"] == {"device_memory_budget_bytes": {"value": 19069665280,
                                                           "source": "torch.mps.recommended_max_memory"},
                            "state_page_granule_bytes": {"value": os.sysconf("SC_PAGE_SIZE"),
                                                         "source": "os.sysconf.SC_PAGE_SIZE"}}


def _torch_sees_nothing(monkeypatch, cuda="13.0"):
    """torch as a CUDA `cuda` build on a host whose driver it cannot use: no accelerator in its sight."""
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", cuda)


def _machine_with_driver_535(monkeypatch):
    """The machine the refusal was met on: a V100 under the NVIDIA driver 535.309.01, Linux, CPython 3.11; returns
    the setup plan of its PyTorch branch."""
    from neurobrix.core.runtime import setup_resolver as sr
    probe = sr.HardwareProbe(os_name="linux", machine="x86_64", python_version="3.11", python_release="3.11.18",
                             devices=(sr.DetectedDevice(vendor="nvidia", name="Tesla V100-SXM2-32GB", arch="sm_70",
                                                        driver_version="535.309.01"),))
    monkeypatch.setattr(sr, "detect_hardware_fast", lambda force=False: probe)
    return sr.resolve_runtime_plan(probe, requested_branch="pytorch")


def test_a_torch_that_sees_no_accelerator_refuses_the_profile_by_name_and_writes_nothing(monkeypatch):
    """A cu130 torch on a driver-535 host sees no card: the profile was written without its facts and the planner
    refused it later for a fact the read never gave (runtime_context_mb). The read now refuses there, by name: the
    torch build's CUDA, the driver, its floor (runtime matrix), and the torch build and wheel index setup installs."""
    _torch_sees_nothing(monkeypatch, cuda="13.0")
    plan = _machine_with_driver_535(monkeypatch)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)
    profile = {"devices": [{"model": "Tesla V100-SXM2-32GB"}]}
    with pytest.raises(RuntimeError, match="no hardware profile is written") as refused:
        hf.stamp(profile)
    said = str(refused.value)
    assert "sees no accelerator" in said and "Tesla V100-SXM2-32GB" in said
    assert ("The NVIDIA driver is 535.309.01; this torch build is for CUDA 13.0, which needs a driver >= 580.65.06: "
            "the driver is too old." in said)
    assert plan.action == "install_pytorch" and f"{plan.pip_spec} from {plan.index_url}" in said
    assert "neurobrix setup --branch pytorch" in said
    assert profile == {"devices": [{"model": "Tesla V100-SXM2-32GB"}]}          # nothing written


@pytest.mark.parametrize("cuda, facts", [
    ("12.6", "The NVIDIA driver is 535.309.01; this torch build is for CUDA 12.6, which needs a driver >= 525.60.13."),
    ("99.1", "The NVIDIA driver is 535.309.01; this torch build is for CUDA 99.1, which the runtime matrix does not "
             "list.")], ids=["new-enough", "cuda-not-listed"])
def test_the_driver_and_its_floor_are_said_and_a_driver_new_enough_is_not_called_too_old(monkeypatch, cuda, facts):
    _torch_sees_nothing(monkeypatch, cuda=cuda)
    _machine_with_driver_535(monkeypatch)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)
    with pytest.raises(RuntimeError, match="no hardware profile is written") as refused:
        hf.stamp({"devices": [{"model": "Tesla V100-SXM2-32GB"}]})
    assert facts in str(refused.value) and "too old" not in str(refused.value)


def test_a_profile_an_earlier_engine_marked_unread_is_read_again_and_refused(monkeypatch):
    _torch_sees_nothing(monkeypatch)
    _machine_with_driver_535(monkeypatch)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)
    mark = {"engine": hf._engine_version(), "torch": "2.14.0", "read": False,
            "reason": "facts not read: torch 2.14.0+cu130 sees no accelerator"}
    profile = {"torch_facts_read": mark, "devices": [{"model": "Tesla V100-SXM2-32GB"}]}
    with pytest.raises(RuntimeError, match="no hardware profile is written"):
        hf.complete(profile)
    assert profile["torch_facts_read"] == mark


def test_the_reading_child_says_the_cuda_its_torch_was_built_for(monkeypatch):
    answer = '{"not_read": "facts not read: torch 2.14.0+cu130 sees no accelerator", "lasting": true, "cuda": "13.0"}'
    monkeypatch.setattr(hf.subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 0, answer, ""))
    with pytest.raises(hf.FactsNotRead) as not_read:
        hf._read_in_child(1)
    assert not_read.value.lasting is True and not_read.value.cuda == "13.0"
    assert "'cuda': getattr(exc, 'cuda', None)" in hf._CHILD


def test_a_profile_the_triton_branch_read_is_read_again_with_torch_and_its_facts_are_not_taken(monkeypatch):
    """CodeRabbit PR126: both branches write the machine's one generated profile. The Triton branch's read (its
    `facts:` block and `facts_read` marker, from the library) is neither this branch's completion nor its facts: torch
    reads the devices once for itself, into its own block and marker, and the Triton block is left as it was."""
    from neurobrix.triton.prism import hardware_facts as triton_side
    _stand_in_cuda(monkeypatch, V100_16)
    monkeypatch.setattr(hf, "_read_in_child", hf.read_here)
    triton_read = {"state_page_granule_bytes": {"value": 4096, "source": "a driver call"}}
    profile = {"facts_read": triton_side._engine_version(), "devices": [dict(VOLTA, facts=triton_read)]}
    assert hf.complete(profile) is True
    assert profile["torch_facts_read"] == hf._engine_version() and profile["devices"][0]["torch_facts"] == V100_FACTS
    assert profile["devices"][0]["facts"] == triton_read and profile["facts_read"] == triton_side._engine_version()
    hf.declare([dict(VOLTA, facts=triton_read)], vendor_profile_for_device)
    assert hf._IN_FORCE[("nvidia", "volta")]["facts"] == {}             # the other branch's read is not this one's


def test_a_failed_child_is_said_and_marks_nothing(monkeypatch):
    def failed(_n):
        raise hf.FactsNotRead("facts not read: the reading child failed (exit 1)")
    monkeypatch.setattr(hf, "_read_in_child", failed)
    profile = {"devices": [{"model": "x"}]}
    assert hf.complete(profile) is False and "torch_facts_read" not in profile


# ---------------------------------------------------------------------------------------------------------------------
# The PyTorch twin of the resolution: stated > read > measured once > launch > policy
# ---------------------------------------------------------------------------------------------------------------------

VOLTA = {"brand": "nvidia", "architecture": "volta", "compute_capability": "7.0", "model": "Tesla V100-SXM2-16GB",
         "memory_mb": 16160}
ADA = {"brand": "nvidia", "architecture": "ada", "compute_capability": "8.9", "model": "NVIDIA GeForce RTX 4090",
       "memory_mb": 24564}
MI300X = {"brand": "amd", "architecture": "cdna3", "compute_capability": "gfx942", "model": "AMD Instinct MI300X",
          "memory_mb": 196592}


def test_the_loader_resolves_with_the_pytorch_twin_on_the_pytorch_branch():
    from neurobrix.core.config import loader
    assert loader._facts_twin() is hf


def test_the_pytorch_side_takes_the_shared_memory_torch_reads():
    """The library's half, where the Triton side reads Volta's stated 96 KB, is not the PyTorch side's: its shared
    memory per block is torch's read, whatever it reads."""
    assert "max_shared_memory_per_block" not in get_vendor_config("nvidia", "volta")["memory"]
    hf.declare([dict(VOLTA, torch_facts=V100_FACTS)], vendor_profile_for_device)
    assert get_vendor_config("nvidia", "volta")["memory"]["max_shared_memory_per_block"] == 98304
    odd = dict(V100_FACTS, shared_memory_per_block_bytes={"value": 49152, "source": "torch.cuda.x"})
    hf.declare([dict(VOLTA, torch_facts=odd)], vendor_profile_for_device)
    assert get_vendor_config("nvidia", "volta")["memory"]["max_shared_memory_per_block"] == 49152


def test_a_stated_key_is_kept_over_a_read_that_differs_and_both_are_named(caplog):
    stated = {"memory": {"max_shared_memory_per_block": 98304}}
    read = {"facts": {"shared_memory_per_block_bytes": {"value": 49152, "source": "torch.cuda.x"}}}
    with caplog.at_level(logging.WARNING, logger=hf.__name__):
        out = hf.merged(stated, read, where="nvidia/volta")
    assert out["memory"]["max_shared_memory_per_block"] == 98304
    assert "stated 98304 (kept), read 49152 from torch.cuda.x" in caplog.text


def test_a_torch_read_resolves_a_key_no_file_states():
    """Ada's engine half states no shared memory (the documented figure is the library's half, the Triton side's):
    the torch read fills it."""
    assert "max_shared_memory_per_block" not in get_vendor_config("nvidia", "ada")["memory"]
    facts = hf._props_facts("cuda", _props(shared_memory_per_block_optin=101376, total_memory=25757220864))
    hf.declare([dict(ADA, torch_facts=facts["facts"])], vendor_profile_for_device)
    assert get_vendor_config("nvidia", "ada")["memory"]["max_shared_memory_per_block"] == 101376


def test_a_measured_value_beats_the_policy_and_loses_to_the_stated():
    hf.declare([dict(ADA, measured={"memory": {"compiled_conv3d_workspace_floor_bytes": 7}})],
               vendor_profile_for_device)
    assert get_vendor_config("nvidia", "ada")["memory"]["compiled_conv3d_workspace_floor_bytes"] == 7
    hf.declare([dict(VOLTA, measured={"memory": {"compiled_conv3d_workspace_floor_bytes": 7}})],
               vendor_profile_for_device)
    assert get_vendor_config("nvidia", "volta")["memory"]["compiled_conv3d_workspace_floor_bytes"] == 0


def test_the_policies_and_torchs_launch_fill_what_nothing_states():
    facts = hf._props_facts("cuda", _props(total_memory=25757220864))["facts"]
    hf.declare([dict(ADA, torch_facts=facts)], vendor_profile_for_device)
    mem = get_vendor_config("nvidia", "ada")["memory"]
    pol = hf.policies()
    assert mem["deferred_drain_cliff_bytes"] == int(pol["memory.deferred_drain_cliff_bytes"]
                                                    ["fraction_of_device_memory"] * 25757220864)
    assert mem["deferred_drain_pressure_reserve_bytes"] == int(0.1 * 25757220864)
    assert mem["state_page_granule_bytes"] == 128            # documented CUDA figure: torch states no granule
    hf.declare([MI300X], vendor_profile_for_device)
    amd = get_vendor_config("amd", "cdna3")["memory"]
    assert amd["async_release"] is False                     # torch's issue order on ROCm


def test_on_hip_the_page_granule_is_the_documented_rocm_policy():
    """Torch states no cache line: on ROCm the page granule is the policy for hip (128 B, the largest line ROCm
    documents, policies.yml), the PyTorch branch's own resolution, nbxtensor never reached."""
    hf.declare([MI300X], vendor_profile_for_device)
    assert get_vendor_config("amd", "cdna3")["memory"]["state_page_granule_bytes"] == 128
    assert "state_page_granule_bytes" in hf.NOT_IN_TORCH                     # torch states none: the policy answers
    assert "hip" in hf.policies()["memory.state_page_granule_bytes"]["per_backend"]
    source = hf.policies()["memory.state_page_granule_bytes"]["source"]
    hosts = {urlparse(u).hostname for u in re.findall(r"https?://\S+", source)}
    assert any(host == "rocm.docs.amd.com" for host in hosts)           # the hip policy cites ROCm's own page


def test_on_apple_the_page_granule_is_the_machines_page_read_at_first_launch(monkeypatch):
    """CodeRabbit PR126 m2: an Apple chip whose vendor file states no page granule (the M1: no hand value) takes, on
    the PyTorch branch, the machine's page size read at first launch (os.sysconf SC_PAGE_SIZE, macOS's vm_page_size),
    which the compiled paged KV cache reads (core/module/cache/factory.paged_params); never a policy, never a default."""
    _stand_in_mps(monkeypatch)
    monkeypatch.setattr(os, "sysconf", lambda name: 16384 if name == "SC_PAGE_SIZE" else pytest.fail(name))
    (mps,) = hf.read_here(1)
    m1 = {"brand": "apple", "architecture": "apple_silicon", "compute_capability": "apple-m1", "model": "Apple M1",
          "memory_mb": 10922}
    hf.declare([dict(m1, torch_facts=mps["facts"])], vendor_profile_for_device)
    assert get_vendor_config("apple", "apple_m1")["memory"]["state_page_granule_bytes"] == 16384
    assert "metal" not in hf.policies()["memory.state_page_granule_bytes"]["per_backend"]   # read, not a policy


def test_devices_of_one_file_that_read_differently_give_it_no_read():
    one = dict(V100_FACTS, shared_memory_per_block_bytes={"value": 1, "source": "a"})
    two = dict(V100_FACTS, shared_memory_per_block_bytes={"value": 2, "source": "b"})
    hf.declare([dict(VOLTA, torch_facts=one), dict(VOLTA, torch_facts=two)], vendor_profile_for_device)
    assert "shared_memory_per_block_bytes" not in hf._IN_FORCE[("nvidia", "volta")]["facts"]


def test_the_two_twins_resolve_by_the_same_rule():
    """The same stated file, the same read and measured facts, the same policies: the two twins agree on every key both
    read (they differ only in where a read and a launch fact come from)."""
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    from neurobrix.triton.prism import hardware_facts as triton_side
    cfg = {"memory": {"state_page_granule_bytes": 128}}
    facts = {"shared_memory_per_block_bytes": {"value": 101376, "source": "s"},
             "device_memory_budget_bytes": {"value": 25757220864, "source": "s"}}
    for twin in (hf, triton_side):
        block = "torch_facts" if twin is hf else "facts"         # each branch's own block of the profile
        twin.declare([dict(ADA, **{block: facts}, measured={"memory": {"compiled_op_workspace": {"aten::x": 0.5}}})],
                     vendor_profile_for_device)
    try:
        got = [twin.resolve("nvidia", "ada", cfg, PLATFORM_OF_VENDOR["nvidia"]) for twin in (hf, triton_side)]
    finally:
        triton_side.forget()
    from nbxtensor.backend.backend_constants import POLICIES   # the library's own policies: the Triton branch's keys
    for key in POLICIES:                                    # a key the PyTorch branch never reads, answered by no file
        if not hf._value(got[0], key)[0]:
            assert hf._value(got[1], key)[0], key           # the library still answers it
            head, _, leaf = key.rpartition(".")
            (hf._value(got[1], head)[1] if head else got[1]).pop(leaf)
    assert got[0] == got[1]


# ---------------------------------------------------------------------------------------------------------------------
# The Apple memory, asked of torch.mps
# ---------------------------------------------------------------------------------------------------------------------

def test_the_apple_memory_is_torch_mps_recommended_max_memory(monkeypatch):
    from neurobrix.pytorch.prism import autodetect as A
    _stand_in_mps(monkeypatch, working_set=19069665280)
    monkeypatch.setattr(A, "_detect_apple_host_memory_mb", lambda: pytest.fail("the host RAM was read"))
    assert A._detect_apple_memory_mb() == 18186


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_apple_gpu_memory_that_cannot_be_read_is_refused_by_name_never_the_host_ram(monkeypatch, branch):
    """CodeRabbit PR126: the host's RAM is not what the Apple GPU may hold (24 GiB against 18186 MiB on the M4 Pro); a
    budget its reader does not answer (torch sees no MPS device; the library refuses the fact) refuses the detection
    by name, on both branches, and no profile records it."""
    import importlib
    import torch
    A = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")
    monkeypatch.setattr(A, "_detect_apple_host_memory_mb", lambda: 24576)
    if branch == "pytorch":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        if hasattr(torch, "xpu"):
            monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    else:
        from nbxtensor.backend import device_facts
        refused = {"refused": {"device_memory_budget_bytes": {"why": "no Metal device", "source": "MTLDevice"}}}
        monkeypatch.setattr(device_facts, "read", lambda index=0: refused, raising=False)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the memory the GPU may hold"):
        A._detect_apple_memory_mb()
