"""Orchestrator ruling of 22/11/2026 17:43, line 1: the serving process opens no context on a card its plan does not
name. A generated profile's runtime card facts (`runtime_total_mb`, `runtime_context_mb`) are READ once in a short child
that sees ONE card (`neurobrix.pytorch.one_card_env.one_device_env`, torch's runtime's variables, R34), through
the runtime's own reads (its total, the driver's per-process accounting: torch's and NVML's in the PyTorch twin, R34), written to the profile and read
from it at every later launch.

What each test would do if the code were wrong: a child shown every card of the launch, or asked for the card by the
parent's index (red); a context read through the engine's own nvidia-smi query instead of the runtime's reads (red); a
read that allocates or times (red: the runtime's two reads are the only calls; the PyTorch twin's are torch's and NVML's)."""
from __future__ import annotations

import subprocess
import sys


from neurobrix.pytorch.prism import autodetect as A
from neurobrix.pytorch.prism import facts_probe as P


def test_the_child_sees_the_card_alone_and_reads_it_as_its_device_0(monkeypatch):
    import torch
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", "12.6")          # a CUDA build of torch: CUDA's variable hides cards
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    seen = []

    def run(argv, **kw):
        seen.append((argv, kw["env"]))
        return subprocess.CompletedProcess(argv, 0, 'CARD_FACTS {"runtime_total_mb": 16151, "runtime_context_mb": 306}\n', "")
    monkeypatch.setattr(subprocess, "run", run)
    assert P.card_facts_in_a_child(1) == {"runtime_total_mb": 16151, "runtime_context_mb": 306}
    (argv, env), = seen
    assert argv[0] == sys.executable and env["CUDA_VISIBLE_DEVICES"] == "3", env.get("CUDA_VISIBLE_DEVICES")
    assert "runtime_card_facts(0)" in argv[-1], argv[-1]


def test_the_facts_are_the_runtimes_reads_and_nothing_else(monkeypatch):
    """The PyTorch twin reads them through torch and NVIDIA's per-process accounting (R34: never the library)."""
    import torch
    from types import SimpleNamespace
    from neurobrix.core.runtime import nvidia_nvml

    def no_tool(*a, **k):
        raise AssertionError(f"the engine queried a tool of its own: {a}")
    monkeypatch.setattr(subprocess, "run", no_tool)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (15845 << 20, 16151 << 20))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: SimpleNamespace(pci_domain_id=0, pci_bus_id=0x3B, pci_device_id=0))
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(nvidia_nvml, "device_used_bytes", lambda bus: None)
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: 306 << 20)
    assert A.runtime_card_facts(0) == {"runtime_total_mb": 16151, "runtime_context_mb": 306}
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: None)   # no reading: {}
    assert A.runtime_card_facts(0) == {}
    monkeypatch.setattr(nvidia_nvml, "process_held_bytes", lambda bus, pid: 0)      # 0 MB is never a valid reading
    assert A.runtime_card_facts(0) == {}


def test_a_cuda_child_is_narrowed_by_cuda_s_variable_whatever_amd_s_variables_say(monkeypatch):
    # The variables that narrow the child are the runtime torch was built for, never guessed from what the environment happens to
    # hold: a CUDA build with a stale ROCR_VISIBLE_DEVICES and no CUDA_VISIBLE_DEVICES still shows the child the card
    # by CUDA's variable (left unset, the child would see every card and read device 0 of the launch, not this one)
    import torch
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", "12.6")          # a CUDA build of torch: CUDA's variable hides cards
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    seen = []

    def run(argv, **kw):
        seen.append(kw["env"])
        return subprocess.CompletedProcess(argv, 0, 'CARD_FACTS {"runtime_total_mb": 1, "runtime_context_mb": 1}\n', "")
    monkeypatch.setattr(subprocess, "run", run)
    P.card_facts_in_a_child(1)
    (env,) = seen
    assert env.get("CUDA_VISIBLE_DEVICES") == "1", env.get("CUDA_VISIBLE_DEVICES")
    assert env.get("ROCR_VISIBLE_DEVICES") == "0,1", env.get("ROCR_VISIBLE_DEVICES")
