"""The cards as torch sees them, for the PyTorch branch (red line R34).

Two facts the PyTorch Prism reads of a card, through torch's own runtime: its driver-free and total memory
(`card_memory`: the reading `pytorch/prism/memory_budget` takes when no driver tool answers) and this process's own
context on it (`runtime_context`: the `runtime_context_mb` a generated profile carries, `pytorch/prism/autodetect`).

The accelerator is torch's (`torch.accelerator`: CUDA and ROCm through `torch.cuda`, Intel through `torch.xpu`). A host
where torch has none - a CPU build of torch, no device, no driver torch can use - raises `NoTorchDevice`: a plan for a
target profile is then made unmeasured, by name. A device torch counts and the driver refuses to read raises torch's
own error, never read as a card of 0 MB.

The process's context is what NVIDIA's driver attributes to this process (`core/runtime/nvidia_nvml`, per-process
accounting by PCI bus id); where it attributes none per process (Windows WDDM) it is the card's used-memory rise
across torch opening its context, in a fresh child that holds no context on the card yet. A backend without NVML
(ROCm, Intel) gives no reading."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Optional, Tuple

from neurobrix.core.runtime import nvidia_nvml

#: tries of the WDDM child (a desktop's own activity can lower the card's used memory across one)
WDDM_ATTEMPTS = 3
_WDDM_MARK = "NBX_WDDM_CTX "
_WDDM_CHILD = ("import json, sys; from neurobrix.pytorch.torch_device_memory import context_rise; "
               f"print({_WDDM_MARK!r} + json.dumps(context_rise(int(sys.argv[1]))))")


class NoTorchDevice(RuntimeError):
    """torch has no accelerator on this host to read (a CPU build, no device, no driver torch can use): a fact of the
    host, told apart from a device torch counts and the driver refuses to read (torch's own error)."""


def _device_module() -> Any:
    import torch
    if not torch.accelerator.is_available():
        raise NoTorchDevice(f"torch {torch.__version__} has no accelerator on this host")
    return torch.get_device_module(torch.accelerator.current_accelerator())


def card_memory(index: int) -> Tuple[int, int]:
    """(free, total) bytes the driver reports for device `index` as torch numbers it (torch's `mem_get_info`, which
    opens torch's context on the card)."""
    free, total = _device_module().mem_get_info(int(index))
    return int(free), int(total)


def usable_bytes(device: Any) -> Optional[int]:
    """The bytes this process may still take on `device` now: what the driver has free (`card_memory`) plus what torch's
    caching allocator holds and does not use (reserved less allocated), the room a transient (a GEMM's dequantized
    weight tile) can be cut to. None for the host or a device of a type other than torch's accelerator: no budget is
    stated there."""
    import torch
    dev = torch.device(device)
    if dev.type == "cpu" or not torch.accelerator.is_available() or \
            dev.type != torch.accelerator.current_accelerator().type:
        return None
    module = _device_module()
    index = dev.index if dev.index is not None else module.current_device()
    free, _total = card_memory(index)
    return free + int(module.memory_reserved(index)) - int(module.memory_allocated(index))


def _pci_bus_id(index: int) -> Optional[str]:
    """The PCI bus id of device `index` ("0000:3b:00.0", NVML's name of the card), None when torch does not give it."""
    props = _device_module().get_device_properties(int(index))
    try:
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except AttributeError:
        return None


def context_rise(index: int) -> Optional[Tuple[int, int]]:
    """(torch's total, the card's used-memory rise across torch opening its context on device `index`) - meaningful in
    a process with no context on the card yet (the WDDM child); None when NVML cannot read the card."""
    bus = _pci_bus_id(index)
    before = nvidia_nvml.device_used_bytes(bus) if bus else None
    _, total = card_memory(index)
    after = nvidia_nvml.device_used_bytes(bus) if bus else None
    if before is None or after is None or total <= 0:
        return None
    return total, after - before


def _context_rise_in_a_child(index: int) -> Optional[Tuple[int, int]]:
    try:
        proc = subprocess.run([sys.executable, "-c", _WDDM_CHILD, str(int(index))], capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = [line for line in proc.stdout.splitlines() if line.startswith(_WDDM_MARK)] if proc.returncode == 0 else []
    got = json.loads(lines[-1][len(_WDDM_MARK):]) if lines else None
    return (int(got[0]), int(got[1])) if isinstance(got, list) and len(got) == 2 else None


def runtime_context(index: int) -> Optional[Tuple[int, int]]:
    """(torch's total, this process's own context) in bytes on device `index`, the context opened by the reading
    itself; None when no figure above 0 can be read (no NVML, no per-process accounting and no WDDM rise above 0) -
    never a context of 0, which no card has. An NVML that cannot start rises by name
    (`nvidia_nvml.NvidiaProbeFailed`)."""
    import torch
    _, total = card_memory(index)
    if total <= 0 or torch.version.cuda is None:          # NVML is NVIDIA's: no accounting under ROCm or Intel
        return None
    bus = _pci_bus_id(index)
    if bus is None:
        return None
    own = nvidia_nvml.process_held_bytes(bus, os.getpid())
    if own is not None:
        return (total, own) if own > 0 else None
    if nvidia_nvml.device_used_bytes(bus) is None:
        return None
    for _ in range(WDDM_ATTEMPTS):
        risen = _context_rise_in_a_child(index)
        if risen is not None and risen[0] > 0 and risen[1] > 0:
            return risen
    return None
