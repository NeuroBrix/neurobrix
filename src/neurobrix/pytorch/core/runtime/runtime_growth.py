"""What the PyTorch engine's runtime holds on a card outside torch's allocator (`neurobrix.core.runtime.runtime_growth`)."""
from __future__ import annotations

import os
from typing import Dict, Optional

from neurobrix.core.runtime import nvidia_nvml
from neurobrix.core.runtime.runtime_growth import COMPILED_PROCESS_METHOD as METHOD  # noqa: F401  (the recorder reads it)
from neurobrix.pytorch import torch_device_memory as _cards


def untracked_mb(devices) -> Optional[Dict[int, float]]:
    """{device index: MB the driver attributes to THIS process that torch has not reserved} for `devices`; None when the
    driver gives no per-process figure (no NVML: ROCm, Intel; Windows WDDM) - the growth is then not measured, never read
    from the card's free/total, which counts every other process. Torch's cached blocks are its own, not growth."""
    import torch
    if torch.version.cuda is None:
        return None
    out = {}
    for d in devices:
        _cards.card_memory(d)                       # the context exists before it is read
        bus = _cards._pci_bus_id(d)
        held = nvidia_nvml.process_held_bytes(bus, os.getpid()) if bus else None
        if not held:                                # 0: the driver does not see this process (another pid namespace)
            return None
        out[int(d)] = (int(held) - torch.cuda.memory_reserved(int(d))) / 2**20
    return out
