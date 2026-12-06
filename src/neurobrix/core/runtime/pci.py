"""Sysfs PCI display-controller listing shared across detection modules.

Zero torch, zero nbxtensor.
"""
from __future__ import annotations

import glob
import os
from typing import List, Tuple


def pci_display_devices(root: str = "/sys/bus/pci/devices") -> List[Tuple[int, int, str]]:
    """Return ``[(vendor_id, device_id, pci_bus)]`` for PCI display controllers (class 0x03)."""
    out = []
    for dev in sorted(glob.glob(os.path.join(root, "*"))):
        try:
            with open(os.path.join(dev, "class"), encoding="utf-8") as f:
                cls = int(f.read().strip(), 16)
            with open(os.path.join(dev, "vendor"), encoding="utf-8") as f:
                vendor = int(f.read().strip(), 16)
            with open(os.path.join(dev, "device"), encoding="utf-8") as f:
                device = int(f.read().strip(), 16)
        except (OSError, ValueError):
            continue
        if (cls >> 16) == 0x03:
            out.append((vendor, device, os.path.basename(dev)))
    return out
