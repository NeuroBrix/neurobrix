"""Which CUDA devices this process may address: the one reading of `CUDA_VISIBLE_DEVICES`, shared by both Prism
twins' hardware detection and by setup's probe (setup_resolver.detect_hardware_fast), so the devices `neurobrix setup`
installs for, the devices the default engine is chosen for and the devices a plan counts are the same."""
from __future__ import annotations

import os
from typing import List, Optional


def cuda_visible_indices() -> Optional[List[int]]:
    """Physical indices the process may actually use, per CUDA_VISIBLE_DEVICES.

    `nvidia-smi` reports every card in the machine and ignores the variable
    entirely. Prism planning on that raw list places components on devices
    the process cannot address — the CUDA runtime then refuses with
    "invalid device ordinal", or, worse, the user who deliberately pinned a
    card watches work land on one they excluded.

    Returns None when there is nothing to filter (variable unset, or set to
    a form we will not guess at, such as GPU-UUID entries). CUDA itself
    stops at the first entry it cannot parse, and so do we.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    entries = [e.strip() for e in raw.split(",") if e.strip()]
    if not entries:
        return []                      # explicitly set to empty: no GPU visible
    visible: List[int] = []
    for entry in entries:
        try:
            visible.append(int(entry))
        except ValueError:
            return None                # UUID form — do not guess
    return visible
