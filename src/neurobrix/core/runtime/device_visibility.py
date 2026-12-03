"""Which accelerators this process may address: the one reading of the device mask (`CUDA_VISIBLE_DEVICES`), shared by
both Prism twins' hardware detection and by setup's probe (setup_resolver.visible_probe), so the devices `neurobrix
setup` installs for, the devices the default engine is chosen for and the devices a plan counts are the same.

The rule is the CUDA runtime's own, applied to whichever vendor's list the detection cascade kept (HIP reads the same
variable). It holds no vendor knowledge: a device's identifiers (an NVIDIA card's `GPU-` UUID and the `MIG-` UUIDs of
its instances) are read by the vendor seam that lists the devices and handed in, and only when the mask names one.

  * unset: no restriction (None);
  * set and empty: no device visible;
  * otherwise its entries, in order: a device index, or a `GPU-`/`MIG-` UUID or a unique prefix of one, read as the
    CUDA runtime reads them (measured on a CUDA machine, the table in tests/unit/runtime/
    test_a_card_named_twice_is_read_as_cuda_reads_it.py): the first entry sets the form (index or UUID) and the list
    ends at the first entry of the other form, or the first it cannot resolve (not an index the machine has, a UUID
    naming no device, an ambiguous prefix, anything else): a mask whose first entry names no device leaves none
    visible; a device named twice (a card, or one MIG instance) leaves NO device at all.
"""
from __future__ import annotations

import os
import re
from typing import List, Mapping, Optional, Sequence

_INDEX = re.compile(r"\d+")
_UUID_FORMS = ("GPU-", "MIG-")


def mask_entries() -> Optional[List[str]]:
    """The mask's entries as set (None: the variable is unset; []: set and empty, no device visible)."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    return [e.strip() for e in raw.split(",") if e.strip()]


def names_a_uuid(entries: Optional[Sequence[str]]) -> bool:
    """Whether the mask selects a device by UUID: the vendor seam then reads the devices' identifiers."""
    return any(e.startswith(_UUID_FORMS) for e in entries or ())


def visible_devices(entries: Sequence[str], devices: Mapping[int, Sequence[str]]) -> List[int]:
    """The devices `entries` makes visible, in the order the mask lists them, as keys of `devices` (each device's
    index mapped to its identifiers: its GPU UUID, then its MIG instances' UUIDs; none for a vendor that has none),
    by the CUDA runtime's reading (module docstring): one form per mask, a device named twice voids it."""
    picked: List[int] = []
    seen: set = set()
    form = None
    for entry in entries:
        if _INDEX.fullmatch(entry):
            if int(entry) not in devices:
                break
            kind, index, device = "index", int(entry), ("card", int(entry))
        elif entry.startswith(_UUID_FORMS):
            hits = {(index, ident) for index, idents in devices.items() for ident in idents if ident.startswith(entry)}
            if len(hits) != 1:
                break                       # names no device, or a prefix of several
            index, ident = hits.pop()
            # a GPU- UUID names the card itself; a MIG- UUID one instance on it (two instances: two devices)
            kind, device = "uuid", (("instance", ident) if ident.startswith("MIG-") else ("card", index))
        else:
            break
        if form is not None and kind != form:
            break                           # the list ends where the form changes
        if device in seen:
            return []                       # a device named twice: CUDA sees none
        form = kind
        seen.add(device)
        picked.append(index)
    return picked
