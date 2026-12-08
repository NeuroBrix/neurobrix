"""Triton-branch KV host-tier backend re-exported from `nbxtensor.memory`."""
from __future__ import annotations

from nbxtensor.memory import HostPages, HostSpill, kv_host_tier as _kv_host_tier, spill_bytes_per_position
HostPagePool = _kv_host_tier.HostPagePool
PrefixIndex = _kv_host_tier.PrefixIndex
host_tier_pages = _kv_host_tier.host_tier_pages
sequence_pages = _kv_host_tier.sequence_pages

__all__ = [
    "HostPagePool",
    "HostPages",
    "HostSpill",
    "PrefixIndex",
    "host_tier_pages",
    "sequence_pages",
    "spill_bytes_per_position",
]
