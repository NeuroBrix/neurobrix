"""Every Apple family file declares every key the Apple platform reads (the Apple part of the completeness test).

A card is never refused, and never planned with a silent default, because its family file lacks a key that the
apple_m4_pro file declares. Each key below has a reader in the engine (`git grep` of the key in src/), or is a
provenance key that the M4 Pro file declares beside its values. A key that no document gives for a chip and that cannot
be derived stays OPEN here, with what is missing, instead of an invented value. The test also fails when an OPEN key
appears, so the list can only get shorter.
"""
from pathlib import Path

import pytest
import yaml

APPLE = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "config" / "vendors" / "apple"

#: memory.* keys the engine reads on the Apple platform (compiled and Triton branches).
READ_MEMORY_KEYS = (
    "compiled_untyped_oom_message",               # core/runtime/replan.py
    "triton_arena_activation_factor",             # PrismSolver._live_activation_mb (null = declared, not measured)
    "compiled_stream_driver_over_price",          # pytorch/prism (null = priced at its tensors)
    "compiled_sdpa_full_scores",                  # pytorch/prism/attention_scratch.py
    "compiled_conv3d_workspace_input_fraction",   # pytorch/prism/op_workspace.py
    "compiled_conv3d_workspace_floor_bytes",      # pytorch/prism/op_workspace.py
    "compiled_op_workspace",                      # pytorch/prism/op_workspace.py
    "compiled_allocator_retention",               # core/runtime/graph/compiled_sequence.py
    "compiled_sdpa_scores_device_fraction",
    "compiled_sdpa_chunks_in_flight",
    "compiled_allocator_memory_fraction",         # core/runtime/torch_allocator.py
    "compiled_allocator_low_watermark_ratio",     # core/runtime/torch_allocator.py (absent = torch's own 1.4)
    "compiled_private_reserve_mb",                # pytorch|triton/prism/solver.py (absent = 0)
    "state_page_granule_bytes",                   # core/state/price.paged_cache_params (absent = refused)
    "async_release",                              # core/state/price.paged_cache_params (absent = refused)
    "alloc_pool_fit_slack_fraction",
    "deferred_drain_cliff_bytes",
    "deferred_drain_floor_bytes",
    "deferred_drain_pressure_reserve_bytes",
    "deferred_drain_freecheck_interval",
)
#: Top-level keys read on the Apple platform (engine and library).
READ_TOP_KEYS = ("device_prefix", "sdpa_smem_safety", "block_sizes", "shader", "precision", "tiling")
#: Provenance keys that the M4 Pro file declares beside its values: the GPU family (Metal Feature Set Tables) and where
#: the conv3d workspace figures come from.
PROVENANCE = {"top": ("gpu_family",), "memory": ("compiled_conv3d_workspace_source",)}

#: OPEN: (file stem, or "chips" for every apple_m* chip file, key) -> what is missing. No document gives the value for the chip and no derivation holds.
OPEN = {
    ("chips", "memory.compiled_private_reserve_mb"):
        "MPS's allocations outside torch's, measured only on the M4 Pro (3 900 MB, VACE); an absolute reserve "
        "that no Apple document gives per chip and that does not scale with a chip's memory",
    ("apple_silicon", "gpu_family"):
        "the family file covers M1 to M4, that is Apple7, Apple8 and Apple9: no single GPU family",
}


def _files():
    return sorted(p for p in APPLE.glob("*.yml") if p.stem != "apple_m4_pro")


def _declared(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def _contract():
    keys = [f"memory.{k}" for k in READ_MEMORY_KEYS] + list(READ_TOP_KEYS)
    keys += list(PROVENANCE["top"]) + [f"memory.{k}" for k in PROVENANCE["memory"]]
    return keys


def _open(stem, key):
    return OPEN.get((stem, key)) or (OPEN.get(("chips", key)) if stem.startswith("apple_m") else None)


def test_the_reference_m4_pro_declares_the_whole_contract():
    cfg = yaml.safe_load((APPLE / "apple_m4_pro.yml").read_text())
    assert [k for k in _contract() if not _declared(cfg, k)] == []


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.stem)
def test_every_apple_family_file_declares_every_key_the_platform_reads(path):
    cfg = yaml.safe_load(path.read_text())
    missing = [k for k in _contract() if not _declared(cfg, k) and not _open(path.stem, k)]
    assert missing == [], f"{path.name} lacks {missing}: add each with its source beside it"


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.stem)
def test_an_open_key_is_still_open(path):
    """When an OPEN key gets its sourced value, it leaves OPEN in the same change."""
    cfg = yaml.safe_load(path.read_text())
    closed = [k for k in _contract() if _open(path.stem, k) and _declared(cfg, k)]
    assert closed == [], f"{path.name} now declares {closed}: remove them from OPEN"
