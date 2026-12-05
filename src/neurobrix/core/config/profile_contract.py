"""The vendor-profile contract: which keys of a device's vendor file (`config/vendors/<vendor>/<name>.yml` merged with the
library's half, `nbxtensor/backend/devices/<vendor>/<name>.yml`) each engine branch READS such that their absence stops
or degrades a run on that device's platform. One table, each row naming the reader that holds it.

A row's `absent` says what the reader does when the key is missing:
  * "refused"     — the reader raises by name (ZERO FALLBACK): the card cannot run that branch;
  * "uncertified" — the reader logs an uncertified profile and runs a degraded path (the Triton dead-tensor queue drains
                    at every op; a compiled conv3d is priced with no workspace).
Either way a card of that platform is not served as it should be, so every vendor file of the platform states the key.
A row with `when` binds only a file whose `when` key is true (a compiled attention that writes its full scores).
A file that declares `memory.triton_refused` (no Triton code for its compute capability) owes no Triton row.

`READ_WITH_A_DEFAULT` lists the keys read with a default that changes nothing on a card that omits them: not owed.

Read by tests/unit/config/test_every_vendor_profile_declares_what_its_branches_read.py, which also holds that every
reader named here still reads its key."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

#: vendor directory -> the platform its devices run on
PLATFORM_OF_VENDOR = {"nvidia": "cuda", "amd": "rocm", "intel": "xpu", "apple": "mps", "cpu": "cpu"}
ACCELERATORS = frozenset({"cuda", "rocm", "xpu", "mps"})
EVERY_PLATFORM = ACCELERATORS | {"cpu"}


@dataclass(frozen=True)
class ProfileRead:
    """One key a branch reads from a vendor file, on the platforms it binds."""
    key: str                       # dotted path in the merged vendor file
    branch: str                    # "compiled", "triton" or "both"
    platforms: frozenset
    reader: str                    # "<package path>[:<function>]" of the reader (the module when the key is its constant)
    absent: str                    # "refused" or "uncertified"
    when: Optional[str] = None     # bound only where this dotted key is true


_PYTORCH_ACCEL = dict(branch="compiled", platforms=ACCELERATORS)
_TRITON_ACCEL = dict(branch="triton", platforms=ACCELERATORS)

REQUIRED: Tuple[ProfileRead, ...] = (
    # both branches, every platform (the host CPU included): the paged KV cache
    ProfileRead("memory.state_page_granule_bytes", "both", EVERY_PLATFORM,
                "neurobrix/core/state/price.py:paged_cache_params", "refused"),
    ProfileRead("memory.async_release", "both", EVERY_PLATFORM,
                "neurobrix/core/state/price.py:paged_cache_params", "refused"),
    # the compiled branch on an accelerator
    ProfileRead("memory.compiled_op_workspace", reader="neurobrix/pytorch/prism/op_workspace.py:op_workspace_fractions",
                absent="refused", **_PYTORCH_ACCEL),
    ProfileRead("memory.compiled_conv3d_workspace_input_fraction",
                reader="neurobrix/pytorch/prism/op_workspace.py:conv3d_workspace_bytes", absent="uncertified",
                **_PYTORCH_ACCEL),
    ProfileRead("memory.compiled_conv3d_workspace_floor_bytes",
                reader="neurobrix/pytorch/prism/op_workspace.py:conv3d_workspace_bytes", absent="uncertified",
                **_PYTORCH_ACCEL),
    ProfileRead("memory.compiled_sdpa_full_scores", reader="neurobrix/pytorch/prism/attention_scratch.py:writes_full_scores",
                absent="refused", **_PYTORCH_ACCEL),
    ProfileRead("memory.compiled_sdpa_scores_device_fraction", reader="neurobrix/pytorch/prism/attention_scratch.py:scores_budget",
                absent="refused", when="memory.compiled_sdpa_full_scores", **_PYTORCH_ACCEL),
    ProfileRead("memory.compiled_sdpa_chunks_in_flight", reader="neurobrix/pytorch/prism/attention_scratch.py:chunks_in_flight",
                absent="refused", when="memory.compiled_sdpa_full_scores", **_PYTORCH_ACCEL),
    ProfileRead("memory.compiled_allocator_retention",
                reader="neurobrix/core/runtime/graph/compiled_sequence.py:__init__", absent="refused", **_PYTORCH_ACCEL),
    ProfileRead("precision.supports_fp64", reader="neurobrix/core/dtype/config.py:device_supports_fp64",
                absent="refused", **_PYTORCH_ACCEL),
    ProfileRead("precision.kernels_carry_fp64.compiled", reader="neurobrix/core/dtype/config.py:device_supports_fp64",
                absent="refused", **_PYTORCH_ACCEL),
    ProfileRead("precision.stores_fp64.compiled", reader="neurobrix/core/dtype/config.py:device_supports_fp64",
                absent="refused", **_PYTORCH_ACCEL),
    # the Triton branch on an accelerator: the engine's readers
    ProfileRead("memory.deferred_drain_cliff_bytes", reader="neurobrix/triton/prism/memory_budget.py:deferred_drain_policy_of",
                absent="uncertified", **_TRITON_ACCEL),
    ProfileRead("memory.deferred_drain_floor_bytes", reader="neurobrix/triton/prism/memory_budget.py:deferred_drain_policy_of",
                absent="uncertified", **_TRITON_ACCEL),
    ProfileRead("precision.kernels_carry_fp64.triton", reader="neurobrix/triton/dtype.py:triton_stores_fp64",
                absent="refused", **_TRITON_ACCEL),
    ProfileRead("precision.stores_fp64.triton", reader="neurobrix/triton/dtype.py:triton_stores_fp64",
                absent="refused", **_TRITON_ACCEL),
    # the Triton branch on an accelerator: the library's readers (its half of the device file)
    ProfileRead("precision.attention_operands", reader="nbxtensor/dtype/operands.py:attention_operand_alignment",
                absent="refused", **_TRITON_ACCEL),
    ProfileRead("autotune.buckets.default", reader="nbxtensor/ops/autotune_bucket.py:ladder_for",
                absent="refused", **_TRITON_ACCEL),
    ProfileRead("autotune.compile_bound_s", reader="nbxtensor/backend/compile_bound.py:bound_s",
                absent="refused", **_TRITON_ACCEL),
    ProfileRead("autotune_screen_rtol", reader="nbxtensor/backend/launcher.py:_screen_rtol",
                absent="refused", **_TRITON_ACCEL),
    ProfileRead("autotune_screen_max_bytes", reader="nbxtensor/backend/launcher.py:_screen_configs",
                absent="refused", **_TRITON_ACCEL),
    ProfileRead("conv.weight_layout", reader="nbxtensor/ops/launch_keys.py:conv_weight_layout",
                absent="refused", **_TRITON_ACCEL),
)

#: (key, reader, what its absence reads) — read with a default that leaves the run as it is: owed by no file.
READ_WITH_A_DEFAULT: Tuple[Tuple[str, str, str], ...] = (
    ("memory.deferred_drain_pressure_reserve_bytes", "neurobrix/triton/prism/memory_budget.py:deferred_drain_policy_of",
     "0: the queue drains at its cliff only"),
    ("memory.deferred_drain_freecheck_interval", "neurobrix/triton/prism/memory_budget.py:deferred_drain_policy_of",
     "8 ops between two free-memory probes"),
    ("memory.alloc_pool_fit_slack_fraction", "nbxtensor/memory/pool.py:fit_slack", "0.0: exact-size pool hits"),
    ("memory.alloc_pool_parked_cap_fraction", "nbxtensor/memory/pool.py:parked_cap_bytes", "0: unbounded"),
    ("memory.triton_arena_activation_factor", "neurobrix/core/config/loader.py:declared_arena_factor",
     "the vendor's family figure (vendors/family_facts.yml)"),
    ("memory.compiled_allocator_settings", "neurobrix/core/runtime/torch_allocator.py", "torch's own"),
    ("memory.compiled_allocator_memory_fraction", "neurobrix/core/runtime/torch_allocator.py",
     "torch's own"),
    ("memory.compiled_private_reserve_mb", "neurobrix/pytorch/prism/solver.py:_prepare_devices", "0"),
    ("memory.compiled_stream_driver_over_price", "neurobrix/pytorch/prism/solver.py:_stream_driver_limit",
     "a stream chunk priced at its tensors"),
    ("tiling.extent_lattice", "neurobrix/pytorch/prism/structure.py:tile_extent_lattice", "0: the extent as computed"),
    ("pipelining.max_num_stages", "nbxtensor/ops/_configs.py:_safe_num_stages", "the Triton target's own cap"),
    ("memory.max_shared_memory_per_block", "nbxtensor/ops/_configs.py:_profiles_for", "no tile filtering"),
    ("device_prefix", "neurobrix/core/config/loader.py:get_device_prefix", "cuda"),
)


def _value(profile: Dict[str, Any], dotted: str) -> Tuple[bool, Any]:
    """(whether the dotted key is present, its value) in a nested mapping."""
    node: Any = profile
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def owed(vendor: str, profile: Dict[str, Any]) -> List[ProfileRead]:
    """The rows a vendor file of `vendor` owes, given its own content (its Triton refusal, its `when` keys)."""
    platform = PLATFORM_OF_VENDOR[vendor]
    triton_refused = bool((profile.get("memory") or {}).get("triton_refused"))
    rows = []
    for row in REQUIRED:
        if platform not in row.platforms or (row.branch == "triton" and triton_refused):
            continue
        if row.when is not None and not _value(profile, row.when)[1]:
            continue
        rows.append(row)
    return rows


def missing(vendor: str, profile: Dict[str, Any]) -> List[ProfileRead]:
    """The rows a vendor file owes and does not state."""
    return [row for row in owed(vendor, profile) if not _value(profile, row.key)[0]]
