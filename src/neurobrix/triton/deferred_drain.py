"""When the Triton sequence's hot loops release the tensors they evicted: the thresholds of the deferred drain, and what a
refused allocation says of the queue they bound."""

import os
from typing import Optional

from neurobrix.triton.prism.memory_budget import DEFERRED_DRAIN_COUNT, deferred_drain_policy


# ----------------------------------------------------------------------------
# Route A (April 2026)
# ----------------------------------------------------------------------------
# The hot loops keep every tensor evicted from an arena slot (output overwrite + kill_slot) in nbxtensor's
# `DeferredFrees` (memory/deferred_frees.py), released in batches after the devices that may still read them
# synchronise. Released once per run, the batch grew to ~950 tensors x ~40 MB = 30 GB on PixArt-Sigma (5600 ops a
# forward, CFG batch 2) and ran a V100 32 GB out of memory: it is released at a bytes cliff. Its thresholds are this
# engine's policy, below.
#
# Pressure-sensitive policy (audit #2 F1, P-TRITON-LIVE-SET): a flat 2 GB cap
# let the deferred queue carry up to ~2 GB of dead tensors above the compiled
# free-at-last-use watermark. But draining is not free - with the caching
# pool off (default) every drain is a cudaFree→cudaMalloc cycle, so draining
# eagerly on a model that HAS headroom is pure churn (a fixed 650 MiB cap was
# measured to regress CogVideoX-2b VAE decode ~49% with ~21 GB free - no
# benefit). So `triton.prism.memory_budget.deferred_drain_policy()` returns
# (cliff, floor, pressure_reserve, freecheck_interval): the queue always
# drains at `cliff` (2 GB, throughput ceiling - unchanged when there is
# headroom, hence NO runtime regression), and drains EARLY (at `floor`) only
# when a throttled driver-free probe shows the device is within
# `pressure_reserve` of capacity - i.e. only when a lower watermark is needed
# to avoid OOM, where a slower run that fits beats an OOM. Unconfigured arch
# → cliff-only (prior behavior preserved).
#
# Tuning via env vars (lookup once, not in the hot loop):
#   NBX_DEFERRED_DRAIN_BYTES   pins the cliff AND disables the pressure branch
#      (floor := cliff) - reproduces a fixed cap exactly (debug / A-B).
#   NBX_DEFERRED_DRAIN_RESERVE  pins the pressure reserve (force/relax the
#      early-drain pressure gate for demonstration).
#   NBX_DEFERRED_DRAIN_COUNT  default 512
#      Safety net against pathologies where many small tensors accumulate
#      without ever crossing the bytes threshold (hypothetical: many-heads
#      SDPA with strided workspace). OR-ed with the bytes threshold -
#      the first trigger drains.
#   NBX_DEFERRED_DRAIN_DIAG   default "0"
#      Set to "1" to print drain events (count, bytes, trigger reason).
#
# Known limit (April 2026): Route A plafonne le peak concurrency
# INTRA-run. PixArt-Sigma/Alpha triton crash further along with an
# independent arena-state bug between runs (cross-run slot corruption
# - a tensor retained by `_base` chain across the first run's final
# drain has a dangling data_ptr on run 3). Tracked in the project's
# follow-up notes (not published).
# ----------------------------------------------------------------------------

def _parse_env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if not v:
        return default
    try:
        return int(v)
    except ValueError:
        return default


# The pressure-branch floor a NBX_DEFERRED_DRAIN_RESERVE override re-enables the branch at (a debug / A-B knob; the
# run's own floor is the vendor file's, `triton.prism.memory_budget.deferred_drain_policy`).
_DEFERRED_DRAIN_FLOOR_DEFAULT = 268_435_456     # 256 MiB


def resolve_drain_policy(planned_cliff: Optional[int] = None):
    """Resolve the per-run deferred-drain policy once, applying env overrides.

    Returns `(cliff, floor, reserve, interval, count_limit)`. The config-driven
    base comes from `triton.prism.memory_budget.deferred_drain_policy()`; the cliff is then the
    PLAN's (`planned_cliff`, `ComponentAllocation.deferred_drain_cliff_bytes`)
    when Prism set one - Prism budgeted this device against that figure, never
    against the profile's, and the pressure floor never exceeds it. Two env
    overrides layer
    on top for reproducibility/demonstration (looked up once per run, never in
    the hot loop):
      - NBX_DEFERRED_DRAIN_BYTES pins `cliff` AND disables the pressure branch
        (`floor := cliff`, `reserve := 0`) → reproduces a fixed cap exactly.
      - NBX_DEFERRED_DRAIN_RESERVE pins `reserve`; if the pressure branch was
        disabled it is re-enabled at the default floor.
    Shared by both hot loops so the policy is identical single- and multi-device
    (R30 by construction). No torch, no compute (R33).
    """
    cliff, floor, reserve, interval = deferred_drain_policy()
    if planned_cliff is not None:
        cliff = int(planned_cliff)
        floor = min(floor, cliff)
    _env_cap = _parse_env_int("NBX_DEFERRED_DRAIN_BYTES", 0)
    if _env_cap > 0:
        cliff = _env_cap
        floor = _env_cap        # disable the pressure branch
        reserve = 0
    _env_res = _parse_env_int("NBX_DEFERRED_DRAIN_RESERVE", -1)
    if _env_res >= 0:
        reserve = _env_res
        if floor >= cliff:      # pressure branch was disabled - re-enable it
            floor = min(_DEFERRED_DRAIN_FLOOR_DEFAULT, cliff)
    count_limit = _parse_env_int(
        "NBX_DEFERRED_DRAIN_COUNT", DEFERRED_DRAIN_COUNT)
    return cliff, floor, reserve, interval, count_limit


def deferred_drain_context(exc, deferred_bytes: int, drain_cliff: int,
                           planned: bool = False) -> str:
    """For a refused device allocation only: what the deferred dead-tensor queue held when the op
    asked, against the cliff this run drained at - the PLAN's (`planned`: Prism's
    `ComponentAllocation.deferred_drain_cliff_bytes`, the room it left beside what it holds whole
    on the device) or the profile's (`memory.deferred_drain_cliff_bytes`, which
    `PrismSolver._deferred_drain_mb` subtracts from every card's usable part). The allocator no
    longer drains the queue and retries (2026-10-11): an OOM is raised, and this line says whether
    the queue stayed inside its price - then the plan under-priced the op's live set - or not.
    Any other failure passes through with nothing appended."""
    from nbxtensor.errors import OutOfDeviceMemory
    if not isinstance(exc, OutOfDeviceMemory):
        return ""
    mb = 1024 * 1024
    asked = getattr(exc, "requested", None)
    within = deferred_bytes <= drain_cliff
    whose = "the plan's drain cliff" if planned else "the profile's drain cliff"
    return (f" | the op asked {asked / mb:,.0f} MB" if asked else " | the op's request")\
        + (f" with the deferred-free queue holding {deferred_bytes / mb:,.0f} MB of the "
           f"{drain_cliff / mb:,.0f} MB priced for it ({whose}): "
           + ("the queue stayed inside its price, so the plan under-priced this op's live set"
              if within else "the queue overran its price"))
