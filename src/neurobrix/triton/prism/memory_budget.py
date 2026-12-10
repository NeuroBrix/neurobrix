"""The memory budget — one law for every device kind, every machine.

Hocine Benkelaya's memory doctrine (the owner, 2026-09-21), as it stands for a Mac, this rack, Windows, a
CPU-only host, all of them:

* On a SHARED device — unified memory, a GPU driving a display, or a card part of whose memory
  another process holds — the budget is the FREE reading rounded DOWN onto the commercial
  memory ladder, never a value off the ladder.
* On a DEDICATED compute card that nothing else uses, the card is used whole, less only the
  runtime's own context.
* On a dedicated card partly held by someone else, the remainder is rounded down onto the ladder
  (the second rule again: a card someone else holds is shared).
* The same law governs host RAM, which is always shared with the operating system.

The ladder is DATA (`PRISM_DEFAULTS["memory_ladder_gb"]`, 4 GB to 512 GB), never a literal
here. The dedicated-or-shared decision is read from the DEVICE — its display activity, the
memory other processes hold, whether its memory is unified — never from a brand or a model
name. A reading that cannot be taken is answered as SHARED: rounding the free figure down is
the safe side, and the plan says which side it took.

What this replaces (measured on main before this brick): a literal ladder that stopped at
128 GB; a rung function that passed any reading under 4 GB through untouched; a capacity door
that took the minimum of (capacity − max(3072 MB, 12 %)) and the rung of the free reading, so an
idle V100-16GB reading ~15.7 GB free was budgeted at 12 GB and an idle V100-32GB at 24 GB — a
quarter of each card never used, the margin stacked on a rounding that already was the
headroom; and host RAM budgeted as 0.7 × the installed figure, never through the ladder.

The tile a plan cuts is derived from the RUNG (Hocine Benkelaya's tiling standard): on a dedicated card
the card's own nominal rung, on a shared device the rung of the free reading — so the tile is a
pure function of (component, rung), the input size creates no extra shapes, and a census can
enumerate every rung up to a card's capacity.

Doors: `NBX_PRISM_BUDGET_MB=<mb>` makes every device's budget and tile rung that value (the
census enumerating rungs; a measurement), said in clear.
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from neurobrix.core.config.system import PRISM_DEFAULTS
from nbxtensor import memory as _nbx_memory


@dataclass(frozen=True)
class DeviceReading:
    """What the machine says about one memory pool, read once, at the plan's entry."""
    kind: str                       # "device" or "host"
    capacity_mb: float              # the pool's whole size (a card's total, a host's installed RAM)
    free_mb: float                  # the free reading at this moment
    unified: bool = False           # the pool is shared with the host (Apple, an APU)
    display_active: bool = False    # the device drives a display
    held_by_others_mb: float = 0.0  # memory other processes hold on this device
    own_context_mb: float = 0.0     # the runtime's own context on the device (a dedicated card's only deduction)
    measured: bool = True           # False when the sharing facts could not be read: treated as shared
    source: str = ""                # where the reading came from, for the plan's own words


def memory_ladder_mb() -> List[int]:
    """The commercial ladder in MB, ascending, from configuration — never a literal here."""
    rungs = PRISM_DEFAULTS.get("memory_ladder_gb")
    if not rungs:
        raise RuntimeError("ZERO HARDCODE: PRISM_DEFAULTS['memory_ladder_gb'] declares no memory ladder")
    out = sorted({int(g) * 1024 for g in rungs})
    if out[0] <= 0:
        raise RuntimeError("the memory ladder's lowest rung must be positive")
    return out


def rung_down_mb(mb: float) -> int:
    """The largest rung ≤ `mb`; 0 when the reading is under the lowest rung (nothing to size
    against there — the caller refuses or streams in its own words). Never a value off the
    ladder: a reading under 4 GB used to pass through untouched, exactly where standard rungs
    matter most."""
    rung = 0
    for r in memory_ladder_mb():
        if r <= mb:
            rung = r
    return rung


def door_mb() -> Optional[int]:
    """The rung imposed on this process in MB (`NBX_PRISM_BUDGET_MB`), None without one."""
    v = os.environ.get("NBX_PRISM_BUDGET_MB")
    return int(v) if v else None


def apply_imposed_rung() -> None:
    """The rung imposed on this process (`NBX_PRISM_BUDGET_MB`: the census, the rung proofs, the gate's class cells)
    applied to the Triton allocator through the library's public limit (`nbxtensor.memory.set_limit`), so the
    allocator holds to the card the plan was sized for; no rung, the limit lifted. Applied when the engine starts
    (`neurobrix._nbxtensor_host.install`); a caller that changes the variable later applies it again."""
    from nbxtensor.memory import set_limit
    door = door_mb()
    set_limit(None if door is None else int(door) << 20)


def sized_by_the_moment(r: DeviceReading) -> bool:
    """The pools whose budget is still the FREE reading rounded onto the ladder: host RAM (no profile states what a
    plan may hold of it) and a device whose facts could not be read at all. Every device pool with a declared capacity
    — dedicated, unified, a display on it, another process on it — is budgeted by that fact (the owner, 2026-10-25
    15:16: a plan must be reproducible from one run to the next; the moment's free reading is the DOOR at execution,
    `execution_door`, never the budget). Until then a unified pool's budget was its free memory rounded down, and
    Janus-Pro-7B on Apple silicon moved from a resident plan to layer_streaming (six times slower) for 0.3 GB less free
    at a rung edge (2026-10-25 14:56)."""
    return r.kind == "host" or not r.measured


def budget_mb(r: DeviceReading) -> int:
    """What a plan may be budgeted against on this pool: the pool's declared capacity less the runtime's own context
    (a fact of the profile and of this process), or — host RAM and an unreadable device — the free reading rounded
    down onto the ladder."""
    door = door_mb()
    if door is not None:
        return door
    if sized_by_the_moment(r):
        return rung_down_mb(r.free_mb)
    return int(max(0.0, r.capacity_mb - r.own_context_mb))


def tile_rung_mb(r: DeviceReading) -> int:
    """The rung a tiled component sizes its tile from: a device pool's own nominal rung (its declared capacity),
    a host's or an unreadable device's free rung."""
    door = door_mb()
    if door is not None:
        return door
    if sized_by_the_moment(r):
        return rung_down_mb(r.free_mb)
    return rung_down_mb(r.capacity_mb)


def execution_door(r: DeviceReading, planned_mb: float) -> Optional[str]:
    """The door the moment's reading keeps: a plan sized by the pool's facts that does not fit what is FREE now is
    refused by name — what holds the memory is said — never traded for a slower plan. None when the reading is no
    live one (a census shadow, an unreadable device) or the plan fits."""
    if door_mb() is not None or r.kind != "device" or not r.measured or planned_mb <= r.free_mb:
        return None
    holder = (f"{r.held_by_others_mb:.0f} MB held by other processes" if r.held_by_others_mb > 0
              else "a display on it" if r.display_active
              else "the pool is shared with the host" if r.unified
              else "the device's free memory is below its declared capacity")
    return (f"ZERO FALLBACK: the plan places {planned_mb:.0f} MB on this pool and {r.free_mb:.0f} MB are free now "
            f"({holder}); the plan is sized by the pool's declared {r.capacity_mb:.0f} MB and is not traded for a "
            f"slower one — free the memory or plan under a smaller profile" + (f" [{r.source}]" if r.source else ""))


def describe(r: DeviceReading) -> str:
    door = door_mb()
    if door is not None:
        return f"budget {door} MB by the NBX_PRISM_BUDGET_MB door"
    if sized_by_the_moment(r):
        why = "host RAM" if r.kind == "host" else "sharing could not be read"
        return (f"sized by the moment ({why}): free {r.free_mb:.0f} MB rounds down to the {rung_down_mb(r.free_mb)} MB rung"
                + (f" [{r.source}]" if r.source else ""))
    kind = ("unified pool" if r.unified else "a display on it" if r.display_active
            else f"{r.held_by_others_mb:.0f} MB held by other processes" if r.held_by_others_mb > 0 else "dedicated")
    return (f"{kind}: the pool's declared {r.capacity_mb:.0f} MB less its own context {r.own_context_mb:.0f} MB "
            f"= {budget_mb(r)} MB; tile rung {tile_rung_mb(r)} MB; free now {r.free_mb:.0f} MB (the door)"
            + (f" [{r.source}]" if r.source else ""))


# ----------------------------------------------------------------------------- readings
def _reading_from_facts(index: int, facts: Optional[Mapping[str, Any]]) -> DeviceReading:
    if facts is not None and facts.get("total_mb") and facts.get("free_mb") is not None:
        return DeviceReading(kind="device", capacity_mb=float(facts["total_mb"]), free_mb=float(facts["free_mb"]),
                             display_active=bool(facts.get("display_active")),
                             held_by_others_mb=float(facts.get("held_by_others_mb") or 0.0),
                             own_context_mb=float(facts.get("own_context_mb") or 0.0),
                             measured=True, source=str(facts.get("source") or ""))
    return _read_through_the_runtime(index, facts)


def read_device_sharing(index: int, sharing_snapshot: Optional[Mapping[int, Any]] = None) -> DeviceReading:
    """The sharing facts of one card, read from the driver's own tool through the vendor's
    seam (`neurobrix.triton.prism.autodetect.device_sharing`): its capacity and free memory, display activity, memory
    other processes hold, the runtime's own context. The tool answers WITHOUT a context on the card: reading a card
    through the runtime (`DeviceAllocator.free_memory_mb`) creates this process's context there, and a plan that then
    never names the card kept it — 306 MiB on the second card of a two-card profile for a model planned on the first
    (2026-11-10). The runtime is asked only when no seam answers; the card is then read as shared
    (`measured=False`) — the plan rounds the free figure down, the safe side."""
    if sharing_snapshot is not None:
        entry = sharing_snapshot.get(index)
        if isinstance(entry, DeviceReading):
            return entry
        return _reading_from_facts(index, entry)
    from neurobrix.triton.prism import autodetect
    return _reading_from_facts(index, autodetect.device_sharing(index))


_SHARING_SNAPSHOT_TTL_S = 2.0
_SHARING_SNAPSHOT_CACHE: Dict[Tuple[int, Optional[str]], Tuple[float, Optional[Dict[int, Dict[str, Any]]]]] = {}


def clear_device_sharing_cache() -> None:
    """Drop cached batched `nvidia-smi` sharing snapshots."""
    _SHARING_SNAPSHOT_CACHE.clear()


def _query_nvidia_gpu_rows() -> Optional[Dict[int, Dict[str, Any]]]:
    """Run `nvidia-smi --query-gpu=...` and parse per-board memory/display rows."""
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,display_active,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    if q.returncode != 0:
        return None
    rows: Dict[int, Dict[str, Any]] = {}
    for line in q.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 5 and parts[0].isdigit():
            rows[int(parts[0])] = {
                "uuid": parts[1],
                "display": parts[2].lower() == "enabled",
                "used_mb": float(parts[3]),
                "total_mb": float(parts[4]),
            }
    return rows


def _visible_nvidia_boards(rows: Dict[int, Dict[str, Any]]) -> List[Tuple[int, int]]:
    """Map visible process-local GPU indices to physical `nvidia-smi` board indices."""
    from neurobrix.core.runtime.device_visibility import mask_entries, visible_devices
    from neurobrix.core.runtime.nvidia_nvml import nvidia_identifiers

    entries = mask_entries()
    if entries is None:
        return [(b, b) for b in rows]
    idents = {b: (row["uuid"],) for b, row in rows.items()}
    if any(e.startswith("MIG-") for e in entries):
        migs = nvidia_identifiers()
        idents = {b: ids + migs.get(b, ())[1:] for b, ids in idents.items()}
    boards = visible_devices(entries, idents)
    return [(idx, b) for idx, b in enumerate(boards) if b in rows]


def _query_nvidia_compute_apps() -> Dict[str, Tuple[float, float]]:
    """Query `nvidia-smi --query-compute-apps=...` and aggregate `(own_mb, others_mb)` per GPU UUID."""
    apps_by_uuid: Dict[str, Tuple[float, float]] = {}
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    if apps.returncode != 0:
        return apps_by_uuid
    me = os.getpid()
    for line in apps.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        mb = float(parts[2]) if parts[2].replace(".", "", 1).isdigit() else 0.0
        own_cur, others_cur = apps_by_uuid.get(parts[0], (0.0, 0.0))
        if int(parts[1]) == me:
            apps_by_uuid[parts[0]] = (own_cur + mb, others_cur)
        else:
            apps_by_uuid[parts[0]] = (own_cur, others_cur + mb)
    return apps_by_uuid


def _query_all_device_sharing() -> Optional[Dict[int, Dict[str, Any]]]:
    """Query sharing facts for all visible NVIDIA boards in one batched `nvidia-smi` pass."""
    try:
        rows = _query_nvidia_gpu_rows()
        if rows is None:
            return None
        if not rows:
            return {}
        visible_boards = _visible_nvidia_boards(rows)
        apps_by_uuid = _query_nvidia_compute_apps()
        snapshot: Dict[int, Dict[str, Any]] = {}
        for idx, board in visible_boards:
            r = rows[board]
            own, others = apps_by_uuid.get(r["uuid"], (0.0, 0.0))
            snapshot[idx] = {
                "display_active": r["display"],
                "held_by_others_mb": others,
                "own_context_mb": own,
                "total_mb": r["total_mb"],
                "free_mb": r["total_mb"] - r["used_mb"],
                "source": "nvidia-smi",
            }
        return snapshot
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def read_all_device_sharing_facts(num_gpus: Optional[int] = None, *, refresh: bool = False) -> Optional[Dict[int, Dict[str, Any]]]:
    """Batched raw sharing facts for all visible GPUs (cached briefly per process + `CUDA_VISIBLE_DEVICES`)."""
    key = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    now = time.monotonic()
    if not refresh:
        cached = _SHARING_SNAPSHOT_CACHE.get(key)
        if cached is not None and (now - cached[0]) < _SHARING_SNAPSHOT_TTL_S:
            snap = cached[1]
            if snap is None:
                return None
            return {k: v for k, v in snap.items() if 0 <= k < num_gpus} if num_gpus is not None else dict(snap)
    snap = _query_all_device_sharing()
    _SHARING_SNAPSHOT_CACHE[key] = (now, snap)
    if snap is None:
        return None
    return {k: v for k, v in snap.items() if 0 <= k < num_gpus} if num_gpus is not None else dict(snap)


def read_all_device_sharing(num_gpus: Optional[int] = None, *,
                            sharing_snapshot: Optional[Mapping[int, Any]] = None) -> Dict[int, DeviceReading]:
    """Batched sharing readings for all visible GPUs from one `nvidia-smi` snapshot."""
    if sharing_snapshot is not None:
        return {
            idx: (val if isinstance(val, DeviceReading) else _reading_from_facts(idx, val))
            for idx, val in sharing_snapshot.items()
            if num_gpus is None or 0 <= idx < num_gpus
        }
    snap = read_all_device_sharing_facts(num_gpus=num_gpus)
    if snap is None:
        return {} if num_gpus is None else {i: _read_through_the_runtime(i, None) for i in range(num_gpus)}
    return {idx: _reading_from_facts(idx, facts) for idx, facts in snap.items()}


def _read_through_the_runtime(index: int, facts) -> DeviceReading:
    """The card's capacity and free memory as the runtime answers (it selects the card: a context), beside whatever
    sharing facts the seam gave."""
    free = _nbx_memory.free_memory_mb(index)                       # a refused read rises: never a card of 0 MB (qa)
    total = _nbx_memory.device_total_bytes(index) / (1024 * 1024)
    if facts is None:
        return DeviceReading(kind="device", capacity_mb=float(total), free_mb=float(free),
                             measured=False, source="no sharing reading for this device")
    return DeviceReading(kind="device", capacity_mb=float(total), free_mb=float(free),
                         display_active=bool(facts.get("display_active")),
                         held_by_others_mb=float(facts.get("held_by_others_mb") or 0.0),
                         own_context_mb=float(facts.get("own_context_mb") or 0.0),
                         measured=True, source=str(facts.get("source") or ""))


def host_reading() -> DeviceReading:
    from nbxtensor.memory import host_memory_state as memory_state
    st = memory_state()
    return DeviceReading(kind="host", capacity_mb=float(getattr(st, "total_mb", 0) or 0),
                         free_mb=float(getattr(st, "available_mb", 0) or 0),
                         measured=bool(getattr(st, "measured", False)), source=str(getattr(st, "source", "")))


def host_budget_known(profile, budget: Callable[[object], float]) -> Optional[float]:
    """The host budget `budget(profile)` (the solver's, `PrismSolver._host_budget_mb`) where something gives it — a host
    reading, the installed figure, the budget door, a unified pool — a zero included (a reading under the lowest rung);
    None where nothing does: the capacity refusal then says it is not measured, never a zero it did not read."""
    installed = float(getattr(getattr(profile, "cpu", None), "ram_mb", 0) or 0)
    unified = any(getattr(d, "has_unified_memory", False) for d in (getattr(profile, "devices", None) or []))
    if installed <= 0 and not unified and door_mb() is None and not host_reading().measured:
        return None
    return budget(profile)


def host_budget_mb() -> int:
    """Host RAM through the same law: the free reading rounded down onto the ladder."""
    return budget_mb(host_reading())


# ----------------------------------------------------------------------------- the deferred drain
#: The env door that pins the drain cliff (`triton/sequence.py::_resolve_drain_policy`), read here
#: by the same name so the plan prices the cliff the run will hold.
DEFERRED_DRAIN_DOOR = "NBX_DEFERRED_DRAIN_BYTES"
#: The tensors the queue holds at most before it drains whatever its bytes (many small tensors that never reach the
#: cliff): the hot loops' default (`NBX_DEFERRED_DRAIN_COUNT` overrides it) and the plan's price of the queue.
DEFERRED_DRAIN_COUNT = 512


def refused_card(memory: dict) -> None:
    """A card the Triton branch has no code for (below sm_70: Maxwell, Pascal — the project lead, 2026-11-24): its vendor
    file's `memory.triton_refused` says so and names the remedy; raised by name before any drain figure is read."""
    if (memory or {}).get("triton_refused"):
        raise KeyError(str(memory["triton_refused"]))


_log = logging.getLogger(__name__)
_UNCERTIFIED_DRAIN_LOGGED: set = set()


def _log_uncertified_drain_once(profile_label: str, key: str) -> None:
    token = (profile_label or "unknown", key)
    if token in _UNCERTIFIED_DRAIN_LOGGED:
        return
    _UNCERTIFIED_DRAIN_LOGGED.add(token)
    who = f" ({profile_label})" if profile_label else ""
    _log.warning(
        "Uncertified hardware profile%s: memory.%s is absent; running on the uncertified Triton "
        "path with no deferred-drain cliff assumed (0 bytes retained, immediate drain; slower until measured).",
        who, key,
    )


def deferred_drain_policy_of(memory: dict, *, profile_label: str = "") -> tuple:
    """The Triton engine's deferred-free drain policy from ONE vendor profile's `memory:` section,
    as `(cliff_bytes, floor_bytes, pressure_reserve_bytes, freecheck_interval)` — the pure reading
    shared by the runtime (`deferred_drain_policy` below, which the hot loops drain by) and the
    plan (`PrismSolver._deferred_drain_mb`, which prices it). One function, so the two can never
    read two figures.

    The hot loops retire every dead or overwritten tensor onto a queue and free it only after a
    device sync, when the queue reaches `cliff` bytes (or, with the pressure branch armed and the
    allocator pool off, earlier). Between two drains the queue's bytes are dead to the program and
    alive to the card. When an uncertified profile omits `deferred_drain_cliff_bytes` (or sets it
    to null), no figure is guessed and the card is not refused: `(0, 0, 0, 1 << 30)` is returned
    (immediate drain, 0 bytes retained) and logged once per profile/key."""
    refused_card(memory)
    mem = memory or {}
    cliff_raw = mem.get("deferred_drain_cliff_bytes")
    if cliff_raw is None:
        _log_uncertified_drain_once(profile_label, "deferred_drain_cliff_bytes")
        return (0, 0, 0, 1 << 30)
    cliff = int(cliff_raw)
    reserve = int(mem.get("deferred_drain_pressure_reserve_bytes") or 0)
    if reserve <= 0:
        return (cliff, cliff, 0, 1 << 30)
    floor_raw = mem.get("deferred_drain_floor_bytes")
    if floor_raw is None:
        _log_uncertified_drain_once(profile_label, "deferred_drain_floor_bytes")
        return (cliff, cliff, 0, 1 << 30)
    floor = min(int(floor_raw), cliff)
    interval = max(1, int(mem.get("deferred_drain_freecheck_interval") or 8))
    return (cliff, floor, reserve, interval)


def deferred_drain_policy() -> tuple:
    """The deferred-drain policy of the run in force: `deferred_drain_policy_of` the vendor file of the first device of
    the hardware profile the run declared (`triton.dtype.declare_hardware_profile`). The Triton hot loops read it
    (`triton.sequence._resolve_drain_policy`); the queue is the engine's, so the reading is too (nbxtensor holds no
    drain policy). No profile declared, or a device with no vendor file: refused by name — the library's reader this
    replaces returned a 2 GB cliff in silence on either (and on any exception)."""
    from nbxtensor.dtype import compute as _compute_policy
    from neurobrix.core.config.loader import get_vendor_config
    prof = _compute_policy().hardware_profile
    devices = getattr(prof, "devices", None) if prof is not None else None
    if not devices:
        raise RuntimeError("ZERO FALLBACK: the Triton hot loop sizes its dead-tensor queue from the hardware profile's "
                           "vendor file, and no profile with a device was declared for this run "
                           "(triton.dtype.declare_hardware_profile)")
    brand = getattr(devices[0].brand, "value", devices[0].brand)
    arch = devices[0].architecture
    return deferred_drain_policy_of(
        get_vendor_config(brand, arch).get("memory", {}),
        profile_label=f"{brand}/{arch}",
    )


def deferred_drain_retained_bytes(memory: dict, *, profile_label: str = "") -> int:
    """The most dead bytes a Triton hot loop's queue holds at any allocation: its CLIFF.

    Why the cliff bounds it exactly: the loop appends an op's evicted tensors AFTER the op ran and
    tests the cliff right there, so every allocation an op makes sees a queue below the cliff. The
    pressure branch only drains earlier, and under the allocator pool (the default) it is off — so
    the cliff, not the floor, is what a card must hold room for. The door pins it as it pins the
    run's cliff."""
    door = _drain_door_bytes()
    return door if door > 0 else deferred_drain_policy_of(memory, profile_label=profile_label)[0]


def _drain_door_bytes() -> int:
    """The door's pinned cliff in bytes, 0 when the door is shut (unset, empty, unparsable, <= 0)."""
    door = os.environ.get(DEFERRED_DRAIN_DOOR)
    if not door:
        return 0
    try:
        return max(0, int(door))
    except ValueError:
        return 0


def deferred_drain_floor_of(memory: dict, *, profile_label: str = "") -> int:
    """The SMALLEST queue a plan may leave the Triton hot loop: the profile's
    `deferred_drain_floor_bytes`, clamped to the cliff.

    Source: the same key the runtime's pressure branch drains early at (`deferred_drain_policy_of`)
    — the profile's statement of the queue size below which draining costs more than it frees
    (each drain is a device sync, then a free per dead tensor). On an uncertified profile that
    omits `deferred_drain_cliff_bytes` or `deferred_drain_floor_bytes`, no figure is guessed and
    the card is not refused: 0 is returned and logged once per profile/key."""
    refused_card(memory)
    mem = memory or {}
    if mem.get("deferred_drain_cliff_bytes") is None:
        _log_uncertified_drain_once(profile_label, "deferred_drain_cliff_bytes")
        return 0
    floor_raw = mem.get("deferred_drain_floor_bytes")
    if floor_raw is None:
        _log_uncertified_drain_once(profile_label, "deferred_drain_floor_bytes")
        return 0
    return min(int(floor_raw), deferred_drain_policy_of(mem, profile_label=profile_label)[0])


def planned_drain_cliff_bytes(memory: dict, room_bytes: float, *, profile_label: str = "") -> int:
    """THE drain cliff a plan gives one device, read by Prism (which plans and prices it) and, through
    the plan, by the Triton hot loop (which drains at it):

        cliff = min(profile cliff, room),   room = what the device's usable part leaves beside the
                                            largest component the plan holds whole on it.

    Pass a room at or above the profile cliff when nothing is held whole. The door
    (`NBX_DEFERRED_DRAIN_BYTES`) pins the result, as it pins the run. Never below 0; a room under
    the floor (`deferred_drain_floor_of`) is a placement the plan refuses, not a cliff it returns."""
    door = _drain_door_bytes()
    if door > 0:
        return door
    return max(0, min(deferred_drain_policy_of(memory, profile_label=profile_label)[0], int(room_bytes)))


def planned_drain_floor_bytes(memory: dict, *, profile_label: str = "") -> int:
    """The room a component held whole must leave the queue: the floor, or the door's pinned cliff."""
    door = _drain_door_bytes()
    return door if door > 0 else deferred_drain_floor_of(memory, profile_label=profile_label)
