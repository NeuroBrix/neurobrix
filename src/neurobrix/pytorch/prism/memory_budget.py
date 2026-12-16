"""The memory budget - one law for every device kind, every machine.

Hocine Benkelaya's memory doctrine (the owner, 2026-09-21), as it stands for a Mac, this rack, Windows, a
CPU-only host, all of them:

* On a SHARED device - unified memory, a GPU driving a display, or a card part of whose memory
  another process holds - the budget is the FREE reading rounded DOWN onto the commercial
  memory ladder, never a value off the ladder.
* On a DEDICATED compute card that nothing else uses, the card is used whole, less only the
  runtime's own context.
* On a dedicated card partly held by someone else, the remainder is rounded down onto the ladder
  (the second rule again: a card someone else holds is shared).
* The same law governs host RAM, which is always shared with the operating system.

The ladder is DATA (`PRISM_DEFAULTS["memory_ladder_gb"]`, 4 GB to 512 GB), never a literal
here. The dedicated-or-shared decision is read from the DEVICE - its display activity, the
memory other processes hold, whether its memory is unified - never from a brand or a model
name. A reading that cannot be taken is answered as SHARED: rounding the free figure down is
the safe side, and the plan says which side it took.

What this replaces (measured on main before this brick): a literal ladder that stopped at
128 GB; a rung function that passed any reading under 4 GB through untouched; a capacity door
that took the minimum of (capacity − max(3072 MB, 12 %)) and the rung of the free reading, so an
idle V100-16GB reading ~15.7 GB free was budgeted at 12 GB and an idle V100-32GB at 24 GB - a
quarter of each card never used, the margin stacked on a rounding that already was the
headroom; and host RAM budgeted as 0.7 × the installed figure, never through the ladder.

The tile a plan cuts is derived from the RUNG (Hocine Benkelaya's tiling standard): on a dedicated card
the card's own nominal rung, on a shared device the rung of the free reading - so the tile is a
pure function of (component, rung), the input size creates no extra shapes, and a census can
enumerate every rung up to a card's capacity.

Doors: `NBX_PRISM_BUDGET_MB=<mb>` makes every device's budget and tile rung that value (the
census enumerating rungs; a measurement), said in clear.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Optional

from neurobrix.core.config.system import PRISM_DEFAULTS
from neurobrix.pytorch.torch_device_memory import card_memory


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
    """The commercial ladder in MB, ascending, from configuration - never a literal here."""
    rungs = PRISM_DEFAULTS.get("memory_ladder_gb")
    if not rungs:
        raise RuntimeError("ZERO HARDCODE: PRISM_DEFAULTS['memory_ladder_gb'] declares no memory ladder")
    out = sorted({int(g) * 1024 for g in rungs})
    if out[0] <= 0:
        raise RuntimeError("the memory ladder's lowest rung must be positive")
    return out


def rung_down_mb(mb: float) -> int:
    """The largest rung ≤ `mb`; 0 when the reading is under the lowest rung (nothing to size
    against there - the caller refuses or streams in its own words). Never a value off the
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


def sized_by_the_moment(r: DeviceReading) -> bool:
    """The pools whose budget is still the FREE reading rounded onto the ladder: host RAM (no profile states what a
    plan may hold of it) and a device whose facts could not be read at all. Every device pool with a declared capacity
    - dedicated, unified, a display on it, another process on it - is budgeted by that fact (the owner, 2026-10-25
    15:16: a plan must be reproducible from one run to the next; the moment's free reading is the DOOR at execution,
    `execution_door`, never the budget). Until then a unified pool's budget was its free memory rounded down, and
    Janus-Pro-7B on Apple silicon moved from a resident plan to layer_streaming (six times slower) for 0.3 GB less free
    at a rung edge (2026-10-25 14:56)."""
    return r.kind == "host" or not r.measured


def budget_mb(r: DeviceReading) -> int:
    """What a plan may be budgeted against on this pool: the pool's declared capacity less the runtime's own context
    (a fact of the profile and of this process), or - host RAM and an unreadable device - the free reading rounded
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


def busy_rung_mb(free_mb: float, budget_mb: float, growth_fact, fraction: float) -> float:
    """The rung a busy card is re-planned at (`PrismSolver.solve_smart`): what is free now (the reading less this
    process's context) less what the runtime grows to on the card during the run, never above the facts' `budget_mb`.
    That growth is an amount, not a share of what is free: the measured one where it is a fact (`growth_fact`, the
    solver's `_runtime_growth_fact`: (MB, words); the facts' budget already holds it), else the part of the device's own
    budget the whole-component fraction keeps for it (`budget_mb x (1 - fraction)`), stated as the rung whose usable part
    (`fraction` of it, `_part_of_rung_mb`) is what is left. Before, the rung was what is free: a V100-16GB another daemon
    held all but 422 MB of kept 34 MB for a growth of 78 MB (the compiled engine, TinyLlama served zero3) and the Triton
    engine none for its 911 MB; the run ran out of device memory at its first request."""
    held_back = float(growth_fact[0]) if growth_fact is not None else budget_mb * (1.0 - fraction)
    rung = free_mb - held_back if growth_fact is not None else (free_mb - held_back) / fraction
    return max(0.0, min(float(budget_mb), rung))


def growth_held_back_mb(free_mb: float, budget_mb: float, growth_fact, fraction: float) -> float:
    """What the execution door holds back of what is free for the runtime's growth during the run beside the plan's own
    figure: what is free less the rung the moment gives (`busy_rung_mb`). A plan that fits what is free only without
    it is not let through: the busy re-plan sizes the next one on that rung."""
    return max(0.0, float(free_mb) - busy_rung_mb(free_mb, budget_mb, growth_fact, fraction))


def execution_door(r: DeviceReading, planned_mb: float, grows_mb: float = 0.0) -> Optional[str]:
    """The door the moment's reading keeps: a plan sized by the pool's facts that does not fit what is FREE now, with
    what the runtime grows to there during the run beside it (`grows_mb`, `growth_held_back_mb`), is refused by name -
    what holds the memory is said - never traded for a slower plan. None when the reading is no live one (a census
    shadow, an unreadable device) or the plan fits."""
    if door_mb() is not None or r.kind != "device" or not r.measured or planned_mb + grows_mb <= r.free_mb:
        return None
    holder = (f"{r.held_by_others_mb:.0f} MB held by other processes" if r.held_by_others_mb > 0
              else "a display on it" if r.display_active
              else "the pool is shared with the host" if r.unified
              else "the device's free memory is below its declared capacity")
    grows = f", the runtime grows {grows_mb:.0f} MB beyond its context there during the run," if grows_mb > 0 else ""
    return (f"ZERO FALLBACK: the plan places {planned_mb:.0f} MB on this pool{grows} and {r.free_mb:.0f} MB are free now "
            f"({holder}); the plan is sized by the pool's declared {r.capacity_mb:.0f} MB and is not traded for a "
            f"slower one - free the memory or plan under a smaller profile" + (f" [{r.source}]" if r.source else ""))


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
def read_device_sharing(index: int) -> DeviceReading:
    """The sharing facts of one card, read from the driver's own tool through the vendor's
    seam (`neurobrix.pytorch.prism.autodetect.device_sharing`): its capacity and free memory, display activity, memory
    other processes hold, the runtime's own context. The tool answers WITHOUT a context on the card: reading a card
    through the runtime (torch's `mem_get_info`, `torch_device_memory.card_memory`) creates this process's context
    there, and a plan that then never names the card kept it - 306 MiB on the second card of a two-card profile for a
    model planned on the first (2026-11-10). The runtime is asked only when no seam answers; the card is then read as shared
    (`measured=False`) - the plan rounds the free figure down, the safe side."""
    from neurobrix.pytorch.prism import autodetect
    facts = autodetect.device_sharing(index)
    if facts is not None and facts.get("total_mb") and facts.get("free_mb") is not None:
        return DeviceReading(kind="device", capacity_mb=float(facts["total_mb"]), free_mb=float(facts["free_mb"]),
                             display_active=bool(facts.get("display_active")),
                             held_by_others_mb=float(facts.get("held_by_others_mb") or 0.0),
                             own_context_mb=float(facts.get("own_context_mb") or 0.0),
                             measured=True, source=str(facts.get("source") or ""))
    return _read_through_the_runtime(index, facts)


def _read_through_the_runtime(index: int, facts) -> DeviceReading:
    """The card's capacity and free memory as torch's runtime answers (it selects the card: a context), beside
    whatever sharing facts the seam gave. A host where torch has no device raises `NoTorchDevice`; a refused read
    rises as torch's error: never a card of 0 MB (qa)."""
    free_b, total_b = card_memory(index)
    free, total = free_b / (1024 * 1024), total_b / (1024 * 1024)
    if facts is None:
        return DeviceReading(kind="device", capacity_mb=float(total), free_mb=float(free),
                             measured=False, source="no sharing reading for this device")
    return DeviceReading(kind="device", capacity_mb=float(total), free_mb=float(free),
                         display_active=bool(facts.get("display_active")),
                         held_by_others_mb=float(facts.get("held_by_others_mb") or 0.0),
                         own_context_mb=float(facts.get("own_context_mb") or 0.0),
                         measured=True, source=str(facts.get("source") or ""))


def host_reading() -> DeviceReading:
    from neurobrix.core.host_memory import memory_state
    st = memory_state()
    return DeviceReading(kind="host", capacity_mb=float(getattr(st, "total_mb", 0) or 0),
                         free_mb=float(getattr(st, "available_mb", 0) or 0),
                         measured=bool(getattr(st, "measured", False)), source=str(getattr(st, "source", "")))


def host_budget_known(profile, budget: Callable[[object], float]) -> Optional[float]:
    """The host budget `budget(profile)` (the solver's, `PrismSolver._host_budget_mb`) where something gives it - a host
    reading, the installed figure, the budget door, a unified pool - a zero included (a reading under the lowest rung);
    None where nothing does: the capacity refusal then says it is not measured, never a zero it did not read."""
    installed = float(getattr(getattr(profile, "cpu", None), "ram_mb", 0) or 0)
    unified = any(getattr(d, "has_unified_memory", False) for d in (getattr(profile, "devices", None) or []))
    if installed <= 0 and not unified and door_mb() is None and not host_reading().measured:
        return None
    return budget(profile)


def host_budget_mb() -> int:
    """Host RAM through the same law: the free reading rounded down onto the ladder."""
    return budget_mb(host_reading())
