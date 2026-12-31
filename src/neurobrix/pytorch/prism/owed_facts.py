"""The facts a plan is priced with that a first launch does not owe (the coordinator's ruling of 22/11/2026 17:43,
lines 4 and 5): the per-piece reload rate of a streamed candidate and the host's GEMM and copy of a host-placed one,
measured when Prism prices a candidate whose time can decide the plan (`measure_owed`), once, and kept in the generated
profile. The profile's file, its directory and the first-launch sizes are `autodetect`'s: read there at each call,
never copied here.
"""
from __future__ import annotations

import logging
from itertools import groupby
from pathlib import Path
from typing import List, Optional

import yaml

from neurobrix.core.config import engine_facts
from neurobrix.pytorch.prism import launch_lines

_log = logging.getLogger(__name__)


def measure_owed(mode, ranked, container, profile, busy_caps=None) -> None:
    """The facts a candidate in the running is priced with that this machine has not measured yet, measured NOW,
    once, and kept in the generated profile - never at every first launch (the coordinator's ruling of 22/11/2026
    17:43): the per-piece reload rate when a STREAMED candidate (reloaded at every use from the container, not
    host-held) is ranked (`measure_reload_rates`, line 4); the host's GEMM and copy when a candidate
    places a component on the host, the branch of the estimate that reads them (`measure_host_facts`,
    line 5). Each is said in one line where it is measured; what
    was written is read back into `profile`, under the keys the estimate reads. A fact a plan needs is never a
    default: one that cannot be measured here leaves the candidate not estimated, said by name. `busy_caps`: a busy
    re-plan's {device: MB free now} (`solve_smart`), None otherwise: the reload probe then loads into the least of
    them, never into the declared card another process holds most of."""
    from neurobrix.pytorch.prism import autodetect
    from neurobrix.pytorch.prism.host_footprint import engine_of
    from neurobrix.pytorch.prism.solver import STRATEGY_RANK
    from neurobrix.pytorch.prism import time_estimate as TE
    if not any(getattr(d, "measured", None) for d in profile.devices):
        return                  # no measured device facts: no candidate is timed, none owes a measure
    hw, engine = autodetect.ACTIVE_HARDWARE_ID, engine_of(mode)
    # only the candidates the estimate can decide between: the best physical rank present (`order_candidates`
    # orders by rank first, the time only inside a rank) - a streamed or host-placed candidate behind a plan of a
    # better rank is never chosen by its time, and owes no measure (every LLM that fits its card is also streamable)
    best = min((STRATEGY_RANK.get(n, 9) for _s, n, _a, _d in ranked), default=None)
    ranked = [c for c in ranked if STRATEGY_RANK.get(c[1], 9) == best]
    measured = False
    if any(n in TE.STREAM_EVERY_USE and n not in TE.HOST_HELD for _s, n, _a, _d in ranked):
        measured |= bool(measure_reload_rates(hw, engine, getattr(container, "cache_path", None),
                                              min(busy_caps.values()) if busy_caps else None))
    if any(TE.on_host(a) for _s, _n, allocs, _d in ranked for a in (allocs or {}).values()):
        measured |= bool(measure_host_facts(hw))
    if measured:
        from neurobrix.pytorch.prism.loader import load_profile
        profile.host_measured = load_profile(hw).host_measured


def eligible(candidates, declined_why) -> list:
    """`candidates` less those the cascade turns down before they are weighed (`declined_why(name)` not None: the
    solver's `_declined_why`) - what is priced. A declined streamed candidate priced first ran its reload probe on a busy
    card, and a probe that failed stopped the selection before the CPU plan the descent was for."""
    return [c for c in candidates if declined_why(c[1]) is None]


def each_rank_priced(ranked, priced, estimates):
    """`ranked` (rank by rank, `order_candidates`) yielded in order, except that a rank the selection reaches after the
    best one is priced before it is ordered: what that rank owes is measured and its candidates timed (`priced(group)`,
    taken into `estimates`). The best rank was measured before the first estimate (`measure_owed` measures the best
    rank present only); when the selection turns every candidate of it down (its host side declined, the arena door, a
    KV cache that does not fit), the streamed or host-placed plan that wins is ordered by its measured time, never by
    the figure taken before its facts existed (review finding-2). A rank never reached is never measured, and a rank
    another one was put inside of (`time_estimate.cpu_first_when_faster`) is yielded where each part of it stands."""
    from neurobrix.pytorch.prism.solver import STRATEGY_RANK, order_candidates
    for i, group in enumerate(list(g) for _, g in groupby(ranked, key=lambda c: STRATEGY_RANK.get(c[1], 9))):
        if i:
            estimates.update(priced(group))
            group = order_candidates(group, estimates)
        yield from group


def measure_host_facts(hardware_id: Optional[str]) -> List[str]:
    """The host's GEMM and copy (`facts_probe.host_matmul_gflops`, `host_memory_gbps`: torch's CPU mm and copy, what the
    compiled engine's host path runs), measured when Prism prices a plan that
    places a component on the host (`measure_owed`), never at every first launch - the coordinator's
    ruling of 22/11/2026 17:43, line 5. The host's block lies over the vendor's key by key (`loader.load_profile`): only
    what neither states is measured, once, and kept in the generated profile. Returns the keys written; [] when none is
    owed, on a committed profile or under a census shadow."""
    from neurobrix.pytorch.prism import autodetect as A
    path = A.generated_profile(hardware_id)
    if path is None:
        return []
    from neurobrix.pytorch.prism.loader import vendor_block
    from neurobrix.pytorch.prism import facts_probe as H
    import time as _time
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    devices = data.get("devices") or []
    from neurobrix.pytorch.prism.kept_launch_facts import OWN_ENGINE as engine   # its own, beside the other engine's
    vendor_host = vendor_block(devices[0], "host_measured") if devices else None
    host_block = data.get("host_measured")
    need_matmul = engine_facts.host_facts_owed(vendor_host, host_block, engine)
    need_memory = engine_facts.host_memory_owed(vendor_host, host_block, engine)
    if not (need_matmul or need_memory):
        return []
    launch_lines.say("host")
    q = A.FIRST_LAUNCH
    gflops = round(H.host_matmul_gflops(q["host_gemm_n"])) if need_matmul else None
    gbps = round(H.host_memory_gbps(q["host_copy_bytes"]), 1) if need_memory else None
    written = engine_facts.put_host_facts(
        data, engine, gflops, gbps,
        f"measured {_time.strftime('%Y-%m-%dT%H:%M:%SZ', _time.gmtime())} when a host-held plan was first priced on this "
        f"machine (autodetect, quick)")
    A.write_profile_atomically(path, data)
    return written


def measure_reload_rates(hardware_id: Optional[str], engine: str, container_dir=None,
                         free_mb: Optional[float] = None) -> List[str]:
    """The per-piece reload rate a STREAMED candidate is priced with (`time_estimate.reload_bps`), measured when Prism
    prices one (`measure_owed`), never at every first launch - the coordinator's ruling of
    22/11/2026 17:43, line 4 (a model that fits its card owes none). Per stored dtype of the requested model (of the cache
    without one) that neither the generated profile nor its vendor block states for `engine`: the smallest component
    stored so, at least the loader-rate floor and at most the card, reloaded in its own process (`arena_probe.child`),
    which writes the rate with its spread (`note_reload_rate`): measured once, kept. "The card" is its declared size,
    or - a busy re-plan, `free_mb` - what is free on it now, never above the declared size: Sana's 4.9 GB text encoder
    was probed on a V100-16GB another process held 11.9 GB of, and the busy machine was refused instead of re-planned.
    A component the device cannot hold now (`ProbeOutOfMemory`) hands the probe to the next smaller one; none fits ->
    the rate stays unmeasured and the streamed candidate not estimated, never a refusal. Returns the stored dtypes
    measured; [] when none is owed or none could be, on a committed profile or under a census shadow."""
    from neurobrix.pytorch.prism import autodetect as A
    path = A.generated_profile(hardware_id)
    if path is None:
        return []
    from neurobrix.pytorch.prism.loader import vendor_block
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    devices = data.get("devices") or []
    if not devices:
        return []
    probes = []                  # the reload probes owed, decided first: what is said is what is done
    from neurobrix.core.paths import cache_dir
    from neurobrix.nbx.atomic_install import is_install_artifact
    # the cache's models, never an installation's staging tree or aside (its weights index may be empty mid-extraction)
    cached = [r for r in Path(cache_dir()).glob("*") if not is_install_artifact(r.name)]
    held = (data.get("host_measured"), vendor_block(devices[0], "host_measured"))
    wanted = None if container_dir is None else {
        A.stored_major(container_dir, c.name) for c in (Path(container_dir) / "components").glob("*")}
    bound = int(devices[0].get("memory_mb") or 0) << 20
    if free_mb is not None:          # a busy re-plan: the probe loads into what is free now, never above the card
        bound = min(bound, int(float(free_mb) * (1 << 20)))
    fits = {}                        # every component that may stand in, by stored dtype: the next smaller one on an OOM
    for name, st in A.STORED_DTYPES.items():
        if wanted is not None and name not in wanted:
            continue
        if any((((b or {}).get("weight_reload_gbps") or {}).get(engine) or {}).get(st) for b in held):
            continue
        # the asked model's own component first; the rate is the machine's: another's when none is large enough
        for roots in ([Path(container_dir)] if container_dir is not None else [], cached):
            comps = sorted((sum(f.stat().st_size for f in c.rglob("*.safetensors")), str(c.parent.parent), c.name)
                           for root in roots for c in (root / "components").glob("*")
                           if A.stored_major(c.parent.parent, c.name) == name)
            comps = [x for x in comps if A.LOADER_RATE_MIN_BYTES <= x[0] <= bound]
            fits.setdefault(st, set()).update(comps)
            if comps and not any(p[3] == st for p in probes):
                probes.append((*comps[0], st))
    if not probes:
        return []
    launch_lines.say("reload", A.work_said(probes))
    from neurobrix.pytorch.prism import arena_probe as A
    measured = []
    for first, root, comp, st in probes:
        for _bytes, root, comp in [(first, root, comp)] + sorted((x for x in fits[st] if x[0] < first), reverse=True):
            try:
                r = A.child(root, comp, hardware_id, engine)
            except A.ProbeOutOfMemory as exc:      # the device's bound now, not a failed measure: the next smaller one
                _log.info(f"   [Auto-detect] {Path(root).name}:{comp} does not fit the memory free now: "
                          f"{str(exc).splitlines()[0][-200:]}")
                continue
            _log.debug(f"   [Auto-detect] {engine} {st} reloads of {r['container']}:{r['component']}: "
                       f"{[round(b / s / 1e9, 3) for b, s in r['draws']]} GB/s (written when three agree)")
            measured.append(st)
            break
        else:
            _log.info(f"   [Auto-detect] no component stored as {st} fits the memory free now: the {engine} reload "
                      f"rate stays unmeasured and a streamed plan is not estimated (measured at a later launch)")
    return measured


def measure_first_launch_host_memory(path: Path, data: dict, devices: list, stamp: str,
                                     write: bool = False) -> dict:
    """Measure `host_measured.host_memory_gbps.<engine>` once at first launch (~20 ms host copy)."""
    from neurobrix.pytorch.prism import autodetect as A
    from neurobrix.pytorch.prism.kept_launch_facts import OWN_ENGINE as engine
    from neurobrix.pytorch.prism.loader import vendor_block
    from neurobrix.pytorch.prism import facts_probe as P
    vendor_host = vendor_block(devices[0], "host_measured") if devices else None
    if not engine_facts.host_memory_owed(vendor_host, data.get("host_measured"), engine):
        return {}
    q = A.FIRST_LAUNCH
    gbps = round(P.host_memory_gbps(q["host_copy_bytes"]), 1)
    engine_facts.put_host_memory(
        data, engine, gbps,
        f"measured {stamp} at the first launch on this machine (autodetect, quick: {q['host_copy_bytes'] >> 20} MB host copy)",
    )
    engine_facts.record_ram_info(data)
    if write:
        A.write_profile_atomically(path, data)
    return {"host_memory_gbps": gbps}
