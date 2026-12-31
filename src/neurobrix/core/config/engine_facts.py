"""The facts each engine measures for itself on a machine, kept side by side in the machine's hardware profile.

Both Prisms (`neurobrix.pytorch.prism`, the compiled engine's; `neurobrix.triton.prism`, the Triton engine's) write the
same GENERATED profile. A fact each engine measures on its own runtime is kept under that engine's name,
`{engine: figure}`, as `gemv_gbps` and `cpu.runtime_base_mb` are:

  a device entry        runtime_context_mb   the runtime's own context on the card (torch's, or the library's)
  a device `measured`   matmul_tflops, memory_gbps, h2d_gbps, d2h_gbps, h2d_pageable_gbps
  `host_measured`       host_matmul_gflops, host_memory_gbps

Each Prism reads its own engine's figure (`of_engine`, in its loader) and writes its own (`put`, `complete_runtime_card_
facts`): one engine's launch never reads, replaces or drops the other's. A committed profile and a vendor file state
them in the same form. A figure of a generated profile that names no engine (one figure, written by whichever engine
launched first, before the keys) is no engine's: dropped (`drop_unkeyed`) at each Prism's read of the profile and at
each launch, which measures its own engine's and writes it.

The reload rates (`host_measured.weight_reload_gbps.<engine>`) are keyed per engine too, and each engine's carry what
measured them (`weight_reload_under.<engine>`: the driver and that engine's runtime release, its Prism's `card_key`): a
rate measured under another is dropped by its own engine's Prism only (`drop_stale_reloads`, `key_reload`). A sibling
profile's facts are taken engine by engine (`take_card_facts`, `take_host_facts`). Engine-neutral: no torch, no library.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

#: the engines a profile keys its measured facts by (`branch_door`: the PyTorch side's "compiled", the Triton side's)
ENGINES = ("compiled", "triton")
#: the facts of a device entry, of its `measured` block and of `host_measured` that each engine measures for itself
CARD_KEYED = ("runtime_context_mb",)
DEVICE_KEYED = ("matmul_tflops", "memory_gbps", "h2d_gbps", "d2h_gbps", "h2d_pageable_gbps")
HOST_KEYED = ("host_matmul_gflops", "host_memory_gbps")
#: the device-entry facts a card's runtime gives (`complete_runtime_card_facts`): the same on every card of one model
RUNTIME_CARD_FACTS = ("runtime_total_mb", "runtime_context_mb")


def _keyed(value: Any) -> bool:
    """Whether `value` is a fact keyed per engine: a table whose keys are engines."""
    return isinstance(value, Mapping) and bool(value) and set(value) <= set(ENGINES)


def has(block: Optional[Mapping], key: str, engine: str) -> bool:
    """Whether `block` states `engine`'s figure of the keyed fact `key`."""
    value = (block or {}).get(key)
    return _keyed(value) and engine in value


def put(block: dict, key: str, engine: str, figure: Any) -> None:
    """`engine`'s `figure` of the keyed fact `key` into `block`, beside the other engine's."""
    kept = block.get(key)
    block[key] = {**(dict(kept) if _keyed(kept) else {}), engine: figure}


def of_engine(block: Optional[Mapping], keys: Iterable[str], engine: str, where: str) -> Optional[dict]:
    """`block` as `engine` reads it: each of the keyed facts `keys` its engine's figure, absent where that engine has
    none. A figure that names no engine is refused by name: no engine's figure is ever read for another's."""
    if not isinstance(block, Mapping):
        return block
    keys, out = set(keys), {}
    for key, value in block.items():                 # in the block's order
        if key not in keys or value is None:
            out[key] = value
            continue
        if not _keyed(value):
            raise ValueError(f"ZERO FALLBACK: {where}: `{key}: {value}` names no engine: a measured fact is kept "
                             f"per engine, {{engine: figure}} with engine one of {list(ENGINES)}, each engine's own "
                             f"measure (neurobrix.core.config.engine_facts)")
        if engine in value:
            out[key] = value[engine]
    return out


def drop_unkeyed(data: dict) -> List[str]:
    """Drops from a generated profile's content `data` each keyed fact kept with no engine (written before the keys,
    by the engine that launched first): no engine's, measured again by each engine's launch. Each Prism's loader drops
    them from what it reads of a generated profile (`load_profile`), and its launch from what it writes. Returns what
    was dropped, worded for the launch's account."""
    dropped = []
    for i, d in enumerate(data.get("devices") or []):
        for block, keys in ((d, CARD_KEYED), (d.get("measured"), DEVICE_KEYED)):
            for key in keys:
                if isinstance(block, dict) and block.get(key) is not None and not _keyed(block[key]):
                    block.pop(key)
                    dropped.append(f"card {d.get('index', i)}: {key} kept with no engine")
    host = data.get("host_measured")
    for key in HOST_KEYED:
        if isinstance(host, dict) and host.get(key) is not None and not _keyed(host[key]):
            host.pop(key)
            dropped.append(f"host: {key} kept with no engine")
    return dropped


def complete_runtime_card_facts(devices, measure: Optional[Callable[[int], dict]], engine: str) -> dict:
    """The runtime's total and `engine`'s own context on each card of a GENERATED profile that lacks either (no context
    of that engine, or no total): measured now by `measure(index)` (its Prism's `card_facts_in_a_child`, autodetect's
    own reading in its own process, or that reading in this process; {} when the runtime cannot answer) and set on the
    device entry, the context under `engine` (`runtime_context_mb.<engine>`), beside the other engine's. A profile
    generated before, or at a moment the runtime could not answer, stayed without them for ever and every plan on it
    was refused by name, telling the user to delete the file (the two-card `default-*` profile of the rack,
    2026-11-11). Identical cards (one `model`) are measured once: the first card of a model answers for the others
    (the launch-time cure, 2026-11-19). None for `measure`: no reader at this point (each Prism's
    `card_facts_readers`). Returns {"runtime_card_facts": [device indices completed]} or {}."""
    done, of_model = [], {}
    for device in devices if measure is not None else ():
        if device.get("unified_memory") or (device.get("runtime_total_mb") is not None
                                            and has(device, "runtime_context_mb", engine)):
            continue                                  # a card stating both facts; one missing either is measured
        model = device.get("model")
        facts = of_model.get(model) if model is not None else None
        if facts is None:
            facts = measure(int(device.get("index", 0)))
            if facts and model is not None:
                of_model[model] = facts
        if facts:
            device["runtime_total_mb"] = facts["runtime_total_mb"]
            put(device, "runtime_context_mb", engine, facts["runtime_context_mb"])
            done.append(int(device.get("index", 0)))
    return {"runtime_card_facts": done} if done else {}


def declared_card_reading(device: Any, capacity: float, where: str, refused: type, remedy: str) -> dict:
    """The reading of a card that cannot be read, as its profile declares a run reads it: the fields of each Prism's
    `memory_budget.DeviceReading` for a discrete card, with `where` saying why the card itself was not read (a host
    with no GPU runtime: a plan for a target profile, the machine elsewhere; the census shadow, which plans the machine
    and not the room).

    The profile's `runtime_total_mb` is the card's capacity and its runtime context (`runtime_context_mb`, this
    engine's, as its loader read it) the runtime's own share of it, each when the profile states it: a stated fact is
    the source, and the card's `memory_mb` overstates what a run gets (16384 against 16151 usable less 306 of context
    on a V100-16GB). Planned by those facts, as the card a run on it reads. A profile that states neither keeps the
    card's `memory_mb`, unmeasured, its free figure the solver's `capacity` for it, said in the reading's source. A
    profile that states one and not the other is refused by name (`refused`, the Prism's `ProfileFactMissing`, with
    `remedy`, its loader's `CONTEXT_REMEDY`), as a card that is read refuses a missing context: read alone, the total
    would leave this engine's context unreserved, and the context alone would sit on the larger `memory_mb` (a
    generated profile whose context named no engine is read so until its next launch measures this engine's)."""
    total = getattr(device, "runtime_total_mb", None)
    context = getattr(device, "runtime_context_mb", None)
    if total is None and context is None:
        return dict(capacity_mb=float(device.memory_mb), free_mb=float(capacity), measured=False,
                    source=f"{where}: the profile's capacity, unmeasured")
    if total is None or context is None:
        stated, lacking = (("runtime_total_mb", "runtime_context_mb") if context is None
                           else ("runtime_context_mb", "runtime_total_mb"))
        raise refused(f"ZERO FALLBACK: the hardware profile declares {stated} but no {lacking} for "
                      f"{device.get_device_string()} ({where}): the card a run reads is planned by both: {remedy}")
    return dict(capacity_mb=float(total), free_mb=float(total) - float(context), own_context_mb=float(context),
                measured=True, source=f"{where}: the profile's declared runtime total and runtime context")


def _take_keyed(mine: dict, theirs: Mapping, keys: Iterable[str]) -> List[str]:
    """Into `mine` each engine's figure of the keyed facts `keys` that `theirs` states and `mine` lacks; the names
    taken (`<key>.<engine>`)."""
    taken = []
    for key in keys:
        value = theirs.get(key)
        for engine, figure in (value.items() if _keyed(value) else ()):
            if not has(mine, key, engine):
                put(mine, key, engine, figure)
                taken.append(f"{key}.{engine}")
    return taken


def _take_measured(d, i, mine, name, donor, took) -> None:
    """Onto `mine` (the `measured` block of device `d`, the `i`-th of its profile) the facts of `donor`'s block it lacks
    (a donor of the same model, from the profile or file `name`), each engine's keyed facts per engine, with their
    source worded in `source`."""
    theirs = donor.get("measured") or {}
    missing = {k: v for k, v in theirs.items() if k not in mine and k != "source" and k not in DEVICE_KEYED}
    mine.update(missing)
    names = sorted(missing) + _take_keyed(mine, theirs, DEVICE_KEYED)
    if not names:
        return
    src = theirs.get("source")
    mine["source"] = (f"{mine['source']}; " if mine.get("source") else "") + \
        f"{names} of {d.get('model')} from {name}" + (f" ({src})" if src else "")
    took.append(f"card {d.get('index', i)}: {names} from {name}")


def take_card_facts(d, i, donors, took) -> None:
    """Onto device `d` (the `i`-th of its profile): the `measured` facts and the runtime's card facts it lacks, each
    engine's per engine, from the donors (name, device) of its own model (each Prism's `other_card_models.
    from_siblings`)."""
    mine = dict(d.get("measured") or {})
    for name, donor in donors:
        if donor is d or donor.get("model") != d.get("model"):
            continue
        _take_measured(d, i, mine, name, donor, took)
        if d.get("runtime_total_mb") is None and donor.get("runtime_total_mb") is not None:
            d["runtime_total_mb"] = donor["runtime_total_mb"]
            took.append(f"card {d.get('index', i)}: runtime_total_mb from {name}")
        for taken in _take_keyed(d, donor, CARD_KEYED):
            took.append(f"card {d.get('index', i)}: {taken} from {name}")
    if mine != dict(d.get("measured") or {}):
        d["measured"] = mine


def engine_keys(host: Mapping) -> dict:
    """{engine: key} of `host`'s (`host_measured`) `weight_reload_under` for the engines that hold rates: a key of no
    engine (one key for every engine, kept before the keys were per engine) is none."""
    rates = host.get("weight_reload_gbps") or {}
    under = host.get("weight_reload_under")
    return {e: k for e, k in (under.items() if isinstance(under, Mapping) else ()) if e in rates}


def drop_reload(host: dict, engine: str) -> None:
    """`engine`'s reload rates out of `host` (`host_measured`): its rates, spreads, key and source lines; a block left
    empty goes with them, and a key of no engine that holds rates."""
    for k in ("weight_reload_gbps", "weight_reload_spread"):
        if isinstance(host.get(k), dict):
            host[k] = {e: v for e, v in host[k].items() if e != engine}
            if not host[k]:
                host.pop(k)
    under = engine_keys(host)
    host.pop("weight_reload_under", None)
    if under:
        host["weight_reload_under"] = under
    if "weight_reload_source" in host:
        host["weight_reload_source"] = [x for x in host["weight_reload_source"] or []
                                        if not str(x).startswith(f"{engine} ")]
        if not host["weight_reload_source"]:
            host.pop("weight_reload_source")


def drop_stale_reloads(host: dict, engine: str, key: Mapping) -> List[str]:
    """Drops from `host` (`host_measured`) `engine`'s reload rates when they were measured under another driver or
    runtime than `key` (its Prism's `card_key`; no key is another): the other engine's rates, keyed by their own, are
    its own Prism's to judge. Returns what was dropped, worded for the launch's account."""
    under = engine_keys(host).get(engine)
    if not (host.get("weight_reload_gbps") or {}).get(engine) or under == key:
        return []
    drop_reload(host, engine)
    return [f"host: weight_reload_gbps.{engine} measured under {under or 'no key'}"]


def key_reload(host: dict, engine: str, key: Mapping) -> None:
    """`engine`'s reload rates in `host` (`host_measured`) keyed as measured under `key` (its Prism's `card_key`): the
    other engine's key kept beside, a key of no engine dropped."""
    host["weight_reload_under"] = {**engine_keys(host), engine: key}


def _take_reload_rates(host, theirs, name, took) -> None:
    """Into `host` (the profile's `host_measured`) the reload rates `theirs` (a sibling's `host_measured`) holds that it
    lacks, per engine and stored dtype: a rate comes with its spread when the sibling kept it unsteady, and with its
    engine's key (`weight_reload_under.<engine>`) when this profile keeps none for that engine."""
    for eng, by in (theirs.get("weight_reload_gbps") or {}).items():
        for st, val in (by or {}).items():
            if st in ((host.get("weight_reload_gbps") or {}).get(eng) or {}):
                continue
            host.setdefault("weight_reload_gbps", {}).setdefault(eng, {})[st] = val
            key = engine_keys(theirs).get(eng)
            if key is not None and eng not in engine_keys(host):
                key_reload(host, eng, key)
            spread = ((theirs.get("weight_reload_spread") or {}).get(eng) or {}).get(st)
            if spread is not None:
                host.setdefault("weight_reload_spread", {}).setdefault(eng, {})[st] = spread
            took.append(f"host: weight_reload_gbps.{eng}.{st} from {name}")


def take_host_facts(data: dict, name: str, sibling: Mapping, took: list) -> None:
    """Into the profile `data` the host's measured facts the `sibling` profile (the file `name`) holds that it lacks,
    key by key; each engine's keyed facts per engine; the reload rates per engine and stored dtype, each with its spread
    and its engine's key."""
    theirs = sibling.get("host_measured") or {}
    if not theirs:
        return
    host = data.setdefault("host_measured", {})
    for k, v in theirs.items():
        if k == "weight_reload_gbps" and isinstance(v, dict):
            _take_reload_rates(host, theirs, name, took)
        elif k in HOST_KEYED:
            took.extend(f"host: {taken} from {name}" for taken in _take_keyed(host, theirs, (k,)))
        elif k == "weight_read":
            if not isinstance(v, dict) or "workers" in v:
                continue             # a width kept with no key (before 1215's cure) is no fact to take
            # the reader's widths, each under its key (library, storage, kernel): a key this profile lacks is taken
            mine = host.get("weight_read") if isinstance(host.get("weight_read"), dict) else {}
            mine = {} if "workers" in mine else mine
            for key in (key for key in v if key not in mine):
                mine[key] = v[key]
                took.append(f"host: weight_read [{key}] from {name}")
            host["weight_read"] = mine
        elif k == "weight_reload_source":
            have = host.setdefault(k, [])
            have.extend(x for x in (v or []) if x not in have)
        elif k not in ("weight_reload_spread", "weight_reload_under") and k not in host:
            host[k] = v
            took.append(f"host: {k} from {name}")


def host_memory_owed(vendor: Optional[Mapping], host: Optional[Mapping], engine: str) -> bool:
    """Whether `engine` owes its host memory copy bandwidth (`host_memory_gbps`, measured at first launch): neither the
    vendor's `host_measured` block nor the profile's states its figure."""
    return not (has(vendor, "host_memory_gbps", engine) or has(host, "host_memory_gbps", engine))


def put_host_memory(data: dict, engine: str, gbps: float, source: str) -> List[str]:
    """`engine`'s host memory copy bandwidth into the profile `data`'s `host_measured`, beside the other engine's, with
    its source line; the keys written."""
    host = data.setdefault("host_measured", {})
    put(host, "host_memory_gbps", engine, gbps)
    host["source"] = (f"{host['source']}; " if host.get("source") else "") + f"{engine}: {source}"
    return ["host_memory_gbps"]


def host_facts_owed(vendor: Optional[Mapping], host: Optional[Mapping], engine: str) -> bool:
    """Whether `engine` owes its host GEMM (`host_matmul_gflops`, measured lazily when a host-placed plan is priced):
    neither the vendor's `host_measured` block nor the profile's states its figure."""
    return not (has(vendor, "host_matmul_gflops", engine) or has(host, "host_matmul_gflops", engine))


def put_host_facts(
    data: dict,
    engine: str,
    gflops: Optional[float],
    gbps: Optional[float],
    source: str,
) -> List[str]:
    """`engine`'s host GEMM and/or copy into the profile `data`'s `host_measured`, beside the other engine's, with their
    source line; the keys written. A None figure is left untouched (so a lazy `host_matmul_gflops` measure keeps the
    `host_memory_gbps` already measured at first launch)."""
    host = data.setdefault("host_measured", {})
    written: List[str] = []
    if gflops is not None:
        put(host, "host_matmul_gflops", engine, gflops)
        written.append("host_matmul_gflops")
    if gbps is not None:
        put(host, "host_memory_gbps", engine, gbps)
        written.append("host_memory_gbps")
    if written:
        host["source"] = (f"{host['source']}; " if host.get("source") else "") + f"{engine}: {source}"
    return written


def device_speeds_owed(first: Mapping, engine: str) -> bool:
    """Whether `engine` owes its device speeds (its GEMM and copies) on card 0's model: `first`, that model's
    `measured` block, states no figure of that engine."""
    return not all(has(first, key, engine) for key in ("matmul_tflops", "memory_gbps", "h2d_gbps", "d2h_gbps"))


def put_device_speeds(first: dict, engine: str, speeds: Dict[str, Any], source: str) -> List[str]:
    """`engine`'s device speeds (`speeds`: its GEMM per dtype and its copies) into `first`, card 0's model's `measured`
    block, beside the other engine's, with their source line; the keys written."""
    for key, figure in speeds.items():
        put(first, key, engine, figure)
    first["source"] = (f"{first['source']}; " if first.get("source") else "") + f"{engine}: {source}"
    return sorted(speeds)


def _read_edac_ram_types() -> List[str]:
    """Return sorted distinct non-empty EDAC DIMM memory types readable without sudo on Linux."""
    from pathlib import Path
    edac = Path("/sys/devices/system/edac/mc")
    if not edac.is_dir():
        return []
    found = set()
    for p in sorted(edac.glob("mc*/dimm*/dimm_mem_type")):
        try:
            val = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if val and val.lower() not in ("unknown", "empty", "reserved"):
            found.add(val)
    return sorted(found)


def detect_ram_info() -> Dict[str, Any]:
    """Read-only, non-privileged OS RAM metadata when exposed without sudo; {} otherwise."""
    import platform
    import subprocess
    system = platform.system()
    if system == "Linux":
        types = _read_edac_ram_types()
        return {"type": ", ".join(types), "source": "sysfs:/sys/devices/system/edac"} if types else {}
    if system == "Darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2)
        except Exception:
            return {}
        if r.returncode == 0 and r.stdout.strip().isdigit():
            return {"memsize_bytes": int(r.stdout.strip()), "source": "sysctl:hw.memsize"}
    return {}


def record_ram_info(data: dict) -> None:
    """Record unprivileged OS RAM metadata into `cpu` or `host_measured` when available and not yet set."""
    cpu = data.get("cpu")
    target = cpu if isinstance(cpu, dict) else data.setdefault("host_measured", {})
    if "ram_info" in target:
        return
    info = detect_ram_info()
    if info:
        target["ram_info"] = info
