"""The machine's hardware facts, read from its driver once at first launch, and the one resolution of a vendor-file key.

ONE READER. The library owns the driver ABI: `nbxtensor.backend.device_facts.read(device_index)` answers, for the device
at that index, one entry per fact its backend can answer, `{"value": int|bool, "source": str}`. `source` names the
driver call (`cuDeviceGetAttribute(97)`, `MTLDevice.heapBufferSizeAndAlign(shared)`), or `documented:<ref>` for a
backend constant no attribute gives (logged UNVERIFIED). A fact the backend does not offer is absent; a fact it claims
and cannot answer is refused by the library by name (`DeviceFactUnreadable`), never a default. This module is the
engine's one caller: both autodetect twins call it (one line each), so the PyTorch branch imports nothing of the
library for it (R34: core may call `device_facts`, a reader, not mechanics).

WRITTEN ONCE. At first launch every device of the generated hardware profile gains a `facts:` block, the profile is
stamped `facts_read: <engine version>`, and each fact is logged once (`stamp`). An older profile, or one stamped by
another engine version, is completed once through the twins' `_complete_measured_fields` (`complete`). The read runs
in a child process: whatever context the driver creates to answer stays out of the process that plans.

RESOLVED ONCE. A vendor-file key (`config/vendors/<vendor>/<name>.yml` merged with the library's half) resolves as
  stated in the device's file  >  read from the machine (this block)  >  policy (`config/vendors/policies.yml`)
  >  refused by name by its reader.
A readable fact is stated in a vendor file only where it was MEASURED on a card of that family (the readable facts
written from documentation for a family never run were deleted, so the read wins there); a stated value that differs
from the read is kept and the mismatch is logged as a WARNING naming both (`resolve`). The loader applies the
resolution to every vendor file it hands out (`core/config/loader.py`), with the facts of the hardware profile loaded
(`declare`, called by both prism loaders)."""
from __future__ import annotations

import copy
import json
import logging
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_log = logging.getLogger(__name__)

#: The facts the library's reader answers (the 1815 contract, agreed with the library), by their profile key names.
FACT_KEYS = ("state_page_granule_bytes", "unified_memory", "shared_memory_per_block_bytes", "compute_units",
             "vmm_granularity_bytes", "device_memory_budget_bytes")

#: The vendor-file key each read fact answers. The other facts are kept in the profile's `facts:` block only (the
#: device's memory budget feeds the policies stated as a fraction of it).
VENDOR_KEY = {"state_page_granule_bytes": "memory.state_page_granule_bytes",
              "shared_memory_per_block_bytes": "memory.max_shared_memory_per_block"}

#: The library backend a vendor directory's devices run on (`nbxtensor.backend.backend_constants`' keys). The host CPU's
#: files have none: they read nothing from a driver.
BACKEND_OF_VENDOR = {"nvidia": "cuda", "amd": "hip", "intel": "xpu", "apple": "metal"}

#: How the library launches, by vendor-file key: read from the library's backend table (`device_facts.launch_facts`),
#: a fact of the library on that backend, not of a chip.
LAUNCH_KEY = {"async_release": "memory.async_release"}

#: The vendor-file keys MEASURED ONCE on the machine (design 1815 §5; RL15: once, announced, kept), by probe: the
#: platforms whose probe exists (`pytorch/prism/facts_probe.measure_compiled_memory`, at the first --compiled launch, in
#: a child) and the keys it measures together. Kept per device in the generated profile: `measured.memory.<leaf>` (the
#: value) and `measured.memory_source.<leaf>`; resolved after the read facts, before the policies. Until measured a key
#: stays absent and its reader does what it does today (refused or uncertified, by name).
MEASURED_ONCE = {
    "op_workspace": {"keys": ("memory.compiled_op_workspace",), "platforms": frozenset({"cuda", "rocm", "xpu"})},
    "conv3d_workspace": {"keys": ("memory.compiled_conv3d_workspace_input_fraction",
                                  "memory.compiled_conv3d_workspace_floor_bytes"),
                         "platforms": frozenset({"cuda", "rocm", "xpu"})},
    "private_reserve": {"keys": ("memory.compiled_private_reserve_mb",), "platforms": frozenset({"mps"})},
}
MEASURED_KEYS = frozenset(k for probe in MEASURED_ONCE.values() for k in probe["keys"])

NOT_READ = "facts not read: this nbxtensor has no device_facts.read"
POLICIES = Path(__file__).resolve().parents[2] / "config" / "vendors" / "policies.yml"


class FactsNotRead(RuntimeError):
    """The library offers no facts reader (or answered outside the contract): nothing is read, nothing is guessed."""


# ---------------------------------------------------------------------------------------------------------------------
# Reading (first launch)
# ---------------------------------------------------------------------------------------------------------------------

def _library_reader():
    try:
        from nbxtensor.backend import device_facts
    except ImportError as exc:
        raise FactsNotRead(f"{NOT_READ} ({exc})") from exc
    reader = getattr(device_facts, "read", None)
    if reader is None:
        raise FactsNotRead(NOT_READ)
    return reader


def _backend_table():
    """The library's backend table (`nbxtensor.backend.backend_constants`): which facts each backend answers."""
    try:
        from nbxtensor.backend import backend_constants
    except ImportError as exc:
        raise FactsNotRead(f"{NOT_READ} (no backend table: {exc})") from exc
    return backend_constants


def answered(backend: Optional[str]) -> frozenset:
    """The facts the library's reader answers on `backend` (a driver call or the backend's documented constant)."""
    table = _backend_table()
    return frozenset(table.FACT_SOURCES.get(backend, {})) | frozenset(table.DOCUMENTED.get(backend, {}))


def _launch_fact(backend: Optional[str], fact: str) -> Optional[Dict[str, Any]]:
    """`{value, source}` of how the library launches on `backend`, None where it states none (no table, or the
    library's named refusal `DeviceFactUnreadable` for that backend). Any other error of the library propagates."""
    if not backend:
        return None
    try:
        from nbxtensor.backend import device_facts
        launch_facts, refusal = device_facts.launch_facts, device_facts.DeviceFactUnreadable
    except (ImportError, AttributeError):
        return None
    try:
        return (launch_facts(backend) or {}).get(fact)
    except refusal:
        return None


def _checked(index: int, answer: Any) -> Dict[str, Dict[str, Any]]:
    """The library's answer for one device, held to the contract: known keys, each `{value, source}`."""
    if not isinstance(answer, dict):
        raise FactsNotRead(f"device_facts.read({index}) answered {type(answer).__name__}, not a mapping of facts")
    out = {}
    for key, entry in answer.items():
        if key not in FACT_KEYS:
            raise FactsNotRead(f"device_facts.read({index}) answered {key!r}, a fact outside the contract {FACT_KEYS}")
        if not isinstance(entry, dict) or "value" not in entry or not entry.get("source"):
            raise FactsNotRead(f"device_facts.read({index}) answered {key!r} without its value and source: {entry!r}")
        out[key] = {"value": entry["value"], "source": str(entry["source"])}
    return out


def _read_one(reader, index: int) -> Dict[str, Any]:
    try:
        return {"facts": _checked(index, reader(int(index)))}
    except FactsNotRead:
        raise
    except Exception as exc:  # noqa: BLE001 — the library's named refusal (DeviceFactUnreadable), said as such
        return {"refused": f"{type(exc).__name__}: {exc}"}


def read_here(count: int) -> List[Dict[str, Any]]:
    """For devices 0..count-1, in THIS process: `{"facts": {...}}` per device, or `{"refused": why}` for a device the
    library refused by name. Raises FactsNotRead when the library has no reader."""
    reader = _library_reader()
    return [_read_one(reader, index) for index in range(int(count))]


_CHILD = ("import json, sys\n"
          "from neurobrix.core.config import hardware_facts as h\n"
          "try:\n"
          "    print(json.dumps({'devices': h.read_here(int(sys.argv[1]))}))\n"
          "except h.FactsNotRead as exc:\n"
          "    print(json.dumps({'not_read': str(exc)}))\n")


def _read_in_child(count: int) -> List[Dict[str, Any]]:
    """`read_here` in a child process of this interpreter (the driver's context stays there)."""
    try:
        r = subprocess.run([sys.executable, "-c", _CHILD, str(int(count))], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FactsNotRead(f"facts not read: the reading child did not run ({exc})") from exc
    lines = [line for line in r.stdout.strip().splitlines() if line.startswith("{")]
    if r.returncode != 0 or not lines:
        raise FactsNotRead(f"facts not read: the reading child failed (exit {r.returncode}): "
                           f"{(r.stderr or r.stdout).strip()[-400:]}")
    answer = json.loads(lines[-1])
    if "not_read" in answer:
        raise FactsNotRead(answer["not_read"])
    return answer["devices"]


def _engine_version() -> str:
    from neurobrix import __version__
    return str(__version__)


def _log_facts(index: int, facts: Dict[str, Dict[str, Any]]) -> None:
    for key, entry in facts.items():
        unverified = " (documented constant, UNVERIFIED)" if entry["source"].startswith("documented:") else ""
        _log.info(f"[hardware facts] device {index}: {key} = {entry['value']}  <- {entry['source']}{unverified}")


def stamp(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Read the facts of every device of a generated `profile` and write them in: a `facts:` block per device and the
    profile's `facts_read: <engine version>`; each fact logged once. When the library has no reader, the profile
    is marked `facts_read: {engine, library, read: false, reason}` (said by name; no child is started again by this
    engine and library version). Returns `profile`."""
    devices = [d for d in (profile.get("devices") or []) if isinstance(d, dict)]
    if not devices:
        return profile                      # a host with no device: nothing to read
    try:
        answers = _read_in_child(len(devices))
    except FactsNotRead as exc:
        _log.warning(f"[hardware facts] {exc}")
        if _reader_absent():
            # stamped once for this engine and library version: the next launch starts no child; a new engine or
            # library version, or a library that gains the reader, reads again (`_stamped`)
            profile["facts_read"] = {"engine": _engine_version(), "library": _library_version(), "read": False,
                                    "reason": str(exc)}
        return profile
    for index, (device, answer) in enumerate(zip(devices, answers)):
        if "refused" in answer:
            _log.warning(f"[hardware facts] device {index}: the library refused its facts by name: {answer['refused']}")
            device.pop("facts", None)
            continue
        device["facts"] = answer["facts"]
        _log_facts(index, answer["facts"])
    profile["facts_read"] = _engine_version()
    return profile


def _library_version() -> str:
    """The installed nbxtensor's version ("none" when it is not installed): a marker stamped under one library version
    is read again under another, which may have gained the reader."""
    try:
        from importlib.metadata import version
        return version("nbxtensor")
    except Exception:  # noqa: BLE001 — not installed / no metadata: that is the value the marker records
        return "none"


def _reader_absent() -> bool:
    """True when THIS process's library offers no facts reader (a cheap import check, no child, no driver)."""
    try:
        _library_reader()
    except FactsNotRead:
        return True
    return False


def _stamped(profile: Dict[str, Any]) -> bool:
    """The profile needs no read: stamped by this engine version, or marked `read: false` by it while the library
    still has no reader."""
    mark = profile.get("facts_read")
    if isinstance(mark, dict):
        return (mark.get("engine") == _engine_version() and mark.get("library") == _library_version()
                and mark.get("read") is False and _reader_absent())
    return mark == _engine_version()


def complete(profile: Dict[str, Any]) -> bool:
    """An older generated profile (no `facts_read`, or another engine version's): its devices read once, in place.
    True when the profile changed (the caller writes it atomically)."""
    if _stamped(profile) or not profile.get("devices"):
        return False
    before = profile.get("facts_read")
    stamp(profile)
    return profile.get("facts_read") != before


def device_memory_budget_bytes(index: int = 0) -> Optional[int]:
    """The memory device `index` may hold, read by the library in this process (Metal's working set): None when its
    backend answers no such fact or refuses it by name (said); FactsNotRead when the library has no reader."""
    answer = _read_one(_library_reader(), index)
    if "refused" in answer:
        _log.warning(f"[hardware facts] device {index}: memory budget refused by the library: {answer['refused']}")
        return None
    entry = answer["facts"].get("device_memory_budget_bytes")
    return int(entry["value"]) if entry else None


# ---------------------------------------------------------------------------------------------------------------------
# The facts in force (the hardware profile loaded) and the resolution of a vendor file
# ---------------------------------------------------------------------------------------------------------------------

_IN_FORCE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_TOKEN = [0]
_SAID: set = set()


def token() -> int:
    """Changes whenever the facts in force change: the loader's resolved files are cached under it."""
    return _TOKEN[0]


def forget() -> None:
    """No facts in force (a test; a process that loads another profile declares again)."""
    _IN_FORCE.clear()
    _TOKEN[0] += 1


def declare(devices: Iterable[Dict[str, Any]]) -> None:
    """The devices of the hardware profile loaded (its YAML `devices:` entries): each one's read facts and memory, by
    the vendor file that describes it. Devices of one file that read different values of a fact give that file none
    (said). Called by both prism loaders."""
    from neurobrix.core.config.loader import UnsupportedArchitectureError, vendor_profile_for_device
    by_file: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for d in devices or []:
        if not isinstance(d, dict):
            continue
        vendor = str(getattr(d.get("brand"), "value", d.get("brand")) or "")
        try:
            stem = vendor_profile_for_device(vendor, d.get("architecture"), d.get("compute_capability"),
                                             model=d.get("model") or d.get("name"))
        except (UnsupportedArchitectureError, OSError, ValueError):
            continue
        entry = by_file.setdefault((vendor, stem), {"facts": {}, "memory_bytes": None, "conflict": set()})
        facts = {k: v for k, v in (d.get("facts") or {}).items() if isinstance(v, dict) and "value" in v}
        for key, fact in facts.items():
            seen = entry["facts"].get(key)
            if seen is not None and seen["value"] != fact["value"]:
                entry["conflict"].add(key)
            entry["facts"].setdefault(key, fact)
        _take_measured(entry, d.get("measured"))
        budget = facts.get("device_memory_budget_bytes", {}).get("value")
        nbytes = int(budget) if budget else (int(d["memory_mb"]) << 20 if d.get("memory_mb") else None)
        if nbytes:
            entry["memory_bytes"] = nbytes if entry["memory_bytes"] is None else min(entry["memory_bytes"], nbytes)
    for (vendor, stem), entry in by_file.items():
        for key in entry.pop("conflict"):
            entry["facts"].pop(key, None)
            entry["measured"].pop(key.partition("memory.")[2], None)
            _say_once(f"{vendor}/{stem}: its devices read or measured different {key}: not taken from them")
    _IN_FORCE.clear()
    _IN_FORCE.update(by_file)
    _TOKEN[0] += 1


def _take_measured(entry: Dict[str, Any], measured: Any) -> None:
    """Into a vendor file's facts in force (`entry`): the measured-once keys a device's `measured.memory` holds; two
    devices of one file that measured different values give it none (said by `declare`, as for a read fact)."""
    kept = entry.setdefault("measured", {})
    for leaf, value in ((measured or {}).get("memory") or {}).items() if isinstance(measured, dict) else ():
        if f"memory.{leaf}" not in MEASURED_KEYS:
            continue
        if leaf in kept and kept[leaf] != value:
            entry["conflict"].add(f"memory.{leaf}")
        kept.setdefault(leaf, value)


def declared(profile: Any) -> Any:
    """`declare` the devices of a hardware profile just parsed, and hand the profile back (the prism loaders' one line)."""
    declare(((profile or {}).get("devices") or []) if isinstance(profile, dict) else [])
    return profile


def _say_once(message: str) -> None:
    if message not in _SAID:
        _SAID.add(message)
        _log.warning(f"[hardware facts] {message}")


@lru_cache(maxsize=1)
def policies() -> Dict[str, Dict[str, Any]]:
    """`config/vendors/policies.yml`, parsed once (a copy is never handed out: read only)."""
    import yaml
    return yaml.safe_load(POLICIES.read_text()) or {}


def _value(cfg: Dict[str, Any], dotted: str) -> Tuple[bool, Any]:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _set(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = cfg
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _policy_value(policy: Dict[str, Any], platform: Optional[str], memory_bytes: Optional[int]) -> Tuple[bool, Any]:
    if "per_platform" in policy:
        table = policy["per_platform"] or {}
        return (platform in table, table.get(platform))
    if "fraction_of_device_memory" in policy:
        if not memory_bytes:
            return False, None
        return True, int(float(policy["fraction_of_device_memory"]) * int(memory_bytes))
    raise ValueError(f"policies.yml: a policy of no known form: {policy!r}")


def resolve(vendor: str, stem: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Vendor file `vendor/stem` (both halves merged, `cfg`, not edited) resolved with the facts in force and the
    policies: stated > read > measured once > the library's launch facts > policy. A copy."""
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    out = copy.deepcopy(cfg)
    entry = _IN_FORCE.get((vendor, stem)) or {}
    for fact, key in VENDOR_KEY.items():
        read = (entry.get("facts") or {}).get(fact)
        if read is None:
            continue
        stated, value = _value(out, key)
        if not stated:
            _set(out, key, read["value"])
        elif value != read["value"]:
            _say_once(f"{vendor}/{stem}: {key} stated {value!r} (kept), read {read['value']!r} "
                      f"from {read['source']}")
    for leaf, value in (entry.get("measured") or {}).items():
        if not _value(out, f"memory.{leaf}")[0]:
            _set(out, f"memory.{leaf}", copy.deepcopy(value))
    backend = BACKEND_OF_VENDOR.get(vendor)
    for fact, key in LAUNCH_KEY.items():
        launch = None if _value(out, key)[0] else _launch_fact(backend, fact)
        if launch is not None:
            _set(out, key, launch["value"])
    platform = PLATFORM_OF_VENDOR.get(vendor)
    for key, policy in policies().items():
        if _value(out, key)[0]:
            continue
        applies, value = _policy_value(policy, platform, entry.get("memory_bytes"))
        if applies:
            _set(out, key, value)
    return out


def source_of(vendor: str, cfg: Dict[str, Any], key: str) -> Optional[str]:
    """Where key `key` of a vendor file of `vendor` (both halves merged, unresolved: `cfg`) resolves on a machine of its
    platform: "stated", "read" (the library's reader answers that fact on the platform's backend, or its backend table states
    how it launches there), "measured" (a first-launch probe measures it once on the platform: `MEASURED_ONCE`),
    "policy", or None (refused)."""
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    if _value(cfg, key)[0]:
        return "stated"
    platform, backend = PLATFORM_OF_VENDOR.get(vendor), BACKEND_OF_VENDOR.get(vendor)
    fact = next((f for f, k in VENDOR_KEY.items() if k == key), None)
    if fact is not None and backend and fact in answered(backend):
        return "read"
    launch = next((f for f, k in LAUNCH_KEY.items() if k == key), None)
    if launch is not None and _launch_fact(backend, launch) is not None:
        return "read"
    if any(key in probe["keys"] and platform in probe["platforms"] for probe in MEASURED_ONCE.values()):
        return "measured"
    policy = policies().get(key)
    if policy is not None:
        if "per_platform" in policy and platform in (policy["per_platform"] or {}):
            return "policy"
        if "fraction_of_device_memory" in policy and backend is not None:
            return "policy"     # a running accelerator always knows its memory (read, else its profile's)
    return None


def measurements_owed(device: Dict[str, Any], measured: Optional[Dict[str, Any]]) -> List[str]:
    """The probes of `MEASURED_ONCE` a device of a generated profile (its YAML entry) still owes: its platform has the
    probe, and one of the probe's keys resolves nowhere in its vendor file (stated, read, policy) nor in the device's
    `measured` block. [] for a device with no vendor file (refused elsewhere, by its own reader)."""
    from neurobrix.core.config.loader import UnsupportedArchitectureError, vendor_config_for_device
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    vendor = str(getattr(device.get("brand"), "value", device.get("brand")) or "")
    try:
        cfg = vendor_config_for_device(vendor, device.get("architecture"), device.get("compute_capability"),
                                       model=device.get("model") or device.get("name"))
    except (UnsupportedArchitectureError, OSError, ValueError):
        return []
    kept = (measured or {}).get("memory") or {}
    platform = PLATFORM_OF_VENDOR.get(vendor)
    return [name for name, probe in MEASURED_ONCE.items() if platform in probe["platforms"]
            and any(not _value(cfg, k)[0] and k.partition("memory.")[2] not in kept for k in probe["keys"])]
