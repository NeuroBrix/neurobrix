"""THE TRITON BRANCH's hardware facts: read from the machine's driver once at first launch through the library, and
the Triton branch's resolution of a vendor-file key, which is the library's (`nbxtensor.device.device_files().merged`).
Its twin, `neurobrix/pytorch/prism/hardware_facts.py`, reads the same facts with torch's own calls and resolves them by
its own twin of the rule, for the PyTorch branch, which never reaches the library (red line 34).

ONE READER. The library owns the driver ABI: `nbxtensor.device.device_facts().read(device_index)` answers, for the device
at that index, three maps of `{fact: entry}`: `facts`, each `{"value": int|bool, "source": the driver call}`;
`documented`, a backend value no driver call answers (`source`: `documented:<vendor URL>`, logged UNVERIFIED);
`refused`, a fact the backend offers whose call failed here, `{"why", "source"}`, refused per fact (the others are
still read). A fact the backend does not offer is in none of them. A device the library cannot read at all is refused
whole by its named refusal (`DeviceFactUnreadable`); any other error of the library propagates. This module is the
Triton branch's one caller: the Triton autodetect calls it (one line each).

WRITTEN ONCE. At first launch every device of the generated hardware profile gains a `facts:` block (read),
`facts_documented:` and `facts_refused:` (each refused fact with its reason), the profile is stamped
`facts_read: <engine version>`, and each fact is logged once (`stamp`). When the library sees no GPU backend at all
(every device refused whole with backend `none`) while the profile lists devices, nothing is written: the profile is
refused by name (`AcceleratorUnseen`), never written without its devices' facts. An older profile, or one stamped by
another engine version, is completed once through autodetect's `_complete_measured_fields` (`complete`). The read runs
in a child process: whatever context the driver creates to answer stays out of the process that plans.

RESOLVED ONCE, BY THE LIBRARY. A vendor-file key (`config/vendors/<vendor>/<name>.yml` merged with the library's half)
resolves through `device_files.merged`:
  stated in the device's file  >  read from the machine (this block)  >  measured once  >  how the library launches
  >  documented  >  policy (`config/vendors/policies.yml`, in the library's forms)  >  refused by name by its reader.
A readable fact is stated in a vendor file only where it was MEASURED on a card of that family (the readable facts
written from documentation for a family never run were deleted, so the read wins there); a stated value that differs
from the read is kept and the library says the mismatch once as a WARNING naming both. The loader applies the
resolution of the branch this process runs to every vendor file it hands out (`core/config/loader.py`, through the
branch door; in a process that chose no branch, the twin the facts were declared to), with the facts of the hardware
profile loaded (`declare`, through `core/config/loader.declare_facts`, called by the Triton prism loader)."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

_log = logging.getLogger(__name__)

#: The facts the library's reader answers (the 1815 contract, agreed with the library), by their profile key names.
FACT_KEYS = ("state_page_granule_bytes", "unified_memory", "shared_memory_per_block_bytes", "compute_units",
             "vmm_granularity_bytes", "device_memory_budget_bytes", "max_buffer_bytes")

#: The library backend a platform's devices run on (`nbxtensor.device`' keys, and a `per_backend`
#: policy's). The host CPU has none: it reads nothing from a driver.
BACKEND_OF_PLATFORM = {"cuda": "cuda", "rocm": "hip", "xpu": "xpu", "mps": "metal"}

#: The three maps of the library's answer for one device, and the device-profile block each is written to.
ANSWER_BLOCKS = {"facts": "facts", "documented": "facts_documented", "refused": "facts_refused"}

#: The vendor-file keys MEASURED ONCE on the machine (design 1815 §5; RL15: once, announced, kept), by probe: the
#: platforms whose probe exists (`pytorch/prism/facts_probe.measure_compiled_memory`, at the first --compiled launch, in
#: a child) and the keys it measures together, the PyTorch twin's table. Kept per device in the generated profile:
#: `measured.memory.<leaf>` (the value) and `measured.memory_source.<leaf>`; resolved after the read facts, before the
#: policies. Until measured a key stays absent and its reader does what it does today (refused or uncertified, by name).
MEASURED_ONCE = {
    "op_workspace": {"keys": ("memory.compiled_op_workspace",), "platforms": frozenset({"cuda", "rocm", "xpu"})},
    "conv3d_workspace": {"keys": ("memory.compiled_conv3d_workspace_input_fraction",
                                  "memory.compiled_conv3d_workspace_floor_bytes"),
                         "platforms": frozenset({"cuda", "rocm", "xpu"})},
    "private_reserve": {"keys": ("memory.compiled_private_reserve_mb",), "platforms": frozenset({"mps"})},
    # what the driver holds for the compiled engine's captured decode step outside torch's allocator (instantiated
    # graphs, the capture stream): a base and a cost per captured node, on the platforms whose torch drives sequence
    # graphs (`sequence_graph._graph_module`)
    "sequence_graph_driver": {"keys": ("memory.compiled_sequence_graph_driver_mb",
                                       "memory.compiled_sequence_graph_driver_kb_per_node"),
                              "platforms": frozenset({"cuda", "rocm"})},
}
MEASURED_KEYS = frozenset(k for probe in MEASURED_ONCE.values() for k in probe["keys"])

NOT_READ = "facts not read: this nbxtensor has no device_facts.read"
#: This branch's own completion marker on the generated profile (its blocks: `ANSWER_BLOCKS`): the PyTorch twin writes
#: its own, `torch_facts:` and `torch_facts_read`, in the same file, from torch's reads.
MARK = "facts_read"
POLICIES = Path(__file__).resolve().parents[2] / "config" / "vendors" / "policies.yml"     # engine data


class FactsNotRead(RuntimeError):
    """The library offers no facts reader (or answered outside the contract): nothing is read, nothing is guessed."""


class AcceleratorUnseen(RuntimeError):
    """The machine lists devices the library sees no GPU backend for (ZERO FALLBACK): no hardware profile is written
    without their facts, and the refusal names the library's own words."""


#: the backend the library names in its whole refusal of a device when no GPU backend is in force
NO_BACKEND = "none"


# ---------------------------------------------------------------------------------------------------------------------
# Reading (first launch)
# ---------------------------------------------------------------------------------------------------------------------

def _library_reader():
    try:
        from nbxtensor import device as _nbx_device
        device_facts = _nbx_device.device_facts()
    except ImportError as exc:
        raise FactsNotRead(f"{NOT_READ} ({exc})") from exc
    reader = getattr(device_facts, "read", None)
    if reader is None:
        raise FactsNotRead(NOT_READ)
    return reader


def _refusal():
    """The library's named refusal of a device's facts (`device_facts.DeviceFactUnreadable`)."""
    from nbxtensor import device as _nbx_device
    return _nbx_device.device_facts().DeviceFactUnreadable


def _checked(index: int, answer: Any) -> Dict[str, Dict[str, Any]]:
    """The library's answer for one device, held to the contract: `facts` and `documented`, each fact a known key with
    its value and source; `refused`, each a known key with why."""
    if not isinstance(answer, dict) or set(answer) - set(ANSWER_BLOCKS):
        raise FactsNotRead(f"device_facts.read({index}) answered {answer!r:.200}, outside the contract "
                           f"{{facts, documented, refused}} of {FACT_KEYS}")
    out: Dict[str, Dict[str, Any]] = {part: {} for part in ANSWER_BLOCKS}
    for part in ANSWER_BLOCKS:
        for key, entry in (answer.get(part) or {}).items():
            if key not in FACT_KEYS:
                raise FactsNotRead(f"device_facts.read({index}) answered {part} {key!r}, a fact outside the contract "
                                   f"{FACT_KEYS}")
            if part == "refused":
                if not isinstance(entry, dict) or not entry.get("why"):
                    raise FactsNotRead(f"device_facts.read({index}) refused {key!r} without why: {entry!r}")
                out[part][key] = {"why": str(entry["why"]), "source": str(entry.get("source") or "")}
                continue
            if not isinstance(entry, dict) or "value" not in entry or not entry.get("source"):
                raise FactsNotRead(f"device_facts.read({index}) answered {part} {key!r} without its value and source: "
                                   f"{entry!r}")
            out[part][key] = {"value": entry["value"], "source": str(entry["source"])}
    return out


def _read_one(reader, index: int) -> Dict[str, Any]:
    """One device's answer held to the contract, or `{"unread": why, "backend": the backend the refusal names}` when
    the library refuses the device whole by its named refusal. Any other error of the library propagates: it is a
    bug, never a refusal."""
    try:
        return _checked(index, reader(int(index)))
    except _refusal() as exc:
        return {"unread": f"{type(exc).__name__}: {exc}", "backend": str(getattr(exc, "backend", ""))}


def read_here(count: int) -> List[Dict[str, Any]]:
    """For devices 0..count-1, in THIS process: `{"facts", "documented", "refused"}` per device, or `{"unread": why}`
    for a device the library refused whole by name. Raises FactsNotRead when the library has no reader."""
    reader = _library_reader()
    return [_read_one(reader, index) for index in range(int(count))]


_CHILD = ("import json, sys\n"
          "from neurobrix.triton.prism import hardware_facts as h\n"
          "try:\n"
          "    print(json.dumps({'devices': h.read_here(int(sys.argv[1]))}))\n"
          "except h.FactsNotRead as exc:\n"
          "    print(json.dumps({'not_read': str(exc)}))\n")


def _read_in_child(count: int) -> List[Dict[str, Any]]:
    """`read_here` in a child process of this interpreter (the driver's context stays there). The child answers its
    devices or the library's named `not_read` (FactsNotRead here); a child that exits otherwise met an error of the
    library, never a refusal: it propagates (RuntimeError), as it would in this process (`_read_one`)."""
    try:
        r = subprocess.run([sys.executable, "-c", _CHILD, str(int(count))], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FactsNotRead(f"facts not read: the reading child did not run ({exc})") from exc
    if r.returncode != 0:
        raise RuntimeError(f"the hardware facts' reading child failed (exit {r.returncode}), an error of the library "
                           f"and not its named refusal: {(r.stderr or r.stdout).strip()[-400:]}")
    lines = [line for line in r.stdout.strip().splitlines() if line.startswith("{")]
    if not lines:
        raise FactsNotRead(f"facts not read: the reading child answered nothing: {r.stdout.strip()[-400:]}")
    answer = json.loads(lines[-1])
    if "not_read" in answer:
        raise FactsNotRead(answer["not_read"])
    return answer["devices"]


def _engine_version() -> str:
    from neurobrix import __version__
    return str(__version__)


def _log_facts(index: int, answer: Dict[str, Dict[str, Any]]) -> None:
    for key, entry in answer["facts"].items():
        _log.info(f"[hardware facts] device {index}: {key} = {entry['value']}  <- {entry['source']}")
    for key, entry in answer["documented"].items():
        _log.info(f"[hardware facts] device {index}: {key} = {entry['value']}  <- {entry['source']} "
                  f"(documented constant, UNVERIFIED)")
    for key, entry in answer["refused"].items():
        _log.warning(f"[hardware facts] device {index}: {key} refused by the library ({entry['source']}): "
                     f"{entry['why']}")


def stamp(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Read the facts of every device of a generated `profile` and write them in: per device a `facts:` block (read),
    `facts_documented:` and `facts_refused:` (each refused fact with its reason), and the profile's
    `facts_read: <engine version>`; each fact logged once. When the library has no reader, the profile is marked
    `facts_read: {engine, library, read: false, reason}` (said by name; no child is started again by this engine and
    library version). When the library sees no GPU backend for any device, raises AcceleratorUnseen and writes
    nothing. Returns `profile`."""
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
            profile[MARK] = {"engine": _engine_version(), "library": _library_version(), "read": False,
                             "reason": str(exc)}
        return profile
    if all(answer.get("backend") == NO_BACKEND for answer in answers):
        models = ", ".join(sorted({str(d.get("model") or d.get("brand") or "a device") for d in devices}))
        raise AcceleratorUnseen(f"ZERO FALLBACK: the library sees no GPU backend on this machine's {models} "
                                f"({answers[0]['unread']}): no hardware profile is written without its devices' facts. "
                                f"`neurobrix doctor` reports the GPU driver this machine runs.")
    for index, (device, answer) in enumerate(zip(devices, answers)):
        for block in ANSWER_BLOCKS.values():
            device.pop(block, None)
        if "unread" in answer:
            _log.warning(f"[hardware facts] device {index}: the library refused its facts by name: {answer['unread']}")
            continue
        for part, block in ANSWER_BLOCKS.items():
            if answer.get(part):
                device[block] = answer[part]
        _log_facts(index, answer)
    profile[MARK] = _engine_version()
    return profile


def _library_version() -> str:
    """The installed nbxtensor's version ("none" when it is not installed): a marker stamped under one library version
    is read again under another, which may have gained the reader."""
    try:
        from importlib.metadata import version
        return version("nbxtensor")
    except Exception:  # noqa: BLE001 - not installed / no metadata: that is the value the marker records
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
    mark = profile.get(MARK)
    if isinstance(mark, dict):
        return (mark.get("engine") == _engine_version() and mark.get("library") == _library_version()
                and mark.get("read") is False and _reader_absent())
    return mark == _engine_version()


def complete(profile: Dict[str, Any]) -> bool:
    """An older generated profile (no `facts_read`, or another engine version's): its devices read once, in place.
    An Intel device the PyTorch side detected carries no largest single allocation (torch.xpu states none): the bound
    of this engine's arena is asked of Level Zero, the device matched by its runtime index and its PCI id (one not
    matched stays without it: the loader refuses a unified one by name). True when the profile changed (the caller
    writes it atomically)."""
    intel = [d for d in profile.get("devices") or [] if d.get("brand") == "intel" and "max_allocation_mb" not in d]
    if intel:
        from nbxtensor.device import level_zero as _level_zero
        level_zero = _level_zero()
        ze = level_zero.gpu_facts() or []
        for d in (d for d in intel if isinstance(d.get("index"), int) and d["index"] < len(ze)):
            if str(d.get("pci_id")).endswith(f":{ze[d['index']]['pci_device_id']:04x}"):
                d["max_allocation_mb"] = ze[d["index"]]["max_allocation_bytes"] >> 20
    allocated = any("max_allocation_mb" in d for d in intel)
    if _stamped(profile) or not profile.get("devices"):
        return allocated
    before = profile.get(MARK)
    stamp(profile)
    return profile.get(MARK) != before or allocated


def device_memory_budget_bytes(index: int = 0) -> int:
    """The memory device `index` may hold, read by the library in this process (Metal's working set). Refused by name
    (ZERO FALLBACK) when its backend answers no such fact or refuses it, FactsNotRead when the library has no reader:
    the host's RAM is not that budget."""
    answer = _read_one(_library_reader(), index)
    why = answer.get("unread") or (answer["refused"].get("device_memory_budget_bytes") or {}).get("why")
    entry = None if why else answer["facts"].get("device_memory_budget_bytes")
    if entry is None:
        raise RuntimeError(f"ZERO FALLBACK: the memory the GPU may hold (device {index}: Metal's "
                           f"recommendedMaxWorkingSetSize on Apple silicon, read by nbxtensor) cannot be read "
                           f"({why or 'the library answers no such fact'}): the host's RAM is not that budget. On a "
                           f"Mac, `python -m nbxtensor install-metal` installs pyobjc-framework-Metal, which this reading "
                           f"needs; then run again to generate the hardware profile.")
    return int(entry["value"])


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


def declare(devices: Iterable[Dict[str, Any]], file_of: Callable[..., str]) -> None:
    """The devices of the hardware profile loaded (its YAML `devices:` entries): each one's read, documented and refused
    facts and its memory, by
    the vendor file that describes it (`file_of(vendor, architecture, compute_capability, model=...)`: its stem, the
    loader's `vendor_profile_for_device`; a device it refuses, OSError or ValueError, the loader's
    UnsupportedArchitectureError included, is left out). Devices of one file that read different values of a fact give
    that file none (said). Called by the Triton prism loader."""
    by_file: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for d in devices or []:
        if not isinstance(d, dict):
            continue
        vendor = str(getattr(d.get("brand"), "value", d.get("brand")) or "")
        try:
            stem = file_of(vendor, d.get("architecture"), d.get("compute_capability"),
                           model=d.get("model") or d.get("name"))
        except (OSError, ValueError):          # UnsupportedArchitectureError is a FileNotFoundError
            continue
        entry = by_file.setdefault((vendor, stem), {"facts": {}, "documented": {}, "refused": {}, "memory_bytes": None,
                                                    "conflict": set()})
        facts = {k: v for k, v in (d.get("facts") or {}).items() if isinstance(v, dict) and "value" in v}
        for key, fact in facts.items():
            seen = entry["facts"].get(key)
            if seen is not None and seen["value"] != fact["value"]:
                entry["conflict"].add(key)
            entry["facts"].setdefault(key, fact)
        for key, doc in (d.get("facts_documented") or {}).items():
            if isinstance(doc, dict) and "value" in doc:
                entry["documented"].setdefault(key, doc)
        for key, why in (d.get("facts_refused") or {}).items():
            if isinstance(why, dict):
                entry["refused"].setdefault(key, why)
        _take_measured(entry, d.get("measured"))
        budget = facts.get("device_memory_budget_bytes", {}).get("value")
        nbytes = int(budget) if budget else (int(d["memory_mb"]) << 20 if d.get("memory_mb") else None)
        if nbytes:
            entry["memory_bytes"] = nbytes if entry["memory_bytes"] is None else min(entry["memory_bytes"], nbytes)
    for (vendor, stem), entry in by_file.items():
        devices, held = entry.pop("devices"), entry.pop("measured_by")
        for leaf in sorted(leaf for leaf, count in held.items() if count < devices):
            entry["measured"].pop(leaf)
            _say_once(f"{vendor}/{stem}: memory.{leaf} was measured on some of its devices only: not taken for the "
                      f"others")
        for key in entry.pop("conflict"):
            entry["facts"].pop(key, None)
            entry["measured"].pop(key.partition("memory.")[2], None)
            _say_once(f"{vendor}/{stem}: its devices read or measured different {key}: not taken from them")
    _IN_FORCE.clear()
    _IN_FORCE.update(by_file)
    _TOKEN[0] += 1


def _take_measured(entry: Dict[str, Any], measured: Any) -> None:
    """Into a vendor file's facts in force (`entry`): the measured-once keys a device's `measured.memory` holds; two
    devices of one file that measured different values give it none (said by `declare`, as for a read fact), and nor
    does a key some of its devices did not measure (another card model of the file: it is never priced with this
    one's measure; said by `declare`)."""
    kept, held = entry.setdefault("measured", {}), entry.setdefault("measured_by", {})
    entry["devices"] = entry.get("devices", 0) + 1
    for leaf, value in ((measured or {}).get("memory") or {}).items() if isinstance(measured, dict) else ():
        if f"memory.{leaf}" not in MEASURED_KEYS:
            continue
        if leaf in kept and kept[leaf] != value:
            entry["conflict"].add(f"memory.{leaf}")
        kept.setdefault(leaf, value)
        held[leaf] = held.get(leaf, 0) + 1


def _say_once(message: str) -> None:
    if message not in _SAID:
        _SAID.add(message)
        _log.warning(f"[hardware facts] {message}")


@lru_cache(maxsize=1)
def policies() -> Dict[str, Dict[str, Any]]:
    """`config/vendors/policies.yml`, parsed once, in the library's policy forms (a copy is never handed out: read
    only)."""
    import yaml
    return yaml.safe_load(POLICIES.read_text(encoding="utf-8")) or {}


def resolve(vendor: str, stem: str, cfg: Dict[str, Any], platform: Optional[str]) -> Dict[str, Any]:
    """Vendor file `vendor/stem` (both halves merged, `cfg`, not edited) of a device of `platform` (cuda, rocm, xpu,
    mps, cpu) resolved by the library (`device_files.merged`) with the facts in force and the policies: stated > read >
    measured once > how the library launches > documented > policy. A copy; what the library says of it (a stated value
    the driver reads otherwise) names the vendor file `vendor/stem`, as the PyTorch twin's does.

    The memory a fraction policy applies to is the least of the file's devices' (each one's read
    `device_memory_budget_bytes`, else the memory its profile declares), handed to the library as that fact."""
    from nbxtensor import device as _nbx_device
    device_files = _nbx_device.device_files()
    entry = _IN_FORCE.get((vendor, stem)) or {}
    facts = dict(entry.get("facts") or {})
    if entry.get("memory_bytes"):
        facts["device_memory_budget_bytes"] = {"value": int(entry["memory_bytes"]),
                                               "source": "the least memory of the file's devices: read, else declared "
                                                         "by its hardware profile"}
    answer = {"facts": facts, "documented": entry.get("documented") or {}, "refused": entry.get("refused") or {}}
    measured = {"memory": entry["measured"]} if entry.get("measured") else None
    return device_files.merged(cfg, answer, measured, policies(), backend=BACKEND_OF_PLATFORM.get(platform),
                               where=f"{vendor}/{stem}")


def merge_vendor_file(vendor: str, stem: str, engine_half: Dict[str, Any]) -> Dict[str, Any]:
    """Merge the library's device YAML half with `engine_half` for `vendor/stem`."""
    from nbxtensor import device as _nbx_device
    df = _nbx_device.device_files()
    return df.merge(df.read(vendor, stem), engine_half, f"{vendor}/{stem}: ")
