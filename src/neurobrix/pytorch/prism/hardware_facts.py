"""THE PYTORCH BRANCH's hardware facts: read with torch's own calls once at first launch, and the PyTorch branch's
resolution of a vendor-file key. The twin of `neurobrix/triton/prism/hardware_facts.py` (red line 8: the same rule once
per branch); this one never reaches nbxtensor, not in this process, not in its reading child (red line 34).

TORCH'S OWN READS. `torch.cuda.get_device_properties` (shared memory per block, multiprocessor count, total memory,
integrated: CUDA and ROCm), `torch.xpu.get_device_properties` (shared local memory, subslices, total memory,
integrated), `torch.mps.recommended_max_memory` (Metal's recommendedMaxWorkingSetSize). Each fact keeps the key of the
1815 contract and `{"value", "source"}`, `source` naming the torch call (`TORCH_SOURCES`). A fact torch has no call
for is absent by name (`NOT_IN_TORCH`: the page granule, the VMM granularity); a vendor file states it, else a policy
(`config/vendors/policies.yml`, engine data), else its reader refuses it by name.

WRITTEN ONCE. At first launch every device of the generated hardware profile gains a `facts:` block, the profile is
stamped `facts_read: <engine version>`, and each fact is logged once (`stamp`). The torch read runs in a child process
that loads this file alone (no engine, no library: `_CHILD`), so the CUDA context it opens stays out of the process that
plans. A torch that sees no accelerator stamps `facts_read: {engine, torch, read: false, reason}` once per engine and
torch version. An older profile is completed once through autodetect's `_complete_measured_fields` (`complete`).

RESOLVED ONCE. A vendor-file key resolves as
  stated in the device's file  >  read with torch (this block)  >  measured once  >  how torch launches  >  policy
  >  refused by name by its reader,
the rule the Triton twin resolves through the library (`nbxtensor.backend.device_files.merged`), kept here as this
branch's own twin fed by torch's reads; the policies are read in the same forms (`value`, `fraction_of_device_memory`,
`per_backend` keyed cuda, hip, xpu, metal). A stated value that differs from the read is kept and the mismatch is logged
as a WARNING naming both (`resolve`). The loader applies the resolution of the
branch this process runs to every vendor file it hands out (`core/config/loader.py`, through the branch door), with the
facts of the hardware profile loaded (`declare`, called by the PyTorch prism loader).

This module imports nothing of the engine or the library at its top: the standard library only, torch and yaml where
they are used."""
from __future__ import annotations

import copy
import json
import logging
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

_log = logging.getLogger(__name__)

#: The facts of the 1815 contract, by their profile key names (the Triton twin's).
FACT_KEYS = ("state_page_granule_bytes", "unified_memory", "shared_memory_per_block_bytes", "compute_units",
             "vmm_granularity_bytes", "device_memory_budget_bytes", "max_buffer_bytes")

#: The vendor-file key each read fact answers. The other facts are kept in the profile's `facts:` block only (the
#: device's memory budget feeds the policies stated as a fraction of it).
VENDOR_KEY = {"state_page_granule_bytes": "memory.state_page_granule_bytes",
              "shared_memory_per_block_bytes": "memory.max_shared_memory_per_block"}

#: The torch call that answers each fact, per platform (the field of the answer after the last dot). The shared memory
#: per block of a CUDA card is its opt-in maximum (cudaDevAttrMaxSharedMemoryPerBlockOptin, the figure the vendor files
#: state: 98304 on a V100, whose default 49152 is `shared_memory_per_block`); ROCm's is hipDeviceAttribute
#: MaxSharedMemoryPerBlock, which torch gives as `shared_memory_per_block`.
TORCH_SOURCES = {
    "cuda": {"unified_memory": "torch.cuda.get_device_properties.is_integrated",
             "shared_memory_per_block_bytes": "torch.cuda.get_device_properties.shared_memory_per_block_optin",
             "compute_units": "torch.cuda.get_device_properties.multi_processor_count",
             "device_memory_budget_bytes": "torch.cuda.get_device_properties.total_memory"},
    "rocm": {"unified_memory": "torch.cuda.get_device_properties.is_integrated",
             "shared_memory_per_block_bytes": "torch.cuda.get_device_properties.shared_memory_per_block",
             "compute_units": "torch.cuda.get_device_properties.multi_processor_count",
             "device_memory_budget_bytes": "torch.cuda.get_device_properties.total_memory"},
    "xpu": {"unified_memory": "torch.xpu.get_device_properties.is_integrated_gpu",
            "shared_memory_per_block_bytes": "torch.xpu.get_device_properties.local_mem_size",
            "compute_units": "torch.xpu.get_device_properties.gpu_subslice_count",
            "device_memory_budget_bytes": "torch.xpu.get_device_properties.total_memory"},
    "mps": {"device_memory_budget_bytes": "torch.mps.recommended_max_memory"},
}

#: The facts torch has no call for: absent on the PyTorch branch, said by name.
NOT_IN_TORCH = {
    "state_page_granule_bytes": "torch states no memory transaction, cache line or page granule of a device",
    "vmm_granularity_bytes": "torch exposes no cuMemGetAllocationGranularity / hipMemGetAllocationGranularity / "
                             "zeVirtualMemQueryPageSize",
}

#: How torch launches, by vendor-file key: eager PyTorch issues every op on the current stream (CUDA, ROCm), the
#: in-order queue (XPU) or the MPS command queue, in issue order, so a released page is written again only after the
#: reads already issued against it. A fact of torch on that platform, not of a chip (the Triton twin reads the
#: library's).
LAUNCH_KEY = {"async_release": "memory.async_release"}
TORCH_LAUNCH = {platform: {"async_release": {"value": False, "source": f"torch on {platform}: ops run in issue order "
                                                                      "on the current stream or queue"}}
                for platform in ("cuda", "rocm", "xpu", "mps")}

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

POLICIES = Path(__file__).resolve().parents[2] / "config" / "vendors" / "policies.yml"     # engine data
#: The backend a platform's devices run on: the keys of a `per_backend` policy (policies.yml). The host CPU has none.
BACKEND_OF_PLATFORM = {"cuda": "cuda", "rocm": "hip", "xpu": "xpu", "mps": "metal"}


class FactsNotRead(RuntimeError):
    """Torch answered no facts (no accelerator in its sight, or an answer outside the contract): nothing is read,
    nothing is guessed. `lasting` is True when the same torch would answer the same (no accelerator)."""


# ---------------------------------------------------------------------------------------------------------------------
# Reading (first launch), with torch only
# ---------------------------------------------------------------------------------------------------------------------

def _platform(torch) -> Optional[str]:
    """The accelerator platform this torch drives (cuda, rocm, xpu, mps), None when it sees none."""
    if torch.cuda.is_available():
        return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return None


def answered(platform: Optional[str]) -> frozenset:
    """The facts torch answers on `platform`."""
    return frozenset(TORCH_SOURCES.get(platform, {}))


def _launch_fact(platform: Optional[str], fact: str) -> Optional[Dict[str, Any]]:
    """`{value, source}` of how torch launches on `platform`, None where it states none (the host CPU)."""
    return (TORCH_LAUNCH.get(platform) or {}).get(fact)


def _props_facts(platform: str, props: Any) -> Dict[str, Any]:
    """The facts one torch answer gives (`props`: a device-properties object, or for MPS an object whose
    `recommended_max_memory` is torch.mps's answer): `{"facts": {key: {value, source}}, "unread": {key: why}}`. A field
    torch does not carry, or a size it answers as zero, is unread, said by name, never a default."""
    facts, unread = {}, {}
    for key, source in TORCH_SOURCES.get(platform, {}).items():
        value = getattr(props, source.rsplit(".", 1)[1], None)
        if key == "unified_memory" and isinstance(value, (bool, int)):
            facts[key] = {"value": bool(value), "source": source}
        elif isinstance(value, int) and not isinstance(value, bool) and value > 0:
            facts[key] = {"value": int(value), "source": source}
        else:
            unread[key] = f"{source} answered {value!r}"
    return {"facts": facts, "unread": unread}


def _torch_facts(torch, platform: str, index: int) -> Dict[str, Any]:
    """`_props_facts` of device `index` of `platform`, asked of torch in this process."""
    if platform in ("cuda", "rocm"):
        return _props_facts(platform, torch.cuda.get_device_properties(int(index)))
    if platform == "xpu":
        return _props_facts(platform, torch.xpu.get_device_properties(int(index)))
    if platform == "mps":
        class _Mps:
            recommended_max_memory = int(torch.mps.recommended_max_memory())
        return _props_facts(platform, _Mps)
    raise FactsNotRead(f"facts not read: no torch reader for platform {platform!r}")


def _checked(index: int, answer: Any) -> Dict[str, Dict[str, Any]]:
    """Torch's answer for one device, held to the contract: known keys, each `{value, source}`."""
    if not isinstance(answer, dict):
        raise FactsNotRead(f"the torch read of device {index} answered {type(answer).__name__}, not a mapping of facts")
    out = {}
    for key, entry in answer.items():
        if key not in FACT_KEYS:
            raise FactsNotRead(f"the torch read of device {index} answered {key!r}, a fact outside the contract "
                               f"{FACT_KEYS}")
        if not isinstance(entry, dict) or "value" not in entry or not entry.get("source"):
            raise FactsNotRead(f"the torch read of device {index} answered {key!r} without its value and source: "
                               f"{entry!r}")
        out[key] = {"value": entry["value"], "source": str(entry["source"])}
    return out


def _read_one(torch, platform: str, index: int) -> Dict[str, Any]:
    try:
        answer = _torch_facts(torch, platform, index)
        return {"facts": _checked(index, answer["facts"]), "unread": answer["unread"]}
    except FactsNotRead:
        raise
    except Exception as exc:  # noqa: BLE001 — torch's own refusal of that device, said as such
        return {"refused": f"{type(exc).__name__}: {exc}"}


def read_here(count: int) -> List[Dict[str, Any]]:
    """For devices 0..count-1 of this torch's platform, in THIS process: `{"facts", "unread"}` per device, or
    `{"refused": why}` for a device torch refused. Raises FactsNotRead (lasting) when torch sees no accelerator."""
    import torch
    platform = _platform(torch)
    if platform is None:
        exc = FactsNotRead(f"facts not read: torch {torch.__version__} sees no accelerator")
        exc.lasting = True
        raise exc
    return [_read_one(torch, platform, index) for index in range(int(count))]


#: The reading child: this file loaded alone, by its path (the engine's package and the library are never imported).
_CHILD = ("import importlib.util, json, sys\n"
          "spec = importlib.util.spec_from_file_location('_nbx_torch_facts', sys.argv[1])\n"
          "h = importlib.util.module_from_spec(spec)\n"
          "spec.loader.exec_module(h)\n"
          "try:\n"
          "    print(json.dumps({'devices': h.read_here(int(sys.argv[2]))}))\n"
          "except h.FactsNotRead as exc:\n"
          "    print(json.dumps({'not_read': str(exc), 'lasting': bool(getattr(exc, 'lasting', False))}))\n")


def _read_in_child(count: int) -> List[Dict[str, Any]]:
    """`read_here` in a child process of this interpreter, isolated (`-I`: no engine source path, no user site): the
    driver's context stays there, and nothing but this file and torch is loaded."""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", _CHILD, str(Path(__file__).resolve()), str(int(count))],
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FactsNotRead(f"facts not read: the reading child did not run ({exc})") from exc
    lines = [line for line in r.stdout.strip().splitlines() if line.startswith("{")]
    if r.returncode != 0 or not lines:
        raise FactsNotRead(f"facts not read: the reading child failed (exit {r.returncode}): "
                           f"{(r.stderr or r.stdout).strip()[-400:]}")
    answer = json.loads(lines[-1])
    if "not_read" in answer:
        exc = FactsNotRead(answer["not_read"])
        exc.lasting = bool(answer.get("lasting"))
        raise exc
    return answer["devices"]


def _engine_version() -> str:
    from neurobrix import __version__
    return str(__version__)


def _torch_version() -> str:
    """The installed torch's version, from its metadata (torch is not imported): a marker stamped under one torch is
    read again under another."""
    try:
        from importlib.metadata import version
        return version("torch")
    except Exception:  # noqa: BLE001 — not installed / no metadata: that is the value the marker records
        return "none"


def _log_facts(index: int, facts: Dict[str, Dict[str, Any]]) -> None:
    for key, entry in facts.items():
        _log.info(f"[hardware facts] device {index}: {key} = {entry['value']}  <- {entry['source']}")


def stamp(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Read the facts of every device of a generated `profile` with torch and write them in: a `facts:` block per device
    and the profile's `facts_read: <engine version>`; each fact logged once, each fact torch did not answer said. When
    torch sees no accelerator, the profile is marked `facts_read: {engine, torch, read: false, reason}` (said by name;
    no child is started again by this engine and torch version). Returns `profile`."""
    devices = [d for d in (profile.get("devices") or []) if isinstance(d, dict)]
    if not devices:
        return profile                      # a host with no device: nothing to read
    try:
        answers = _read_in_child(len(devices))
    except FactsNotRead as exc:
        _log.warning(f"[hardware facts] {exc}")
        if getattr(exc, "lasting", False):
            profile["facts_read"] = {"engine": _engine_version(), "torch": _torch_version(), "read": False,
                                     "reason": str(exc)}
        return profile
    for index, (device, answer) in enumerate(zip(devices, answers)):
        if "refused" in answer:
            _log.warning(f"[hardware facts] device {index}: torch refused its facts: {answer['refused']}")
            device.pop("facts", None)
            continue
        device["facts"] = answer["facts"]
        _log_facts(index, answer["facts"])
        for key, why in sorted((answer.get("unread") or {}).items()):
            _log.warning(f"[hardware facts] device {index}: {key} not read: {why}")
    profile["facts_read"] = _engine_version()
    return profile


def _stamped(profile: Dict[str, Any]) -> bool:
    """The profile needs no read: stamped by this engine version, or marked `read: false` by it under this torch."""
    mark = profile.get("facts_read")
    if isinstance(mark, dict):
        return (mark.get("engine") == _engine_version() and mark.get("torch") == _torch_version()
                and mark.get("read") is False)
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
    """The memory device `index` may hold, asked of torch in this process (on Apple silicon torch.mps.
    recommended_max_memory, Metal's recommendedMaxWorkingSetSize): None when torch sees no accelerator or does not
    answer it (said)."""
    import torch
    platform = _platform(torch)
    if platform is None:
        return None
    answer = _read_one(torch, platform, index)
    if "refused" in answer:
        _log.warning(f"[hardware facts] device {index}: memory budget refused by torch: {answer['refused']}")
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


def declare(devices: Iterable[Dict[str, Any]], file_of: Callable[..., str]) -> None:
    """The devices of the hardware profile loaded (its YAML `devices:` entries): each one's read facts and memory, by
    the vendor file that describes it (`file_of(vendor, architecture, compute_capability, model=...)`: its stem, the
    loader's `vendor_profile_for_device`; a device it refuses, OSError or ValueError, the loader's
    UnsupportedArchitectureError included, is left out). Devices of one file that read different values of a fact give
    that file none (said). Called by the PyTorch prism loader."""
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


def declared(profile: Any, file_of: Callable[..., str]) -> Any:
    """`declare` the devices of a hardware profile just parsed and hand the profile back (the prism loader's line)."""
    declare(((profile or {}).get("devices") or []) if isinstance(profile, dict) else [], file_of)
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


def _policy_value(key: str, policy: Dict[str, Any], backend: Optional[str],
                  memory_bytes: Optional[int]) -> Tuple[bool, Any]:
    """One policy as it applies here, in the forms the Triton twin's resolution (the library's) reads: `value`,
    `fraction_of_device_memory` (of the device's memory; not applied when none is known) or `per_backend` (not applied
    on a backend it does not name). Each states its `source`; a policy of no known form is refused by name."""
    if not isinstance(policy, dict) or not policy.get("source"):
        raise ValueError(f"policies.yml {key}: {policy!r} states no source (each policy says where it comes from)")
    if "value" in policy:
        return True, policy["value"]
    if "fraction_of_device_memory" in policy:
        if not memory_bytes:
            return False, None
        return True, int(float(policy["fraction_of_device_memory"]) * int(memory_bytes))
    if "per_backend" in policy:
        table = policy["per_backend"] or {}
        return (backend in table, table.get(backend))
    raise ValueError(f"policies.yml {key}: {policy!r} is none of value, fraction_of_device_memory, per_backend")


class DeviceKeyUnresolved(LookupError):
    """A key a caller requires that no level answers (`merged`): `key`, `where`, and `why` (what each level said). The
    twin of the library's refusal of the same name, said in the same words (this module never imports the library)."""

    def __init__(self, key: str, where: str, why: str) -> None:
        super().__init__(f"ZERO FALLBACK: {where}: {key} is stated in no device file, read from no driver, measured "
                         f"by no application, launched by no rule, documented by no vendor page and set by no policy "
                         f"({why})")
        self.key, self.where, self.why = key, where, why


def merged(file: Dict[str, Any], facts: Optional[Dict[str, Any]] = None, measured: Optional[Dict[str, Any]] = None,
           policies: Optional[Dict[str, Any]] = None, *, backend: Optional[str] = None,
           launch: Optional[Dict[str, Any]] = None, required=(), where: str = "the device's description") -> Dict[str, Any]:
    """THE PYTORCH BRANCH's twin of the library's resolution (`nbxtensor.backend.device_files.merged`, which this module
    never imports: red line 34), in the SAME order:

        stated in its file  >  read  >  measured once  >  how the branch launches  >  documented  >  policy
        >  absent (refused by name, `DeviceKeyUnresolved`, for a key in `required`).

    `file`: the description (both halves merged; not edited). `facts`: `{"facts", "documented", "refused"}`, each
    `{fact: entry}` (torch reads no documented value today; the rank is kept). `measured`: `{"memory": {leaf: value}}`,
    each measured key taken whole. `launch`: `{fact: {value, source}}`, how this branch launches on the device (torch's
    issue order, `TORCH_LAUNCH`). `backend`: the backend a `per_backend` policy is keyed by. A stated value that differs
    from the read is kept and the difference said once. Held to the library's by
    tests/unit/config/test_the_two_resolutions_resolve_one_table_alike.py. A copy."""
    out = copy.deepcopy(dict(file or {}))
    answer = facts or {}
    read_facts, documented, refused = (answer.get(k) or {} for k in ("facts", "documented", "refused"))
    stated = {key for key in VENDOR_KEY.values() if _value(out, key)[0]}
    for fact, key in VENDOR_KEY.items():                            # read
        entry = read_facts.get(fact)
        if entry is None:
            continue
        if key in stated:
            value = _value(out, key)[1]
            if value != entry["value"]:
                _say_once(f"{where}: {key} stated {value!r} (kept), read {entry['value']!r} from {entry['source']}")
            continue
        _set(out, key, copy.deepcopy(entry["value"]))
    for section, leaves in (measured or {}).items():                # measured once
        for leaf, value in (leaves or {}).items():
            if not _value(out, f"{section}.{leaf}")[0]:
                _set(out, f"{section}.{leaf}", copy.deepcopy(value))
    for fact, key in LAUNCH_KEY.items():                            # how the branch launches
        entry = (launch or {}).get(fact)
        if entry is not None and not _value(out, key)[0]:
            _set(out, key, entry["value"])
    for fact, key in VENDOR_KEY.items():                            # documented
        entry = documented.get(fact)
        if entry is not None and not _value(out, key)[0]:
            _set(out, key, copy.deepcopy(entry["value"]))
    budget = (read_facts.get("device_memory_budget_bytes") or {}).get("value")
    for key, policy in (policies or {}).items():                    # policy
        if _value(out, key)[0]:
            continue
        applies, value = _policy_value(key, policy, backend, budget)
        if applies:
            _set(out, key, copy.deepcopy(value))
    for key in required:
        if not _value(out, key)[0]:
            fact = next((f for f, k in VENDOR_KEY.items() if k == key), None)
            said = refused.get(fact) or refused.get("*")
            why = (f"the driver refused it: {said['why']}" if said else
                   "no fact read answers it" if fact else "no level answers this key")
            raise DeviceKeyUnresolved(key, where, why)
    return out


def resolve(vendor: str, stem: str, cfg: Dict[str, Any], platform: Optional[str]) -> Dict[str, Any]:
    """Vendor file `vendor/stem` (both halves merged, `cfg`, not edited) of a device of `platform` (cuda, rocm, xpu,
    mps, cpu) resolved by this branch's twin of the rule (`merged`) with the facts in force and the policies: stated >
    read with torch > measured once > how torch launches > documented > policy. A copy.

    The memory a fraction policy applies to is the least of the file's devices' (each one's read
    `device_memory_budget_bytes`, else the memory its profile declares), handed to `merged` as that fact."""
    entry = _IN_FORCE.get((vendor, stem)) or {}
    facts = dict(entry.get("facts") or {})
    if entry.get("memory_bytes"):
        facts["device_memory_budget_bytes"] = {"value": int(entry["memory_bytes"]),
                                               "source": "the least memory of the file's devices: read, else declared "
                                                         "by its hardware profile"}
    measured = {"memory": entry["measured"]} if entry.get("measured") else None
    return merged(cfg, {"facts": facts}, measured, policies(), backend=BACKEND_OF_PLATFORM.get(platform),
                  launch=TORCH_LAUNCH.get(platform), where=f"{vendor}/{stem}")


def source_of(platform: Optional[str], cfg: Dict[str, Any], key: str) -> Optional[str]:
    """Where key `key` of a vendor file (both halves merged, unresolved: `cfg`) resolves on a machine of `platform` on
    the PyTorch branch: "stated", "read" (torch answers that fact on the platform, or states how it launches there),
    "measured" (a first-launch probe measures it once on the platform: `MEASURED_ONCE`), "policy", or None (refused)."""
    if _value(cfg, key)[0]:
        return "stated"
    accelerator = platform in TORCH_SOURCES
    fact = next((f for f, k in VENDOR_KEY.items() if k == key), None)
    if fact is not None and fact in answered(platform):
        return "read"
    launch = next((f for f, k in LAUNCH_KEY.items() if k == key), None)
    if launch is not None and _launch_fact(platform, launch) is not None:
        return "read"
    if any(key in probe["keys"] and platform in probe["platforms"] for probe in MEASURED_ONCE.values()):
        return "measured"
    policy = policies().get(key)
    if policy is not None:
        if "value" in policy:
            return "policy"
        if "per_backend" in policy and BACKEND_OF_PLATFORM.get(platform) in (policy["per_backend"] or {}):
            return "policy"
        if "fraction_of_device_memory" in policy and accelerator:
            return "policy"     # a running accelerator always knows its memory (read, else its profile's)
    return None


def measurements_owed(platform: Optional[str], cfg: Dict[str, Any], measured: Optional[Dict[str, Any]]) -> List[str]:
    """The probes of `MEASURED_ONCE` a device of `platform` still owes: its platform has the probe, and one of the
    probe's keys resolves nowhere in its vendor file (`cfg`, as the loader hands it out: stated, read, policy) nor in
    the device's `measured` block. The compiled engine's own (`facts_probe.measure_compiled_memory`)."""
    kept = (measured or {}).get("memory") or {}
    return [name for name, probe in MEASURED_ONCE.items() if platform in probe["platforms"]
            and any(not _value(cfg, k)[0] and k.partition("memory.")[2] not in kept for k in probe["keys"])]
