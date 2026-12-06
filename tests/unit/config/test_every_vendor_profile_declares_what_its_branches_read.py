"""Every key a platform's branches read resolves on every vendor file of the platform (core/config/profile_contract.py,
the one table): stated in the file, READ from the machine's driver at first launch (the library's reader answers that
fact on the platform: torch on the PyTorch branch, the library on the Triton branch), MEASURED ONCE by a first-launch
probe of the platform (hardware_facts.MEASURED_ONCE: the compiled op and conv3d workspaces on CUDA, ROCm and XPU), or
a POLICY (config/vendors/policies.yml) — where the key resolves on the branch's twin (`_torch_source_of`: the tables
of pytorch/prism/hardware_facts, for a compiled row; `_triton_source_of`: those of triton/prism/hardware_facts and the
library's own resolution, for a Triton row; both for a row of both branches).

A key a reader refuses by name when absent (ZERO FALLBACK), or reads on an announced uncertified path, is a card the
engine does not serve as it should: an RTX 40 card on --triton drained its dead-tensor queue at every op, an RTX 20 card
on --compiled priced a 3-D convolution with no workspace (GitHub issue 34), because their vendor files stated neither.
This test loads every vendor file — the engine's half (config/vendors/<vendor>/<name>.yml) merged with the library's
(nbxtensor backend/devices/<vendor>/<name>.yml), every vendor, every device either half describes — and asks each for
what the contract says its platform owes. A second test holds the table to the code: every reader it names still reads
its key, so a key renamed or a reader moved leaves the table red, never silently stale.

Apple is held here like every platform: its files' gaps are listed below by name, never skipped.

Today's gaps (KNOWN_GAPS) are expected failures, by family and key: the file passes the day its values are written
with their sources, and the entry leaves the list in the same change.

Injection: delete memory.deferred_drain_cliff_bytes from nvidia/volta.yml -> nvidia/volta is red."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

import nbxtensor
import neurobrix
from nbxtensor.backend import backend_constants, device_files
from neurobrix.core.config.loader import CONFIG_ROOT
from neurobrix.pytorch.prism import hardware_facts as torch_facts
from neurobrix.triton.prism import hardware_facts as triton_facts
from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR, READ_WITH_A_DEFAULT, REQUIRED

ENGINE_VENDORS = CONFIG_ROOT / "vendors"

#: KNOWN GAPS, by family: each is a strict expected failure, its keys named. What remains after the facts read at first
#: launch, the probes measured once at first launch and the policies has no probe yet: the Triton queue's pressure
#: floor (a drain-cost tradeoff measured on model runs, design 1815 §5: no first-launch probe measures it) and, on AMD
#: and Intel, the compiled engine's allocator retention (no probe: it was read from model runs on Volta and the M4 Pro).
#: A gap not listed fails; a listed gap that is filled fails until it leaves the list.
#: Ampere and Hopper join them: the queue figures they stated were Volta's, copied, never measured there (deleted).
#: AMD's page granule on the PyTorch branch is no gap: torch states none, and policies.yml states the documented ROCm
#: line for hip (128 B, the largest line ROCm documents).
_FLOOR = ("memory.deferred_drain_floor_bytes",)
_COMPILED_NOT_MEASURED = ("memory.compiled_allocator_retention",)
KNOWN_GAPS = {
    **{("nvidia", n): frozenset(_FLOOR) for n in ("ampere", "hopper", "ada", "turing", "blackwell",
                                                  "blackwell_consumer")},
    **{("amd", n): frozenset(_FLOOR + _COMPILED_NOT_MEASURED)
       for n in ("cdna", "cdna2", "cdna3", "cdna4", "rdna3", "rdna4")},
    **{("intel", n): frozenset(_FLOOR + _COMPILED_NOT_MEASURED)
       for n in ("arl_h", "arl_s", "bmg", "dg2", "lnl", "mtl", "ptl_h", "ptl_u", "pvc", "wcl", "xe_lp")},
    # Apple chips other than the M4 Pro (measured) and the family file: no page granule is stated, and no policy states
    # one for metal (the PyTorch branch reads none from torch)
    **{("apple", n): frozenset(("memory.state_page_granule_bytes",))
       for n in ("apple_m1", "apple_m1_max", "apple_m1_pro", "apple_m1_ultra", "apple_m2", "apple_m2_max",
                 "apple_m2_pro", "apple_m2_ultra", "apple_m3", "apple_m3_max", "apple_m3_pro", "apple_m3_ultra",
                 "apple_m4", "apple_m4_max", "apple_m5", "apple_m5_max", "apple_m5_pro", "apple_m5_ultra", "apple_m6")},
}


def _value(profile, dotted):
    """(whether the dotted key is present, its value) in a nested mapping."""
    node = profile
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _measured_once(twin, platform, key):
    return any(key in probe["keys"] and platform in probe["platforms"] for probe in twin.MEASURED_ONCE.values())


def _torch_source_of(platform, cfg, key):
    """Where `key` of a vendor file (both halves merged, unresolved: `cfg`) resolves on a machine of `platform` on the
    PyTorch branch: "stated", "read" (torch answers that fact on the platform, or states how it launches there),
    "measured" (a first-launch probe measures it once on the platform), "policy", or None (refused)."""
    h = torch_facts
    if _value(cfg, key)[0]:
        return "stated"
    fact = next((f for f, k in h.VENDOR_KEY.items() if k == key), None)
    if fact is not None and fact in h.TORCH_SOURCES.get(platform, {}):
        return "read"
    launch = next((f for f, k in h.LAUNCH_KEY.items() if k == key), None)
    if launch is not None and launch in (h.TORCH_LAUNCH.get(platform) or {}):
        return "read"
    if _measured_once(h, platform, key):
        return "measured"
    policy = h.policies().get(key)
    if policy is not None:
        if "value" in policy:
            return "policy"
        if "per_backend" in policy and h.BACKEND_OF_PLATFORM.get(platform) in (policy["per_backend"] or {}):
            return "policy"
        if "fraction_of_device_memory" in policy and platform in h.TORCH_SOURCES:
            return "policy"     # a running accelerator always knows its memory (read, else its profile's)
    return None


#: The memory a running accelerator always knows (read, else its profile's): a fraction policy applies on every one,
#: whatever its size (`_triton_source_of` asks the library whether a policy applies, not its value).
_ANY_MEMORY = {"facts": {"device_memory_budget_bytes": {"value": 1 << 30,
                                                         "source": "any running accelerator's memory"}}}


def _triton_source_of(platform, cfg, key):
    """Where `key` of a vendor file (`cfg`) resolves on a machine of `platform` on the Triton branch: "stated", "read"
    (the library's reader answers that fact on the platform's backend, or its backend table states how it launches
    there), "measured", "policy", or None (refused). The launch and the policy levels are asked of the library's
    resolution itself (`device_files.merged`)."""
    h = triton_facts
    if _value(cfg, key)[0]:
        return "stated"
    backend = h.BACKEND_OF_PLATFORM.get(platform)
    fact = next((f for f, k in backend_constants.DESCRIPTION_KEYS.items() if k == key), None)
    if fact is not None and backend and (fact in backend_constants.FACT_SOURCES.get(backend, {})
                                         or fact in backend_constants.DOCUMENTED.get(backend, {})):
        return "read"
    if backend and _value(device_files.merged({}, backend=backend), key)[0]:
        return "read"
    if _measured_once(h, platform, key):
        return "measured"
    policy = h.policies().get(key)
    if policy is not None and backend and _value(device_files.merged({}, _ANY_MEMORY, policies={key: policy},
                                                                     backend=backend), key)[0]:
        return "policy"
    return None


#: where a row's key resolves, by the twin of each branch that reads it
SOURCES = {"compiled": (_torch_source_of,), "triton": (_triton_source_of,),
           "both": (_torch_source_of, _triton_source_of)}


def owed(vendor, profile):
    """The rows a vendor file of `vendor` owes, given its own content (its Triton refusal, its `when` keys)."""
    platform = PLATFORM_OF_VENDOR[vendor]
    triton_refused = bool((profile.get("memory") or {}).get("triton_refused"))
    return [row for row in REQUIRED
            if platform in row.platforms and not (row.branch == "triton" and triton_refused)
            and (row.when is None or _value(profile, row.when)[1])]


def missing(vendor, profile):
    """The rows a file of `vendor` owes and that resolve nowhere on a branch that reads them (neither stated, read,
    measured once nor policy)."""
    platform = PLATFORM_OF_VENDOR.get(vendor)
    return [row for row in owed(vendor, profile)
            if any(source_of(platform, profile, row.key) is None for source_of in SOURCES[row.branch])]


def _devices():
    """(vendor, name) of every device the engine's or the library's vendor files describe."""
    found = {(p.parent.name, p.stem) for p in ENGINE_VENDORS.glob("*/*.yml")}
    found |= {(p.parent.name, p.stem) for p in device_files.DEVICES.glob("*/*.yml")}
    assert found, "no vendor file found: the contract would hold vacuously"
    return sorted(found)


def _merged(vendor: str, name: str) -> dict:
    engine = ENGINE_VENDORS / vendor / f"{name}.yml"
    engine_half = (yaml.safe_load(engine.read_text()) or {}) if engine.is_file() else {}
    return device_files.merge(device_files.read(vendor, name), engine_half, f"{vendor}/{name}: ")


@pytest.mark.parametrize("vendor,name", [pytest.param(*d, id="/".join(d)) for d in _devices()])
def test_every_vendor_profile_declares_what_its_branches_read(vendor, name):
    assert vendor in PLATFORM_OF_VENDOR, f"{vendor}: a vendor directory the contract names no platform for"
    gaps = missing(vendor, _merged(vendor, name))
    known = KNOWN_GAPS.get((vendor, name), frozenset())
    unknown = [row for row in gaps if row.key not in known]
    assert not unknown, f"{vendor}/{name} resolves no:\n" + "\n".join(
        f"  {row.key}  ({row.branch}; absent -> {row.absent} by {row.reader})" for row in unknown)
    closed = sorted(known - {row.key for row in gaps})
    assert not closed, f"{vendor}/{name} now states {closed}: remove them from KNOWN_GAPS"
    if gaps:
        pytest.xfail(f"{vendor}/{name}: known gap, no probe measures it yet: " + ", ".join(row.key for row in gaps))


def _reader_source(reader: str) -> str:
    """The source of the reader a row names: the function (every one of that name in the module), else the module."""
    path, _, func = reader.partition(":")
    root = Path((neurobrix if path.startswith("neurobrix/") else nbxtensor).__file__).resolve().parents[1]
    text = (root / path).read_text()
    if not func:
        return text
    segments = [ast.get_source_segment(text, node) or "" for node in ast.walk(ast.parse(text))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func]
    assert segments, f"{reader}: no function {func} in {path}"
    return "\n".join(segments)


@pytest.mark.parametrize("key,reader", [(r.key, r.reader) for r in REQUIRED] + [(k, r) for k, r, _ in READ_WITH_A_DEFAULT],
                         ids=lambda v: str(v))
def test_every_reader_the_contract_names_reads_its_key(key, reader):
    word = max(key.split("."), key=len)
    assert f'"{word}"' in _reader_source(reader) or f"'{word}'" in _reader_source(reader), (
        f"{reader} no longer reads {key!r}: move the contract's row to the reader that does")
