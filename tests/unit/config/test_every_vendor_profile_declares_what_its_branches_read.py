"""Every key a platform's branches read resolves on every vendor file of the platform (core/config/profile_contract.py,
the one table): stated in the file, READ from the machine's driver at first launch (the library's reader answers that
fact on the platform: torch on the PyTorch branch, the library on the Triton branch), MEASURED ONCE by a first-launch
probe of the platform (hardware_facts.MEASURED_ONCE: the compiled op and conv3d workspaces on CUDA, ROCm and XPU), or
a POLICY (config/vendors/policies.yml) — `source_of` of the branch's twin (pytorch/prism/hardware_facts for a
compiled row, triton/prism/hardware_facts for a Triton row, both for a row of both branches).

A key a reader refuses by name when absent (ZERO FALLBACK), or reads on an announced uncertified path, is a card the
engine does not serve as it should: an RTX 40 card on --triton drained its dead-tensor queue at every op, an RTX 20 card
on --compiled priced a 3-D convolution with no workspace (GitHub issue 34), because their vendor files stated neither.
This test loads every vendor file — the engine's half (config/vendors/<vendor>/<name>.yml) merged with the library's
(nbxtensor backend/devices/<vendor>/<name>.yml), every vendor, every device either half describes — and asks each for
what the contract says its platform owes. A second test holds the table to the code: every reader it names still reads
its key, so a key renamed or a reader moved leaves the table red, never silently stale.

Apple: skipped here. The Apple platform's files are held by their own, wider contract
(tests/unit/config/test_every_apple_family_declares_its_profile_keys.py: every key the M4 Pro reference declares), kept
by the Apple side; one platform, one contract.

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
from nbxtensor.backend import device_files
from neurobrix.core.config.loader import CONFIG_ROOT
from neurobrix.pytorch.prism import hardware_facts as torch_facts
from neurobrix.triton.prism import hardware_facts as triton_facts
from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR, READ_WITH_A_DEFAULT, REQUIRED, owed

ENGINE_VENDORS = CONFIG_ROOT / "vendors"

#: The Apple files' contract is the Apple platform's own test, not this one.
APPLE_CONTRACT = "tests/unit/config/test_every_apple_family_declares_its_profile_keys.py"

#: KNOWN GAPS, by family: each is a strict expected failure, its keys named. What remains after the facts read at first
#: launch, the probes measured once at first launch and the policies has no probe yet: the Triton queue's pressure
#: floor (a drain-cost tradeoff measured on model runs, design 1815 §5: no first-launch probe measures it) and, on AMD
#: and Intel, the compiled engine's allocator retention (no probe: it was read from model runs on Volta and the M4 Pro).
#: A gap not listed fails; a listed gap that is filled fails until it leaves the list.
#: Ampere and Hopper join them: the queue figures they stated were Volta's, copied, never measured there (deleted).
#: On AMD, the PyTorch branch's page granule: torch states none and no verified AMD document does (policies.yml).
_FLOOR = ("memory.deferred_drain_floor_bytes",)
_COMPILED_NOT_MEASURED = ("memory.compiled_allocator_retention",)
_TORCH_GRANULE = ("memory.state_page_granule_bytes",)
KNOWN_GAPS = {
    **{("nvidia", n): frozenset(_FLOOR) for n in ("ampere", "hopper", "ada", "turing", "blackwell",
                                                  "blackwell_consumer")},
    **{("amd", n): frozenset(_FLOOR + _COMPILED_NOT_MEASURED + _TORCH_GRANULE)
       for n in ("cdna", "cdna2", "cdna3", "cdna4", "rdna3", "rdna4")},
    **{("intel", n): frozenset(_FLOOR + _COMPILED_NOT_MEASURED)
       for n in ("arl_h", "arl_s", "bmg", "dg2", "lnl", "mtl", "ptl_h", "ptl_u", "pvc", "wcl", "xe_lp")},
}


#: the twin whose resolution a row's branch reads
TWINS = {"compiled": (torch_facts,), "triton": (triton_facts,), "both": (torch_facts, triton_facts)}


def missing(vendor, profile):
    """The rows a file of `vendor` owes and that resolve nowhere on a branch that reads them (neither stated, read,
    measured once nor policy)."""
    platform = PLATFORM_OF_VENDOR.get(vendor)
    return [row for row in owed(vendor, profile)
            if any(twin.source_of(platform, profile, row.key) is None for twin in TWINS[row.branch])]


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


def _param(device):
    vendor, name = device
    marks = []
    if vendor == "apple":
        marks.append(pytest.mark.skip(reason=f"the Apple platform's files are held by {APPLE_CONTRACT}"))
    return pytest.param(vendor, name, id=f"{vendor}/{name}", marks=marks)


@pytest.mark.parametrize("vendor,name", [_param(d) for d in _devices()])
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
