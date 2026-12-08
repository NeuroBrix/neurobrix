"""Every key of the Volta certified directory is served, on a 16 GB and on a 32 GB card, to the triton the engine pins
for each Python line a Linux user installs (below 3.15: the one torch 2.14 shares; 3.15: the first with a 3.15 wheel).
A key certified only under another triton is swept at the user's first launch instead, which is minutes of start-up on
a large model. The rule served is the library's own: the class heads in serving order and the certification each
holds for that generator, with the class's size-refusal register passed as the runtime passes it: a key no card of
the class can hold is listed as refused by size, not as unserved. Each Python line is its own case, so the line still
owed certificates is named alone."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from nbxtensor.ops.autotune_certified import certification_for_generator, read_refused, serving_heads

ROOT = Path(__file__).resolve().parents[3]
VOLTA = ROOT / "src" / "neurobrix" / "config" / "autotune" / "nvidia" / "volta"
CLASSES = (16, 32)


PYTHON_LINES = (
    "3.12",
    pytest.param("3.15", marks=pytest.mark.xfail(strict=True, reason=(
        "4744 Volta entries outside the model catalogue (9488 class cases) hold Triton 3.8.0 proofs only; their "
        "stored settings are being re-proven under Triton 3.9.0, and the data that brings them removes this mark"))),
)


def _pinned_triton(python: str) -> str:
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    for line in deps:
        req = Requirement(line)
        if req.name == "triton" and req.marker is not None and req.marker.evaluate(
                {"sys_platform": "linux", "platform_machine": "x86_64", "python_version": python}):
            (spec,) = req.specifier
            assert spec.operator in ("~=", "=="), (
                f"the triton of Python {python} is pinned to one release line, so a certificate can name it: {line}")
            return f"triton {spec.version}"
    raise AssertionError(f"pyproject.toml pins no triton for Linux on Python {python}")


def test_the_pin_below_315_is_the_release_line():
    assert _pinned_triton("3.12") == "triton 3.8.0"


@pytest.mark.parametrize("python", PYTHON_LINES)
def test_every_volta_key_is_served_to_the_pinned_triton_on_both_classes(python):
    gen = _pinned_triton(python)
    registers = {cls: read_refused(VOLTA / f"refused.{cls}g.jsonl") for cls in CLASSES}
    unserved, refused_by_size = [], []
    for path in sorted(VOLTA.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or "entries" not in doc:
            continue
        for key, entry in doc["entries"].items():
            for cls in CLASSES:
                refused = (doc["kernel"], key) in registers[cls]
                if not any(certification_for_generator(h, gen) is not None
                           for h in serving_heads(entry, cls, refused=refused)):
                    (refused_by_size if refused else unserved).append(f"{path.name} {cls}g {key}")
    print(f"{len(refused_by_size)} Volta keys refused by size under {gen} (no card of the class holds them):\n"
          + "\n".join(refused_by_size))
    assert not unserved, f"{len(unserved)} Volta keys not served under {gen}:\n" + "\n".join(unserved[:60])
