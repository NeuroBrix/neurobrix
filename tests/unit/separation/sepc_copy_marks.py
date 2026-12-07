"""The strict xfail marks of the branch copies the separation's cleanup step (SEP-c) still has to clean.

Step b copies each mixed module's torch-bound code verbatim into `pytorch/` and `triton/`; a Triton copy keeps its
dead PyTorch path until SEP-c removes it. Per guard, `sepc_copy_modules.json` lists the copies that import the other
branch's libraries (read from the AST by the split that made them, never written by hand). A guard parametrized per
module or file marks exactly those `xfail(strict=True)`: a new offender anywhere else stays red, and a copy that
becomes clean turns its mark red (the entry must leave the data file). The release gate refuses a release while any
list holds a module.

The key `census_shadow_common` holds, per common guard (rule common, the common smoke), the PyTorch-only files and
modules left in the common code on a library at import (their module-level torch reads; only the PyTorch paths read
them, after the engine choice: moving them into the PyTorch branch clears them), generated from step b's SEP-c list;
the same strict marks, its own reason, its own count at the release gate.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

DATA = json.loads(Path(__file__).with_name("sepc_copy_modules.json").read_text(encoding="utf-8"))


def listed(guard: str) -> list:
    """The copies the data file lists for `guard`."""
    return list(DATA[guard]["items"])


CENSUS = "census_shadow_common"


def params(guard: str, values, walks_all: bool = True) -> list:
    """`values` as pytest params, the copies listed for `guard` marked xfail(strict=True) with its SEP-c reason. For a
    guard that walks every module (`walks_all`), a listed copy that is not among `values` is refused (the data file
    names a module the guard no longer walks)."""
    return _marked(guard, listed(guard), DATA[guard]["reason"], values, walks_all)


def census_params(guard: str, values) -> list:
    """`values` as pytest params, the files / modules `census_shadow_common` lists for the common `guard` marked
    xfail(strict=True) with the census shadow's reason; one listed that is not among `values` is refused. No key, no
    mark (every case then runs unmarked)."""
    census = DATA.get(CENSUS, {})
    return _marked(guard, list(census.get(guard, [])), census.get("reason", ""), values, True)


def _marked(guard: str, items: list, reason: str, values, walks_all: bool) -> list:
    values = list(values)
    marked = set(items) & (set(items) if walks_all else set(values))
    stray = sorted(marked - set(values))
    if stray:
        raise ValueError(f"{guard}: the data file lists copies the guard does not walk: {stray}")
    mark = pytest.mark.xfail(strict=True, reason=reason)
    return [pytest.param(v, id=str(v), marks=mark) if v in marked else pytest.param(v, id=str(v)) for v in values]
