"""The strict xfail marks of the branch copies the separation's cleanup step (SEP-c) still has to clean.

Step b copies each mixed module's torch-bound code verbatim into `pytorch/` and `triton/`; a Triton copy keeps its
dead PyTorch path until SEP-c removes it. Per guard, `sepc_copy_modules.json` lists the copies that import the other
branch's libraries (read from the AST by the split that made them, never written by hand). A guard parametrized per
module or file marks exactly those `xfail(strict=True)`: a new offender anywhere else stays red, and a copy that
becomes clean turns its mark red (the entry must leave the data file). The release gate refuses a release while any
list holds a module.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

DATA = json.loads(Path(__file__).with_name("sepc_copy_modules.json").read_text(encoding="utf-8"))


def listed(guard: str) -> list:
    """The copies the data file lists for `guard`."""
    return list(DATA[guard]["items"])


def params(guard: str, values, walks_all: bool = True) -> list:
    """`values` as pytest params, the copies listed for `guard` marked xfail(strict=True) with its SEP-c reason. For a
    guard that walks every module (`walks_all`), a listed copy that is not among `values` is refused (the data file
    names a module the guard no longer walks)."""
    values = list(values)
    marked = set(listed(guard)) & (set(listed(guard)) if walks_all else set(values))
    stray = sorted(marked - set(values))
    if stray:
        raise ValueError(f"{guard}: the data file lists copies the guard does not walk: {stray}")
    mark = pytest.mark.xfail(strict=True, reason=DATA[guard]["reason"])
    return [pytest.param(v, id=str(v), marks=mark) if v in marked else pytest.param(v, id=str(v)) for v in values]
