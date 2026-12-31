"""Refuse any workflow job that a pull request could route to a self-hosted runner.

A job may target a self-hosted runner only for a push to main, a tag push, or a
workflow_dispatch by a maintainer. Any job whose `runs-on` names `self-hosted` or
one of our runner labels, or uses an expression, must carry the exact job-level
`if:` guard below.

Usage: python3 scripts/ci/selfhosted_guard_check.py .github/workflows/*.yml
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

OUR_LABELS = {"self-hosted", "nbx-linux", "nbx-windows", "nbx-macos"}
GUARD = (
    "github.repository_owner == 'NeuroBrix' && (github.event_name == 'workflow_dispatch' || "
    "(github.event_name == 'push' && (github.ref == 'refs/heads/main' || startsWith(github.ref, 'refs/tags/'))))"
)


def _labels(runs_on) -> set[str]:
    if isinstance(runs_on, str):
        return {runs_on}
    if isinstance(runs_on, list):
        return {str(x) for x in runs_on}
    if isinstance(runs_on, dict):
        return {"self-hosted"} if runs_on.get("group") else _labels(runs_on.get("labels"))
    return set()


_MATRIX = re.compile(r"^\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}$")


def _matrix_values(job: dict, key: str):
    m = (job.get("strategy") or {}).get("matrix")
    if not isinstance(m, dict):
        return None
    vals = []
    axis = m.get(key)
    if isinstance(axis, str):
        return None
    vals += list(axis or [])
    for inc in m.get("include") or []:
        if isinstance(inc, dict) and key in inc:
            vals.append(inc[key])
    return vals


def may_reach_our_machines(job: dict) -> bool:
    labels: set[str] = set()
    for x in _labels(job.get("runs-on")):
        mm = _MATRIX.match(x.strip())
        if mm:
            vals = _matrix_values(job, mm.group(1))
            if vals is None:
                return True
            for v in vals:
                labels |= _labels(v)
        else:
            labels.add(x)
    return bool(labels & OUR_LABELS) or any("${{" in x for x in labels)


def offenders(path: Path) -> list[str]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[str] = []
    for name, job in (doc.get("jobs") or {}).items():
        if not isinstance(job, dict) or "uses" in job:
            continue
        if may_reach_our_machines(job) and GUARD not in " ".join(str(job.get("if", "")).split()):
            out.append(f"{path}: job '{name}' can run on our machines without the guard")
    return out


def main(argv: list[str]) -> int:
    bad = [o for p in argv for o in offenders(Path(p))]
    print("\n".join(bad) if bad else f"self-hosted guard: {len(argv)} workflow file(s) clean")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
