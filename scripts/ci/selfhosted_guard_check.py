"""Refuse any workflow job that a pull request could route to a self-hosted runner.

A job may target a self-hosted runner only for a push to main, a tag push, or a
workflow_dispatch by a maintainer. Any job whose `runs-on` names `self-hosted` or
one of our runner labels, or uses an expression not provably restricted to hosted
runners, must carry the exact guard as a root-level conjunct with no outer `||`
and no nested or mixed `${{ ... }}` interpolation.

Usage: python3 scripts/ci/selfhosted_guard_check.py .github/workflows/*.yml
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

OUR_LABELS = {"self-hosted", "nbx-linux", "nbx-windows", "nbx-macos"}
KNOWN_HOSTED_RUNNERS = {
    "ubuntu-latest", "ubuntu-24.04", "ubuntu-24.04-arm", "ubuntu-22.04",
    "macos-latest", "macos-15", "macos-15-intel", "macos-14",
    "windows-latest", "windows-2022", "windows-11-arm",
}
GUARD_OWNER = "github.repository_owner == 'NeuroBrix'"
GUARD_EVENT = (
    "(github.event_name == 'workflow_dispatch' || "
    "(github.event_name == 'push' && (github.ref == 'refs/heads/main' || startsWith(github.ref, 'refs/tags/'))))"
)
GUARD = f"{GUARD_OWNER} && {GUARD_EVENT}"

_MATRIX = re.compile(r"^\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}$")
_UNTRUSTED_EXPR = re.compile(r"\b(inputs|needs|vars|env|secrets|github\.event\.pull_request)\b")
_SINGLE_QUOTED = re.compile(r"'([^']*)'")


def _labels(runs_on) -> set[str]:
    if isinstance(runs_on, str):
        return {runs_on}
    if isinstance(runs_on, list):
        return {str(x) for x in runs_on}
    if isinstance(runs_on, dict):
        return {"self-hosted"} if runs_on.get("group") else _labels(runs_on.get("labels"))
    return set()


def _hosted_fromjson_values(expr: str) -> list[str] | None:
    """If expr is a pure fromJSON(...) selecting between literal arrays of known hosted runners, return them."""
    if "fromJSON(" not in expr or _UNTRUSTED_EXPR.search(expr):
        return None
    arrays = _SINGLE_QUOTED.findall(expr)
    if not arrays:
        return None
    collected: list[str] = []
    for raw in arrays:
        if not raw.strip().startswith("["):
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(parsed, list) or not parsed:
            return None
        for item in parsed:
            if not isinstance(item, str) or item not in KNOWN_HOSTED_RUNNERS:
                return None
            collected.append(item)
    return collected if collected else None


def _matrix_values(job: dict, key: str):
    m = (job.get("strategy") or {}).get("matrix")
    if not isinstance(m, dict):
        return None
    vals = []
    axis = m.get(key)
    if isinstance(axis, str):
        hosted = _hosted_fromjson_values(axis)
        if hosted is None:
            return None
        vals += hosted
    else:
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


def _split_top_level(expr: str, op: str) -> list[str] | None:
    """Split expr on two-character operator `op` at parenthesis depth 0 outside single quotes.
    Returns None on unbalanced parentheses or unclosed quotes."""
    parts: list[str] = []
    depth = 0
    in_quote = False
    start = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "'":
            if in_quote and i + 1 < n and expr[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
            i += 1
            continue
        if not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return None
            elif depth == 0 and expr[i : i + 2] == op:
                parts.append(expr[start:i].strip())
                i += 2
                start = i
                continue
        i += 1
    if in_quote or depth != 0:
        return None
    parts.append(expr[start:].strip())
    return parts


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        inner = s[1:-1]
        depth = 0
        in_quote = False
        wraps_all = True
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "'":
                if in_quote and i + 1 < len(inner) and inner[i + 1] == "'":
                    i += 2
                    continue
                in_quote = not in_quote
            elif not in_quote:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth < 0:
                        wraps_all = False
                        break
            i += 1
        if wraps_all and depth == 0 and not in_quote:
            s = inner.strip()
        else:
            break
    return s


def has_valid_guard(if_val) -> bool:
    """True iff `if_val` has no nested/mixed ${{ }}, no outer ||, and requires GUARD as a root conjunct."""
    if not isinstance(if_val, str) or not if_val.strip():
        return False
    norm = " ".join(if_val.split())
    # Allow at most a single outer ${{ ... }} wrapper; refuse any nested or mixed ${{ / }}
    if norm.startswith("${{") and norm.endswith("}}"):
        norm = norm[3:-2].strip()
    if "${{" in norm or "}}" in norm:
        return False
    norm = _strip_outer_parens(norm)
    or_parts = _split_top_level(norm, "||")
    if or_parts is None or len(or_parts) != 1:
        return False
    and_parts = _split_top_level(norm, "&&")
    if and_parts is None:
        return False
    # Expand any parenthesized conjuncts (e.g. `(GUARD) && other`) at root AND level
    conjuncts: list[str] = []
    for p in and_parts:
        s = _strip_outer_parens(p)
        sub_or = _split_top_level(s, "||")
        if sub_or is not None and len(sub_or) == 1:
            sub_and = _split_top_level(s, "&&")
            if sub_and is not None and len(sub_and) > 1:
                conjuncts.extend(_strip_outer_parens(x) for x in sub_and)
                continue
        conjuncts.append(s)
    return GUARD_OWNER in conjuncts and _strip_outer_parens(GUARD_EVENT) in conjuncts


def offenders(path: Path) -> list[str]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[str] = []
    for name, job in (doc.get("jobs") or {}).items():
        if not isinstance(job, dict) or "uses" in job:
            continue
        if may_reach_our_machines(job) and not has_valid_guard(job.get("if")):
            out.append(f"{path}: job '{name}' can run on our machines without the guard")
    return out


def main(argv: list[str]) -> int:
    bad = [o for p in argv for o in offenders(Path(p))]
    print("\n".join(bad) if bad else f"self-hosted guard: {len(argv)} workflow file(s) clean")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
