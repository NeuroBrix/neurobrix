#!/usr/bin/env python3
"""Release gate (Red Line 16): scan built wheel(s) or source tree for internal lab paths and forbidden tokens."""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path
from typing import Iterable, List, Tuple

FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("mnt_path", re.compile("/" + "mnt" + "/")),
    ("home_path", re.compile("/" + "home" + "/[a-zA-Z0-9._-]+")),
    ("campaigns_path", re.compile(r"\b" + "camp" + "aigns/")),
    ("builder_token", re.compile(r"\b" + "fo" + "rge\b|" + "fo" + "rge_new_models|" + "fo" + "rge010", re.IGNORECASE)),
)

TEXT_SUFFIXES = {".py", ".yml", ".yaml", ".json", ".jsonl", ".txt", ".md", ".toml", ".cfg", ".ini"}


def scan_text(rel_name: str, text: str) -> List[str]:
    hits: List[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(line):
                hits.append(f"{rel_name}:{lineno} [{label}]: {line.strip()[:140]}")
    return hits


def scan_wheel(wheel_path: Path) -> List[str]:
    hits: List[str] = []
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            if p.suffix.lower() not in TEXT_SUFFIXES and not info.filename.endswith("METADATA"):
                continue
            try:
                text = zf.read(info.filename).decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                continue
            hits.extend(scan_text(info.filename, text))
    return hits


def scan_tree(root: Path, skip_names: Iterable[str] = ("__pycache__", ".git")) -> List[str]:
    hits: List[str] = []
    skip = set(skip_names)
    for path in sorted(root.rglob("*")):
        if any(part in skip for part in path.parts) or not path.is_file():
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            continue
        hits.extend(scan_text(str(path.relative_to(root)), text))
    return hits


def main(argv: List[str]) -> int:
    if not argv:
        print("usage: check_wheel_hygiene.py <wheel.whl|dir> [...]", file=sys.stderr)
        return 2
    all_hits: List[str] = []
    for raw in argv:
        target = Path(raw)
        if target.is_file() and target.suffix == ".whl":
            all_hits.extend(scan_wheel(target))
        elif target.is_dir():
            all_hits.extend(scan_tree(target))
        else:
            print(f"check_wheel_hygiene: unsupported target {target}", file=sys.stderr)
            return 2
    if all_hits:
        print(f"RED LINE 16 WHEEL HYGIENE GATE FAILED ({len(all_hits)} hit(s)):", file=sys.stderr)
        for h in all_hits[:40]:
            print(f"  {h}", file=sys.stderr)
        if len(all_hits) > 40:
            print(f"  ... and {len(all_hits) - 40} more", file=sys.stderr)
        return 1
    print(f"RED LINE 16 WHEEL HYGIENE GATE PASSED (0 hits across {len(argv)} target(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
