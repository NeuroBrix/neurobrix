#!/usr/bin/env python3
"""Release gate (Red Line 16): scan built wheel(s), sdist(s), or source tree for internal lab paths and forbidden tokens."""
from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Iterable, List, Tuple

FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("mnt_path", re.compile("/" + "mnt" + "/")),
    ("home_path", re.compile("/" + "home" + "/[a-zA-Z0-9._-]+")),
    ("srv_path", re.compile("/" + "srv" + "/")),
    ("users_path", re.compile("/" + "Users" + "/")),
    ("campaigns_path", re.compile(r"\b" + "camp" + "aigns/")),
    ("builder_token", re.compile(r"\b" + "fo" + "rge" + r"\b|" + "fo" + "rge_new_models|" + "fo" + "rge010", re.IGNORECASE)),
    ("lab_host", re.compile(r"\b" + "De" + "ll" + r"\b")),
    ("lab_mac", re.compile(r"\b" + "the " + "Mac" + r"\b", re.IGNORECASE)),
    ("role_sup", re.compile(r"\b" + "super" + "visor" + r"\b", re.IGNORECASE)),
    ("role_orch", re.compile(r"\b" + "orche" + "strat", re.IGNORECASE)),
    ("owner_ord", re.compile("owner" + "'?s " + "order", re.IGNORECASE)),
    ("review_id", re.compile(r"\b" + "q" + r"a\s+\d{3,5}\b", re.IGNORECASE)),
    ("agent_doc", re.compile("clau" + "de|" + "anthro" + "pic", re.IGNORECASE)),
    ("internal_db", re.compile(r"\b" + "stat_" + "runs" + r"\b")),
    ("internal_doc", re.compile("docs/" + "internal")),
    ("lab_ip", re.compile(r"10\.0\." + r"0\.")),
)

TEXT_SUFFIXES = {".py", ".yml", ".yaml", ".json", ".jsonl", ".txt", ".md", ".toml", ".cfg", ".ini"}


def scan_text(rel_name: str, text: str) -> List[str]:
    hits: List[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(line):
                hits.append(f"{rel_name}:{lineno} [{label}]: {line.strip()[:140]}")
    return hits


def _is_binary(raw: bytes) -> bool:
    return b"\x00" in raw[:8192]


def scan_wheel(wheel_path: Path) -> List[str]:
    hits: List[str] = []
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw = zf.read(info.filename)
            if _is_binary(raw):
                continue
            hits.extend(scan_text(f"{wheel_path.name}!{info.filename}", raw.decode("utf-8", errors="ignore")))
    return hits


def scan_sdist(tar_path: Path) -> List[str]:
    hits: List[str] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw = fh.read()
            if _is_binary(raw):
                continue
            hits.extend(scan_text(f"{tar_path.name}!{member.name}", raw.decode("utf-8", errors="ignore")))
    return hits


def scan_tree(root: Path) -> List[str]:
    hits: List[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        rel = str(p.relative_to(root))
        hits.extend(scan_text(rel, p.read_text(encoding="utf-8", errors="ignore")))
    return hits


def scan_target(target: Path) -> List[str]:
    if target.is_dir():
        return scan_tree(target)
    name = target.name.lower()
    if name.endswith(".whl"):
        return scan_wheel(target)
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        return scan_sdist(target)
    return scan_text(target.name, target.read_text(encoding="utf-8", errors="ignore"))


def main(argv: Iterable[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: check_wheel_hygiene.py <wheel|sdist|dir> [...]", file=sys.stderr)
        return 2
    all_hits: List[str] = []
    for raw in args:
        p = Path(raw)
        if not p.exists():
            print(f"ERROR: path not found: {p}", file=sys.stderr)
            return 2
        all_hits.extend(scan_target(p))
    if all_hits:
        print(f"RED LINE 16 WHEEL HYGIENE GATE FAILED ({len(all_hits)} hits):", file=sys.stderr)
        for h in all_hits[:50]:
            print(f"  {h}", file=sys.stderr)
        return 1
    print(f"RED LINE 16 WHEEL HYGIENE GATE PASSED (0 hits across {len(args)} target(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
