"""Guard test: `[pytorch]` and manual `pip install ... torch ... --index-url` must never
appear in README, docs, or runtime source files.

The single user-facing install flow is `pip install neurobrix` followed by
`neurobrix setup` (or `neurobrix setup --branch pytorch` when requesting the
PyTorch branch). `pyproject.toml` retains `pytorch = [...]` under
`[project.optional-dependencies]` solely as the validated-version pin; users
must never be told to install the `[pytorch]` extra or manual PyTorch wheels directly.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NEEDLE = "[" + "pytorch]"
MANUAL_TORCH_RE = re.compile(
    r"pip\s+install\b[^\n]*(?:\btorch\b[^\n]*--index-url|--index-url[^\n]*\btorch\b)",
    re.IGNORECASE,
)


def _is_binary(raw: bytes) -> bool:
    return b"\x00" in raw[:8192]


def _scan_files() -> list[Path]:
    files: list[Path] = [ROOT / "README.md", ROOT / "pyproject.toml"]
    docs_dir = ROOT / "docs"
    if docs_dir.is_dir():
        files.extend(sorted(p for p in docs_dir.rglob("*") if p.is_file()))
    src_dir = ROOT / "src" / "neurobrix"
    if src_dir.is_dir():
        files.extend(sorted(src_dir.rglob("*.py")))
    return files


def _find_hits(files: list[Path], pattern: re.Pattern[str] | None = None) -> list[str]:
    hits: list[str] = []
    for path in files:
        raw = path.read_bytes()
        if _is_binary(raw):
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            matched = NEEDLE in line if pattern is None else bool(pattern.search(line))
            if matched:
                hits.append(f"{rel}:{lineno}: {line.strip()}")
    return hits


def test_no_pytorch_extra_in_public_text():
    hits = _find_hits(_scan_files())
    assert hits == [], (
        "Found `[pytorch]` in public docs or runtime source \u2014 replace with "
        "`pip install neurobrix` + `neurobrix setup` (or `neurobrix setup --branch pytorch`):\n"
        + "\n".join(hits)
    )


def test_no_manual_torch_index_url_in_public_text():
    hits = _find_hits(_scan_files(), MANUAL_TORCH_RE)
    assert hits == [], (
        "Found manual `pip install ... torch ... --index-url` in public docs or runtime source \u2014 "
        "replace with `pip install neurobrix` + `neurobrix setup` (or `neurobrix setup --branch pytorch`):\n"
        + "\n".join(hits)
    )
