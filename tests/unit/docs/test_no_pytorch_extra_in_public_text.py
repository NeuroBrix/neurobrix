"""Guard test: `[pytorch]` must never appear in README, docs, or runtime source files.

The single user-facing install flow is `pip install neurobrix` followed by
`neurobrix setup` (or `neurobrix setup --branch pytorch` when requesting the
PyTorch branch). `pyproject.toml` retains `pytorch = [...]` under
`[project.optional-dependencies]` solely as the validated-version pin; users
must never be told to install the `[pytorch]` extra directly.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NEEDLE = "[" + "pytorch]"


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


def _find_hits(files: list[Path]) -> list[str]:
    hits: list[str] = []
    for path in files:
        raw = path.read_bytes()
        if _is_binary(raw):
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            if NEEDLE in line:
                hits.append(f"{rel}:{lineno}: {line.strip()}")
    return hits


def test_no_pytorch_extra_in_public_text():
    hits = _find_hits(_scan_files())
    assert hits == [], (
        "Found `[pytorch]` in public docs or runtime source — replace with "
        "`pip install neurobrix` + `neurobrix setup` (or `neurobrix setup --branch pytorch`):\n"
        + "\n".join(hits)
    )
