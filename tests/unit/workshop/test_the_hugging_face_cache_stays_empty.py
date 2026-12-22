"""The engine never downloads into the Hugging Face hub cache. A model is downloaded once.

A snapshot is downloaded ONCE, into the configured snapshots root, and every
consumer reads it THERE - the build toolchain builds from it, vendor tools and
oracles load from it, the engine resolves its third-party fallbacks against it.
A second copy under the hub cache is a duplicate of NAS-resident data on the one
filesystem that cannot hold it.

On 2026-09-17 that cache held 4.0 G across 25 entries - and EVERY model in it
already had its snapshot on the NAS, verified by checksum, while the local disk
had reached 0 MB the same day. Four writers put it there: a bare hub id in the
audio output processor, a literal path with "otherwise try Hub" behind it in one
profiler, a bare hub id in another, and the R29 judging harness.

Until 2026-12-08 this gate read the hub cache of the machine running it, so its
verdict was whatever any program on that machine had left there (a vendor tool's
download failed the engine's suite). It now checks the ENGINE, hermetically, from
the source: every call in `src/` that can reach the hub (`from_pretrained`,
`snapshot_download`, `hf_hub_download`, `WhisperModel`) is read, none is handed a
bare hub id, and the engine calls no hub download function at all. The audio
codec the engine once loaded from a snapshot is gone: SNAC tokens are decoded
only by the codec built into the container.
"""

import ast
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src" / "neurobrix"

#: The calls that resolve a hub id when handed one, and the functions that only download.
LOADERS = {"from_pretrained", "WhisperModel"}
DOWNLOADERS = {"snapshot_download", "hf_hub_download"}


def _hub_calls(path: Path):
    """(line, called name, first argument node or None) of every call in `path` to a loader or a downloader."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        if name not in LOADERS | DOWNLOADERS:
            continue
        first = node.args[0] if node.args else next(
            (k.value for k in node.keywords
             if k.arg in ("pretrained_model_name_or_path", "repo_id", "model_size_or_path")), None)
        out.append((node.lineno, name, first))
    return out


def test_the_scan_reads_a_hub_call_where_one_is_written(tmp_path):
    """The scan proves itself on a file it must flag, not on the engine still holding a hub call: the engine's last
    one (the tokenizer factory's `from_pretrained`) left with the tokenizer contract, so the engine may hold none."""
    sample = tmp_path / "sample.py"
    sample.write_text("a.from_pretrained('org/name')\nb.hf_hub_download(repo_id='org/name')\n", encoding="utf-8")
    assert [(ln, name) for ln, name, _ in _hub_calls(sample)] == [(1, "from_pretrained"), (2, "hf_hub_download")]


def test_no_engine_call_hands_the_hub_a_bare_id_or_downloads():
    calls = {p: _hub_calls(p) for p in sorted(SRC.rglob("*.py"))}
    assert calls, "no engine source found in src/: the scan reads nothing"
    bare = [f"{p.relative_to(REPO)}:{ln} {name}({first.value!r})" for p, cs in calls.items() for ln, name, first in cs
            if name in LOADERS and isinstance(first, ast.Constant) and isinstance(first.value, str)]
    downloads = [f"{p.relative_to(REPO)}:{ln} {name}" for p, cs in calls.items() for ln, name, _ in cs
                 if name in DOWNLOADERS]
    assert not bare, ("a loader is handed a literal, which it resolves as a hub id into the hub cache - pass the "
                      "snapshot's path in the snapshots root (core.workspace.snapshots_root):\n  " + "\n  ".join(bare))
    assert not downloads, ("the engine downloads from the hub - a snapshot is downloaded once, into the snapshots "
                           "root, outside the engine:\n  " + "\n  ".join(downloads))
