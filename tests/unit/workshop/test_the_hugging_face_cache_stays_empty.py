"""The engine never downloads into the Hugging Face hub cache. A model is downloaded once.

A snapshot is downloaded ONCE, into the configured snapshots root, and every
consumer reads it THERE — the build toolchain builds from it, vendor tools and
oracles load from it, the engine resolves its third-party fallbacks against it.
A second copy under the hub cache is a duplicate of NAS-resident data on the one
filesystem that cannot hold it.

On 2026-09-17 that cache held 4.0 G across 25 entries — and EVERY model in it
already had its snapshot on the NAS, verified by checksum, while the local disk
had reached 0 MB the same day. Four writers put it there: a bare hub id in the
audio output processor, a literal path with "otherwise try Hub" behind it in one
profiler, a bare hub id in another, and the R29 judging harness.

Until 2026-12-08 this gate read the hub cache of the machine running it, so its
verdict was whatever any program on that machine had left there (a vendor tool's
download failed the engine's suite). It now checks the ENGINE, hermetically, two
ways:

- the engine's one third-party snapshot resolution — the SNAC codec the audio
  output processor loads (`decode_snac_tokens`, the PyTorch branch's: the Triton branch decodes
  with the codec built into the container) through
  `core.workspace.snapshot_path` — runs against a synthetic snapshots root, with
  the hub cache pointed at an empty per-test directory and the hub offline; it
  must read the codec in that root, ask the hub for nothing, and leave the hub
  cache without model bytes;
- every call in `src/` that can reach the hub (`from_pretrained`,
  `snapshot_download`, `hf_hub_download`, `WhisperModel`) is read from the
  source: none is handed a bare hub id, and the engine calls no hub download
  function at all. The codec path is the only one cheap to run on a CPU; this
  scan covers the others and any new one.
"""

import ast
import os
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src" / "neurobrix"

#: Below this, an entry is bookkeeping (refs, version.txt, .locks), not a model.
BOOKKEEPING_BYTES = 1024 * 1024

#: The calls that resolve a hub id when handed one, and the functions that only download.
LOADERS = {"from_pretrained", "WhisperModel"}
DOWNLOADERS = {"snapshot_download", "hf_hub_download"}


def _models_with_bytes(cache: Path):
    if not cache.is_dir():
        return []
    found = []
    for entry in cache.iterdir():
        if not entry.name.startswith("models--"):
            continue
        total = 0
        for dirpath, _, names in os.walk(entry):
            for n in names:
                p = Path(dirpath) / n
                try:
                    if not p.is_symlink():
                        total += p.stat().st_size
                except OSError:
                    pass
        if total > BOOKKEEPING_BYTES:
            found.append((entry.name, total))
    return sorted(found, key=lambda t: -t[1])


@pytest.fixture
def an_empty_offline_hub(monkeypatch, tmp_path):
    """The hub cache an empty directory of this test (HF_HOME, HF_HUB_CACHE), the hub offline, and the snapshots root a
    synthetic one holding the codec's snapshot (`snac_24khz`: config.json and pytorch_model.bin)."""
    hub = tmp_path / "hf_home" / "hub"
    hub.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(hub.parent))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    snapshots = tmp_path / "snapshots"
    codec = snapshots / "snac_24khz"
    codec.mkdir(parents=True)
    (codec / "config.json").write_text('{"sampling_rate": 24000}')
    (codec / "pytorch_model.bin").write_bytes(b"\0" * 64)
    monkeypatch.setenv("NEUROBRIX_HF_SNAPSHOTS", str(snapshots))
    return hub, snapshots


def _the_codec_package(monkeypatch, torch):
    """A stand-in for the `snac` package (a third-party library, not an engine dependency) that dispatches as its
    `SNAC.from_pretrained` does: a directory is read in place (its config.json and pytorch_model.bin), anything else is
    a hub id resolved through the hub client into the hub cache — refused here, since the hub is offline. Returns the
    list of what it read and the list of what it asked the hub for."""
    read, fetched = [], []

    class SNAC:
        @classmethod
        def from_pretrained(cls, repo_id, **kwargs):
            if os.path.isdir(repo_id):
                read.extend(str(Path(repo_id) / f) for f in ("config.json", "pytorch_model.bin")
                            if (Path(repo_id) / f).is_file())
                return cls()
            fetched.append(repo_id)
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise OSError(f"{repo_id!r} is not a directory: it would be fetched from the hub (offline here)")
            raise AssertionError(f"{repo_id!r} would be downloaded into {os.environ.get('HF_HUB_CACHE')}")

        def to(self, _device):
            return self

        def eval(self):
            return self

        def decode(self, codes):
            return torch.zeros(1, 1, 2048 * codes[0].shape[-1])

    monkeypatch.setitem(sys.modules, "snac", types.SimpleNamespace(SNAC=SNAC))
    return read, fetched


@pytest.mark.parametrize("side", ["pytorch"])   # the Triton branch runs no torch codec (a container carries its own)
def test_the_audio_codec_is_read_in_the_snapshots_root_and_nothing_reaches_the_hub_cache(
        an_empty_offline_hub, monkeypatch, side):
    # The PyTorch branch decodes with SNAC, a torch model, and `decode_snac_tokens` imports torch first: on a host without
    # torch the codec cannot run, so this case skips by name; the source scan below needs no torch and still runs.
    torch = pytest.importorskip("torch", reason="the SNAC codec the PyTorch branch decodes with is a torch model")
    import importlib
    hub, snapshots = an_empty_offline_hub
    read, fetched = _the_codec_package(monkeypatch, torch)
    processor = importlib.import_module(f"neurobrix.{side}.core.module.audio.output_processor").AudioOutputProcessor
    audio_token_start, frames = 128266, 2
    audio = processor.decode_snac_tokens(list(range(audio_token_start, audio_token_start + 7 * frames)),
                                         audio_token_start=audio_token_start)
    assert tuple(audio.shape[:2]) == (1, 1)
    assert fetched == []
    assert read == [str(snapshots / "snac_24khz" / "config.json"), str(snapshots / "snac_24khz" / "pytorch_model.bin")]
    offenders = _models_with_bytes(hub)
    assert not offenders, (
        "the Hugging Face hub cache is holding model bytes:\n  "
        + "\n  ".join(f"{n}: {s / 2**20:.0f} MB" for n, s in offenders)
        + "\nA snapshot is downloaded once, into the configured snapshots root, "
          "and read there. Find what fetched this — a bare hub id handed to "
          "`from_pretrained`, or a path that falls back to the local disk — and "
          "fix it at that source rather than deleting the bytes and waiting."
    )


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


def test_no_engine_call_hands_the_hub_a_bare_id_or_downloads():
    calls = {p: _hub_calls(p) for p in sorted(SRC.rglob("*.py"))}
    assert any(calls.values()), "no hub-reaching call found in src/: the scan reads nothing"
    bare = [f"{p.relative_to(REPO)}:{ln} {name}({first.value!r})" for p, cs in calls.items() for ln, name, first in cs
            if name in LOADERS and isinstance(first, ast.Constant) and isinstance(first.value, str)]
    downloads = [f"{p.relative_to(REPO)}:{ln} {name}" for p, cs in calls.items() for ln, name, _ in cs
                 if name in DOWNLOADERS]
    assert not bare, ("a loader is handed a literal, which it resolves as a hub id into the hub cache — pass the "
                      "snapshot's path in the snapshots root (core.workspace.snapshot_path):\n  " + "\n  ".join(bare))
    assert not downloads, ("the engine downloads from the hub — a snapshot is downloaded once, into the snapshots "
                           "root, outside the engine:\n  " + "\n  ".join(downloads))
