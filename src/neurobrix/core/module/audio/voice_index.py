"""The voices a container ships, as its voice index declares them: one brick, read by both engine branches.

A container built for multi-voice speech keeps every voice in ONE safetensors file
(`modules/voices/voices.safetensors`, one tensor per voice) described by `modules/voices/index.json`:

    {"format": "nbx-module-tensors", "version": "1", "module": "voices", "file": "voices.safetensors",
     "default": <a voice id>, "entries": [{"id", "key", "source", "shape", "dtype", "language", "lang_code",
                                          "espeak", "gender", "lexicon"}, ...]}

Each entry names the tensor that holds the voice (`key`) and the pronunciation lexicon of the language it speaks
(`lexicon`, a path inside the container; null where the container holds no lexicon for that language). This module
reads the index and answers by name; it reads no tensor (each branch reads the voice's bytes with its own reader) and
names no voice: every name comes from the index. A container without an index ships its voices one file each
(`modules/voices/<voice>.pt`, the older layout), answered by `index_of` returning None.

Standard library only: it is imported by both branches and by the serving layer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = ["INDEX_FILE", "VoiceEntry", "VoiceIndex", "index_of"]

#: where a container keeps its voice index, relative to the container root
INDEX_FILE = Path("modules") / "voices" / "index.json"

_FORMAT, _MODULE, _VERSION = "nbx-module-tensors", "voices", "1"
_ENTRY_KEYS = ("id", "key", "shape", "dtype", "espeak", "lexicon")
#: the voice layouts both branches' loaders bind (pytorch/core/audio_frontend._bind_styles,
#: triton/audio_frontend._load_voicepack_np): one style row [W], one row per phoneme count [N, W], or one [1, W]
#: row per phoneme count [N, 1, W]
_RANKS = (1, 2, 3)


@dataclass(frozen=True)
class VoiceEntry:
    """One voice of the index: the tensor that holds it, its stored dtype and shape, the espeak language it speaks and
    the lexicon of that language (a path inside the container, or None where the container holds none)."""
    id: str
    key: str
    shape: Tuple[int, ...]
    dtype: str
    espeak: str
    lexicon: Optional[str]
    language: Optional[str] = None
    gender: Optional[str] = None


@dataclass(frozen=True)
class VoiceIndex:
    """A container's voice index: its voices by id, the one it declares as default, and the file holding them."""
    root: Path
    file: Path
    default: Optional[str]
    entries: Dict[str, VoiceEntry]

    @property
    def names(self) -> List[str]:
        return sorted(self.entries)

    def entry(self, voice: str) -> VoiceEntry:
        """The entry of `voice`, refused by name when the index lists no such voice (never another voice)."""
        if voice not in self.entries:
            raise RuntimeError(f"ZERO FALLBACK: voice '{voice}' was requested but this model's voice index "
                               f"({self.root / INDEX_FILE}) lists no such voice. Available voices: "
                               f"{', '.join(self.names)}. Substituting another voice would answer a different question.")
        return self.entries[voice]

    def lexicon_of(self, voice: str) -> Path:
        """The pronunciation lexicon of the language `voice` speaks, refused by name where the container holds none
        (text read by another language's rules is fluent speech that says other words)."""
        e = self.entry(voice)
        if not e.lexicon:
            raise RuntimeError(f"ZERO FALLBACK: voice '{voice}' speaks {e.language or e.espeak} ({e.espeak}) and this "
                               f"container holds no pronunciation lexicon for that language (its voice index names "
                               f"none). Ask for a voice whose language it holds one for.")
        return _inside(self.root, e.lexicon, f"names the lexicon of voice {voice!r} as")

    def stored(self, voice: str, read) -> Tuple[memoryview, str, Tuple[int, ...]]:
        """`voice`'s stored bytes, dtype and shape, read by the branch's one-read safetensors reader `read(path, keys)`
        (the voice's own bytes only); a stored shape or dtype other than the entry's is refused by name (the index and
        the file disagree on which tensor is the voice, or on how its bytes read)."""
        e = self.entry(voice)
        if len(e.shape) not in _RANKS or (len(e.shape) == 3 and e.shape[1] != 1):
            raise _refuse(self.root / INDEX_FILE, f"says voice {voice!r} is {list(e.shape)}, a layout no loader binds "
                                                  f"(a style row [W], [N, W] or [N, 1, W])")
        c = read(self.file, [e.key])[e.key]
        if tuple(c.shape) != e.shape or str(c.dtype) != e.dtype:
            raise _refuse(self.root / INDEX_FILE, f"says voice {voice!r} is {e.dtype} {list(e.shape)} and "
                                                  f"{self.file.name} stores {e.key!r} as {c.dtype} {list(c.shape)}")
        return c.raw, c.dtype, tuple(c.shape)


def _refuse(path: Path, what: str) -> RuntimeError:
    return RuntimeError(f"ZERO FALLBACK: the voice index {path} {what}: the container is malformed (rebuild it)")


def _inside(root: Path, named: str, what: str) -> Path:
    """`named` (a path the index declares, relative to the container), refused by name when it resolves outside the
    container: an absolute path, a `..` or a symbolic link leading elsewhere is never read."""
    path = root / named
    if not path.resolve().is_relative_to(root.resolve()):
        raise _refuse(root / INDEX_FILE, f"{what} {named!r}, which resolves outside the container ({path.resolve()})")
    return path


def index_of(nbx_path) -> Optional[VoiceIndex]:
    """The voice index of the container at `nbx_path`, or None when it ships none (the one-file-per-voice layout). An
    index that is not a readable file, of another format, module or version, an entry missing a field or with a
    dimension that is not an integer, a voice listed twice, a default that is not one of its voices, a file or lexicon
    outside the container, or a voices file or lexicon the container does not hold, is refused by name."""
    root = Path(nbx_path)
    path = root / INDEX_FILE
    if not path.exists() and not path.is_symlink():
        return None
    if not path.is_file():
        raise _refuse(path, "is not a file (a directory or a link to nothing): it cannot be read")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != _FORMAT or data.get("module") != _MODULE:
        raise _refuse(path, f"is {data.get('format')!r} / {data.get('module')!r}, not {_FORMAT!r} / {_MODULE!r}")
    if data.get("version") != _VERSION:
        raise _refuse(path, f"is version {data.get('version')!r}; this engine reads version {_VERSION!r}")
    if not data.get("file"):
        raise _refuse(path, "names no file")
    entries: Dict[str, VoiceEntry] = {}
    for raw in data.get("entries") or ():
        missing = [k for k in _ENTRY_KEYS if k not in raw]
        if missing:
            raise _refuse(path, f"lists an entry without {missing} ({raw.get('id')!r})")
        if raw["id"] in entries:
            raise _refuse(path, f"lists voice {raw['id']!r} twice")
        if not all(type(d) is int for d in raw["shape"]):
            raise _refuse(path, f"says voice {raw['id']!r} is {raw['shape']!r}: every dimension must be an integer")
        entries[raw["id"]] = VoiceEntry(id=raw["id"], key=raw["key"], shape=tuple(raw["shape"]),
                                        dtype=raw["dtype"], espeak=raw["espeak"], lexicon=raw["lexicon"] or None,
                                        language=raw.get("language"), gender=raw.get("gender"))
    if not entries:
        raise _refuse(path, "lists no voice")
    default = data.get("default") or None
    if default is not None and default not in entries:
        raise _refuse(path, f"declares default {default!r}, which it does not list")
    for e in entries.values():
        if e.lexicon and not _inside(root, e.lexicon, f"names the lexicon of voice {e.id!r} as").is_file():
            raise _refuse(path, f"names the lexicon of voice {e.id!r} as {e.lexicon}, which the container does "
                                f"not hold")
    file = _inside(root, str(INDEX_FILE.parent / data["file"]), "names the voices file")
    if not file.is_file():
        raise _refuse(path, f"names the voices file {data['file']!r}, which the container does not hold ({file})")
    return VoiceIndex(root=root, file=file, default=default, entries=entries)
