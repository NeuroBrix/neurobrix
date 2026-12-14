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

_FORMAT, _MODULE = "nbx-module-tensors", "voices"
_ENTRY_KEYS = ("id", "key", "shape", "dtype", "espeak", "lexicon")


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
        return self.root / e.lexicon

    def stored(self, voice: str, read) -> Tuple[memoryview, str, Tuple[int, ...]]:
        """`voice`'s stored bytes, dtype and shape, read by the branch's one-read safetensors reader `read(path, keys)`
        (the voice's own bytes only); a stored shape or dtype other than the entry's is refused by name (the index and
        the file disagree on which tensor is the voice, or on how its bytes read)."""
        e = self.entry(voice)
        c = read(self.file, [e.key])[e.key]
        if tuple(c.shape) != e.shape or str(c.dtype) != e.dtype:
            raise _refuse(self.root / INDEX_FILE, f"says voice {voice!r} is {e.dtype} {list(e.shape)} and "
                                                  f"{self.file.name} stores {e.key!r} as {c.dtype} {list(c.shape)}")
        return c.raw, c.dtype, tuple(c.shape)


def _refuse(path: Path, what: str) -> RuntimeError:
    return RuntimeError(f"ZERO FALLBACK: the voice index {path} {what}: the container is malformed (rebuild it)")


def index_of(nbx_path) -> Optional[VoiceIndex]:
    """The voice index of the container at `nbx_path`, or None when it ships none (the one-file-per-voice layout). An
    index of another format or module, an entry missing a field, a voice listed twice, or a default that is not one of
    its voices, is refused by name."""
    root = Path(nbx_path)
    path = root / INDEX_FILE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != _FORMAT or data.get("module") != _MODULE:
        raise _refuse(path, f"is {data.get('format')!r} / {data.get('module')!r}, not {_FORMAT!r} / {_MODULE!r}")
    if not data.get("file"):
        raise _refuse(path, "names no file")
    entries: Dict[str, VoiceEntry] = {}
    for raw in data.get("entries") or ():
        missing = [k for k in _ENTRY_KEYS if k not in raw]
        if missing:
            raise _refuse(path, f"lists an entry without {missing} ({raw.get('id')!r})")
        if raw["id"] in entries:
            raise _refuse(path, f"lists voice {raw['id']!r} twice")
        entries[raw["id"]] = VoiceEntry(id=raw["id"], key=raw["key"], shape=tuple(int(d) for d in raw["shape"]),
                                        dtype=raw["dtype"], espeak=raw["espeak"], lexicon=raw["lexicon"] or None,
                                        language=raw.get("language"), gender=raw.get("gender"))
    if not entries:
        raise _refuse(path, "lists no voice")
    default = data.get("default") or None
    if default is not None and default not in entries:
        raise _refuse(path, f"declares default {default!r}, which it does not list")
    return VoiceIndex(root=root, file=path.parent / data["file"], default=default, entries=entries)
