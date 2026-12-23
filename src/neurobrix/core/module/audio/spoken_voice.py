"""The voice a request speaks in: one the container ships, one in a file, or the mean of several (`--speaker
af_heart,af_bella,mine.pt`), for both branches. The creator's own rule (hexgrad/kokoro `kokoro/pipeline.py`
`load_voice`): a voice named twice counts twice. Numpy on the host; a file is read by the branch's own readers, none of
which runs what the file says."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Mapping, NamedTuple, Optional

import numpy as np

from neurobrix.core.module.audio.voice_index import VoiceEntry, VoiceIndex

#: a voice is a file where its name ends so
SAFETENSORS, PICKLED = (".safetensors",), (".pt", ".pth")

#: a file, or some keys of it -> {name: its stored tensor (raw bytes, dtype, shape)}
Read = Callable[..., Mapping[str, Any]]


class SpokenVoice(NamedTuple):
    """`name`, as the request gives it; `table` [phonemes, styles]; `first`, the entry of the first voice named, None
    where it is a file, which states no language."""
    name: str
    table: np.ndarray
    first: Optional[VoiceEntry]

    def style(self, phonemes: int) -> np.ndarray:
        """The row of a segment of `phonemes` phonemes."""
        if phonemes > len(self.table):
            raise RuntimeError(f"ZERO FALLBACK: voice {self.name!r} holds the styles of {len(self.table)} phonemes at most "
                               f"and this segment has {phonemes}.")
        return self.table[phonemes - 1:phonemes]


def is_a_file(name: str) -> bool:
    return name.lower().endswith((*SAFETENSORS, *PICKLED))


def voices_named(asked: str) -> List[str]:
    """The voices `asked` names, between commas, always, as the creator's `load_voice` reads them."""
    names = [name.strip() for name in asked.split(",")]
    if not all(names):
        raise RuntimeError(f"ZERO FALLBACK: --speaker {asked!r}: a voice of the mix has no name.")
    return names


def from_anywhere(asked: str) -> str:
    """`asked` with its files by their whole paths, for a process that runs in another folder."""
    whole = [str(Path(name).expanduser().resolve()) if is_a_file(name) else name for name in voices_named(asked)]
    if held := [path for path in whole if "," in path]:
        raise RuntimeError(f"ZERO FALLBACK: --speaker {held[0]!r}: a comma separates two voices, and this path holds one.")
    return ",".join(whole)


def voice_asked(asked: str, index: VoiceIndex, read: Read, read_pickled: Read) -> SpokenVoice:
    """The voice of a request. `read(path, keys)` reads a safetensors file, `read_pickled(path)` one that PyTorch
    saved."""
    names = voices_named(asked)
    first = None if is_a_file(names[0]) else index.entry(names[0])
    held = {name: _of_a_file(name, index, read, read_pickled) if is_a_file(name) else _shipped(name, index, read)
            for name in names}
    tables = [held[name] for name in names]
    if len(tables) == 1:
        return SpokenVoice(asked, tables[0], first)
    if len({table.shape for table in tables}) > 1:
        raise RuntimeError("ZERO FALLBACK: the voices of a mix have one size: "
                           + ", ".join(f"{name!r} is {list(held[name].shape)}" for name in held) + ".")
    return SpokenVoice(asked, np.mean(np.stack([t.astype(np.float32) for t in tables]), axis=0), first)


def _table(name: str, raw: Any, dtype: str, shape: Any) -> np.ndarray:
    if dtype not in ("float32", "float16"):
        raise RuntimeError(f"ZERO FALLBACK: voice {name!r} is stored as {dtype}; a voice is read as float32 or float16.")
    return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape[0], -1)


def _shipped(name: str, index: VoiceIndex, read: Read) -> np.ndarray:
    return _table(name, *index.stored(name, read))


def _of_a_file(name: str, index: VoiceIndex, read: Read, read_pickled: Read) -> np.ndarray:
    """The one tensor of the file `name`, of the width of the model's own voices."""
    path = Path(name).expanduser()
    if not path.is_file():
        raise RuntimeError(f"ZERO FALLBACK: --speaker {name!r}: there is no such file.")
    try:
        held = read(path, None) if is_safetensors(name) else read_pickled(path)
    except Exception as wrong:                       # a file of any other kind, by whatever its reader stops on
        raise RuntimeError(f"ZERO FALLBACK: --speaker {name!r} is no voice: {wrong}") from wrong
    if len(held) != 1:
        raise RuntimeError(f"ZERO FALLBACK: --speaker {name!r} holds {len(held)} tensors; the file of a voice holds one.")
    (stored,) = held.values()
    shape, width = tuple(stored.shape), next(iter(index.entries.values())).shape[-1]
    if len(shape) not in (2, 3) or shape[-1] != width or shape[1:-1] not in ((), (1,)) or not shape[0]:
        raise RuntimeError(f"ZERO FALLBACK: --speaker {name!r} is {list(shape)}; a voice of this model is [phonemes, "
                           f"{width}] or [phonemes, 1, {width}].")
    return _table(name, stored.raw, str(stored.dtype), shape)


def is_safetensors(name: str) -> bool:
    return name.lower().endswith(SAFETENSORS)
