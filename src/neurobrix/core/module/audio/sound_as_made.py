"""A sound written while it is made: a WAV whose header leaves its length open, then each piece in 16 bits, by the writer
that writes the whole file. A piece's peak is not the sound's: what goes past full scale is cut there, and said, where the
whole file is brought down to it."""
from __future__ import annotations

import io
import logging
import struct
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from neurobrix import decode_progress

log = logging.getLogger(__name__)
OPEN = 0xFFFFFFFF            # the length of a WAV that is not known yet, as every player reads it


def open_header(sample_rate: int) -> bytes:
    """The 44 bytes before the samples of one channel in 16 bits, its two lengths open."""
    return (b"RIFF" + struct.pack("<I", OPEN) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, 2 * sample_rate, 2, 16)
            + b"data" + struct.pack("<I", OPEN))


class SoundAsMade:
    """The pieces of one sound given to `write` as they come, the header before the first."""

    def __init__(self, write: Callable[[bytes], Any], sample_rate: int) -> None:
        self.pieces, self._peak, self._write, self._rate = 0, 0.0, write, sample_rate

    def hear(self, sound: Any) -> None:
        import soundfile
        samples = np.asarray(sound, dtype=np.float32)
        if samples.size != samples.shape[-1]:
            raise ValueError(f"a sound written as it is made has one channel, this one is {list(samples.shape)}")
        if not samples.size:
            return
        self._peak = max(self._peak, float(np.abs(samples).max()))
        raw = io.BytesIO()
        soundfile.write(raw, samples.reshape(-1), self._rate, format="RAW", subtype="PCM_16")
        self._write((b"" if self.pieces else open_header(self._rate)) + raw.getvalue())
        self.pieces += 1

    def tell(self) -> None:
        if self._peak > 1.0:
            log.info(f"--stream: this sound peaks at {self._peak:.2f} times full scale: what was sent as it was made is cut "
                     f"there; the whole file is brought down to it")


@contextmanager
def written_as_made(path: Any, defaults: Mapping[str, Any]) -> Iterator[None]:
    """`path` holds the sound of what runs here as it is made; the caller writes the whole file over it at the end."""
    from neurobrix.core.config.container_contract import read_count
    rate = read_count(defaults, "sample_rate", "runtime/defaults.json")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb", buffering=0) as out:
        sound = SoundAsMade(out.write, rate)
        with decode_progress.hearing(sound.hear):
            yield
        sound.tell()
