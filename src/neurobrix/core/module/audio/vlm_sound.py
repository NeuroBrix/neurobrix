"""The sound of a model that also reads images, from the `audio` block of its container's
`modules/processor/preprocessor_config.json` (contract 2.5), in numpy, for both branches.

Three front ends, by the block's `type`:
  semicausal_log_mel  `win_length // 2` zeros before the sound, frames of `win_length` samples every `hop_length` (the
                      last one asks for one sample more), a periodic Hann window, the magnitude over `n_fft` points, HTK
                      mel filters without a norm, `log(mel + mel_floor)`. It returns the frames and which of them are
                      real; the others hold zeros.
  waveform_frames     the raw samples, zero-padded to a multiple of `samples_per_token` and cut into rows, all real.
  whisper_mel         Whisper's log-mel, over the sound's own length (`windowing: whole`) or over windows of `n_samples`,
                      each zero-padded for the calculation and cut back to its real frames (`windowing: split`).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.module.audio import mel_dsp
from neurobrix.core.module.audio.sound_loading import SoundLoading, read_sound as sound_file, sound_loading

WHERE = "modules/processor/preprocessor_config.json audio"
_COUNTS = {
    "semicausal_log_mel": ("sample_rate", "n_fft", "win_length", "hop_length", "n_mels", "max_samples",
                           "pad_to_multiple_of"),
    "waveform_frames": ("sample_rate", "samples_per_token"),
    "whisper_mel": ("sample_rate", "n_fft", "hop_length", "n_mels"),
}
#: the front ends whose frames the model reads one vector each, at places the sound itself counts
FRAMES = ("semicausal_log_mel", "waveform_frames")


class Sound(NamedTuple):
    """`frames` [1, T, width] in float32; `real` [1, T], the frames made of the sound alone, None when all are."""
    frames: np.ndarray
    real: Optional[np.ndarray]


def _block(cache_path) -> dict:
    member = read_member(Path(cache_path) / "modules" / "processor" / "preprocessor_config.json")
    return read_fact(member, "audio", where="modules/processor/preprocessor_config.json", kind=dict)


def loading_of(cache_path) -> Tuple[SoundLoading, int]:
    """(how the container's creator opens a sound, the rate its model reads it at)."""
    block = _block(cache_path)
    return sound_loading(block, WHERE), read_fact(block, "sample_rate", where=WHERE, kind=int)


def kind_of(cache_path) -> str:
    """The front end the container's `audio` block names, one of the three."""
    return read_fact(_block(cache_path), "type", where=WHERE, kind=str, allowed=tuple(_COUNTS))


def sound_facts(cache_path, types: Sequence[str]) -> dict:
    """The `audio` block's `type`, one of `types`, and what that type reads, each refused by name when missing or
    mistyped. A null block is a creator that takes no sound."""
    block = _block(cache_path)
    kind = read_fact(block, "type", where=WHERE, kind=str, allowed=tuple(types))
    facts = {"type": kind, "sound_loading": sound_loading(block, WHERE)}
    counts = _COUNTS[kind]
    if kind == "whisper_mel":
        facts["windowing"] = read_fact(block, "windowing", where=WHERE, kind=str, allowed=("whole", "split"))
        counts += ("n_samples",) if facts["windowing"] == "split" else ()
    for key in counts:
        facts[key] = read_fact(block, key, where=WHERE, kind=int)
        if facts[key] <= 0:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE} '{key}' = {facts[key]}; it is a count.")
    if kind == "semicausal_log_mel":
        for key in ("mel_floor", "fmin", "fmax"):
            facts[key] = float(read_fact(block, key, where=WHERE, kind=float))
        facts["padding_side"] = read_fact(block, "padding_side", where=WHERE, kind=str, allowed=("right", "left"))
        for key in ("dither", "preemphasis"):              # neither is computed here: a creator that sets one is refused
            read_fact(block, key, where=WHERE, kind=float, allowed=(0.0,))
    return facts


def _samples(audio, facts: dict) -> np.ndarray:
    """The samples of the sound at the path `audio`, or `audio` itself when it is samples at the model's own rate."""
    return audio if isinstance(audio, np.ndarray) else sound_file(str(audio), facts["sound_loading"], facts["sample_rate"])


def named(audio) -> str:
    """How a refusal names a sound: its path, or the voice whose samples it is."""
    return "the voice's own sound" if isinstance(audio, np.ndarray) else str(audio)


def read_sound(audio_path: str, facts: dict) -> Sound:
    """The sound at `audio_path` as the front end `facts` (`sound_facts`, one of `FRAMES`) names makes it."""
    audio = _samples(audio_path, facts)
    if facts["type"] == "waveform_frames":
        width = facts["samples_per_token"]
        return Sound(np.pad(audio, (0, -len(audio) % width)).reshape(1, -1, width).astype(np.float32), None)
    return _semicausal_log_mel(audio, facts)


def whisper_windows(cache_path, audio) -> List[np.ndarray]:
    """The log-mel [n_mels, frames] of each window of the sound `audio` (a path, or samples at the model's rate): one over its own length, or one per
    `n_samples` samples, as the container's `audio` block says."""
    facts = sound_facts(cache_path, ("whisper_mel",))
    said, audio = named(audio), _samples(audio, facts)
    mel = lambda samples: mel_dsp.whisper_log_mel(samples, *(facts[k] for k in _COUNTS["whisper_mel"]))
    hop = facts["hop_length"]
    if facts["windowing"] == "whole":
        if len(audio) < hop:
            raise RuntimeError(f"ZERO FALLBACK: {said} holds {len(audio)} samples, too short for a frame of {hop}.")
        return [mel(audio)]
    size = facts["n_samples"]
    windows = [audio[at:at + size] for at in range(0, len(audio), size)]
    return [mel(np.pad(w, (0, size - len(w))))[:, :-(-len(w) // hop)] for w in windows]


def one_window(cache_path, audio) -> np.ndarray:
    """The log-mel [n_mels, frames] of a sound its model reads in one pass."""
    windows = whisper_windows(cache_path, audio)
    if len(windows) != 1:
        raise RuntimeError(f"ZERO FALLBACK: {named(audio)} makes {len(windows)} windows, and this model's flow reads one.")
    return windows[0]


def _semicausal_log_mel(audio: np.ndarray, facts: dict) -> Sound:
    audio = audio[:facts["max_samples"]]
    added = -len(audio) % facts["pad_to_multiple_of"]
    sides = (added, 0) if facts["padding_side"] == "left" else (0, added)
    window, hop = facts["win_length"], facts["hop_length"]
    before = window // 2
    held = np.pad(np.pad(audio, sides), (before, 0)).astype(np.float64)
    real = np.pad(np.pad(np.ones(len(audio), bool), sides), (before, 0))
    count = (len(held) - window - 1) // hop + 1
    if count < 1:
        raise RuntimeError(f"ZERO FALLBACK: a sound of {len(audio)} samples gives no frame of {window} samples.")
    starts = hop * np.arange(count)
    frames = held[starts[:, None] + np.arange(window)] * mel_dsp.hann_window(window, periodic=True)
    filters = mel_dsp.mel_filters(facts["sample_rate"], facts["n_fft"], facts["n_mels"], htk=True, norm=None,
                                   fmin=facts["fmin"], fmax=facts["fmax"])
    mel = np.abs(np.fft.rfft(frames, n=facts["n_fft"], axis=1)) @ filters.T
    kept = real[starts + window]
    log = np.log(mel + facts["mel_floor"]) * kept[:, None]
    return Sound(log[None].astype(np.float32), kept[None])
