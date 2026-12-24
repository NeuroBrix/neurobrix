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
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.flow.conversation import SaidIn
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


#: The samples the last stretch of a video's sound is completed to with silence: the creator's own number.
_LAST_STRETCH = 1600


def _samples(audio, facts: dict, whole: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """The samples of the sound at the path `audio`, or `audio` itself when it is samples at the model's own rate. Of the
    sound of a video, its span; `whole`: the sounds of the videos already read, by their paths."""
    if isinstance(audio, np.ndarray):
        return audio
    if not (isinstance(audio, SaidIn) and audio.of_a_video):
        return sound_file(str(audio), facts["sound_loading"], facts["sample_rate"])
    whole = {} if whole is None else whole
    if audio not in whole:
        whole[audio] = sound_file(str(audio), facts["sound_loading"], facts["sample_rate"], of_a_video=True)
    if audio.span is None:
        return whole[audio]
    wave = whole[audio][slice(*(int(at * facts["sample_rate"]) for at in audio.span))]
    return np.pad(wave, (0, max(0, _LAST_STRETCH - len(wave)))) if audio.last else wave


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


class Mel(NamedTuple):
    """The log-mel `frames` [n_mels, T] a tower is handed for one run; the first `real` ones are the sound's own."""
    frames: np.ndarray
    real: int


def whisper_mels(cache_path, sounds: Sequence[Any]) -> List[List[Mel]]:
    """The runs of the tower for the `sounds` of a request (each a path, or samples at the model's rate), one list a sound:
    over its own length, or one per `n_samples` samples, as the container's `audio` block says. Runs of one request are
    put together as its creator puts them (`mel_dsp.several_sounds`): sounds he joins make one list."""
    facts = sound_facts(cache_path, ("whisper_mel",))
    videos: Dict[str, np.ndarray] = {}
    waves, hop = [_samples(sound, facts, videos) for sound in sounds], facts["hop_length"]
    size = facts["n_samples"] if facts["windowing"] == "split" else None
    if size is None:
        for sound, wave in zip(sounds, waves):
            if len(wave) < hop:
                raise RuntimeError(f"ZERO FALLBACK: {named(sound)} holds {len(wave)} samples, too short for a frame of {hop}.")
    runs = sum(1 if size is None else -(-len(wave) // size) for wave in waves)
    how = mel_dsp.APART if runs < 2 else mel_dsp.several_sounds(_block(cache_path), WHERE)
    if how == mel_dsp.JOINED:
        waves = _joined_in_a_message(sounds, waves)
    longest = max(map(len, waves)) if how == mel_dsp.PADDED_SOUNDS else 0
    mel = lambda samples: mel_dsp.whisper_log_mel(samples, *(facts[k] for k in _COUNTS["whisper_mel"]))
    made = []
    for wave in waves:
        if size is None:
            held = np.pad(wave, (0, max(0, longest - len(wave))))
            made.append([_own(mel(held), -(-len(wave) // hop))])
        else:
            windows = [wave[at:at + size] for at in range(0, len(wave), size)]
            made.append([_own(mel(np.pad(w, (0, size - len(w)))), -(-len(w) // hop)) for w in windows])
    if how in (mel_dsp.PADDED_FEATURES, mel_dsp.JOINED):
        most = max(one.real for of_one in made for one in of_one)
        made = [[Mel(np.pad(one.frames, ((0, 0), (0, most - one.real))), one.real) for one in of_one] for of_one in made]
    return made


def _own(mel: np.ndarray, frames: int) -> Mel:
    """The first `frames` of `mel`, a sound's own; a sound of a length its hop does not divide has none for its rest when
    nothing follows it."""
    mel = mel[:, :frames]
    return Mel(mel, int(mel.shape[1]))


def _joined_in_a_message(sounds: Sequence[Any], waves: Sequence[np.ndarray]) -> List[np.ndarray]:
    """`waves`, those of the sounds that stand in one message (`SaidIn`) end to end."""
    joined, before = [], None
    for sound, wave in zip(sounds, waves):
        turn = sound.turn if isinstance(sound, SaidIn) else None
        if turn is not None and turn == before:
            joined[-1] = np.concatenate([joined[-1], wave])
        else:
            joined.append(wave)
        before = turn
    return joined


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
