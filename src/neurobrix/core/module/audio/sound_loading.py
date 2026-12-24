"""How a sound file becomes the wave a model reads: the container's `sound_loading` (contract 2.5), by the tool its
creator uses for each step, in numpy, for both branches.

  1. `reader` opens the file: `ffmpeg` with the creator's own options, or `soundfile`; a file `soundfile` does not open
     goes through ffmpeg when `other_formats` says so, else it is refused.
  2. `channels` makes one channel of them: their mean, the first, or `one` (a file of several is refused).
  3. `resampler` brings the wave to the model's rate: soxr, resampy, torchaudio's sinc, or ffmpeg while it reads.
     It is never called when the rates are equal; a creator without one takes no other rate.

A web address is never fetched; the sound of a video is taken only of a video the request asks to hear. Both are refused by
name otherwise."""
from __future__ import annotations

import io
import math
import os
import re
import struct
import subprocess
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from neurobrix import branch_door
from neurobrix.core.components.ffmpeg import ffmpeg_library
from neurobrix.core.config.container_contract import ContractRefusal, read_fact

_TOOLS = {
    "ffmpeg": {},
    "soxr": {"quality": (str, ("HQ",)), "length": (str, ("ceil", "tool"))},
    "resampy": {"filter": (str, ("kaiser_best",)), "length": (str, ("ceil",))},
    "torchaudio": {"method": (str, ("sinc_interp_hann",)), "lowpass_filter_width": (int, None),
                   "rolloff": (float, None), "length": (str, ("tool", "round_half_up"))},
}
_INT16_SCALE = 32768.0
_ADDRESS = re.compile(r"[a-z][a-z0-9+.\-]+:/", re.IGNORECASE)
_SOUND_STREAM = re.compile(r"^\s*Stream #\d+:\d+.*?: Audio: ", re.MULTILINE)
_VIDEO_STREAM = re.compile(r"^\s*Stream #\d+:\d+.*?: Video: (?!.*\(attached pic\))", re.MULTILINE)


class SoundLoading(NamedTuple):
    """The container's `sound_loading`, validated. `where` names its place for a refusal."""
    reader: str
    ffmpeg_args: Optional[Tuple[str, ...]]
    channels: str
    resampler: Optional[dict]
    other_formats: Optional[str]
    where: str


def resampler_facts(member: Mapping[str, Any], key: str, where: str) -> Optional[dict]:
    """The resampler `member[key]` names, one of the contract's four forms, or None (a creator that has none)."""
    block = read_fact(member, key, where=where, kind=dict, nullable=True)
    if block is None:
        return None
    here = f"{where} {key}"
    facts = {"tool": read_fact(block, "tool", where=here, kind=str, allowed=tuple(_TOOLS))}
    for name, (kind, allowed) in _TOOLS[facts["tool"]].items():
        facts[name] = read_fact(block, name, where=here, kind=kind, allowed=allowed)
    return facts


def sound_loading(member: Mapping[str, Any], where: str) -> SoundLoading:
    """`member["sound_loading"]`, every sub-key required, refused by name when one is missing or when two disagree."""
    block = read_fact(member, "sound_loading", where=where, kind=dict)
    here = f"{where} sound_loading"
    reader = read_fact(block, "reader", where=here, kind=str, allowed=("ffmpeg", "soundfile"))
    args = read_fact(block, "ffmpeg_args", where=here, kind=list, nullable=True)
    channels = read_fact(block, "channels", where=here, kind=str, allowed=("mean", "first", "one"))
    resampler = resampler_facts(block, "resampler", here)
    other = read_fact(block, "other_formats", where=here, kind=str, allowed=("ffmpeg",), nullable=True)
    by_ffmpeg = reader == "ffmpeg"
    if by_ffmpeg != (args is not None) or by_ffmpeg != (resampler is not None and resampler["tool"] == "ffmpeg"):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {here} has reader {reader!r}, ffmpeg_args {args!r} and "
                              f"resampler {resampler!r}; the options and the rate change of ffmpeg go with its reader, "
                              f"and only with it.")
    if by_ffmpeg and ("s16le" not in args or "-ar" not in args[:-1]):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {here} ffmpeg_args {args!r} do not ask for 16-bit samples "
                              f"('s16le') at a stated rate ('-ar').")
    return SoundLoading(reader, None if args is None else tuple(map(str, args)), channels, resampler, other, here)


def read_sound(path, loading: SoundLoading, rate: int, slowest: int = 0, of_a_video: bool = False) -> np.ndarray:
    """The sound file at `path`, or the sound of the video there, as one float32 channel at `rate` samples per second; one
    sampled less than `slowest` times per second is refused."""
    file = _local_file(path)
    if loading.reader == "ffmpeg":
        asked = int(loading.ffmpeg_args[loading.ffmpeg_args.index("-ar") + 1])
        if asked != rate:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {loading.where} ffmpeg_args ask for {asked} samples per "
                                  f"second and the model reads {rate}.")
        wave = np.frombuffer(_ffmpeg(file, loading.ffmpeg_args, of_a_video), np.int16).astype(np.float32) / np.float32(_INT16_SCALE)
    else:
        channels, own_rate = _opened(file, loading, of_a_video)
        if own_rate < slowest:
            raise RuntimeError(f"ZERO FALLBACK: {file} is sampled {own_rate} times per second and this model's creator takes "
                               f"no less than {slowest}. Give a sound of {slowest} or more.")
        wave = resampled(_one_channel(channels, loading.channels, file), own_rate, rate, loading.resampler,
                         f"{file} ({loading.where})")
    if not wave.size:
        raise RuntimeError(f"ZERO FALLBACK: {file} holds no sample.")
    return np.ascontiguousarray(wave, dtype=np.float32)


def resampled(wave: np.ndarray, source: int, target: int, how: Optional[dict], where: str) -> np.ndarray:
    """`wave`, sampled at `source`, at `target` samples per second by the tool `how` (`resampler_facts`) names."""
    if source == target:
        return wave
    if how is None or how["tool"] == "ffmpeg":
        raise RuntimeError(f"ZERO FALLBACK: {where} is sampled {source} times per second, the model reads {target}, and "
                           f"its creator changes no rate. Give a sound at {target}.")
    if how["tool"] == "torchaudio":
        sinc_resample, = branch_door.names("sound_tools", "", "sinc_resample")
        out = sinc_resample(wave, source, target, lowpass_filter_width=how["lowpass_filter_width"],
                            rolloff=how["rolloff"], method=how["method"])
    elif how["tool"] == "soxr":
        out = _tool("soxr", where).resample(wave, source, target, quality=how["quality"])
    else:
        out = _tool("resampy", where).resample(wave, source, target, filter=how["filter"], axis=-1)
    if how["length"] == "ceil":                             # librosa's: the product in float64, as it writes it
        n = int(math.ceil(len(wave) * (float(target) / source)))
        out = np.pad(out[:n], (0, max(0, n - len(out))))
    elif how["length"] == "round_half_up":
        out = out[:(2 * len(wave) * target + source) // (2 * source)]
    return np.asarray(out, dtype=np.float32)


def through_pcm16(wave: np.ndarray) -> np.ndarray:
    """`wave` as a 16-bit file gives it back, what `soundfile` writes then reads: each sample rounded to 32 bits, of
    which the file keeps the 16 upper ones."""
    whole = np.clip(np.rint(np.asarray(wave, np.float64) * 2.0 ** 31), -(2 ** 31), 2 ** 31 - 1).astype(np.int64)
    return ((whole >> 16) / _INT16_SCALE).astype(np.float32)


def _tool(name: str, where: str):
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(f"ZERO FALLBACK: {where} needs another sampling rate, which its creator makes with '{name}', "
                           f"and that package is not here. It is installed with neurobrix where it publishes a build for "
                           f"the platform: reinstall neurobrix, or give a sound at the model's own rate.") from exc


def _local_file(path) -> str:
    text = str(path)
    if _ADDRESS.match(text):
        raise RuntimeError(f"ZERO FALLBACK: {text!r} is a web address; the engine reads a sound from a file of this "
                           f"machine. Download it first.")
    if not Path(text).is_file():
        raise FileNotFoundError(f"Audio file not found: {text}")
    return text


def _opened(file: str, loading: SoundLoading, of_a_video: bool = False) -> Tuple[np.ndarray, int]:
    """(samples [n, channels] in float32, rate) of a file at its own rate."""
    import soundfile
    try:
        return soundfile.read(file, dtype="float32", always_2d=True)
    except soundfile.LibsndfileError as exc:
        if loading.other_formats is None:
            raise RuntimeError(f"ZERO FALLBACK: {file} is not a sound file this model's creator opens ({exc}); give it "
                               f"as WAV or FLAC.") from exc
    return _wav16(_ffmpeg(file, ("-vn", "-acodec", "pcm_s16le", "-f", "wav", "-"), of_a_video), file)


def _one_channel(samples: np.ndarray, how: str, file: str) -> np.ndarray:
    if how == "one" and samples.shape[1] != 1:
        raise RuntimeError(f"ZERO FALLBACK: {file} has {samples.shape[1]} channels and this model's creator takes one.")
    return samples.T.mean(axis=0) if how == "mean" else samples[:, 0]


def has_a_sound(video) -> bool:
    """Whether the video at the path `video` holds a sound."""
    return _SOUND_STREAM.search(_asked_of_ffmpeg(_local_file(video), ()).stderr.decode("utf-8", errors="replace")) is not None


def _asked_of_ffmpeg(file: str, options) -> subprocess.CompletedProcess:
    # the absolute path: a file name is never read as one of ffmpeg's protocols, nor does a play list fetch anything
    command = [ffmpeg_library().get_ffmpeg_exe(), "-nostdin", "-threads", "0", "-protocol_whitelist", "file", "-i", os.path.abspath(file)]
    return subprocess.run([*command, *options], stdin=subprocess.DEVNULL, capture_output=True)


def _ffmpeg(file: str, options, of_a_video: bool = False) -> bytes:
    """What ffmpeg writes on its output for `file` with the creator's `options`; a video is refused, unless its sound is
    what is asked."""
    done = _asked_of_ffmpeg(file, options)
    said = done.stderr.decode("utf-8", errors="replace")
    if not of_a_video and _VIDEO_STREAM.search(said):
        raise RuntimeError(f"ZERO FALLBACK: {file} is a video, given as a sound. Extract its sound to a WAV file first; a "
                           f"model that hears the videos it is shown takes it with --input-video and --video-sound.")
    if done.returncode != 0:
        raise RuntimeError(f"ZERO FALLBACK: ffmpeg does not read {file} (exit {done.returncode}): {said.strip()[-400:]}")
    return done.stdout


def _wav16(raw: bytes, file: str) -> Tuple[np.ndarray, int]:
    """(samples [n, channels], rate) of the 16-bit WAV ffmpeg wrote on a pipe: its sizes are unknown to its header, so
    the samples run to the end."""
    stream = io.BytesIO(raw)
    stream.seek(12)
    channels = rate = None
    while len(head := stream.read(8)) == 8:
        name, size = struct.unpack("<4sI", head)
        if name == b"fmt ":
            _, channels, rate = struct.unpack("<HHI", stream.read(size)[:8])
        elif name == b"data" and channels:
            samples = np.frombuffer(raw, np.int16, offset=stream.tell())
            return samples.reshape(-1, channels).astype(np.float32) / np.float32(_INT16_SCALE), rate
        else:
            stream.seek(size + size % 2, 1)
    raise RuntimeError(f"ZERO FALLBACK: ffmpeg gave no sound for {file}.")
