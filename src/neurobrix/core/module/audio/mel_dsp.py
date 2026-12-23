"""Vendor-free numpy mel / waveform DSP - shared by BOTH execution modes (R34).

Pure numpy + stdlib log-mel / raw-waveform feature extraction. NO torch, NO
torchaudio, NO librosa, NO transformers. This is the single source of truth for
the audio front-end DSP: the compiled path
(`pytorch/core/flow/audio_utils.py`) and the triton path
(`triton/audio_frontend.py`) both import these functions and only differ in how
they wrap the resulting numpy array (torch.Tensor vs NBXTensor) at the boundary.

Validated bit-close to the original vendor extractors (whisper mel maxdiff
~1.7e-5, conformer ~1.3e-5; filterbank vs torchaudio ~5e-6 - fp32-level), then
proven by STT of each model. Preprocessing types:
whisper_mel (Whisper/Voxtral), nemo_mel (Canary/Parakeet), conformer_mel
(Granite), raw_waveform, as the container's preprocessor_config `type` names them.
"""
import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from neurobrix import branch_door
from neurobrix.core.module.audio.sound_loading import read_sound, sound_loading


# ---------------------------------------------------------------------------
# STFT and mel filters (numpy)
# ---------------------------------------------------------------------------
def hann_window(n: int, *, periodic: bool) -> np.ndarray:
    """Hann window of n samples: periodic (torch.hann_window's default, librosa's fftbins) or
    symmetric (torch.hann_window(periodic=False), NeMo's)."""
    return (np.hanning(n + 1)[:-1] if periodic else np.hanning(n)).astype(np.float64)


def _stft_power(audio: np.ndarray, n_fft: int, hop_length: int, *, window: np.ndarray,
                pad_mode: str) -> np.ndarray:
    """Centered power spectrogram via numpy rfft: `n_fft // 2` samples added at each edge by
    `pad_mode` ("reflect", or "constant" = zeros, torch.stft's two modes), `window` zero-centred
    inside n_fft as torch.stft places a shorter window. [n_freqs, frames]."""
    win = np.asarray(window, dtype=np.float64)
    if len(win) < n_fft:
        left = (n_fft - len(win)) // 2
        win = np.pad(win, (left, n_fft - len(win) - left))
    if pad_mode not in ("reflect", "constant"):
        raise RuntimeError(f"ZERO FALLBACK: STFT pad_mode {pad_mode!r} is not one of 'reflect', 'constant'.")
    a = np.pad(audio.astype(np.float64), (n_fft // 2, n_fft // 2), mode=pad_mode)
    return _power(a, n_fft, hop_length, win)


def _power(samples: np.ndarray, n_fft: int, hop_length: int, window: np.ndarray) -> np.ndarray:
    """[n_freqs, frames]: the power of each whole frame of `n_fft` samples, one every `hop_length`."""
    nframes = 1 + (len(samples) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(nframes)[:, None]
    return (np.abs(np.fft.rfft(samples[idx] * window, n=n_fft, axis=1)) ** 2).T


def _hz_to_mel(freqs: np.ndarray, *, htk: bool) -> np.ndarray:
    """Hz → mel. htk=True: O'Shaughnessy log; htk=False: Slaney auditory toolbox
    (linear below 1 kHz, log above) - both bit-for-bit as librosa.hz_to_mel."""
    freqs = np.asarray(freqs, dtype=float)
    if htk:
        return 2595.0 * np.log10(1.0 + freqs / 700.0)
    f_min, f_sp = 0.0, 200.0 / 3.0
    mels = (freqs - f_min) / f_sp
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_t = freqs >= min_log_hz
    safe = np.where(log_t, freqs, min_log_hz)   # the linear branch never reaches the log
    mels = np.where(log_t, min_log_mel + np.log(safe / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz(mels: np.ndarray, *, htk: bool) -> np.ndarray:
    """mel → Hz, inverse of _hz_to_mel (librosa.mel_to_hz)."""
    mels = np.asarray(mels, dtype=float)
    if htk:
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    f_min, f_sp = 0.0, 200.0 / 3.0
    freqs = f_min + f_sp * mels
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_t = mels >= min_log_mel
    freqs = np.where(log_t, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def mel_filters(sr: int, n_fft: int, n_mels: int, *, htk: bool, norm,
                 fmin: float = 0.0, fmax: Optional[float] = None) -> np.ndarray:
    """Mel filterbank [n_mels, n_freqs] - pure numpy, R34 (no librosa). Bit-for-bit
    reimplementation of librosa.filters.mel: triangular bands over the rfft grid,
    Slaney or HTK mel scale, Slaney area-norm or none. htk+norm=None matches
    torchaudio.melscale_fbanks (~5e-6); slaney/htk=False+norm='slaney' matches whisper."""
    fmax = float(sr / 2.0) if fmax is None else float(fmax)
    n_freqs = 1 + n_fft // 2
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs)
    # mel band edges: n_mels+2 points equally spaced in mel
    min_mel = _hz_to_mel(np.array([fmin]), htk=htk)[0]
    max_mel = _hz_to_mel(np.array([fmax]), htk=htk)[0]
    mel_f = _mel_to_hz(np.linspace(min_mel, max_mel, n_mels + 2), htk=htk)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]            # [n_mels+2, n_freqs]
    weights = np.zeros((n_mels, n_freqs), dtype=float)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    if norm == "slaney":
        enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
        weights *= enorm[:, None]
    return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# extractors (numpy) - bit-close mirrors of the original vendor extractors
# ---------------------------------------------------------------------------
# The audio front ends a container names in its preprocessor_config `type` (contract 2.5) and the facts each one
# reads there at their contract types (`nemo_mel` reads its own, `_NEMO_MEL_FACTS`). Every value is the container's.
_FRONT_END_FACTS = {
    "whisper_mel": {"sample_rate": int, "n_fft": int, "hop_length": int, "n_mels": int,
                    "chunk_length": int, "n_samples": int},
    "conformer_mel": {"sample_rate": int, "n_fft": int, "win_length": int, "hop_length": int,
                      "n_mels": int, "frame_stack": int},
    "raw_waveform": {"sample_rate": int},
}


def _preprocessor_config(model_path: Path, front_end: str) -> "Tuple[dict, str]":
    """The container's `preprocessor_config.json` (`model_path` is its `modules/processor` directory) and the
    name refusals give it; an absent file is refused by name (red line 23)."""
    from neurobrix.core.config.container_contract import ContractRefusal
    cp = Path(model_path) / "preprocessor_config.json"
    if not cp.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {cp} is absent; {front_end} carries its "
                              f"preprocessing facts there (contract 2.5). Rebuild the container.")
    return json.loads(cp.read_text(encoding="utf-8")), f"{cp}"


def _positive_facts(cfg: dict, keys: dict, where: str) -> dict:
    """`keys` read from `cfg` at their contract types; each one is a count, a rate or a length, so above zero."""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    p = {k: read_fact(cfg, k, where=where, kind=t) for k, t in keys.items()}
    for k, v in p.items():
        if v <= 0:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{k}' = {v!r}; the contract "
                                  f"requires it above zero.")
    return p


def audio_front_end(model_path: Path) -> dict:
    """The audio front end the container declares: its `type` and the facts that type reads, from
    `preprocessor_config.json` alone (contract 2.5). The type is never read off the graph's input shape and
    no value has an engine default: a missing or mistyped fact is refused by name (red line 23)."""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    cfg, where = _preprocessor_config(model_path, "an audio model")
    kind = read_fact(cfg, "type", where=where, kind=str, allowed=tuple(_TIME_DIM))
    if kind == "nemo_mel":
        return {"type": kind, **nemo_mel_params(model_path)}
    p = _positive_facts(cfg, _FRONT_END_FACTS[kind], where)
    if kind == "whisper_mel" and p["n_samples"] != p["chunk_length"] * p["sample_rate"]:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'n_samples' = {p['n_samples']} is not "
                              f"chunk_length x sample_rate ({p['chunk_length']} x {p['sample_rate']}), "
                              f"the window the contract defines it as.")
    return {"type": kind, "sound_loading": sound_loading(cfg, where), **p}


#: How a creator puts together the sounds of one request (contract 2.5 `several_sounds`): each as if it were alone; its
#: samples completed with zeros up to the longest of the request, and the tower reads their whole mel, or the sound's own
#: frames of it; its mel completed; the sounds of a message end to end, then the mel of each window completed. A sound keeps
#: the vectors of its own length.
APART, PADDED_SOUNDS, PADDED_SOUNDS_OWN_FRAMES, PADDED_FEATURES, JOINED = (
    "apart", "padded_sounds", "padded_sounds_own_frames", "padded_features", "joined_in_a_message")


def several_sounds(block: dict, where: str, allowed: Tuple[str, ...]) -> str:
    """How the container's creator puts together the sounds of one request, one of `allowed`,
    the ways its reader of sounds has."""
    from neurobrix.core.config.container_contract import read_fact
    return read_fact(block, "several_sounds", where=where, kind=str, allowed=allowed)


def front_end_for(model_path: Path, sounds: Sequence[str]) -> dict:
    """The audio front end of the container for a request that gives `sounds` to listen to, one at a time: with
    `completed_to`, the samples of the longest, when its creator completes the others with zeros."""
    front = audio_front_end(model_path)
    if len(sounds) > 1 and several_sounds(*_preprocessor_config(model_path, "an audio model"), (APART, PADDED_SOUNDS)) != APART:
        front["completed_to"] = max(len(_heard(sound, front)) for sound in sounds)
    return front


def _heard(audio_path: str, p: dict) -> np.ndarray:
    """The clip as the front end `p` of the container reads a sound file, with the zeros `front_end_for` asks for."""
    wave = read_sound(audio_path, p["sound_loading"], p["sample_rate"])
    return np.pad(wave, (0, max(0, p.get("completed_to", 0) - len(wave))))


def _whisper_mel(audio_path: str, p: dict) -> np.ndarray:
    """Whisper log-mel of one window (WhisperFeatureExtractor called with the creator's `max_length` padding):
    the clip cut or zero-padded to the container's `n_samples`. [1, n_mels, frames]."""
    audio = _heard(audio_path, p)
    nsamp = p["n_samples"]
    audio = audio[:nsamp] if len(audio) >= nsamp else np.pad(audio, (0, nsamp - len(audio)))
    return whisper_log_mel(audio, p["sample_rate"], p["n_fft"], p["hop_length"], p["n_mels"])[None]


def whisper_log_mel(audio: np.ndarray, sr: int, n_fft: int, hop: int,
                    n_mels: int) -> np.ndarray:
    """The Whisper log-mel core on one waveform: power STFT (last frame
    dropped), slaney mel, log10, the dynamic-range floor `max - 8`
    taken over THE WHOLE INPUT, then (x + 4) / 4. [n_mels, frames]."""
    power = _stft_power(audio, n_fft, hop, window=hann_window(n_fft, periodic=True),
                        pad_mode="reflect")[:, :-1]   # drop last frame
    mf = mel_filters(sr, n_fft, n_mels, htk=False, norm="slaney")
    mel = mf @ power
    log = np.log10(np.clip(mel, 1e-10, None))
    log = np.maximum(log, log.max() - 8.0)
    log = (log + 4.0) / 4.0
    return log.astype(np.float32)


def _conformer_mel(audio_path: str, p: dict) -> np.ndarray:
    """Granite conformer: log10 mel + amax norm + frame-stacking, from the container's facts."""
    sr, n_fft, win, hop = p["sample_rate"], p["n_fft"], p["win_length"], p["hop_length"]
    n_mels, fs = p["n_mels"], p["frame_stack"]
    audio = _heard(audio_path, p)
    power = _stft_power(audio, n_fft, hop, window=hann_window(win, periodic=True), pad_mode="reflect")
    mf = mel_filters(sr, n_fft, n_mels, htk=True, norm=None)
    log = np.log10(np.clip((mf @ power).T, 1e-10, None))    # [frames, n_mels]
    log = np.maximum(log, log.max() - 8.0) / 4.0 + 1.0
    if fs > 1:
        rem = log.shape[0] % fs
        if rem:
            log = log[: log.shape[0] - rem]
        log = log.reshape(-1, fs * log.shape[-1])
    return log[None].astype(np.float32)                    # [1, frames//fs, fs*n_mels]


# The NeMo mel's facts (contract 2.5, amendments 9 and 10): key -> (type, closed set or None).
_NEMO_MEL_FACTS = {
    "sample_rate": (int, None), "n_fft": (int, None), "window_size": (float, None),
    "window_stride": (float, None), "n_mels": (int, None), "dither": (float, None),
    "preemphasis": (float, None), "normalize": (str, ("per_feature",)), "mel_norm": (str, ("slaney",)),
    "log_zero_guard_type": (str, ("add", "clamp")), "log_zero_guard_value": (float, None),
    "window_type": (str, ("hann",)), "window_periodic": (bool, None),
    "pad_mode": (str, ("reflect", "constant")), "mask_last_frame": (bool, None),
}
# NeMo's `per_feature` adds this to the standard deviation (features.py CONSTANT, NeMo@e938df32 L56,
# named by the contract's `normalize` line): part of what `per_feature` means, not a model value.
_PER_FEATURE_STD_GUARD = 1e-5


def nemo_mel_params(model_path: Path) -> dict:
    """The NeMo mel's facts, read from the container's `modules/processor/preprocessor_config.json`
    (`model_path` is that directory) at their contract types: the one source both engines read, for
    the mel itself and for any frame arithmetic built on it. A missing file or key is refused by name
    (red line 23): the engine holds no NeMo value of its own."""
    from neurobrix.core.config.container_contract import read_fact
    cfg, where = _preprocessor_config(model_path, "a nemo_mel model")
    read_fact(cfg, "type", where=where, kind=str, allowed=("nemo_mel",))
    p = {k: read_fact(cfg, k, where=where, kind=t, allowed=a) for k, (t, a) in _NEMO_MEL_FACTS.items()}
    p["win"] = int(p["window_size"] * p["sample_rate"])     # NeMo audio_preprocessing.py: int(size * rate)
    p["hop"] = int(p["window_stride"] * p["sample_rate"])
    p["sound_loading"] = sound_loading(cfg, where)
    return p


def nemo_mel_valid_frames(n_samples: int, p: dict) -> int:
    """The frames NeMo counts as valid for a clip of `n_samples` (its get_seq_len, centered STFT):
    `(n + 2 * (n_fft // 2) - n_fft) // hop`, plus one unless the model masks its last frame."""
    n = (n_samples + 2 * (p["n_fft"] // 2) - p["n_fft"]) // p["hop"]
    return n if p["mask_last_frame"] else n + 1


def nemo_mel_np(audio: np.ndarray, p: dict) -> Tuple[np.ndarray, int]:
    """NeMo FilterbankFeatures at inference on one waveform at `p["sample_rate"]`: dither (the
    inference amplitude), pre-emphasis, centered STFT (`window_type`, `window_periodic`, `pad_mode`),
    power, slaney mel, log with its zero guard, `per_feature` normalisation over the valid frames
    (std over n - 1, plus the guard), frames past the valid length set to zero.
    ([1, n_mels, frames] float32, valid frames)."""
    x = audio.astype(np.float64)
    valid = nemo_mel_valid_frames(len(x), p)
    if valid < 2:
        raise RuntimeError(f"ZERO FALLBACK: a {len(x)}-sample clip gives {valid} valid mel frame(s); NeMo's "
                           f"per_feature normalisation needs at least 2 (its own refusal).")
    if p["dither"] > 0:
        x = x + p["dither"] * np.random.standard_normal(x.shape)
    x = np.concatenate([x[:1], x[1:] - p["preemphasis"] * x[:-1]])
    window = hann_window(p["win"], periodic=p["window_periodic"])     # window_type: the closed set is hann
    power = _stft_power(x, p["n_fft"], p["hop"], window=window, pad_mode=p["pad_mode"])
    mf = mel_filters(p["sample_rate"], p["n_fft"], p["n_mels"], htk=False, norm=p["mel_norm"])
    mel = mf.astype(np.float64) @ power                                 # [n_mels, frames]
    guard = p["log_zero_guard_value"]
    mel = np.log(mel + guard) if p["log_zero_guard_type"] == "add" else np.log(np.maximum(mel, guard))
    v = mel[:, :valid]
    mean = v.mean(axis=1, keepdims=True)
    std = np.sqrt(((v - mean) ** 2).sum(axis=1, keepdims=True) / (valid - 1)) + _PER_FEATURE_STD_GUARD
    mel = (mel - mean) / std
    mel[:, valid:] = 0.0
    return mel[None].astype(np.float32), valid


# The axis each feature extractor's clip extent runs along ([1, frames, feats] for the conformer front end,
# [1, mels | channels, frames | samples] for every other); every other axis is a feature axis.
_TIME_DIM = {"whisper_mel": 2, "nemo_mel": 2, "raw_waveform": 2, "conformer_mel": 1}


def frozen_dim_padding(feat_shape, input_shape, preprocessing: str) -> "Optional[list]":
    """Zeros to append on each dim of the features so they meet the first stage's graph input: a dim
    the graph declares symbolic (None in `input_shape`) keeps the input's own length; on the clip's
    time axis (`preprocessing`'s) a frozen dim is zero-padded up to its extent and an input longer than
    it is refused, never cut; on a feature axis a frozen dim must equal the input's, else the input is
    refused (zeros are never features). The batch dim is never fitted. None when the ranks differ."""
    if not (input_shape and len(input_shape) == len(feat_shape) and len(input_shape) >= 3):
        return None
    if preprocessing not in _TIME_DIM:
        raise RuntimeError(f"ZERO FALLBACK: no time axis known for audio preprocessing {preprocessing!r} "
                           f"(known: {', '.join(sorted(_TIME_DIM))}).")
    time_dim = _TIME_DIM[preprocessing]
    pads = [0] * len(feat_shape)
    for d in range(1, len(input_shape)):
        built, actual = input_shape[d], int(feat_shape[d])
        if built is None or actual == built:
            continue
        if d != time_dim:
            raise RuntimeError(
                f"ZERO FALLBACK: the audio features are {actual} wide on dim {d}, a feature axis the "
                f"first stage's graph freezes at {built} (input shape {tuple(input_shape)}, "
                f"{preprocessing} features). A feature axis is never padded or cut.")
        if actual > built:
            raise RuntimeError(
                f"ZERO FALLBACK: the audio input is {actual} long on dim {d}, past the {built} the "
                f"first stage's graph freezes there (input shape {tuple(input_shape)}). The engine "
                f"never cuts an input: give a clip that fits, or a container whose graph declares "
                f"that dim symbolic.")
        pads[d] = built - actual
    return pads


def _raw_waveform(audio_path: str, p: dict, input_shape) -> np.ndarray:
    """Raw waveform at the container's sample rate, shaped to the graph input."""
    audio = _heard(audio_path, p)[None]       # [1, samples]
    if input_shape and len(input_shape) == 3:
        channels = input_shape[1]
        wf = audio[:, None, :]                              # [1, 1, samples]
        if channels is not None and channels > 1:
            wf = np.repeat(wf, channels, axis=1)
        wf = np.pad(wf, [(0, p) for p in frozen_dim_padding(wf.shape, input_shape, "raw_waveform")])
        return wf.astype(np.float32)
    return audio.astype(np.float32)


def extract_features_np(front: dict, audio_path: str,
                        input_shape: Optional[Tuple[int, ...]] = None) -> Tuple[np.ndarray, int]:
    """(features, valid extent) of one clip by the front end `front` (`audio_front_end`) declares. The valid extent is
    the length a graph's length input takes, along the features' time axis: NeMo's counts the frames its creator
    counts (`nemo_mel_valid_frames`: a masked last frame is in the features and not in the length)."""
    kind = front["type"]
    if kind == "nemo_mel":
        return nemo_mel_np(_heard(audio_path, front), front)
    if kind == "whisper_mel":
        feats = _whisper_mel(audio_path, front)
    elif kind == "conformer_mel":
        feats = _conformer_mel(audio_path, front)
    else:
        feats = _raw_waveform(audio_path, front, input_shape)
    return feats, time_extent(feats.shape, kind)


def features_extent(front: dict, audio_path: str, input_shape: Optional[Tuple[int, ...]]) -> Tuple[int, ...]:
    """The shape the features of one clip reach the first stage in: `extract_features_np`, then the zeros a graph that
    freezes the time asks for."""
    feats, _valid = extract_features_np(front, audio_path, input_shape)
    pads = frozen_dim_padding(feats.shape, input_shape, front["type"])
    return tuple(int(n) + pad for n, pad in zip(feats.shape, pads or [0] * feats.ndim))


def time_extent(feats_shape, front_end: str) -> int:
    """The extent of `front_end`'s features along their time axis."""
    return int(feats_shape[_TIME_DIM[front_end]])


def whisper_sound(audio_path: str, p: dict) -> dict:
    """A recording as the creator of Whisper reads it (`log_mel_spectrogram(audio, padding=N_SAMPLES)`): the log-mel of
    the whole of it and one window of silence after it. `mel` [n_mels, frames of both], `content` the recording's own
    frames, `frames` one window's. `p` is the whisper front end (`audio_front_end`)."""
    hop, window = p["hop_length"], p["n_samples"]
    mel = whisper_log_mel(np.pad(_heard(audio_path, p), (0, window)), p["sample_rate"], p["n_fft"], hop, p["n_mels"])
    frames = window // hop
    return {"mel": mel, "content": mel.shape[1] - frames, "frames": frames, "hop_length": hop, "sample_rate": p["sample_rate"]}


def fixed_window_mels(audio_path: str, p: dict) -> "Optional[np.ndarray]":
    """Long-form audio for the whisper-encoder audio LLMs (Voxtral class)
    by FIXED windows - the vendor's own contract (`VoxtralProcessor.
    _retrieve_input_features` / mistral_common `AudioEncoder`): the
    waveform is zero-padded to the next multiple of one window
    (`n_samples` samples of the whisper front end `p`), the log-mel is
    computed over the WHOLE padded audio (one dynamic-range floor for the
    recording), and the frames are split into consecutive windows of
    `frames` each. Every window then goes through the unchanged
    single-window encoder + projector, and the embeddings are concatenated
    in order before the prompt (one BEGIN_AUDIO for the whole recording -
    mistral_common `_encode_audio_tokens`). Returns [n_windows, n_mels,
    frames], or None when the audio fits one window (the classic path,
    nothing computed twice)."""
    sr, hop, nsamp, n_mels = p["sample_rate"], p["hop_length"], p["n_samples"], p["n_mels"]
    audio = _heard(audio_path, p)
    if len(audio) <= nsamp:
        return None
    n_win = -(-len(audio) // nsamp)               # ceil: next multiple of one window
    padded = np.pad(audio, (0, n_win * nsamp - len(audio)))
    mel_full = whisper_log_mel(padded, sr, p["n_fft"], hop, n_mels)
    frames = nsamp // hop
    mel_full = mel_full[:, :n_win * frames]
    return np.ascontiguousarray(
        mel_full.reshape(n_mels, n_win, frames).transpose(1, 0, 2))


def whisper_window(sound: dict, seek: int) -> Tuple[np.ndarray, int]:
    """(the window starting at the mel frame `seek` [n_mels, frames], zeros past the recording's end, and how many of
    its frames are the recording's)."""
    size = min(sound["frames"], sound["content"] - seek)
    return np.pad(sound["mel"][:, seek:seek + size], ((0, 0), (0, sound["frames"] - size))), size


# ---------------------------------------------------------------------------
# the mels of a reference voice
# ---------------------------------------------------------------------------
# What the function each creator calls holds of its own, beside the values the container states: librosa.effects.trim's
# frame, hop and least amplitude; the reference mel's two floors (matcha's `mel_spectrogram`).
_TRIM_FRAME, _TRIM_HOP, _TRIM_AMIN = 2048, 512, 1e-5
_MAGNITUDE_FLOOR, _LOG_FLOOR = 1e-9, 1e-5


def _trimmed(wave: np.ndarray, top_db: float) -> np.ndarray:
    """`librosa.effects.trim(wave, top_db=top_db)[0]`: the sound without its silent ends, silent being `top_db` under
    the loudest frame."""
    padded = np.pad(wave.astype(np.float64), _TRIM_FRAME // 2)
    starts = np.arange(0, len(padded) - _TRIM_FRAME + 1, _TRIM_HOP)
    loudness = np.array([np.mean(padded[at:at + _TRIM_FRAME] ** 2) for at in starts])
    level = 10.0 * np.log10(np.maximum(loudness, _TRIM_AMIN ** 2) / max(loudness.max(), _TRIM_AMIN ** 2))
    heard = np.flatnonzero(level > -top_db)
    return wave[heard[0] * _TRIM_HOP:min(len(wave), (heard[-1] + 1) * _TRIM_HOP)]


def voice_encoder_windows(wave: np.ndarray, p: dict) -> np.ndarray:
    """[windows, partial_frames, n_mels]: the power mel, no logarithm taken, of the sound without its silent ends, in
    windows of `partial_frames` frames every `partial_hop_frames`; the last one is kept when the sound covers at least
    `min_coverage` of it, zeros after the sound."""
    window = hann_window(p["win_length"], periodic=True)
    power = _stft_power(_trimmed(wave, p["trim_top_db"]), p["n_fft"], p["hop_length"], window=window, pad_mode="reflect")
    filters = mel_filters(p["sample_rate"], p["n_fft"], p["n_mels"], htk=False, norm="slaney", fmin=p["fmin"],
                          fmax=p["fmax"])
    mel = (filters @ power).T
    size, step = p["partial_frames"], p["partial_hop_frames"]
    count, rest = divmod(max(len(mel) - size + step, 0), step)
    if count == 0 or (rest + size - step) / size >= p["min_coverage"]:
        count += 1
    mel = np.pad(mel, ((0, max(0, size + step * (count - 1) - len(mel))), (0, 0)))
    return np.stack([mel[i * step:i * step + size] for i in range(count)]).astype(np.float32)


def speaker_fbank(wave: np.ndarray, p: dict) -> np.ndarray:
    """[frames, n_mels]: Kaldi's log filterbank by the branch's own tool, each band less its mean when
    `center_per_bin`."""
    frame = int(p["sample_rate"] * p["frame_length"] * 0.001)
    if p["n_fft"] != 1 << (frame - 1).bit_length():
        raise RuntimeError(f"ZERO FALLBACK (red line 23): the speaker encoder's 'n_fft' = {p['n_fft']}, and Kaldi pads "
                           f"a frame of {frame} samples to the next power of two.")
    if len(wave) < frame:
        raise RuntimeError(f"ZERO FALLBACK: the reference voice holds {len(wave)} samples, less than a frame of {frame}.")
    kaldi_fbank, = branch_door.names("sound_tools", "", "kaldi_fbank")
    bands = kaldi_fbank(wave, sample_rate=p["sample_rate"], mel_bins=p["n_mels"], frame_length_ms=p["frame_length"],
                        frame_shift_ms=p["frame_shift"], low_freq=p["fmin"], high_freq=p["fmax"],
                        preemphasis=p["preemphasis"], window=p["window"], snip_edges=p["snip_edges"],
                        remove_dc_offset=p["remove_dc_offset"])
    return bands - bands.mean(axis=0, keepdims=True) if p["center_per_bin"] else bands


def sound_engine_mel(wave: np.ndarray, p: dict) -> np.ndarray:
    """[mel_bins, frames]: the natural logarithm of the magnitude mel a flow decoder and its vocoder are trained on; the
    sound is reflected by half of what a frame has over its hop, and no frame is centred past that."""
    n_fft, hop, win = p["ref_n_fft"], p["ref_hop_length"], p["ref_win_length"]
    reach, left = (n_fft - hop) // 2, (n_fft - win) // 2
    if len(wave) <= reach:
        raise RuntimeError(f"ZERO FALLBACK: the reference voice holds {len(wave)} samples; its mel needs more than {reach}.")
    window = np.pad(hann_window(win, periodic=True), (left, n_fft - win - left))
    power = _power(np.pad(wave.astype(np.float64), reach, mode="reflect"), n_fft, hop, window)
    filters = mel_filters(p["ref_sample_rate"], n_fft, p["mel_bins"], htk=False, norm="slaney", fmin=p["ref_fmin"],
                          fmax=p["ref_fmax"])
    return np.log(np.maximum(filters @ np.sqrt(power + _MAGNITUDE_FLOOR), _LOG_FLOOR)).astype(np.float32)
