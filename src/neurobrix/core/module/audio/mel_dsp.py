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
import math  # noqa: F401  (kept available for downstream callers / parity tooling)
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# audio IO + STFT (numpy)
# ---------------------------------------------------------------------------
def _load_audio(audio_path: str, target_sr: int) -> np.ndarray:
    try:
        import soundfile as sf
        audio, sr = sf.read(str(audio_path), dtype="float32")
    except ImportError:
        import wave
        with wave.open(str(audio_path), "rb") as wf:
            sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise RuntimeError(f"ZERO FALLBACK: unsupported PCM sample width {sw} without soundfile.")
        if ch > 1:
            audio = audio.reshape(-1, ch)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        n = int(len(audio) / sr * target_sr)
        audio = np.interp(np.linspace(0, len(audio) - 1, n),
                          np.arange(len(audio)), audio).astype(np.float32)
    return audio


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
    nframes = 1 + (len(a) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(nframes)[:, None]
    frames = a[idx] * win
    spec = np.fft.rfft(frames, n=n_fft, axis=1)        # [frames, n_freqs]
    return (np.abs(spec) ** 2).T                        # [n_freqs, frames]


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


def _mel_filters(sr: int, n_fft: int, n_mels: int, *, htk: bool, norm,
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
    return {"type": kind, **p}


def _whisper_mel(audio_path: str, p: dict) -> np.ndarray:
    """Whisper log-mel of one window (WhisperFeatureExtractor called with the creator's `max_length` padding):
    the clip cut or zero-padded to the container's `n_samples`. [1, n_mels, frames]."""
    audio = _load_audio(audio_path, p["sample_rate"])
    nsamp = p["n_samples"]
    audio = audio[:nsamp] if len(audio) >= nsamp else np.pad(audio, (0, nsamp - len(audio)))
    return _whisper_logmel(audio, p["sample_rate"], p["n_fft"], p["hop_length"], p["n_mels"])[None]


# The keys a vlm's audio block (topology.flow.vlm.audio_preprocessing) gives its whisper mel.
_VLM_MEL_FACTS = {"sample_rate": int, "n_fft": int, "hop_length": int, "n_mels": int}


def vlm_audio_mel(audio_path: str, block: dict, where: str) -> np.ndarray:
    """The whisper log-mel a vlm's audio tower reads, over the clip's own length (the creators' processors call
    the extractor with `padding=True, truncation=False`), from the facts of the container's audio block `block`
    (`where` names it); a missing or mistyped fact is refused by name (red line 23). [n_mels, frames]."""
    from neurobrix.core.config.container_contract import read_fact
    read_fact(block, "type", where=where, kind=str, allowed=("whisper_mel",))
    p = _positive_facts(block, _VLM_MEL_FACTS, where)
    audio = _load_audio(audio_path, p["sample_rate"])
    return _whisper_logmel(audio, p["sample_rate"], p["n_fft"], p["hop_length"], p["n_mels"])


def _whisper_logmel(audio: np.ndarray, sr: int, n_fft: int, hop: int,
                    n_mels: int) -> np.ndarray:
    """The Whisper log-mel core on one waveform: power STFT (last frame
    dropped), slaney mel, log10, the dynamic-range floor `max - 8`
    taken over THE WHOLE INPUT, then (x + 4) / 4. [n_mels, frames]."""
    power = _stft_power(audio, n_fft, hop, window=hann_window(n_fft, periodic=True),
                        pad_mode="reflect")[:, :-1]   # drop last frame
    mf = _mel_filters(sr, n_fft, n_mels, htk=False, norm="slaney")
    mel = mf @ power
    log = np.log10(np.clip(mel, 1e-10, None))
    log = np.maximum(log, log.max() - 8.0)
    log = (log + 4.0) / 4.0
    return log.astype(np.float32)


def _conformer_mel(audio_path: str, p: dict) -> np.ndarray:
    """Granite conformer: log10 mel + amax norm + frame-stacking, from the container's facts."""
    sr, n_fft, win, hop = p["sample_rate"], p["n_fft"], p["win_length"], p["hop_length"]
    n_mels, fs = p["n_mels"], p["frame_stack"]
    audio = _load_audio(audio_path, sr)
    power = _stft_power(audio, n_fft, hop, window=hann_window(win, periodic=True), pad_mode="reflect")
    mf = _mel_filters(sr, n_fft, n_mels, htk=True, norm=None)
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
    mf = _mel_filters(p["sample_rate"], p["n_fft"], p["n_mels"], htk=False, norm=p["mel_norm"])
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
    audio = _load_audio(audio_path, p["sample_rate"])[None]       # [1, samples]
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
        return nemo_mel_np(_load_audio(audio_path, front["sample_rate"]), front)
    if kind == "whisper_mel":
        feats = _whisper_mel(audio_path, front)
    elif kind == "conformer_mel":
        feats = _conformer_mel(audio_path, front)
    else:
        feats = _raw_waveform(audio_path, front, input_shape)
    return feats, time_extent(feats.shape, kind)


def time_extent(feats_shape, front_end: str) -> int:
    """The extent of `front_end`'s features along their time axis."""
    return int(feats_shape[_TIME_DIM[front_end]])


def whisper_seek_context(audio_path: str, p: dict) -> "Optional[dict]":
    """Long-form whisper by TIMESTAMP SEEK (the vendor's own algorithm,
    rules in `stt_longform`): the flow decodes a window with timestamps,
    seeks to the end of the last complete segment and decodes again from
    there - no word is cut at a fixed window boundary. `p` is the whisper
    front end (`audio_front_end`). Returns the audio and the window
    parameters; each window's mel goes through the window mel code
    (`whisper_window_mel`)."""
    sr, hop, nsamp = p["sample_rate"], p["hop_length"], p["n_samples"]
    audio = _load_audio(audio_path, sr)
    if len(audio) <= nsamp:
        return None   # one window: the classic path, nothing computed twice
    # The vendor computes the log-mel over the WHOLE audio (dynamic-range
    # floor = whole-audio max) padded by one window of silence, keeps the
    # CONTENT frames, and zero-pads each window's slice in feature space
    # (openai `log_mel_spectrogram(audio, padding=N_SAMPLES)` then
    # `pad_or_trim`; transformers pads the feature slice the same way).
    padded = np.pad(audio, (0, nsamp))
    mel_full = _whisper_logmel(padded, sr, p["n_fft"], hop, p["n_mels"])
    content = len(audio) // hop
    return {"audio": audio, "sr": sr, "nsamp": nsamp, "hop": hop,
            "chunk_s": float(p["chunk_length"]), "frames": nsamp // hop,
            "mel_full": np.ascontiguousarray(mel_full[:, :content])}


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
    audio = _load_audio(audio_path, sr)
    if len(audio) <= nsamp:
        return None
    n_win = -(-len(audio) // nsamp)               # ceil: next multiple of one window
    padded = np.pad(audio, (0, n_win * nsamp - len(audio)))
    mel_full = _whisper_logmel(padded, sr, p["n_fft"], hop, n_mels)
    frames = nsamp // hop
    mel_full = mel_full[:, :n_win * frames]
    return np.ascontiguousarray(
        mel_full.reshape(n_mels, n_win, frames).transpose(1, 0, 2))


def whisper_window_mel(seek_ctx: dict, seek: int) -> np.ndarray:
    """Mel window starting at sample `seek`: a slice of the whole-audio
    log-mel at the seek frame (`seek` is a whole number of hops by
    construction of the advance); past the content the window is
    zero-padded in feature space, as the vendor does. [1, n_mels, frames]."""
    hop = seek_ctx["hop"]
    if seek % hop:
        raise RuntimeError(f"seek {seek} samples is not a whole number of hops ({hop}).")
    f0 = seek // hop
    n = seek_ctx["frames"]
    win = seek_ctx["mel_full"][:, f0:f0 + n]
    if win.shape[1] < n:
        win = np.pad(win, ((0, 0), (0, n - win.shape[1])))
    return np.ascontiguousarray(win)[None]


load_audio = _load_audio
stft_power = _stft_power
mel_filters = _mel_filters


# ---------------------------------------------------------------------------
# Multi-encoder reference-audio DSP extractors (pure numpy, R34, zero Torch/librosa)
# ---------------------------------------------------------------------------
def _req_dsp_int(cfg: dict, *keys: str, ctx: str) -> int:
    for k in keys:
        if cfg.get(k) is not None:
            return int(cfg[k])
    raise RuntimeError(f"ZERO FALLBACK: {ctx} DSP config missing required key {keys[0]!r}.")


def _trim_silence_np(pcm: np.ndarray, top_db: float, frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Pure-numpy mirror of `librosa.effects.trim(wav, top_db=top_db)`."""
    if len(pcm) == 0 or top_db <= 0:
        return pcm
    pad = frame_length // 2
    padded = np.pad(pcm.astype(np.float64), (pad, pad), mode="reflect")
    n_frames = 1 + max(0, (len(padded) - frame_length) // hop_length)
    if n_frames <= 0:
        return pcm
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    rms = np.sqrt(np.mean(padded[idx] ** 2, axis=1))
    ref = float(np.max(rms))
    if ref <= 1e-10:
        return pcm
    db = 20.0 * np.log10(np.maximum(rms, 1e-10) / ref)
    non_silent = np.flatnonzero(db > -float(top_db))
    if len(non_silent) == 0:
        return pcm
    start = int(non_silent[0] * hop_length)
    end = min(len(pcm), int(non_silent[-1] * hop_length))
    return pcm[start:end] if end > start else pcm


def ve_linear_mel_partials_np(wav_path: str, cfg: dict) -> np.ndarray:
    """Unnormalized linear-power mel partials `[N_partials, partial_frames, mel_bins]` for VoiceEncoder.

    Conforms to chatterbox-tts 0.1.6 `VoiceEncConfig` (`mel_power=2.0`, `mel_type=amp`,
    `normalized_mels=False`) and `VoiceEncoder.embeds_from_wavs(..., trim_top_db=20)`:
    zero `log10` and zero `[0, 1]` clipping. All DSP parameters read strictly from `cfg` (ZERO FALLBACK).
    """
    sr = _req_dsp_int(cfg, "sample_rate", ctx="ve_linear_mel")
    mel_bins = _req_dsp_int(cfg, "mel_bins", "n_mels", ctx="ve_linear_mel")
    n_fft = _req_dsp_int(cfg, "n_fft", ctx="ve_linear_mel")
    hop = _req_dsp_int(cfg, "hop_length", ctx="ve_linear_mel")
    win = int(cfg["win_length"]) if cfg.get("win_length") is not None else n_fft
    partial_frames = _req_dsp_int(cfg, "partial_frames", ctx="ve_linear_mel")
    partial_hop = _req_dsp_int(cfg, "partial_hop_frames", ctx="ve_linear_mel")
    fmin = float(cfg["fmin"]) if cfg.get("fmin") is not None else 0.0
    fmax = float(cfg["fmax"]) if cfg.get("fmax") is not None else float(sr / 2.0)

    pcm = _load_audio(wav_path, sr).astype(np.float32)
    if cfg.get("trim_top_db") is not None:
        pcm = _trim_silence_np(pcm, float(cfg["trim_top_db"]))
    power = _stft_power(pcm, n_fft, hop, window=hann_window(win, periodic=True), pad_mode="reflect")
    fb = _mel_filters(sr, n_fft, mel_bins, htk=False, norm="slaney", fmin=fmin, fmax=fmax)
    mel = (fb @ power).T.astype(np.float32)  # [T, mel_bins], unnormalized linear power mel

    t_frames = mel.shape[0]
    if t_frames < partial_frames:
        pad = np.zeros((partial_frames - t_frames, mel_bins), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate([mel, pad], axis=0)[None])
    step = max(1, partial_hop)
    starts = list(range(0, t_frames - partial_frames + 1, step))
    min_cov = float(cfg.get("min_coverage", 0.8))
    tail_start = starts[-1] + step if starts else 0
    if tail_start < t_frames and (t_frames - tail_start) >= int(round(partial_frames * min_cov)):
        tail = mel[tail_start:]
        pad = np.zeros((partial_frames - tail.shape[0], mel_bins), dtype=np.float32)
        chunks = [mel[s:s + partial_frames] for s in starts] + [np.concatenate([tail, pad], axis=0)]
    else:
        chunks = [mel[s:s + partial_frames] for s in starts]
    return np.ascontiguousarray(np.stack(chunks, axis=0), dtype=np.float32)


def kaldi_fbank_np(wav_path: str, cfg: dict) -> np.ndarray:
    """Per-bin mean-centered Kaldi log-fbank `[1, T, mel_bins]` conforming to CAMPPlus `extract_feature`."""
    sr = _req_dsp_int(cfg, "sample_rate", ctx="kaldi_fbank")
    mel_bins = _req_dsp_int(cfg, "mel_bins", "n_mels", ctx="kaldi_fbank")
    win_len = int(cfg["win_length"]) if cfg.get("win_length") is not None else int(round(sr * float(cfg.get("frame_length", 25.0)) / 1000.0))
    hop_len = int(cfg["hop_length"]) if cfg.get("hop_length") is not None else int(round(sr * float(cfg.get("frame_shift", 10.0)) / 1000.0))
    n_fft = int(cfg["n_fft"]) if cfg.get("n_fft") is not None else (1 << (win_len - 1).bit_length())
    preemph = float(cfg.get("preemphasis", 0.97))
    fmin = float(cfg.get("fmin", 20.0))
    fmax = float(cfg["fmax"]) if cfg.get("fmax") is not None else float(sr / 2.0)

    pcm = _load_audio(wav_path, sr).astype(np.float64)
    if len(pcm) < win_len:
        pcm = np.pad(pcm, (0, win_len - len(pcm)))
    n_frames = 1 + (len(pcm) - win_len) // hop_len
    idx = np.arange(win_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    frames = pcm[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    if preemph > 0.0:
        frames = np.concatenate([frames[:, :1] * (1.0 - preemph), frames[:, 1:] - preemph * frames[:, :-1]], axis=1)
    povey = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len) / max(win_len - 1, 1)), 0.85)
    frames = frames * povey[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (np.abs(spec) ** 2).T
    fb = _mel_filters(sr, n_fft, mel_bins, htk=True, norm=None, fmin=fmin, fmax=fmax)
    log_fbank = np.log(np.maximum(fb @ power, 1e-10)).T
    if cfg.get("center_per_bin", True):
        log_fbank = log_fbank - log_fbank.mean(axis=0, keepdims=True)
    return np.ascontiguousarray(log_fbank[None], dtype=np.float32)


def whisper_log_mel_ref_np(wav_path: str, cfg: dict) -> Tuple[np.ndarray, int]:
    """Whisper log-mel `[1, mel_bins, T]` + frame count `T` for speech_tokenizer reference audio."""
    sr = _req_dsp_int(cfg, "sample_rate", ctx="whisper_log_mel")
    mel_bins = _req_dsp_int(cfg, "mel_bins", "n_mels", ctx="whisper_log_mel")
    n_fft = _req_dsp_int(cfg, "n_fft", ctx="whisper_log_mel")
    hop = _req_dsp_int(cfg, "hop_length", ctx="whisper_log_mel")
    pcm = _load_audio(wav_path, sr).astype(np.float32)
    max_sec = cfg.get("max_seconds")
    if max_sec is not None and float(max_sec) > 0:
        pcm = pcm[: int(round(float(max_sec) * sr))]
    mel = _whisper_logmel(pcm, sr, n_fft, hop, mel_bins)
    return np.ascontiguousarray(mel[None], dtype=np.float32), int(mel.shape[1])
