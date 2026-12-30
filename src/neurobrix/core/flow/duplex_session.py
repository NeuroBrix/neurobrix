"""Tensorless pure-Python + NumPy state machine for live full-duplex and
half-duplex streaming conversations (Contract 2.6.1 / Amendment 57).

Zero Torch, zero nbxtensor, zero model names, zero silent fallbacks. Shared
identically by both engine branches (`pytorch/` and `triton/`).

Covers:
1. Streaming log-mel extractor (`StreamingMelExtractor`) with 30s -> 20s slide,
   global `< 5s` fixed floor vs `>= 5s` dynamic range normalization, first-unit
   1035 ms left-padding (16480 consumed), extra context frames, and APM cache
   reset check (`>= max_positions` BEFORE head/tail crop).
2. Full-duplex unit state machine (`FullDuplexSession`): unit prefill plan,
   `session.break` / `session.resume` / `session.stop`, empty unit handling,
   `force_listen` priority before mid-turn `<|listen|> -> <|tts_bos|>`, two-pass
   `StreamDecoder.decode` sampling (raw `chunk_eos` pass, then forbidden mask,
   full-duplex unconditional division repetition penalty over 512 tokens,
   `scaled_token_id` scaling and `listen_top_k` shortcut, greedy or
   temperature + top_k + top_p), 20-token ceiling, `turn_eos` continuation,
   and all three sliding window modes (`off`, `basic`, `context`).
3. Incremental voice code sampler (`sample_voice_code`, `run_voice_chunk`) and
   vocoder streaming cache state (`Token2WavStreamState`): `force_flush` (min 0
   vs 26, vocoder from 8 codes), `flow_encoder_stream` last-chunk zero-masked
   padding, flow attention cache truncation `cat(cache[:r], cache[-100:])`,
   single session-wide noise buffer (`30000` frames), 7680-sample Hamming
   crossfade, optional PCM16 round-trip + left zero-padding to 1.0 s.
4. Half-duplex streaming manager (`HalfDuplexSessionManager`,
   `HalfDuplexSession`): named sessions with `reset_session(reset_token2wav_cache)`,
   `extra_frames = 0` + `is_last_chunk` padding to `chunk_samples`, `11 + 10k`
   chunking, asymmetric sign-aware repetition and length penalties, round-based
   sliding window active by default, `teacher_forcing`, and speculative
   snapshots (`enable_speculative_snapshot` / `restore_speculative_snapshot`).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.config.duplex_contract import (
    DuplexContract,
    FullDuplexRunOptions,
    HalfDuplexRunOptions,
    resolve_full_duplex_options,
    resolve_half_duplex_options,
)
from neurobrix.core.module.audio import mel_dsp


# ---------------------------------------------------------------------------
# Low-level pure-NumPy math helpers (zero Torch, zero nbxtensor)
# ---------------------------------------------------------------------------

def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    max_val = np.max(x)
    shifted = x - max_val
    exp = np.exp(shifted)
    total = np.sum(exp)
    if total <= 0.0 or not np.isfinite(total):
        probs = np.zeros_like(exp)
        probs[int(np.argmax(x))] = 1.0
        return probs
    return exp / total


def _sample_from_probs(
    probs: np.ndarray,
    rng: Optional[Union[np.random.Generator, Callable[[np.ndarray], int]]] = None,
) -> int:
    if callable(rng):
        return int(rng(probs))
    gen = rng if rng is not None else np.random.default_rng()
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    s = float(np.sum(p))
    if s <= 0.0 or not np.isfinite(s):
        return int(np.argmax(probs))
    p = p / s
    return int(gen.choice(len(p), p=p))


def top_k_top_p_filter_1d(
    logits: np.ndarray,
    *,
    top_k: int = 0,
    top_p: Optional[float] = None,
) -> np.ndarray:
    """Exact NumPy equivalent of creator `utils.py:top_k_top_p_filtering`."""
    out = np.array(logits, dtype=np.float32, copy=True)
    vocab = out.shape[0]
    if top_k > 0:
        k = min(int(top_k), vocab)
        if k < vocab:
            kth = np.partition(out, vocab - k)[vocab - k]
            out[out < kth] = -np.inf
    if top_p is not None and 0.0 <= top_p < 1.0:
        sorted_indices = np.argsort(-out, kind="stable")
        sorted_logits = out[sorted_indices]
        probs = _softmax_1d(sorted_logits)
        cum_probs = np.cumsum(probs)
        to_remove = cum_probs > top_p
        to_remove[1:] = to_remove[:-1].copy()
        to_remove[0] = False
        out[sorted_indices[to_remove]] = -np.inf
    return out


def _centered_reflect_stft_power(
    audio: np.ndarray,
    n_fft: int,
    hop_length: int,
    window: np.ndarray,
) -> np.ndarray:
    """Centered reflect-padded power spectrogram [n_freqs, frames] in float64."""
    padded = np.pad(np.asarray(audio, dtype=np.float64), (n_fft // 2, n_fft // 2), mode="reflect")
    nframes = 1 + (len(padded) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(nframes)[:, None]
    frames = padded[idx] * window
    return (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2).T


# ---------------------------------------------------------------------------
# 1. StreamingMelExtractor (StreamingMelProcessorExact + APM cache planning)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MelChunkPlan:
    """Output of one streaming audio step for `apm_stream`."""

    mel: np.ndarray                    # [1, n_mels, L_mel] float32
    frame_index: np.ndarray            # [1, m] int64 (after conv2 head/tail crop)
    position_ids: np.ndarray           # [1, m] int64 (starting at current apm_cache_len)
    reset_apm_cache: bool              # True when apm_cache_len + max_seq_len >= max_positions
    prefix_extra_frames: int
    suffix_extra_frames: int
    max_seq_len_before_crop: int
    info: Dict[str, Any]


class StreamingMelExtractor:
    """Exact NumPy streaming log-mel front end and audio-encoder cache/frame
    planner (Contract 2.6.1 point 3). All audio front-end facts
    (`sample_rate`, `n_fft`, `hop_length`, `n_mels`) are required explicitly
    from the container's `modules/processor/preprocessor_config.json :: audio`.
    """

    def __init__(
        self,
        contract: DuplexContract,
        *,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        unit_ms: Optional[int] = None,
        first_unit_ms: Optional[int] = None,
        extra_frames: Optional[int] = None,
        enable_sliding_window: bool = True,
    ) -> None:
        for _k, _v in (("sample_rate", sample_rate), ("n_fft", n_fft), ("hop_length", hop_length), ("n_mels", n_mels)):
            if isinstance(_v, bool) or not isinstance(_v, int) or _v <= 0:
                raise ContractRefusal(
                    f"ZERO FALLBACK (red line 23): StreamingMelExtractor requires positive int {_k!r} "
                    f"from modules/processor/preprocessor_config.json :: audio, got {_v!r}."
                )
        h = contract.hearing
        self.unit_ms = int(h.unit_ms if unit_ms is None else unit_ms)
        self.first_unit_ms = int(h.first_unit_ms if first_unit_ms is None else first_unit_ms)
        self.extra_frames = int(h.extra_frames if extra_frames is None else extra_frames)
        self.log_floor = float(h.log_floor)
        self.log_floor_below_seconds = float(h.log_floor_below_seconds)
        self.dynamic_range = float(h.dynamic_range)
        self.slide_at_seconds = float(h.slide_at_seconds)
        self.slide_seconds = float(h.slide_seconds)
        self.max_positions = int(h.max_positions)

        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.half_window = self.n_fft // 2
        self.enable_sliding_window = bool(enable_sliding_window)

        self.chunk_samples = int(round(self.unit_ms * self.sample_rate / 1000))
        self.chunk_frames = self.chunk_samples // self.hop_length
        raw_first = int(round(self.first_unit_ms * self.sample_rate / 1000))
        self.raw_first_samples = raw_first
        self.first_chunk_samples = max(self.hop_length, (raw_first // self.hop_length) * self.hop_length)

        self._window = mel_dsp.hann_window(self.n_fft, periodic=True)
        self._mel_filters = mel_dsp.mel_filters(
            self.sample_rate, self.n_fft, self.n_mels, htk=False, norm="slaney"
        )
        self.reset()

    def reset(self) -> None:
        self.audio_buffer = np.zeros(0, dtype=np.float32)
        self.mel_buffer = np.zeros(0, dtype=np.float32)
        self.last_emitted_T: int = 0
        self.total_samples_processed: int = 0
        self.chunk_count: int = 0
        self.audio_chunk_idx: int = 0
        self.is_first: bool = True
        self.left_samples_dropped: int = 0
        self.base_T: int = 0
        self.apm_cache_len: int = 0

    def get_snapshot(self) -> Dict[str, Any]:
        """Full streaming mel state snapshot (for speculative rollback)."""
        return {
            "audio_buffer": self.audio_buffer.copy(),
            "mel_buffer": self.mel_buffer.copy(),
            "last_emitted_T": self.last_emitted_T,
            "total_samples_processed": self.total_samples_processed,
            "chunk_count": self.chunk_count,
            "audio_chunk_idx": self.audio_chunk_idx,
            "is_first": self.is_first,
            "left_samples_dropped": self.left_samples_dropped,
            "base_T": self.base_T,
            "apm_cache_len": self.apm_cache_len,
        }

    def restore_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        """Restore full streaming mel state from `get_snapshot()`."""
        self.audio_buffer = np.array(snapshot["audio_buffer"], dtype=np.float32, copy=True)
        self.mel_buffer = np.array(snapshot["mel_buffer"], dtype=np.float32, copy=True)
        self.last_emitted_T = int(snapshot["last_emitted_T"])
        self.total_samples_processed = int(snapshot["total_samples_processed"])
        self.chunk_count = int(snapshot["chunk_count"])
        self.audio_chunk_idx = int(snapshot["audio_chunk_idx"])
        self.is_first = bool(snapshot["is_first"])
        self.left_samples_dropped = int(snapshot["left_samples_dropped"])
        self.base_T = int(snapshot["base_T"])
        self.apm_cache_len = int(snapshot["apm_cache_len"])

    def get_chunk_size(self) -> int:
        return self.first_chunk_samples if self.is_first else self.chunk_samples

    def _stable_frames_count(self) -> int:
        length = int(self.mel_buffer.shape[0])
        if length < self.half_window:
            return 0
        return max(0, (length - self.half_window) // self.hop_length + 1)

    def _maybe_slide_buffer(self) -> None:
        if not self.enable_sliding_window:
            return
        sr = self.sample_rate
        hop = self.hop_length
        length = len(self.mel_buffer)
        trigger_samples = int(self.slide_at_seconds * sr)
        stride_samples = int(self.slide_seconds * sr)
        if length < trigger_samples:
            return
        drop = stride_samples
        min_keep_samples = int(1.0 * sr)
        guard_samples = min(min_keep_samples, length - drop)
        max_allowed_drop = max(0, length - guard_samples)
        drop = min(drop, max_allowed_drop)
        drop = (drop // hop) * hop
        if drop <= 0:
            return
        self.mel_buffer = self.mel_buffer[drop:]
        self.left_samples_dropped += drop
        self.base_T += drop // hop

    def _extract_full(self) -> np.ndarray:
        if len(self.mel_buffer) < self.n_fft:
            raise ValueError(f"buffer length is shorter than n_fft ({len(self.mel_buffer)} < {self.n_fft}).")
        power = _centered_reflect_stft_power(
            self.mel_buffer, self.n_fft, self.hop_length, self._window
        )[:, :-1]
        mel = self._mel_filters @ power
        log_spec = np.log10(np.clip(mel, 1e-10, None))
        if len(self.mel_buffer) < self.log_floor_below_seconds * self.sample_rate:
            log_spec = np.maximum(log_spec, self.log_floor)
        else:
            log_spec = np.maximum(log_spec, float(np.max(log_spec)) - self.dynamic_range)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.astype(np.float32)[None, :, :]

    def process_mel_chunk(
        self,
        audio_chunk: np.ndarray,
        *,
        is_last_chunk: bool = False,
        extra_frames_override: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Append `audio_chunk` to the retained waveform, slide if >= trigger,
        recompute full log-mel, and slice the newly emitted frames with extra context.
        """
        chunk_f32 = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        self.chunk_count += 1
        if len(self.mel_buffer) == 0:
            self.mel_buffer = chunk_f32.copy()
        else:
            self.mel_buffer = np.concatenate([self.mel_buffer, chunk_f32])

        self._maybe_slide_buffer()

        mel_full = self._extract_full()
        t_full = int(mel_full.shape[-1])
        stable_t = min(t_full, self._stable_frames_count())
        stable_t_global = self.base_T + stable_t

        extra = self.extra_frames if extra_frames_override is None else int(extra_frames_override)
        core_start_g = self.last_emitted_T
        core_end_g = core_start_g + self.chunk_frames
        required_stable_g = core_end_g + extra

        if stable_t_global >= required_stable_g or is_last_chunk:
            emit_start_g = max(0, core_start_g - extra)
            emit_end_g = core_end_g + extra
            emit_start = max(0, min(emit_start_g - self.base_T, t_full))
            emit_end = max(emit_start, min(emit_end_g - self.base_T, t_full))
            mel_output = mel_full[:, :, emit_start:emit_end]
            self.last_emitted_T = core_end_g
        else:
            mel_output = mel_full[:, :, 0:0]

        self.total_samples_processed += len(chunk_f32)
        self.is_first = False
        info = {
            "chunk_number": self.chunk_count,
            "emitted_frames": int(mel_output.shape[-1]),
            "stable_T": stable_t,
            "T_full": t_full,
            "base_T": self.base_T,
            "stable_T_global": stable_t_global,
            "buffer_len_samples": int(self.mel_buffer.shape[0]),
            "left_samples_dropped": self.left_samples_dropped,
            "core_start": core_start_g,
            "core_end": core_end_g,
        }
        return mel_output, info

    def plan_apm_step(
        self,
        mel: np.ndarray,
        *,
        prefix_extra_frames: int,
        suffix_extra_frames: int,
        info: Optional[Dict[str, Any]] = None,
    ) -> MelChunkPlan:
        """Compute `reset_apm_cache`, `frame_index`, and `position_ids` for `apm_stream`.

        Checks `apm_cache_len + max_seq_len >= max_positions` BEFORE head/tail
        cropping, matching creator `get_audio_embedding_streaming` (M:562-591).
        """
        l_mel = int(mel.shape[-1])
        max_seq_len = (l_mel - 1) // 2 + 1 if l_mel > 0 else 0

        reset_apm = self.apm_cache_len > 0 and (self.apm_cache_len + max_seq_len >= self.max_positions)
        if reset_apm:
            self.apm_cache_len = 0

        prefix_remove = (prefix_extra_frames + 1) // 2 if prefix_extra_frames > 0 else 0
        suffix_remove = (suffix_extra_frames + 1) // 2 if suffix_extra_frames > 0 else 0
        stop_idx = max(prefix_remove, max_seq_len - suffix_remove)
        frame_index = np.arange(prefix_remove, stop_idx, dtype=np.int64)[None, :]
        cur_len = int(frame_index.shape[1])
        position_ids = np.arange(self.apm_cache_len, self.apm_cache_len + cur_len, dtype=np.int64)[None, :]
        self.apm_cache_len += cur_len

        return MelChunkPlan(
            mel=mel,
            frame_index=frame_index,
            position_ids=position_ids,
            reset_apm_cache=reset_apm,
            prefix_extra_frames=prefix_extra_frames,
            suffix_extra_frames=suffix_extra_frames,
            max_seq_len_before_crop=max_seq_len,
            info=dict(info or {}),
        )

    def push_duplex_audio(self, audio_waveform: np.ndarray) -> Optional[MelChunkPlan]:
        """Push one full-duplex mono audio waveform slice at `self.sample_rate`.

        On chunk 0: left-pads with zeros to `raw_first_samples` (`first_unit_ms`)
        and consumes `first_chunk_samples`. On chunk > 0: consumes
        `chunk_samples` (`unit_ms`). Returns None if buffer has not yet
        accumulated enough samples.
        """
        wave = np.asarray(audio_waveform, dtype=np.float32).reshape(-1)
        self.audio_buffer = np.concatenate([self.audio_buffer, wave]) if len(self.audio_buffer) else wave.copy()

        if self.audio_chunk_idx == 0:
            if len(self.audio_buffer) < self.raw_first_samples:
                pad = np.zeros(self.raw_first_samples - len(self.audio_buffer), dtype=np.float32)
                self.audio_buffer = np.concatenate([pad, self.audio_buffer])
            consumed_samples = self.first_chunk_samples
        else:
            consumed_samples = self.chunk_samples
        need_samples = self.get_chunk_size()

        if len(self.audio_buffer) < need_samples:
            return None

        audio_chunk = self.audio_buffer[:need_samples]
        mel_out, info = self.process_mel_chunk(audio_chunk, is_last_chunk=False)
        if mel_out.shape[-1] == 0:
            return None

        prefix_extra = 0 if self.audio_chunk_idx == 0 else self.extra_frames
        suffix_extra = self.extra_frames
        self.audio_buffer = self.audio_buffer[consumed_samples:]
        self.audio_chunk_idx += 1

        return self.plan_apm_step(
            mel_out,
            prefix_extra_frames=prefix_extra,
            suffix_extra_frames=suffix_extra,
            info=info,
        )

    def push_half_duplex_audio(
        self,
        audio_waveform: np.ndarray,
        *,
        is_last_chunk: bool = False,
    ) -> MelChunkPlan:
        """Push one half-duplex audio chunk (`extra_frames = 0`, no crop).

        When `is_last_chunk=True`, pads the tail with zeros up to `chunk_samples`
        if shorter.
        """
        wave = np.asarray(audio_waveform, dtype=np.float32).reshape(-1)
        if self.audio_chunk_idx == 0 and len(wave) < self.raw_first_samples:
            pad_len = self.raw_first_samples - len(wave)
            wave = np.concatenate([np.zeros(pad_len, dtype=np.float32), wave])
        elif is_last_chunk and len(wave) < self.chunk_samples:
            wave = np.pad(wave, (0, self.chunk_samples - len(wave)), mode="constant", constant_values=0.0)
        mel_out, info = self.process_mel_chunk(wave, is_last_chunk=is_last_chunk, extra_frames_override=0)
        self.audio_chunk_idx += 1
        return self.plan_apm_step(
            mel_out,
            prefix_extra_frames=0,
            suffix_extra_frames=0,
            info=info,
        )


# ---------------------------------------------------------------------------
# 2. Voice code sampling & Token2Wav streaming caches (pure NumPy)
# ---------------------------------------------------------------------------

def sample_voice_code(
    logits_1d: np.ndarray,
    prev_codes_this_call: Sequence[int],
    *,
    step_idx: int,
    min_new_tokens: int,
    eos_token_id: int,
    temperature: float,
    repetition_penalty: float,
    repetition_window: int,
    rng: Optional[Union[np.random.Generator, Callable[[np.ndarray], int]]] = None,
) -> int:
    """Single step of streaming speech-code generation (Contract 2.6.1 point 5).

    Applies temperature first, then `CustomRepetitionPenaltyLogitsProcessorRepeat`
    (frequency-powered `penalty ** count` on the last `repetition_window` codes
    of THIS call alone, multiplying negative scores and dividing non-negative
    scores), WITHOUT `top_k` or `top_p`, then masks `eos_token_id` while
    `step_idx < min_new_tokens`.
    """
    scores = np.array(logits_1d, dtype=np.float32, copy=True) / float(temperature)
    if step_idx > 0 and repetition_penalty != 1.0 and len(prev_codes_this_call) > 0:
        window_codes = prev_codes_this_call[-repetition_window:] if repetition_window > 0 else ()
        counts: Dict[int, int] = {}
        vocab = scores.shape[0]
        for cid in window_codes:
            c = int(cid)
            if 0 <= c < vocab:
                counts[c] = counts.get(c, 0) + 1
        for cid, freq in counts.items():
            alpha = float(repetition_penalty) ** freq
            if scores[cid] < 0.0:
                scores[cid] *= alpha
            else:
                scores[cid] /= alpha

    if step_idx < min_new_tokens and 0 <= eos_token_id < scores.shape[0]:
        scores[eos_token_id] = -np.inf

    probs = _softmax_1d(scores)
    return _sample_from_probs(probs, rng=rng)


def run_voice_chunk(
    step_logits_fn: Callable[[int, Optional[int]], np.ndarray],
    *,
    max_new_tokens: int,
    min_new_tokens: int,
    eos_token_id: int,
    temperature: float,
    repetition_penalty: float,
    repetition_window: int,
    rng: Optional[Union[np.random.Generator, Callable[[np.ndarray], int]]] = None,
) -> List[int]:
    """Run one `generate_chunk` loop and return `codes[:t]` (the last drawn code
    is never returned: 26 draws return 25 codes, matching M:4857).
    """
    drawn: List[int] = []
    last_t = 0
    for t in range(max_new_tokens):
        last_t = t
        prev_code = drawn[-1] if t > 0 else None
        logits = step_logits_fn(t, prev_code)
        code = sample_voice_code(
            logits,
            drawn,
            step_idx=t,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            repetition_window=repetition_window,
            rng=rng,
        )
        drawn.append(code)
        if code == eos_token_id:
            return drawn[:t]
    return drawn[:last_t]


@dataclass(frozen=True)
class Token2WavChunkRequest:
    """One chunk ready for `flow_encoder_stream -> flow_dit_stream -> hift_stream`."""

    tokens: Tuple[int, ...]
    token_mask: Tuple[int, ...]
    last_chunk: bool


class Token2WavStreamState:
    """Pure-NumPy state for `token2wav_buffer`, flow attention cache truncation,
    single-draw session noise slicing, Hamming crossfade, PCM16 round-trip,
    and turn-boundary restoration.
    """

    def __init__(
        self,
        contract: DuplexContract,
        *,
        pcm16: Optional[bool] = None,
        min_seconds: Optional[float] = None,
        chunk_tokens: Optional[int] = None,
        mel_bins: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        v = contract.voice
        vc = contract.vocoder_cache
        self.silence_prefix: Tuple[int, ...] = tuple(v.silence_prefix)
        self.pre_lookahead_len: int = len(self.silence_prefix)
        self.chunk_tokens: int = int(v.chunk_tokens if chunk_tokens is None else chunk_tokens)
        self.flush_min_tokens: int = int(v.flush_min_tokens)
        self.pcm16: bool = bool(v.pcm16 if pcm16 is None else pcm16)
        self.min_seconds: float = float(v.min_seconds if min_seconds is None else min_seconds)
        self.output_sample_rate: int = int(contract.output_sample_rate)

        self.mel_cache_len: int = int(vc.mel_frames)
        self.samples_per_frame: int = int(vc.samples_per_frame)
        self.source_cache_len: int = self.mel_cache_len * self.samples_per_frame
        self.attention_tail_frames: int = int(vc.attention_tail_frames)
        self.noise_frames: int = int(vc.noise_frames)
        self.mel_bins: int = int(contract.mel_bins if mel_bins is None else mel_bins)

        # Hamming crossfade window of length 2 * mel_frames * samples_per_frame (7680)
        self.speech_window: np.ndarray = np.hamming(2 * self.source_cache_len).astype(np.float64)

        # Single noise draw per session: [1, mel_bins, noise_frames]
        gen = rng if rng is not None else np.random.default_rng(0)
        self.flow_noise: np.ndarray = gen.standard_normal((1, self.mel_bins, self.noise_frames)).astype(np.float32)

        self.flow_cache_base: Optional[Dict[str, Any]] = None
        self.hift_cache_base: Optional[Dict[str, Any]] = None
        self.flow_cache_live: Optional[Dict[str, Any]] = None
        self.hift_cache_live: Dict[str, np.ndarray] = self._empty_hift_cache()
        self.token2wav_buffer: List[int] = list(self.silence_prefix)

    def _empty_hift_cache(self) -> Dict[str, np.ndarray]:
        return {
            "mel": np.zeros((1, self.mel_bins, 0), dtype=np.float32),
            "source": np.zeros((1, 1, 0), dtype=np.float32),
            "speech": np.zeros((1, 0), dtype=np.float32),
        }

    def set_rng(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def set_base_caches(
        self,
        flow_cache_base: Dict[str, Any],
        hift_cache_base: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.flow_cache_base = copy.deepcopy(flow_cache_base)
        self.hift_cache_base = copy.deepcopy(hift_cache_base) if hift_cache_base is not None else self._empty_hift_cache()
        self.reset_for_new_turn()

    def reset_for_new_turn(self) -> None:
        """Restore `flow_cache_base`, `hift_cache_base`, and `silence_prefix`."""
        self.token2wav_buffer = list(self.silence_prefix)
        self.flow_cache_live = copy.deepcopy(self.flow_cache_base) if self.flow_cache_base is not None else None
        self.hift_cache_live = (
            copy.deepcopy(self.hift_cache_base) if self.hift_cache_base is not None else self._empty_hift_cache()
        )

    def slice_flow_noise(self, cache_pos: int, num_frames: int) -> np.ndarray:
        """Slice `num_frames` from the single session noise buffer starting at `cache_pos`."""
        if cache_pos < 0 or num_frames < 0 or cache_pos + num_frames > self.noise_frames:
            raise ValueError(
                f"Flow noise slice [{cache_pos}:{cache_pos + num_frames}] out of bounds for noise_frames={self.noise_frames}."
            )
        return self.flow_noise[:, :, cache_pos : cache_pos + num_frames]

    def truncate_flow_caches(
        self,
        conformer_att_cache: np.ndarray,
        estimator_att_cache: np.ndarray,
        ref_frames: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Truncate both flow attention caches when `p > ref_frames + attention_tail_frames`
        by `cat(cache[:ref_frames], cache[-attention_tail_frames:])`, matching
        `stepaudio2/token2wav.py:192-204`.
        """
        tail = self.attention_tail_frames
        limit = ref_frames + tail

        est = estimator_att_cache
        if est.shape[4] > limit:
            est = np.concatenate([est[:, :, :, :, :ref_frames], est[:, :, :, :, -tail:]], axis=4)

        conf = conformer_att_cache
        if conf.shape[3] > limit:
            conf = np.concatenate([conf[:, :, :, :ref_frames, :], conf[:, :, :, -tail:, :]], axis=3)

        return conf, est

    def pop_token_chunks(
        self,
        new_tokens: Sequence[int],
        *,
        is_last_chunk: bool = False,
        force_flush: bool = False,
        chunk_terminator_ids: Sequence[int] = (),
    ) -> List[Token2WavChunkRequest]:
        """Enqueue `new_tokens` into `token2wav_buffer` and emit ready chunks.

        Matches creator `_generate_waveform_from_tokens` (M:3557-3595):
        - Normal: wait for `chunk_tokens + pre_lookahead_len` (28), advance by `chunk_tokens` (25).
        - `force_flush` or `has_chunk_eos`: emit from `flush_min_tokens` (8) up to 28,
          advancing by `min(chunk_tokens, chunk_len - pre_lookahead_len)`.
        - `is_last_chunk`: flush any remaining tokens, appending `pre_lookahead_len`
          dummy tokens with `token_mask = 0` for `flow_encoder_stream`.
        """
        term_set = set(chunk_terminator_ids)
        token_list = [int(t) for t in new_tokens]
        self.token2wav_buffer.extend(token_list)
        has_chunk_eos = any(tid in term_set for tid in token_list)

        chunks: List[Token2WavChunkRequest] = []
        full_len = self.chunk_tokens + self.pre_lookahead_len

        if has_chunk_eos or force_flush:
            while len(self.token2wav_buffer) >= self.flush_min_tokens:
                take = min(full_len, len(self.token2wav_buffer))
                toks = tuple(self.token2wav_buffer[:take])
                chunks.append(Token2WavChunkRequest(tokens=toks, token_mask=(1,) * take, last_chunk=False))
                advance = min(self.chunk_tokens, take - self.pre_lookahead_len)
                self.token2wav_buffer = self.token2wav_buffer[advance:]
        else:
            while len(self.token2wav_buffer) >= full_len:
                toks = tuple(self.token2wav_buffer[:full_len])
                chunks.append(Token2WavChunkRequest(tokens=toks, token_mask=(1,) * full_len, last_chunk=False))
                self.token2wav_buffer = self.token2wav_buffer[self.chunk_tokens :]

        if is_last_chunk and len(self.token2wav_buffer) > 0:
            rem = list(self.token2wav_buffer)
            padded_toks = tuple(rem + [0] * self.pre_lookahead_len)
            mask = (1,) * len(rem) + (0,) * self.pre_lookahead_len
            chunks.append(Token2WavChunkRequest(tokens=padded_toks, token_mask=mask, last_chunk=True))
            self.token2wav_buffer = []

        return chunks

    def apply_vocoder_crossfade(
        self,
        speech: np.ndarray,
        mel: np.ndarray,
        source: np.ndarray,
        *,
        is_last_chunk: bool = False,
    ) -> np.ndarray:
        """Apply Hamming overlap-add crossfade and update `hift_cache_live`.

        Matches `stepaudio2/token2wav.py:214-237` bit-for-bit:
        - If previous `hift_cache_live["speech"]` is non-empty, crossfade the
          first `source_cache_len` (3840) samples with `speech_window` (7680).
        - Update `hift_cache_live` (`mel`, `source`, `speech`).
        - If not `is_last_chunk`:
          - First chunk: prepend `source_cache_len` (3840) zeros and drop last 3840.
          - Subsequent chunks: drop last 3840.
        - If `is_last_chunk`: keep all samples (no tail drop).
        """
        speech_arr = np.array(speech, dtype=np.float32, copy=True)
        if speech_arr.ndim == 1:
            speech_arr = speech_arr[None, :]
        prev_speech = self.hift_cache_live["speech"]
        is_first_chunk = prev_speech.shape[-1] == 0

        overlap = self.source_cache_len
        if not is_first_chunk:
            win_in = self.speech_window[:overlap]
            win_out = self.speech_window[overlap:]
            speech_arr[..., :overlap] = (
                speech_arr[..., :overlap] * win_in + prev_speech[..., -overlap:] * win_out
            ).astype(np.float32)

        self.hift_cache_live = {
            "mel": np.array(mel[..., -self.mel_cache_len :], dtype=np.float32, copy=True),
            "source": np.array(source[:, :, -overlap:], dtype=np.float32, copy=True),
            "speech": np.array(speech_arr[:, -overlap:], dtype=np.float32, copy=True),
        }

        if not is_last_chunk:
            if is_first_chunk:
                silence_pad = np.zeros((speech_arr.shape[0], overlap), dtype=np.float32)
                speech_arr = np.concatenate([silence_pad, speech_arr[:, :-overlap]], axis=1)
            else:
                speech_arr = speech_arr[:, :-overlap]

        return speech_arr

    def finalize_unit_waveform(
        self,
        chunk_waveforms: Sequence[np.ndarray],
        *,
        is_last_chunk: bool = False,
    ) -> Optional[np.ndarray]:
        """Merge chunk waveforms, optionally apply PCM16 round-trip
        (`clip[-1,1] -> int16(*32767) / 32768.0`) and left zero-padding to
        `min_seconds` (full-duplex `pcm16=True` only; half-duplex returns raw float32).
        """
        if not chunk_waveforms:
            return None
        merged = np.concatenate([np.asarray(w, dtype=np.float32).reshape(-1) for w in chunk_waveforms])
        if merged.size == 0:
            return None
        if not self.pcm16:
            return merged
        clipped = np.clip(merged, -1.0, 1.0)
        pcm_int16 = (clipped * 32767.0).astype("<i2")
        wav = pcm_int16.astype(np.float32) / 32768.0
        min_samples = int(round(self.min_seconds * self.output_sample_rate))
        if not is_last_chunk and len(wav) < min_samples:
            wav = np.pad(wav, (min_samples - len(wav), 0), mode="constant", constant_values=0.0)
        return wav

    def silence_waveform(self) -> np.ndarray:
        return np.zeros(int(round(self.min_seconds * self.output_sample_rate)), dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Sliding window plans for full-duplex (`off`, `basic`, `context`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BasicEvictionPlan:
    """Exact KV cache eviction span for `basic` window mode."""

    start: int
    count: int
    dropped_unit_ids: Tuple[int, ...]
    cache_len_after: int


@dataclass(frozen=True)
class ContextRebuildPlan:
    """Exact KV cache rebuild specification for `context` window mode."""

    prefix_length: int
    previous_token_ids: Tuple[int, ...]
    suffix_token_ids: Tuple[int, ...]
    dropped_unit_ids: Tuple[int, ...]
    kept_unit_ids: Tuple[int, ...]


class DuplexWindowManager:
    """Tracks unit history and computes exact `off` / `basic` / `context`
    sliding window actions matching creator `StreamDecoder` (U:1338-1970).
    """

    def __init__(
        self,
        contract: DuplexContract,
        options: FullDuplexRunOptions,
        *,
        special_token_ids: Iterable[int] = (),
        previous_marker_token_ids: Sequence[int] = (),
    ) -> None:
        self.mode: str = options.window_mode
        self.high_tokens: int = options.window_high_tokens
        self.low_tokens: int = options.window_low_tokens
        self.max_units: int = options.window_max_units
        self.previous_max_tokens: int = options.window_previous_max_tokens
        self.previous_marker: str = contract.window.previous_marker
        self.previous_marker_token_ids: List[int] = [int(t) for t in previous_marker_token_ids]

        t = contract.tokens
        self.special_token_ids = set(int(x) for x in special_token_ids) | {
            t.unit_start, t.unit_end, t.listen, t.speak, t.tts_bos,
            t.chunk_eos, t.chunk_tts_eos, t.turn_eos, t.tts_pad,
        }
        self.reset()

    def reset(self) -> None:
        self.unit_history: List[Dict[str, Any]] = []
        self.next_unit_id: int = 0
        self.system_preserve_length: int = 0
        self.preserve_prefix_length: int = 0
        self.suffix_token_ids: List[int] = []
        self.has_previous: bool = False
        self.previous_token_ids: List[int] = []
        self.cache_len: int = 0
        self.sliding_event_count: int = 0
        self.total_dropped_tokens: int = 0
        self.total_dropped_units: int = 0

    def register_system_prompt(
        self,
        total_length: int,
        *,
        prefix_length: Optional[int] = None,
        suffix_token_ids: Sequence[int] = (),
    ) -> None:
        self.cache_len = int(total_length)
        self.suffix_token_ids = [int(t) for t in suffix_token_ids]
        if prefix_length is not None:
            self.preserve_prefix_length = int(prefix_length)
            self.system_preserve_length = self.preserve_prefix_length + len(self.suffix_token_ids)
        else:
            self.preserve_prefix_length = int(total_length) - len(self.suffix_token_ids)
            self.system_preserve_length = int(total_length)

    def register_unit(
        self,
        unit_length: int,
        *,
        generated_tokens: Sequence[int] = (),
        is_listen: bool = False,
        unit_type: str = "audio",
    ) -> int:
        uid = self.next_unit_id
        self.next_unit_id += 1
        self.unit_history.append({
            "unit_id": uid,
            "length": int(unit_length),
            "type": unit_type,
            "is_listen": bool(is_listen),
            "generated_tokens": [int(x) for x in generated_tokens],
        })
        self.cache_len += int(unit_length)
        return uid

    def enforce(self) -> Optional[Union[BasicEvictionPlan, ContextRebuildPlan]]:
        if self.mode == "off":
            return None
        if self.mode == "basic":
            return self._enforce_basic()
        if self.mode == "context":
            return self._enforce_context()
        raise ValueError(f"Unknown duplex window mode: {self.mode!r}")

    def _enforce_basic(self) -> Optional[BasicEvictionPlan]:
        if self.cache_len <= self.high_tokens:
            return None
        dropped_ids: List[int] = []
        dropped_tokens = 0
        while self.cache_len > self.low_tokens:
            idx = next(
                (i for i, u in enumerate(self.unit_history) if u.get("type") != "system"),
                None,
            )
            if idx is None:
                break
            entry = self.unit_history.pop(idx)
            dropped_ids.append(entry["unit_id"])
            dropped_tokens += entry["length"]
            self.cache_len -= entry["length"]
        if not dropped_ids:
            return None
        self.sliding_event_count += 1
        self.total_dropped_tokens += dropped_tokens
        self.total_dropped_units += len(dropped_ids)
        return BasicEvictionPlan(
            start=self.system_preserve_length,
            count=dropped_tokens,
            dropped_unit_ids=tuple(dropped_ids),
            cache_len_after=self.cache_len,
        )

    def _enforce_context(self) -> Optional[ContextRebuildPlan]:
        if len(self.unit_history) <= self.max_units:
            return None
        dropped_ids: List[int] = []
        dropped_tokens = 0
        marker_len = len(self.previous_marker_token_ids)

        while len(self.unit_history) > self.max_units:
            idx = next(
                (i for i, u in enumerate(self.unit_history) if u.get("type") != "system"),
                None,
            )
            if idx is None:
                break
            entry = self.unit_history.pop(idx)
            dropped_ids.append(entry["unit_id"])
            dropped_tokens += entry["length"]
            if not entry["is_listen"]:
                new_toks = [t for t in entry["generated_tokens"] if t not in self.special_token_ids]
                if new_toks:
                    if not self.has_previous:
                        self.previous_token_ids = list(self.previous_marker_token_ids) + new_toks
                        self.has_previous = True
                    else:
                        self.previous_token_ids.extend(new_toks)
                    content_count = len(self.previous_token_ids) - marker_len
                    if content_count > self.previous_max_tokens:
                        excess = content_count - self.previous_max_tokens
                        content_kept = self.previous_token_ids[marker_len + excess :]
                        self.previous_token_ids = list(self.previous_marker_token_ids) + content_kept

        if not dropped_ids:
            return None

        self.system_preserve_length = (
            self.preserve_prefix_length + len(self.previous_token_ids) + len(self.suffix_token_ids)
        )
        self.cache_len = self.system_preserve_length + sum(u["length"] for u in self.unit_history)
        self.sliding_event_count += 1
        self.total_dropped_tokens += dropped_tokens
        self.total_dropped_units += len(dropped_ids)

        return ContextRebuildPlan(
            prefix_length=self.preserve_prefix_length,
            previous_token_ids=tuple(self.previous_token_ids),
            suffix_token_ids=tuple(self.suffix_token_ids),
            dropped_unit_ids=tuple(dropped_ids),
            kept_unit_ids=tuple(u["unit_id"] for u in self.unit_history),
        )


# ---------------------------------------------------------------------------
# 4. FullDuplexSession (unit prefill plan + StreamDecoder.decode + unit loop)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UnitPrefillOp:
    """One ordered prefill operation inside `<unit> ... </unit>`."""

    kind: str                          # "token" | "image" | "slice" | "audio" | "text"
    payload: Any                       # token_id, image/slice index, audio placeholder, or list[int]
    return_logits: bool


@dataclass(frozen=True)
class FullDuplexUnitResult:
    """Result of one full-duplex unit decode step."""

    is_listen: bool
    end_of_turn: bool
    token_ids: Tuple[int, ...]
    voice_items: Tuple[Tuple[int, Any, bool], ...]   # (token_id, hidden_state, is_turn_eos) for j >= 1
    fed_token_ids: Tuple[int, ...]
    audio_waveform: Optional[np.ndarray]
    force_flush: bool
    tts_min_new_tokens: int
    tts_max_new_tokens: int
    window_action: Optional[Union[BasicEvictionPlan, ContextRebuildPlan]]


class FullDuplexSession:
    """Pure-Python + NumPy state machine for full-duplex conversation
    (Contract 2.6.1 points 4 & 5).
    """

    def __init__(
        self,
        contract: DuplexContract,
        overrides: Optional[Mapping[str, Any]] = None,
        *,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        special_token_ids: Iterable[int] = (),
        previous_marker_token_ids: Sequence[int] = (),
        mel_bins: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.contract = contract
        self.options = resolve_full_duplex_options(contract, overrides)
        self.mel_extractor = StreamingMelExtractor(
            contract,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            unit_ms=self.options.unit_ms,
            first_unit_ms=self.options.first_unit_ms,
            extra_frames=self.options.extra_frames,
        )
        self.token2wav = Token2WavStreamState(
            contract,
            pcm16=contract.voice.pcm16,
            min_seconds=contract.voice.min_seconds,
            mel_bins=mel_bins,
            rng=rng,
        )
        self.window = DuplexWindowManager(
            contract,
            self.options,
            special_token_ids=special_token_ids,
            previous_marker_token_ids=previous_marker_token_ids,
        )
        self._forbidden_idx = np.array(contract.forbidden_token_ids, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.mel_extractor.reset()
        self.token2wav.reset_for_new_turn()
        self.window.reset()
        self.generated_tokens: List[int] = []
        self.current_turn_ended: bool = True
        self.tts_text_start_pos: int = 0
        self.generate_count: int = 0
        self.break_event: bool = False
        self.session_stop: bool = False
        self.pending_logits: Optional[np.ndarray] = None

    def set_break_event(self) -> None:
        self.break_event = True

    def clear_break_event(self) -> None:
        self.break_event = False

    def set_session_stop(self) -> None:
        self.session_stop = True
        self.break_event = True

    def clear_session_stop(self) -> None:
        self.session_stop = False

    def build_unit_prefill_plan(
        self,
        *,
        image_slice_counts: Sequence[int] = (),
        has_audio: bool = False,
        text_token_ids: Sequence[int] = (),
        image_start_token_id: int = 0,
        image_end_token_id: int = 0,
        slice_start_token_id: int = 0,
        slice_end_token_id: int = 0,
    ) -> List[UnitPrefillOp]:
        """Build the exact ordered prefill sequence for one `<unit>` (M:2955-3148):
        `unit_start`, images (`<image>..overview..</image>` + `<slice>..tile..</slice>`,
        no image number), audio (NO `<|audio_start|>`/`<|audio_end|>`), then text.
        """
        ops: List[UnitPrefillOp] = [
            UnitPrefillOp(kind="token", payload=self.contract.tokens.unit_start, return_logits=False)
        ]
        has_images = any(c > 0 for c in image_slice_counts)
        has_text = len(text_token_ids) > 0

        if has_images:
            img_ops: List[UnitPrefillOp] = []
            embed_idx = 0
            for num_slices in image_slice_counts:
                if num_slices <= 0:
                    continue
                img_ops.append(UnitPrefillOp(kind="token", payload=image_start_token_id, return_logits=False))
                img_ops.append(UnitPrefillOp(kind="image", payload=embed_idx, return_logits=False))
                img_ops.append(UnitPrefillOp(kind="token", payload=image_end_token_id, return_logits=False))
                embed_idx += 1
                for _ in range(1, num_slices):
                    img_ops.append(UnitPrefillOp(kind="token", payload=slice_start_token_id, return_logits=False))
                    img_ops.append(UnitPrefillOp(kind="slice", payload=embed_idx, return_logits=False))
                    img_ops.append(UnitPrefillOp(kind="token", payload=slice_end_token_id, return_logits=False))
                    embed_idx += 1
            if img_ops and not has_audio:
                last = img_ops[-1]
                img_ops[-1] = UnitPrefillOp(kind=last.kind, payload=last.payload, return_logits=True)
            ops.extend(img_ops)

        if has_audio:
            ops.append(UnitPrefillOp(kind="audio", payload=None, return_logits=True))

        if has_text:
            ops.append(
                UnitPrefillOp(
                    kind="text",
                    payload=tuple(int(t) for t in text_token_ids),
                    return_logits=(not has_audio and not has_images),
                )
            )

        if has_images and not has_audio:
            self.mel_extractor.audio_chunk_idx += 1
        return ops

    def decode_next_token(
        self,
        logits_1d: np.ndarray,
        *,
        rng: Optional[Union[np.random.Generator, Callable[[np.ndarray], int]]] = None,
    ) -> int:
        """Exact NumPy implementation of creator `StreamDecoder.decode` (U:2106-2210).

        Pass 1: draw on raw logits without temperature (`argmax` in greedy, else
        `softmax` + sample); if `chunk_eos`, return `chunk_eos` immediately.
        Pass 2: mask `forbidden_token_ids` to `-inf`; divide distinct logits in
        `generated_tokens[-repetition_window:]` by `repetition_penalty` (even
        negative logits!); scale `scaled_token_id` by `listen_scale`; apply
        `listen_top_k` shortcut on `scaled_token_id`; then greedy or
        temperature + top_k + top_p sampling.
        """
        logits = np.array(logits_1d, dtype=np.float32, copy=True).reshape(-1)
        vocab = logits.shape[0]
        opts = self.options
        eos_id = self.contract.tokens.chunk_eos
        scaled_id = self.contract.drawing.scaled_token_id

        # Pass 1: raw logits without temperature
        if opts.decode_mode == "greedy":
            first_draw = int(np.argmax(logits))
        else:
            first_draw = _sample_from_probs(_softmax_1d(logits), rng=rng)
        if first_draw == eos_id:
            return eos_id

        # Pass 2: mask forbidden tokens
        if self._forbidden_idx.size > 0:
            valid_forb = self._forbidden_idx[self._forbidden_idx < vocab]
            logits[valid_forb] = -np.inf

        # Repetition penalty: unconditional division when > 1.0 (even negative logits!)
        rep_pen = opts.repetition_penalty
        if rep_pen != 1.0 and len(self.generated_tokens) > 0 and opts.repetition_window > 0:
            recent = set(self.generated_tokens[-opts.repetition_window :])
            for tid in recent:
                if 0 <= tid < vocab:
                    if rep_pen > 1.0:
                        logits[tid] /= rep_pen
                    else:
                        logits[tid] *= 1.0 / rep_pen

        # Listen scale & listen_top_k act on scaled_token_id (<|im_end|>, 151645)
        if 0 <= scaled_id < vocab:
            if opts.listen_scale != 1.0:
                logits[scaled_id] *= opts.listen_scale
            listen_rank = int(np.sum(logits > logits[scaled_id]))
            if opts.listen_top_k is not None and listen_rank < opts.listen_top_k:
                return scaled_id

        if opts.decode_mode == "greedy":
            next_tok = int(np.argmax(logits))
        else:
            scaled = logits / float(opts.temperature)
            filtered = top_k_top_p_filter_1d(scaled, top_k=opts.top_k, top_p=None if opts.top_p == 0.0 else opts.top_p)
            next_tok = _sample_from_probs(_softmax_1d(filtered), rng=rng)

        self.generated_tokens.append(next_tok)
        return next_tok

    def _silence_result(self, *, end_of_turn: bool, fed_ids: Tuple[int, ...] = (), window_action: Any = None) -> FullDuplexUnitResult:
        return FullDuplexUnitResult(
            is_listen=True,
            end_of_turn=end_of_turn,
            token_ids=(),
            voice_items=(),
            fed_token_ids=fed_ids,
            audio_waveform=self.token2wav.silence_waveform(),
            force_flush=False,
            tts_min_new_tokens=0,
            tts_max_new_tokens=0,
            window_action=window_action,
        )

    def _run_unit_token_loop(
        self,
        logits: np.ndarray,
        step_fn: Callable[[int, bool], Tuple[Optional[np.ndarray], Any]],
        *,
        force_listen: bool,
        rng: Optional[Union[np.random.Generator, Callable[[np.ndarray], int]]],
    ) -> Tuple[List[int], List[int], List[Tuple[int, Any, bool]], bool, bool]:
        t = self.contract.tokens
        opts = self.options
        terminators = set(t.chunk_terminator_ids)
        explicit_eou = opts.end_of_unit == "explicit"
        fed_ids: List[int] = []
        unit_ids: List[int] = []
        voice_items: List[Tuple[int, Any, bool]] = []
        is_listen = False
        end_of_turn = False

        for j in range(opts.max_tokens_per_unit):
            if j == opts.max_tokens_per_unit - 1 and explicit_eou:
                step_fn(t.chunk_eos, False)
                fed_ids.append(t.chunk_eos)
                break
            if force_listen:
                tok = t.listen
            else:
                tok = self.decode_next_token(logits, rng=rng)
                if tok == t.listen and not self.current_turn_ended:
                    tok = t.tts_bos
            is_listen = tok == t.listen
            if tok in terminators:
                if explicit_eou:
                    logits, _ = step_fn(tok, True)
                    fed_ids.append(tok)
                break
            self.current_turn_ended = False
            logits, hidden = step_fn(tok, True)
            fed_ids.append(tok)
            end_of_turn = tok == t.turn_eos
            if end_of_turn:
                self.current_turn_ended = True
            if j >= 1:
                voice_items.append((tok, hidden, end_of_turn))
                unit_ids.append(tok)

        step_fn(t.unit_end, False)
        fed_ids.append(t.unit_end)
        return fed_ids, unit_ids, voice_items, is_listen, end_of_turn

    def step_generate(
        self,
        pending_logits: Optional[np.ndarray],
        step_fn: Callable[[int, bool], Tuple[Optional[np.ndarray], Any]],
        *,
        prefill_unit_len: int = 0,
        unit_type: str = "audio",
        rng: Optional[Union[np.random.Generator, Callable[[np.ndarray], int]]] = None,
    ) -> FullDuplexUnitResult:
        """Run one full-duplex unit generation step (Contract 2.6.1 point 4)
        (M:3151-3405).
        """
        if self.session_stop or self.break_event:
            return self._silence_result(end_of_turn=True)

        logits = pending_logits if pending_logits is not None else self.pending_logits
        self.pending_logits = None
        if logits is None:
            return self._silence_result(end_of_turn=False)

        force_listen = self.generate_count < self.options.force_listen_count
        self.generate_count += 1
        fed_ids, unit_ids, voice_items, is_listen, end_of_turn = self._run_unit_token_loop(
            logits, step_fn, force_listen=force_listen, rng=rng
        )
        self.window.register_unit(
            int(prefill_unit_len) + len(fed_ids),
            generated_tokens=unit_ids,
            is_listen=is_listen,
            unit_type=unit_type,
        )
        window_action = self.window.enforce()
        if is_listen:
            return self._silence_result(end_of_turn=False, fed_ids=tuple(fed_ids), window_action=window_action)

        force_flush = self.tts_text_start_pos == 0
        v = self.contract.voice
        return FullDuplexUnitResult(
            is_listen=False,
            end_of_turn=end_of_turn,
            token_ids=tuple(unit_ids),
            voice_items=tuple(voice_items),
            fed_token_ids=tuple(fed_ids),
            audio_waveform=None,
            force_flush=force_flush,
            tts_min_new_tokens=0 if (end_of_turn or force_flush) else v.min_new_tokens,
            tts_max_new_tokens=v.max_new_tokens,
            window_action=window_action,
        )

    def advance_tts_state(self, *, condition_len: int, generated_codes_count: int, end_of_turn: bool) -> None:
        """Update TTS position / reset state after voice generation (M:3371-3388)."""
        if end_of_turn:
            self.tts_text_start_pos = 0
            self.token2wav.reset_for_new_turn()
        else:
            self.tts_text_start_pos += int(condition_len) + int(generated_codes_count)


# ---------------------------------------------------------------------------
# 5. Half-duplex streaming (`ChunkPrefillChunkGenerate` + named sessions)
# ---------------------------------------------------------------------------

def score_half_duplex_logits(
    logits_1d: np.ndarray,
    *,
    forbidden_token_ids: Sequence[int],
    prev_token_ids: Sequence[int],
    current_chunk_token_ids: Sequence[int],
    terminator_ids: Sequence[int],
    repetition_penalty: float,
    repetition_window: int,
    length_penalty: float,
    temperature: float,
    do_sample: bool,
    top_k: Optional[int],
    top_p: Optional[float],
    rng: Optional[Union[np.random.Generator, Callable[[np.ndarray], int]]] = None,
) -> Tuple[int, np.ndarray]:
    """Exact NumPy implementation of creator `ChunkPrefillChunkGenerate.chunk_generate`
    scoring & sampling (U:176-255).

    1. Mask `forbidden_token_ids` to `-inf` BEFORE penalties.
    2. Asymmetric sign-aware repetition penalty (`> 0` divide, `<= 0` multiply)
       over unique tokens in `prev_token_ids[-repetition_window:] + current_chunk_token_ids`.
    3. Asymmetric sign-aware `length_penalty` on `terminator_ids`.
    4. Temperature scaling, then `do_sample` (top_k + top_p + softmax) or `argmax`.
    """
    scores = np.array(logits_1d, dtype=np.float32, copy=True).reshape(-1)
    vocab = scores.shape[0]

    if forbidden_token_ids:
        forb = np.asarray(forbidden_token_ids, dtype=np.int64)
        scores[forb[forb < vocab]] = -np.inf

    if repetition_penalty != 1.0:
        hist = list(prev_token_ids[-repetition_window:]) if (prev_token_ids and repetition_window > 0) else []
        combined = hist + list(current_chunk_token_ids)
        for tid in set(combined):
            if 0 <= tid < vocab:
                if scores[tid] > 0.0:
                    scores[tid] /= repetition_penalty
                else:
                    scores[tid] *= repetition_penalty

    if length_penalty != 1.0:
        for eos_id in terminator_ids:
            if 0 <= eos_id < vocab:
                if scores[eos_id] > 0.0:
                    scores[eos_id] /= length_penalty
                else:
                    scores[eos_id] *= length_penalty

    if temperature != 1.0:
        scores = scores / float(temperature)

    if do_sample:
        filtered = top_k_top_p_filter_1d(scores, top_k=0 if top_k is None else top_k, top_p=top_p)
        tok = _sample_from_probs(_softmax_1d(filtered), rng=rng)
    else:
        tok = int(np.argmax(scores))
    return tok, scores


@dataclass(frozen=True)
class HalfDuplexEvictionPlan:
    """Exact KV cache eviction span for half-duplex round-based sliding window."""

    start: int
    count: int
    dropped_round_ids: Tuple[int, ...]
    cache_len_after: int


@dataclass
class HalfDuplexSnapshot:
    """Saved session state for `enable_speculative_snapshot` / `restore_speculative_snapshot`."""

    round_history: List[Dict[str, Any]]
    next_round_id: int
    system_preserve_length: int
    cache_len: int
    generated_token_ids: List[int]
    audio_chunk_idx: int
    mel_snapshot: Dict[str, Any]
    audio_cache_state: Any
    tts_last_turn_tokens: List[int]
    new_user_msg: bool
    llm_generated: bool
    llm_generate_completed: bool
    pending_round: Optional[Dict[str, Any]]
    rng_state: Optional[Dict[str, Any]]


_HALF_DUPLEX_PER_CALL_KEYS = frozenset({
    "teacher_forcing",
    "is_last_chunk",
    "restore_speculative_snapshot",
    "enable_speculative_snapshot",
    "reset_token2wav_cache",
})


class HalfDuplexSession:
    """State machine for one named half-duplex streaming session."""

    def __init__(
        self,
        session_id: str,
        contract: DuplexContract,
        overrides: Optional[Mapping[str, Any]] = None,
        *,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        mel_bins: Optional[int] = None,
        generation: Optional[Mapping[str, Any]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.session_id = str(session_id)
        self.contract = contract
        self._generation: Optional[Dict[str, Any]] = dict(generation) if generation is not None else None
        raw_ov = dict(overrides or {})
        self._overrides: Dict[str, Any] = {k: v for k, v in raw_ov.items() if k not in _HALF_DUPLEX_PER_CALL_KEYS}
        self._rng: np.random.Generator = rng if rng is not None else np.random.default_rng()
        self.options = resolve_half_duplex_options(contract, raw_ov, generation=self._generation)
        self.mel_extractor = StreamingMelExtractor(
            contract,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            extra_frames=contract.half_duplex.extra_frames,
        )
        # Half-duplex returns raw float32 waveform (no PCM16, no 1s padding)
        self.token2wav = Token2WavStreamState(
            contract,
            pcm16=False,
            min_seconds=0.0,
            chunk_tokens=self.options.audio_chunk_tokens,
            mel_bins=mel_bins,
            rng=self._rng,
        )
        self.reset(reset_token2wav_cache=True)

    def update_overrides(self, overrides: Mapping[str, Any]) -> None:
        """Merge persistent request overrides onto this session and apply per-call flags once."""
        merged = dict(self._overrides)
        merged.update(overrides)
        self.options = resolve_half_duplex_options(self.contract, merged, generation=self._generation)
        self._overrides = {k: v for k, v in merged.items() if k not in _HALF_DUPLEX_PER_CALL_KEYS}
        self.token2wav.chunk_tokens = self.options.audio_chunk_tokens

    def reset(self, *, reset_token2wav_cache: bool = False) -> None:
        self.mel_extractor.reset()
        self.round_history: List[Dict[str, Any]] = []
        self.next_round_id: int = 0
        self.system_preserve_length: int = 0
        self.cache_len: int = 0
        self.generated_token_ids: List[int] = []
        self.audio_cache_state: Any = None
        self.tts_last_turn_tokens: List[int] = []
        self.new_user_msg: bool = True
        self.llm_generated: bool = False
        self.llm_generate_completed: bool = False
        self.pending_round: Optional[Dict[str, Any]] = None
        self._snapshot: Optional[HalfDuplexSnapshot] = None
        if reset_token2wav_cache:
            self.token2wav.reset_for_new_turn()

    def chunk_schedule(self, max_tokens: Optional[int] = None) -> Tuple[int, ...]:
        """Exact creator chunk sizes: first chunk is `text_chunk_tokens + 1` (11),
        subsequent chunks are `text_chunk_tokens` (10), total chunks =
        `ceil(max_tokens / text_chunk_tokens)`.
        For max_tokens=256 and text_chunk_tokens=10 -> 26 chunks -> 261 tokens max.
        """
        limit = self.options.max_tokens if max_tokens is None else int(max_tokens)
        step = self.contract.half_duplex.text_chunk_tokens
        n_chunks = max(1, math.ceil(limit / step))
        return tuple(step + (1 if idx == 0 else 0) for idx in range(n_chunks))

    def teacher_forcing_chunks(self, forced_token_ids: Sequence[int]) -> List[Tuple[int, ...]]:
        """Slice forced token IDs into `text_chunk_tokens` (10) chunks for teacher forcing."""
        step = self.contract.half_duplex.text_chunk_tokens
        ids = [int(t) for t in forced_token_ids]
        return [tuple(ids[i : i + step]) for i in range(0, len(ids), step)]

    def register_chunk(self, seq_len: int, chunk_type: str, *, round_id: Optional[int] = None) -> int:
        rid = self.next_round_id if round_id is None else int(round_id)
        if seq_len > 0:
            self.round_history.append({
                "length": int(seq_len),
                "type": str(chunk_type),
                "round": rid,
            })
            self.cache_len += int(seq_len)
            if chunk_type == "system":
                self.system_preserve_length = max(self.system_preserve_length, int(seq_len))
        return rid

    def finalize_round(self) -> int:
        rid = self.next_round_id
        self.next_round_id += 1
        return rid

    def enforce_window(self) -> Optional[HalfDuplexEvictionPlan]:
        """Round-based sliding window (active by default in half-duplex, M:1557-1580).

        When `cache_len > high_tokens`, evicts the oldest round that does NOT
        contain a `"system"` chunk (so the first exchange carrying the system
        prompt is never evicted), removing its total length right after
        `system_preserve_length`, repeating until `cache_len <= low_tokens`.
        """
        if not self.options.window_enabled:
            return None
        if self.cache_len <= self.options.window_high_tokens:
            return None

        dropped_rounds: List[int] = []
        dropped_tokens = 0
        while self.cache_len > self.options.window_low_tokens:
            seen: set[int] = set()
            victim_round: Optional[int] = None
            for entry in self.round_history:
                rid = entry["round"]
                if rid in seen:
                    continue
                seen.add(rid)
                round_entries = [e for e in self.round_history if e["round"] == rid]
                if any(e["type"] == "system" for e in round_entries):
                    continue
                victim_round = rid
                break
            if victim_round is None:
                break
            victim_entries = [e for e in self.round_history if e["round"] == victim_round]
            r_len = sum(e["length"] for e in victim_entries)
            self.round_history = [e for e in self.round_history if e["round"] != victim_round]
            self.cache_len -= r_len
            dropped_tokens += r_len
            dropped_rounds.append(victim_round)

        if not dropped_rounds:
            return None
        return HalfDuplexEvictionPlan(
            start=self.system_preserve_length,
            count=dropped_tokens,
            dropped_round_ids=tuple(dropped_rounds),
            cache_len_after=self.cache_len,
        )

    def save_speculative_snapshot(self) -> HalfDuplexSnapshot:
        rng_state = copy.deepcopy(self._rng.bit_generator.state) if self._rng is not None else None
        snap = HalfDuplexSnapshot(
            round_history=copy.deepcopy(self.round_history),
            next_round_id=self.next_round_id,
            system_preserve_length=self.system_preserve_length,
            cache_len=self.cache_len,
            generated_token_ids=list(self.generated_token_ids),
            audio_chunk_idx=self.mel_extractor.audio_chunk_idx,
            mel_snapshot=self.mel_extractor.get_snapshot(),
            audio_cache_state=copy.deepcopy(self.audio_cache_state),
            tts_last_turn_tokens=list(self.tts_last_turn_tokens),
            new_user_msg=self.new_user_msg,
            llm_generated=self.llm_generated,
            llm_generate_completed=self.llm_generate_completed,
            pending_round=copy.deepcopy(self.pending_round),
            rng_state=rng_state,
        )
        self._snapshot = snap
        return snap

    def set_rng(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self.token2wav.set_rng(rng)

    def restore_speculative_snapshot(self) -> bool:
        if self._snapshot is None:
            return False
        snap = self._snapshot
        self.round_history = copy.deepcopy(snap.round_history)
        self.next_round_id = snap.next_round_id
        self.system_preserve_length = snap.system_preserve_length
        self.cache_len = snap.cache_len
        self.generated_token_ids = list(snap.generated_token_ids)
        self.mel_extractor.restore_snapshot(snap.mel_snapshot)
        self.audio_cache_state = copy.deepcopy(snap.audio_cache_state)
        self.tts_last_turn_tokens = list(snap.tts_last_turn_tokens)
        self.new_user_msg = snap.new_user_msg
        self.llm_generated = snap.llm_generated
        self.llm_generate_completed = snap.llm_generate_completed
        self.pending_round = copy.deepcopy(snap.pending_round)
        if self._rng is not None and snap.rng_state is not None:
            self._rng.bit_generator.state = copy.deepcopy(snap.rng_state)
        self._snapshot = None
        return True


class HalfDuplexSessionManager:
    """Registry of named half-duplex streaming sessions (`session_id`)."""

    def __init__(
        self,
        contract: DuplexContract,
        *,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        generation: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.contract = contract
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.generation: Optional[Dict[str, Any]] = dict(generation) if generation is not None else None
        self._sessions: Dict[str, HalfDuplexSession] = {}

    def get_or_create(
        self,
        session_id: str,
        overrides: Optional[Mapping[str, Any]] = None,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> HalfDuplexSession:
        if session_id not in self._sessions:
            self._sessions[session_id] = HalfDuplexSession(
                session_id,
                self.contract,
                overrides,
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                generation=self.generation,
                rng=rng if rng is not None else np.random.default_rng(),
            )
        else:
            sess = self._sessions[session_id]
            if rng is not None:
                sess.set_rng(rng)
            sess.update_overrides(overrides or {})
        return self._sessions[session_id]

    def reset_session(self, session_id: str, *, reset_token2wav_cache: bool = False) -> bool:
        sess = self._sessions.get(session_id)
        if sess is None:
            return False
        sess.reset(reset_token2wav_cache=reset_token2wav_cache)
        return True

    def drop_session(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None
