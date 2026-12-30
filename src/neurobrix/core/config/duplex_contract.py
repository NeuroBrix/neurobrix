"""Strict container contract reader and request option resolver for live duplex
and half-duplex streaming conversations (`topology.json :: flow.duplex`,
Contract 2.6.1 / Amendment 57).

Pure Python only: zero Torch, zero nbxtensor, zero model names, zero silent
fallbacks (Red Lines 1, 3, 7, 9, 22, 23). Every required key and sub-key is
read via `read_fact` / `read_count` and refused by name when absent or mistyped.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Mapping, Optional, Tuple, Union

logger = logging.getLogger(__name__)

from neurobrix.core.config.container_contract import (
    ContractRefusal,
    read_count,
    read_fact,
)

DRAWING_MODES = ("sampling", "greedy")
WINDOW_MODES = ("off", "basic", "context")
CROSSFADE_MODES = ("hamming",)
END_OF_UNIT_MODES = ("explicit", "implicit")


def _read_nonempty_str(member: Mapping[str, Any], key: str, *, where: str) -> str:
    value = read_fact(member, key, where=where, kind=str)
    if not value:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} {key} is empty; the contract requires a non-empty string."
        )
    return value


def _read_nonneg_int(member: Mapping[str, Any], key: str, *, where: str) -> int:
    value = read_fact(member, key, where=where, kind=int)
    if value < 0:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} {key} = {value}; the contract requires an integer >= 0."
        )
    return value


def _read_pos_float(member: Mapping[str, Any], key: str, *, where: str) -> float:
    value = float(read_fact(member, key, where=where, kind=float))
    if value <= 0.0:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} {key} = {value}; the contract requires a number > 0."
        )
    return value


def _read_nonneg_float(member: Mapping[str, Any], key: str, *, where: str) -> float:
    value = float(read_fact(member, key, where=where, kind=float))
    if value < 0.0:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} {key} = {value}; the contract requires a number >= 0."
        )
    return value


def _read_int_list(
    member: Mapping[str, Any],
    key: str,
    *,
    where: str,
    non_empty: bool = False,
) -> Tuple[int, ...]:
    raw = read_fact(member, key, where=where, kind=list)
    if non_empty and len(raw) == 0:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} {key} is empty; the contract requires a non-empty list[int]."
        )
    out = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): {where} {key}[{idx}] = {item!r} is a "
                f"{type(item).__name__}; the contract types it int."
            )
        if item < 0:
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): {where} {key}[{idx}] = {item}; token IDs must be >= 0."
            )
        out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class DuplexComponentsContract:
    audio_encoder: str
    flow_encoder: str
    flow_decoder: str
    vocoder: str


@dataclass(frozen=True)
class DuplexTokensContract:
    unit_start: int
    unit_end: int
    listen: int
    speak: int
    tts_bos: int
    chunk_eos: int
    chunk_tts_eos: int
    turn_eos: int
    tts_pad: int

    @property
    def chunk_terminator_ids(self) -> Tuple[int, ...]:
        return (self.listen, self.chunk_eos, self.chunk_tts_eos)


@dataclass(frozen=True)
class DuplexSystemPromptContract:
    before: str
    text: str
    before_voice: str
    after_voice: str
    after: str


@dataclass(frozen=True)
class DuplexHearingContract:
    unit_ms: int
    first_unit_ms: int
    extra_frames: int
    log_floor: float
    log_floor_below_seconds: float
    dynamic_range: float
    slide_at_seconds: float
    slide_seconds: float
    max_positions: int


@dataclass(frozen=True)
class DuplexDrawingContract:
    mode: str
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    repetition_window: int
    listen_scale: float
    listen_top_k: Optional[int]
    scaled_token_id: int
    force_listen_count: int
    max_tokens_per_unit: int
    end_of_unit: str


@dataclass(frozen=True)
class DuplexVoiceContract:
    temperature: float
    repetition_penalty: float
    repetition_window: int
    max_new_tokens: int
    min_new_tokens: int
    chunk_tokens: int
    flush_min_tokens: int
    silence_prefix: Tuple[int, ...]
    pcm16: bool
    min_seconds: float

    @property
    def pre_lookahead_len(self) -> int:
        return len(self.silence_prefix)


@dataclass(frozen=True)
class DuplexVocoderCacheContract:
    mel_frames: int
    samples_per_frame: int
    attention_tail_frames: int
    crossfade: str
    noise_frames: int

    @property
    def source_cache_len(self) -> int:
        return self.mel_frames * self.samples_per_frame

    @property
    def crossfade_samples(self) -> int:
        return 2 * self.mel_frames * self.samples_per_frame


@dataclass(frozen=True)
class DuplexWindowContract:
    mode: str
    high_tokens: int
    low_tokens: int
    max_units: int
    previous_max_tokens: int
    previous_marker: str


@dataclass(frozen=True)
class HalfDuplexWindowContract:
    high_tokens: int
    low_tokens: int


@dataclass(frozen=True)
class HalfDuplexContract:
    text_chunk_tokens: int
    audio_chunk_tokens: int
    extra_frames: int
    max_tokens: int
    length_penalty: float
    repetition_penalty: float
    repetition_window: int
    window: HalfDuplexWindowContract
    forbidden_token_ids: Tuple[int, ...]


@dataclass(frozen=True)
class DuplexContract:
    components: DuplexComponentsContract
    tokens: DuplexTokensContract
    forbidden_token_ids: Tuple[int, ...]
    system_prompt: DuplexSystemPromptContract
    hearing: DuplexHearingContract
    drawing: DuplexDrawingContract
    voice: DuplexVoiceContract
    vocoder_cache: DuplexVocoderCacheContract
    n_timesteps: int
    window: DuplexWindowContract
    half_duplex: HalfDuplexContract
    output_sample_rate: int
    mel_bins: int


def has_duplex_contract(topology: Mapping[str, Any]) -> bool:
    """True when `topology.json :: flow.duplex` is declared (not absent / not null)."""
    if not isinstance(topology, Mapping):
        return False
    flow = topology.get("flow")
    if not isinstance(flow, Mapping):
        return False
    return flow.get("duplex") is not None


def _read_components(duplex: Mapping[str, Any], base: str) -> DuplexComponentsContract:
    raw = read_fact(duplex, "components", where=base, kind=dict)
    w = f"{base}.components"
    return DuplexComponentsContract(
        audio_encoder=_read_nonempty_str(raw, "audio_encoder", where=w),
        flow_encoder=_read_nonempty_str(raw, "flow_encoder", where=w),
        flow_decoder=_read_nonempty_str(raw, "flow_decoder", where=w),
        vocoder=_read_nonempty_str(raw, "vocoder", where=w),
    )


def _read_tokens(duplex: Mapping[str, Any], base: str) -> DuplexTokensContract:
    raw = read_fact(duplex, "tokens", where=base, kind=dict)
    w = f"{base}.tokens"
    return DuplexTokensContract(
        unit_start=_read_nonneg_int(raw, "unit_start", where=w),
        unit_end=_read_nonneg_int(raw, "unit_end", where=w),
        listen=_read_nonneg_int(raw, "listen", where=w),
        speak=_read_nonneg_int(raw, "speak", where=w),
        tts_bos=_read_nonneg_int(raw, "tts_bos", where=w),
        chunk_eos=_read_nonneg_int(raw, "chunk_eos", where=w),
        chunk_tts_eos=_read_nonneg_int(raw, "chunk_tts_eos", where=w),
        turn_eos=_read_nonneg_int(raw, "turn_eos", where=w),
        tts_pad=_read_nonneg_int(raw, "tts_pad", where=w),
    )


def _read_system_prompt(duplex: Mapping[str, Any], base: str) -> DuplexSystemPromptContract:
    raw = read_fact(duplex, "system_prompt", where=base, kind=dict)
    w = f"{base}.system_prompt"
    return DuplexSystemPromptContract(
        before=read_fact(raw, "before", where=w, kind=str),
        text=read_fact(raw, "text", where=w, kind=str),
        before_voice=read_fact(raw, "before_voice", where=w, kind=str),
        after_voice=read_fact(raw, "after_voice", where=w, kind=str),
        after=read_fact(raw, "after", where=w, kind=str),
    )


def _read_hearing(duplex: Mapping[str, Any], base: str) -> DuplexHearingContract:
    raw = read_fact(duplex, "hearing", where=base, kind=dict)
    w = f"{base}.hearing"
    return DuplexHearingContract(
        unit_ms=read_count(raw, "unit_ms", w),
        first_unit_ms=read_count(raw, "first_unit_ms", w),
        extra_frames=_read_nonneg_int(raw, "extra_frames", where=w),
        log_floor=float(read_fact(raw, "log_floor", where=w, kind=float)),
        log_floor_below_seconds=_read_pos_float(raw, "log_floor_below_seconds", where=w),
        dynamic_range=_read_nonneg_float(raw, "dynamic_range", where=w),
        slide_at_seconds=_read_pos_float(raw, "slide_at_seconds", where=w),
        slide_seconds=_read_pos_float(raw, "slide_seconds", where=w),
        max_positions=read_count(raw, "max_positions", w),
    )


def _read_drawing(duplex: Mapping[str, Any], base: str) -> DuplexDrawingContract:
    raw = read_fact(duplex, "drawing", where=base, kind=dict)
    w = f"{base}.drawing"
    top_p = float(read_fact(raw, "top_p", where=w, kind=float))
    if not (0.0 <= top_p <= 1.0):
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {w} 'top_p' = {top_p}; the contract requires 0.0 <= top_p <= 1.0."
        )
    listen_top_k = read_fact(raw, "listen_top_k", where=w, kind=int, nullable=True)
    if listen_top_k is not None and listen_top_k <= 0:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {w} 'listen_top_k' = {listen_top_k}; must be > 0 or null."
        )
    return DuplexDrawingContract(
        mode=read_fact(raw, "mode", where=w, kind=str, allowed=DRAWING_MODES),
        temperature=_read_pos_float(raw, "temperature", where=w),
        top_k=_read_nonneg_int(raw, "top_k", where=w),
        top_p=top_p,
        repetition_penalty=_read_pos_float(raw, "repetition_penalty", where=w),
        repetition_window=_read_nonneg_int(raw, "repetition_window", where=w),
        listen_scale=_read_pos_float(raw, "listen_scale", where=w),
        listen_top_k=listen_top_k,
        scaled_token_id=_read_nonneg_int(raw, "scaled_token_id", where=w),
        force_listen_count=_read_nonneg_int(raw, "force_listen_count", where=w),
        max_tokens_per_unit=read_count(raw, "max_tokens_per_unit", w),
        end_of_unit=read_fact(raw, "end_of_unit", where=w, kind=str, allowed=END_OF_UNIT_MODES),
    )


def _read_voice(duplex: Mapping[str, Any], base: str) -> DuplexVoiceContract:
    raw = read_fact(duplex, "voice", where=base, kind=dict)
    w = f"{base}.voice"
    return DuplexVoiceContract(
        temperature=_read_pos_float(raw, "temperature", where=w),
        repetition_penalty=_read_pos_float(raw, "repetition_penalty", where=w),
        repetition_window=_read_nonneg_int(raw, "repetition_window", where=w),
        max_new_tokens=read_count(raw, "max_new_tokens", w),
        min_new_tokens=_read_nonneg_int(raw, "min_new_tokens", where=w),
        chunk_tokens=read_count(raw, "chunk_tokens", w),
        flush_min_tokens=read_count(raw, "flush_min_tokens", w),
        silence_prefix=_read_int_list(raw, "silence_prefix", where=w, non_empty=True),
        pcm16=read_fact(raw, "pcm16", where=w, kind=bool),
        min_seconds=_read_nonneg_float(raw, "min_seconds", where=w),
    )


def _read_vocoder_cache(duplex: Mapping[str, Any], base: str) -> DuplexVocoderCacheContract:
    raw = read_fact(duplex, "vocoder_cache", where=base, kind=dict)
    w = f"{base}.vocoder_cache"
    return DuplexVocoderCacheContract(
        mel_frames=read_count(raw, "mel_frames", w),
        samples_per_frame=read_count(raw, "samples_per_frame", w),
        attention_tail_frames=_read_nonneg_int(raw, "attention_tail_frames", where=w),
        crossfade=read_fact(raw, "crossfade", where=w, kind=str, allowed=CROSSFADE_MODES),
        noise_frames=read_count(raw, "noise_frames", w),
    )


def _read_window(duplex: Mapping[str, Any], base: str) -> DuplexWindowContract:
    raw = read_fact(duplex, "window", where=base, kind=dict)
    w = f"{base}.window"
    return DuplexWindowContract(
        mode=read_fact(raw, "mode", where=w, kind=str, allowed=WINDOW_MODES),
        high_tokens=read_count(raw, "high_tokens", w),
        low_tokens=_read_nonneg_int(raw, "low_tokens", where=w),
        max_units=read_count(raw, "max_units", w),
        previous_max_tokens=_read_nonneg_int(raw, "previous_max_tokens", where=w),
        previous_marker=read_fact(raw, "previous_marker", where=w, kind=str),
    )


def _read_half_duplex(duplex: Mapping[str, Any], base: str) -> HalfDuplexContract:
    raw = read_fact(duplex, "half_duplex", where=base, kind=dict)
    w = f"{base}.half_duplex"
    raw_w = read_fact(raw, "window", where=w, kind=dict)
    w_w = f"{w}.window"
    return HalfDuplexContract(
        text_chunk_tokens=read_count(raw, "text_chunk_tokens", w),
        audio_chunk_tokens=read_count(raw, "audio_chunk_tokens", w),
        extra_frames=_read_nonneg_int(raw, "extra_frames", where=w),
        max_tokens=read_count(raw, "max_tokens", w),
        length_penalty=_read_pos_float(raw, "length_penalty", where=w),
        repetition_penalty=_read_pos_float(raw, "repetition_penalty", where=w),
        repetition_window=_read_nonneg_int(raw, "repetition_window", where=w),
        window=HalfDuplexWindowContract(
            high_tokens=read_count(raw_w, "high_tokens", w_w),
            low_tokens=_read_nonneg_int(raw_w, "low_tokens", where=w_w),
        ),
        forbidden_token_ids=_read_int_list(raw, "forbidden_token_ids", where=w),
    )


def read_duplex_contract(
    topology: Mapping[str, Any],
    *,
    where: str = "topology.json",
) -> DuplexContract:
    """Strictly read and validate `topology.json :: flow.duplex` and
    `topology.json :: flow.speech.vocoder.sample_rate` (Contract 2.6.1).
    """
    flow = read_fact(topology, "flow", where=where, kind=dict)
    duplex = read_fact(flow, "duplex", where=f"{where} flow", kind=dict)
    speech = read_fact(flow, "speech", where=f"{where} flow", kind=dict)
    vocoder = read_fact(speech, "vocoder", where=f"{where} flow.speech", kind=dict)
    output_sample_rate = read_count(vocoder, "sample_rate", f"{where} flow.speech.vocoder")
    mel_bins = read_count(vocoder, "mel_bins", f"{where} flow.speech.vocoder")
    base = f"{where} flow.duplex"
    return DuplexContract(
        components=_read_components(duplex, base),
        tokens=_read_tokens(duplex, base),
        forbidden_token_ids=_read_int_list(duplex, "forbidden_token_ids", where=base),
        system_prompt=_read_system_prompt(duplex, base),
        hearing=_read_hearing(duplex, base),
        drawing=_read_drawing(duplex, base),
        voice=_read_voice(duplex, base),
        vocoder_cache=_read_vocoder_cache(duplex, base),
        n_timesteps=read_count(duplex, "n_timesteps", base),
        window=_read_window(duplex, base),
        half_duplex=_read_half_duplex(duplex, base),
        output_sample_rate=output_sample_rate,
        mel_bins=mel_bins,
    )


# ---------------------------------------------------------------------------
# Request override resolution (Red Line 9: request overrides D keys; model
# facts stay fixed from the container contract)
# ---------------------------------------------------------------------------

_FULL_DUPLEX_IMMUTABLE_KEYS = frozenset({
    "components",
    "tokens",
    "forbidden_token_ids",
    "scaled_token_id",
    "vocoder_cache",
    "output_sample_rate",
    "mel_bins",
    "silence_prefix",
    "pcm16",
    "min_seconds",
    "previous_marker",
    "max_positions",
    "log_floor",
    "log_floor_below_seconds",
    "dynamic_range",
    "slide_at_seconds",
    "slide_seconds",
})

_HALF_DUPLEX_IMMUTABLE_KEYS = frozenset({
    "text_chunk_tokens",
    "extra_frames",
    "repetition_window",
    "forbidden_token_ids",
    "components",
    "tokens",
    "output_sample_rate",
    "mel_bins",
})


def _pick(
    overrides: Mapping[str, Any],
    names: Tuple[str, ...],
    default: Any,
) -> Any:
    for name in names:
        if name in overrides and overrides[name] is not None:
            return overrides[name]
    return default


def _normalize_max_slice_nums(value: Any) -> Union[int, Tuple[int, ...]]:
    if isinstance(value, bool):
        raise ValueError(f"max_slice_nums must be int or list[int], got bool ({value!r}).")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"max_slice_nums must be >= 1, got {value}.")
        return value
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            raise ValueError("max_slice_nums list must be non-empty.")
        out = []
        for idx, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                raise ValueError(f"max_slice_nums[{idx}] must be int >= 1, got {item!r}.")
            out.append(item)
        return tuple(out)
    raise ValueError(f"max_slice_nums must be int or list[int], got {type(value).__name__}.")


@dataclass(frozen=True)
class FullDuplexRunOptions:
    """Resolved full-duplex session options (container D defaults overlaid by request)."""

    system_prompt_text: str
    heard_voice_audio: Optional[Any]
    vocoder_voice_audio: Optional[Any]
    generate_audio: bool
    end_of_unit: str
    force_listen_count: int
    decode_mode: str
    temperature: float
    top_k: int
    top_p: float
    listen_scale: float
    listen_top_k: Optional[int]
    repetition_penalty: float
    repetition_window: int
    max_tokens_per_unit: int
    tts_temperature: float
    tts_repetition_penalty: float
    n_timesteps: int
    window_mode: str
    window_high_tokens: int
    window_low_tokens: int
    window_max_units: int
    window_previous_max_tokens: int
    unit_ms: int
    first_unit_ms: int
    extra_frames: int
    max_slice_nums: Union[int, Tuple[int, ...]]
    stack_frames: int
    unit_text: Optional[str]


def _resolve_fd_drawing(contract: DuplexContract, ov: Mapping[str, Any]) -> dict:
    d = contract.drawing
    decode_mode = str(_pick(ov, ("decode_mode", "mode"), d.mode))
    if decode_mode not in DRAWING_MODES:
        raise ValueError(f"decode_mode {decode_mode!r} must be one of {DRAWING_MODES}.")
    temperature = float(_pick(ov, ("temperature",), d.temperature))
    top_k = int(_pick(ov, ("top_k",), d.top_k))
    top_p = float(_pick(ov, ("top_p",), d.top_p))
    listen_scale = float(_pick(ov, ("listen_scale", "listen_prob_scale"), d.listen_scale))
    listen_top_k = ov["listen_top_k"] if "listen_top_k" in ov else d.listen_top_k
    if listen_top_k is not None:
        listen_top_k = int(listen_top_k)
        if listen_top_k <= 0:
            raise ValueError(f"listen_top_k must be > 0 or None, got {listen_top_k}.")
    rep_pen = float(_pick(ov, ("text_repetition_penalty", "repetition_penalty"), d.repetition_penalty))
    rep_win = int(_pick(ov, ("text_repetition_window", "text_repetition_window_size", "repetition_window"), d.repetition_window))
    max_toks = int(_pick(ov, ("max_new_speak_tokens_per_chunk", "max_tokens_per_unit"), d.max_tokens_per_unit))
    force_listen = int(_pick(ov, ("force_listen_count",), d.force_listen_count))
    if temperature <= 0.0 or top_k < 0 or not (0.0 <= top_p <= 1.0) or listen_scale <= 0.0:
        raise ValueError("Invalid sampling parameter in full-duplex request options.")
    if rep_pen <= 0.0 or rep_win < 0 or max_toks <= 0 or force_listen < 0:
        raise ValueError("Invalid repetition/unit limit in full-duplex request options.")
    end_of_unit = str(_pick(ov, ("end_of_unit", "ls_mode"), d.end_of_unit))
    if end_of_unit not in END_OF_UNIT_MODES:
        raise ValueError(f"end_of_unit {end_of_unit!r} must be one of {END_OF_UNIT_MODES}.")
    return {
        "end_of_unit": end_of_unit,
        "force_listen_count": force_listen,
        "decode_mode": decode_mode,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "listen_scale": listen_scale,
        "listen_top_k": listen_top_k,
        "repetition_penalty": rep_pen,
        "repetition_window": rep_win,
        "max_tokens_per_unit": max_toks,
    }


def _resolve_fd_window(contract: DuplexContract, ov: Mapping[str, Any]) -> dict:
    raw_win = ov.get("window")
    if isinstance(raw_win, Mapping):
        win_ov: Mapping[str, Any] = raw_win
    elif isinstance(raw_win, str):
        win_ov = {"mode": raw_win}
    elif raw_win is None:
        win_ov = {}
    else:
        raise ValueError(f"window override must be a mapping or mode string, got {type(raw_win).__name__}.")
    w = contract.window
    mode = str(_pick(ov, ("duplex_window", "window_mode"), _pick(win_ov, ("mode",), w.mode)))
    if mode not in WINDOW_MODES:
        raise ValueError(f"duplex window mode {mode!r} must be one of {WINDOW_MODES}.")
    hi = int(_pick(ov, ("window_high_tokens",), _pick(win_ov, ("high_tokens",), w.high_tokens)))
    lo = int(_pick(ov, ("window_low_tokens",), _pick(win_ov, ("low_tokens",), w.low_tokens)))
    mu = int(_pick(ov, ("window_max_units",), _pick(win_ov, ("max_units",), w.max_units)))
    pm = int(_pick(ov, ("window_previous_max_tokens", "context_previous_max_tokens"), _pick(win_ov, ("previous_max_tokens",), w.previous_max_tokens)))
    if hi <= 0 or lo < 0 or mu <= 0 or pm < 0:
        raise ValueError("Window thresholds must be positive counts (low_tokens / previous_max_tokens >= 0).")
    return {
        "window_mode": mode,
        "window_high_tokens": hi,
        "window_low_tokens": lo,
        "window_max_units": mu,
        "window_previous_max_tokens": pm,
    }


_FULL_DUPLEX_ALLOWED_KEYS = frozenset({
    "system_prompt", "system_prompt_text", "prefix_system_prompt",
    "heard_voice_audio", "ref_audio_path", "system_voice_audio",
    "vocoder_voice_audio", "prompt_wav_path", "reference_audio",
    "generate_audio", "ls_mode", "end_of_unit", "force_listen_count",
    "decode_mode", "mode", "temperature", "top_k", "top_p",
    "listen_prob_scale", "listen_scale", "listen_top_k",
    "text_repetition_penalty", "repetition_penalty",
    "text_repetition_window", "text_repetition_window_size", "repetition_window",
    "max_new_speak_tokens_per_chunk", "max_tokens_per_unit",
    "tts_temperature", "tts_repetition_penalty", "n_timesteps",
    "window", "duplex_window", "window_mode", "window_high_tokens", "window_low_tokens",
    "window_max_units", "window_previous_max_tokens", "context_previous_max_tokens",
    "unit_ms", "first_unit_ms", "extra_frames", "max_slice_nums", "stack_frames",
    "unit_text", "text",
})

_HALF_DUPLEX_ALLOWED_KEYS = frozenset({
    "audio_chunk_tokens", "max_tokens", "max_new_tokens", "length_penalty",
    "repetition_penalty", "window", "window_high_tokens", "window_low_tokens",
    "window_enabled", "is_last_chunk", "generate_audio", "do_sample",
    "temperature", "top_k", "top_p",
    "enable_thinking", "use_tts_template", "omni_mode", "teacher_forcing",
    "enable_speculative_snapshot", "restore_speculative_snapshot", "reset_token2wav_cache",
})


def resolve_full_duplex_options(
    contract: DuplexContract,
    overrides: Optional[Mapping[str, Any]] = None,
) -> FullDuplexRunOptions:
    """Overlay user request overrides onto `contract` D defaults (Red Line 9)."""
    ov = dict(overrides or {})
    for forbidden_key in _FULL_DUPLEX_IMMUTABLE_KEYS:
        if forbidden_key in ov:
            raise ValueError(
                f"Cannot override model fact '{forbidden_key}' from request options (Red Line 9 / 23)."
            )
    unknown = sorted(k for k in ov if k not in _FULL_DUPLEX_ALLOWED_KEYS)
    if unknown:
        logger.info("Ignoring unread full-duplex request option(s): %s", ", ".join(unknown))
    raw_sp = ov.get("system_prompt")
    sp_ov = raw_sp if isinstance(raw_sp, Mapping) else {}
    sp_text = raw_sp if isinstance(raw_sp, str) else _pick(
        ov, ("system_prompt_text", "prefix_system_prompt"), _pick(sp_ov, ("text",), contract.system_prompt.text)
    )
    if not isinstance(sp_text, str):
        raise ValueError(f"system_prompt text must be str, got {type(sp_text).__name__}.")
    tts_temp = float(_pick(ov, ("tts_temperature",), contract.voice.temperature))
    tts_rep = float(_pick(ov, ("tts_repetition_penalty",), contract.voice.repetition_penalty))
    n_steps = int(_pick(ov, ("n_timesteps",), contract.n_timesteps))
    unit_ms = int(_pick(ov, ("unit_ms",), contract.hearing.unit_ms))
    first_unit_ms = int(_pick(ov, ("first_unit_ms",), contract.hearing.first_unit_ms))
    extra_frames = int(_pick(ov, ("extra_frames",), contract.hearing.extra_frames))
    stack_frames = int(_pick(ov, ("stack_frames",), 1))
    if tts_temp <= 0.0 or tts_rep <= 0.0 or n_steps <= 0 or unit_ms <= 0 or first_unit_ms <= 0 or extra_frames < 0 or stack_frames < 1:
        raise ValueError("Invalid voice/hearing/frame parameter in full-duplex request options.")
    unit_text_raw = _pick(ov, ("unit_text", "text"), None)
    return FullDuplexRunOptions(
        system_prompt_text=sp_text,
        heard_voice_audio=_pick(ov, ("heard_voice_audio", "ref_audio_path", "system_voice_audio"), _pick(sp_ov, ("heard_voice_audio", "voice"), None)),
        vocoder_voice_audio=_pick(ov, ("vocoder_voice_audio", "prompt_wav_path", "reference_audio"), None),
        generate_audio=bool(_pick(ov, ("generate_audio",), True)),
        tts_temperature=tts_temp,
        tts_repetition_penalty=tts_rep,
        n_timesteps=n_steps,
        unit_ms=unit_ms,
        first_unit_ms=first_unit_ms,
        extra_frames=extra_frames,
        max_slice_nums=_normalize_max_slice_nums(_pick(ov, ("max_slice_nums",), 1)),
        stack_frames=stack_frames,
        unit_text=str(unit_text_raw) if unit_text_raw is not None else None,
        **_resolve_fd_drawing(contract, ov),
        **_resolve_fd_window(contract, ov),
    )


@dataclass(frozen=True)
class HalfDuplexRunOptions:
    """Resolved half-duplex streaming options (container D defaults overlaid by request)."""

    audio_chunk_tokens: int
    max_tokens: int
    length_penalty: float
    repetition_penalty: float
    window_high_tokens: int
    window_low_tokens: int
    window_enabled: bool
    is_last_chunk: bool
    generate_audio: bool
    do_sample: bool
    temperature: Optional[float]
    top_k: Optional[int]
    top_p: Optional[float]
    enable_thinking: bool
    use_tts_template: bool
    omni_mode: bool
    teacher_forcing: Optional[str]
    enable_speculative_snapshot: bool
    restore_speculative_snapshot: bool
    reset_token2wav_cache: bool


def _resolve_hd_sampling(
    ov: Mapping[str, Any],
    generation: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[float], Optional[int], Optional[float]]:
    gen = generation if isinstance(generation, Mapping) else {}
    raw_temp = _pick(ov, ("temperature",), gen.get("temperature"))
    temperature = float(raw_temp) if raw_temp is not None else None
    if temperature is not None and temperature <= 0.0:
        raise ValueError(f"half-duplex temperature must be > 0, got {temperature}.")
    raw_topk = _pick(ov, ("top_k",), gen.get("top_k"))
    top_k = int(raw_topk) if raw_topk is not None else None
    if top_k is not None and top_k < 0:
        raise ValueError(f"half-duplex top_k must be >= 0, got {top_k}.")
    raw_topp = _pick(ov, ("top_p",), gen.get("top_p"))
    top_p = float(raw_topp) if raw_topp is not None else None
    if top_p is not None and not (0.0 <= top_p <= 1.0):
        raise ValueError(f"half-duplex top_p must be in [0.0, 1.0], got {top_p}.")
    return temperature, top_k, top_p


def resolve_half_duplex_options(
    contract: DuplexContract,
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    generation: Optional[Mapping[str, Any]] = None,
) -> HalfDuplexRunOptions:
    """Overlay user request overrides onto `contract.half_duplex` D defaults (Red Line 9)."""
    ov = dict(overrides or {})
    for forbidden_key in _HALF_DUPLEX_IMMUTABLE_KEYS:
        if forbidden_key in ov:
            raise ValueError(
                f"Cannot override half-duplex model fact {forbidden_key} from request options (Red Line 9 / 23)."
            )
    unknown = sorted(k for k in ov if k not in _HALF_DUPLEX_ALLOWED_KEYS)
    if unknown:
        logger.info("Ignoring unread half-duplex request option(s): %s", ", ".join(unknown))

    hd = contract.half_duplex
    raw_win = ov.get("window")
    win_ov = raw_win if isinstance(raw_win, Mapping) else {}
    if raw_win is not None and not isinstance(raw_win, Mapping):
        raise ValueError(f"half-duplex window override must be a mapping, got {type(raw_win).__name__}.")

    audio_chunk_tokens = int(_pick(ov, ("audio_chunk_tokens",), hd.audio_chunk_tokens))
    max_tokens = int(_pick(ov, ("max_tokens", "max_new_tokens"), hd.max_tokens))
    length_penalty = float(_pick(ov, ("length_penalty",), hd.length_penalty))
    repetition_penalty = float(_pick(ov, ("repetition_penalty",), hd.repetition_penalty))
    window_high_tokens = int(_pick(ov, ("window_high_tokens",), _pick(win_ov, ("high_tokens",), hd.window.high_tokens)))
    window_low_tokens = int(_pick(ov, ("window_low_tokens",), _pick(win_ov, ("low_tokens",), hd.window.low_tokens)))
    window_enabled = bool(_pick(ov, ("window_enabled",), _pick(win_ov, ("enabled",), True)))

    if audio_chunk_tokens <= 0 or max_tokens <= 0:
        raise ValueError("audio_chunk_tokens and max_tokens must be > 0.")
    if length_penalty <= 0.0 or repetition_penalty <= 0.0:
        raise ValueError("length_penalty and repetition_penalty must be > 0.")
    if window_high_tokens <= 0 or window_low_tokens < 0:
        raise ValueError("half-duplex window high_tokens must be > 0 and low_tokens >= 0.")

    temperature, top_k, top_p = _resolve_hd_sampling(ov, generation=generation)

    teacher_forcing_raw = _pick(ov, ("teacher_forcing",), None)
    teacher_forcing = str(teacher_forcing_raw) if teacher_forcing_raw is not None else None

    return HalfDuplexRunOptions(
        audio_chunk_tokens=audio_chunk_tokens,
        max_tokens=max_tokens,
        length_penalty=length_penalty,
        repetition_penalty=repetition_penalty,
        window_high_tokens=window_high_tokens,
        window_low_tokens=window_low_tokens,
        window_enabled=window_enabled,
        is_last_chunk=bool(_pick(ov, ("is_last_chunk",), False)),
        generate_audio=bool(_pick(ov, ("generate_audio",), True)),
        do_sample=bool(_pick(ov, ("do_sample",), True)),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        enable_thinking=bool(_pick(ov, ("enable_thinking",), False)),
        use_tts_template=bool(_pick(ov, ("use_tts_template",), True)),
        omni_mode=bool(_pick(ov, ("omni_mode",), False)),
        teacher_forcing=teacher_forcing,
        enable_speculative_snapshot=bool(_pick(ov, ("enable_speculative_snapshot",), False)),
        restore_speculative_snapshot=bool(_pick(ov, ("restore_speculative_snapshot",), False)),
        reset_token2wav_cache=bool(_pick(ov, ("reset_token2wav_cache",), False)),
    )
