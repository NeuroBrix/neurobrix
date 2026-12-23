"""How a Whisper-class model writes down a recording, for both branches - numpy and the standard library alone.

The creator's own program (openai/whisper@86098128 `transcribe.py`, `decoding.py`, `timing.py`), whole: windows
(or `clip_timestamps`), beam search (`beam_size`, `patience`, `length_penalty`) at T=0, `best_of` at T>0, temperature
retries, silence skip, cross-attention DTW word timestamps, hallucination silence filter, and segment advance."""
from __future__ import annotations

import itertools
import zlib
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple

import numpy as np

from neurobrix import decode_progress, decode_stop
from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.module.audio.stt_timing import (
    add_word_timestamps,
    find_alignment,
    get_end,
    is_segment_anomaly,
    log_softmax as _log_softmax,
    next_words_segment,
    word_timestamps_contract,
)

_NEG = -float("inf")
_WHERE = "runtime/defaults.json"


def _lookup_special_token_id(token_str: str, tokenizer) -> Optional[int]:
    if tokenizer is None:
        return None
    from neurobrix.core.module.tokenizer.contract import facts_of
    unk_id = facts_of(tokenizer, "stt control token").unk_token_id
    for method in ("token_to_id", "convert_tokens_to_ids"):
        fn = getattr(tokenizer, method, None)
        if callable(fn):
            tid = fn(token_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                return int(tid)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if isinstance(vocab, dict) and token_str in vocab:
            return int(vocab[token_str])
    return None


def _resolve_stt_control_token(name: str, table, tokenizer, *, kind: str) -> int:
    key = name.strip().lower()
    if isinstance(table, dict):
        for k, v in table.items():
            if str(k).strip().lower() == key and v is not None:
                return int(v)
    tid = _lookup_special_token_id(f"<|{key}|>", tokenizer)
    if tid is not None:
        return tid
    declared = sorted(str(k) for k in table.keys()) if isinstance(table, dict) else []
    hint = f" (declared {kind}s: {declared})" if declared else ""
    raise RuntimeError(f"ZERO FALLBACK: --{kind} {name!r} is not supported by this container{hint}.")


def _parse_optional_float(value: Any, name: str) -> Optional[float]:
    if value is None or value == "" or (isinstance(value, str) and value.strip().lower() == "none"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float or None, got {value!r}") from exc


def _parse_optional_int(value: Any, name: str) -> Optional[int]:
    if value is None or value == "" or (isinstance(value, str) and value.strip().lower() == "none"):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer or None, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer or None, got {value!r}") from exc


def _parse_clip_timestamps(value: Any) -> Tuple[float, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return tuple(float(p.strip()) for p in value.split(",") if p.strip())
    if isinstance(value, Sequence):
        return tuple(float(x) for x in value)
    raise ValueError(f"clip_timestamps must be a comma-separated string or list of floats, got {value!r}")


def _resolve_suppress_tokens(
    requested: Any, container_suppress: Sequence[int], defaults: Mapping[str, Any],
    start: Sequence[int], previous: int, no_speech: int,
) -> np.ndarray:
    if requested is None:
        return np.asarray(container_suppress, dtype=np.int64)
    if isinstance(requested, str):
        raw = [int(t.strip()) for t in requested.split(",") if t.strip()]
    elif isinstance(requested, Sequence):
        raw = [int(t) for t in requested]
    else:
        raise ValueError(f"suppress_tokens must be a comma-separated string or list of ints, got {requested!r}")
    chosen = ([t for t in raw if t >= 0] + [int(t) for t in container_suppress]) if -1 in raw else list(raw)
    chosen.extend([int(start[0]), int(previous), int(no_speech)])
    task_tokens = defaults.get("task_tokens")
    if isinstance(task_tokens, Mapping):
        chosen.extend(int(tid) for tid in task_tokens.values() if tid is not None)
    return np.asarray(sorted(set(chosen)), dtype=np.int64)


class Rules(NamedTuple):
    """What one transcription follows, read once from the container and the request."""
    start: Tuple[int, ...]
    languages: Optional[Dict[str, int]]
    eos: int
    no_timestamps: int
    suppress: np.ndarray
    begin_suppress: np.ndarray
    max_initial_timestamp: int
    max_tokens: int
    positions: int
    temperatures: Tuple[float, ...]
    repetition_penalty: float
    compression_ratio_threshold: Optional[float]
    logprob_threshold: Optional[float]
    no_speech_threshold: Optional[float]
    no_speech: int
    keeps_text: bool
    previous: int
    previous_max: int
    previous_max_temperature: float
    beam_size: Optional[int] = None
    best_of: Optional[int] = None
    patience: Optional[float] = None
    length_penalty: Optional[float] = None
    clip_timestamps: Tuple[float, ...] = ()
    hallucination_silence_threshold: Optional[float] = None
    carry_initial_prompt: bool = False
    word_timestamps: bool = False
    prepend_punctuations: Optional[str] = None
    append_punctuations: Optional[str] = None
    word_timestamps_cfg: Optional[Dict[str, Any]] = None
    language_name: Optional[str] = None

    timestamps = property(lambda self: self.no_timestamps + 1, doc="The first timestamp's id.")

    @property
    def cache_positions(self) -> int:
        return min(self.positions, prompt_positions(self.previous_max) + len(self.start) + self.max_tokens)


def prompt_positions(previous_max: int) -> int:
    return 1 + int(previous_max)


def prompt_margin(defaults: Mapping[str, Any]) -> int:
    block = defaults.get("transcription")
    if block is None:
        return 0
    return (prompt_positions(read_fact(block, "previous_text_max_tokens", where=f"{_WHERE} transcription", kind=int))
            + 1 + len(read_fact(defaults, "forced_decoder_ids", where=_WHERE, kind=list)))


def verify_decoding_options(
    *, temperatures: Sequence[float], beam_size: Optional[int], best_of: Optional[int],
    patience: Optional[float], length_penalty: Optional[float], single_temperature_explicit: bool = False,
) -> None:
    """Validate beam/sampling options matching openai/whisper@86098128 (`transcribe.py` L190-200 + `decoding.py` L572-585)."""
    has_zero = any(t == 0 for t in temperatures)
    has_pos = any(t > 0 for t in temperatures)
    if has_zero:
        if beam_size is not None and beam_size < 1:
            raise ValueError(f"Invalid beam size ({beam_size})")
        if patience is not None and beam_size is None:
            raise ValueError("patience requires beam_size to be given")
        if beam_size is not None and round(beam_size * (patience or 1.0)) <= 0:
            raise ValueError(f"Invalid beam size ({beam_size}) or patience ({patience})")
    if has_pos and best_of is not None and best_of < 1:
        raise ValueError(f"Invalid best_of ({best_of})")
    if length_penalty is not None and not (0.0 <= length_penalty <= 1.0):
        raise ValueError("length_penalty (alpha) should be a value between 0 and 1")


def _language_name_for_token(token_id: int, defaults: Mapping[str, Any]) -> Optional[str]:
    table = defaults.get("language_tokens")
    if isinstance(table, Mapping):
        for lang, tid in table.items():
            if tid is not None and int(tid) == int(token_id):
                return str(lang)
    return None


def _resolve_search_rules(
    defaults: Mapping[str, Any], asked: Mapping[str, Any], temperatures: Tuple[float, ...], temp_explicit: bool
) -> Tuple[Optional[int], Optional[int], Optional[float], Optional[float]]:
    if bool(asked.get("global.from_cli", False)):
        gen = read_fact(defaults, "generation", where=_WHERE, kind=dict)
        scfg = read_fact(gen, "search", where=f"{_WHERE} generation", kind=dict)
        ws = f"{_WHERE} generation.search"
        c_beam = read_fact(scfg, "beam_size", where=ws, kind=int, nullable=True) if any(t == 0 for t in temperatures) else None
        c_best = read_fact(scfg, "best_of", where=ws, kind=int, nullable=True) if any(t > 0 for t in temperatures) else None
        c_pat = read_fact(scfg, "patience", where=ws, kind=float, nullable=True) if c_beam is not None else None
        c_lp = read_fact(scfg, "length_penalty", where=ws, kind=float, nullable=True)
    else:
        c_beam = c_best = c_pat = c_lp = None
    beam_size = _parse_optional_int(asked["global.beam_size"] if "global.beam_size" in asked else c_beam, "beam_size")
    best_of = _parse_optional_int(asked["global.best_of"] if "global.best_of" in asked else c_best, "best_of")
    patience = _parse_optional_float(asked["global.patience"] if "global.patience" in asked else c_pat, "patience")
    length_penalty = _parse_optional_float(asked["global.length_penalty"] if "global.length_penalty" in asked else c_lp, "length_penalty")
    verify_decoding_options(
        temperatures=temperatures, beam_size=beam_size, best_of=best_of,
        patience=patience, length_penalty=length_penalty, single_temperature_explicit=temp_explicit,
    )
    return beam_size, best_of, patience, length_penalty


def _resolve_temperatures(asked: Mapping[str, Any], base_temp: float, retry_temps: Sequence[Any]) -> Tuple[float, ...]:
    temperature = asked.get("global.temperature")
    has_inc = "global.temperature_increment_on_fallback" in asked
    if temperature is None and not has_inc:
        return tuple(float(t) for t in (base_temp, *retry_temps))
    t0 = float(temperature) if temperature is not None else float(base_temp)
    if has_inc:
        inc = _parse_optional_float(asked["global.temperature_increment_on_fallback"], "temperature_increment_on_fallback")
    elif bool(asked.get("global.from_cli", False)) and retry_temps:
        step = round(float(retry_temps[0]) - float(base_temp), 6)
        inc = step if step > 0 else None
    else:
        inc = None
    if inc is None:
        return (t0,)
    if inc <= 0:
        raise ValueError(f"temperature_increment_on_fallback must be > 0, got {inc}")
    return tuple(round(float(x), 6) for x in np.arange(t0, 1.0 + 1e-6, inc)) or (t0,)


def rules_of(defaults: Mapping[str, Any], asked: Mapping[str, Any], tokenizer) -> Rules:
    """The rules the container declares, with the request overrides in `asked`."""
    from neurobrix.core.module.sampling_contract import sampling_value
    from neurobrix.core.module.tokenizer.contract import facts_of
    from neurobrix.core.runtime.decode_bound import decode_bound
    facts = facts_of(tokenizer, "encoder_decoder")
    block = read_fact(defaults, "transcription", where=_WHERE, kind=dict)
    fact = lambda key, kind: read_fact(defaults, key, where=_WHERE, kind=kind)
    said = lambda key, kind: read_fact(block, key, where=f"{_WHERE} transcription", kind=kind)

    no_timestamps = fact("no_timestamps_token_id", int)
    req_lang = asked.get("global.language")
    start, languages = start_tokens(defaults, no_timestamps, language=req_lang, task=asked.get("global.task"), tokenizer=tokenizer)
    lang_name = None if (languages is not None or len(start) < 2) else (
        str(req_lang).strip().lower() if req_lang and str(req_lang).strip().lower() != "auto"
        else _language_name_for_token(start[1], defaults)
    )
    temperature = asked.get("global.temperature")
    temperatures = _resolve_temperatures(asked, fact("temperature", float), said("retry_temperatures", list))
    beam_size, best_of, patience, length_penalty = _resolve_search_rules(defaults, asked, temperatures, temperature is not None)
    no_speech, previous = said("no_speech_token_id", int), said("previous_text_token_id", int)
    req_max = _parse_optional_int(asked.get("global.max_tokens"), "max_tokens")
    max_tokens = int(decode_bound(req_max if req_max is not None else fact("max_tokens", int)))
    hal_thresh = _parse_optional_float(asked.get("global.hallucination_silence_threshold"), "hallucination_silence_threshold")
    word_ts = bool(asked.get("global.word_timestamps", False))
    if hal_thresh is not None and not word_ts:
        raise ValueError("hallucination_silence_threshold requires word_timestamps=True")
    wt_cfg = word_timestamps_contract(defaults, expected_method="cross_attention_dtw") if word_ts else None
    pre_p = asked.get("global.prepend_punctuations") if asked.get("global.prepend_punctuations") is not None else (read_fact(wt_cfg, "prepend_punctuations", where=f"{_WHERE} generation.word_timestamps", kind=str) if wt_cfg else None)
    app_p = asked.get("global.append_punctuations") if asked.get("global.append_punctuations") is not None else (read_fact(wt_cfg, "append_punctuations", where=f"{_WHERE} generation.word_timestamps", kind=str) if wt_cfg else None)
    return Rules(
        start=start, languages=languages, eos=facts.require("eos_token_id"), no_timestamps=no_timestamps,
        suppress=_resolve_suppress_tokens(asked.get("global.suppress_tokens"), fact("suppress_tokens", list), defaults, start, previous, no_speech),
        begin_suppress=np.asarray(fact("begin_suppress_tokens", list), dtype=np.int64),
        max_initial_timestamp=fact("max_initial_timestamp_index", int), max_tokens=max_tokens,
        positions=facts.require("model_max_length"), temperatures=temperatures,
        repetition_penalty=float(sampling_value(asked, defaults, "repetition_penalty", "encoder_decoder")),
        compression_ratio_threshold=_parse_optional_float(asked["global.compression_ratio_threshold"], "compression_ratio_threshold") if "global.compression_ratio_threshold" in asked else said("compression_ratio_threshold", float),
        logprob_threshold=_parse_optional_float(asked["global.logprob_threshold"], "logprob_threshold") if "global.logprob_threshold" in asked else said("logprob_threshold", float),
        no_speech_threshold=_parse_optional_float(asked["global.no_speech_threshold"], "no_speech_threshold") if "global.no_speech_threshold" in asked else said("no_speech_threshold", float),
        no_speech=no_speech,
        keeps_text=bool(asked["global.condition_on_previous_text"]) if asked.get("global.condition_on_previous_text") is not None else said("condition_on_previous_text", bool),
        previous=previous, previous_max=said("previous_text_max_tokens", int),
        previous_max_temperature=said("previous_text_max_temperature", float),
        beam_size=beam_size, best_of=best_of, patience=patience, length_penalty=length_penalty,
        clip_timestamps=_parse_clip_timestamps(asked.get("global.clip_timestamps")),
        hallucination_silence_threshold=hal_thresh, carry_initial_prompt=bool(asked.get("global.carry_initial_prompt", False)),
        word_timestamps=word_ts, prepend_punctuations=pre_p, append_punctuations=app_p,
        word_timestamps_cfg=wt_cfg, language_name=lang_name,
    )


def start_tokens(defaults: Mapping[str, Any], no_timestamps: int, *, language: Optional[str], task: Optional[str],
                 tokenizer) -> Tuple[Tuple[int, ...], Optional[Dict[str, int]]]:
    placed = {int(pos): tid for pos, tid in read_fact(defaults, "forced_decoder_ids", where=_WHERE, kind=list, nullable=True) or ()
              if tid != no_timestamps}
    language, task = (str(v).strip().lower() if v else None for v in (language, task))
    if language is not None:
        placed[1] = None if language == "auto" else _resolve_stt_control_token(language, defaults.get("language_tokens"), tokenizer, kind="language")
    if task is not None:
        if task not in ("transcribe", "translate"):
            raise RuntimeError(f"ZERO FALLBACK: unsupported --task {task!r} (expected 'transcribe' or 'translate').")
        placed[2] = _resolve_stt_control_token(task, defaults.get("task_tokens"), tokenizer, kind="task")
    unknown = sorted(pos for pos, tid in placed.items() if tid is None and pos != 1)
    if unknown or sorted(placed) != list(range(1, len(placed) + 1)):
        raise RuntimeError(f"ZERO FALLBACK (red line 23): {_WHERE} 'forced_decoder_ids' gives invalid start tokens {sorted(placed.items())}.")
    languages = None
    if 1 in placed and placed[1] is None:
        languages = read_fact(defaults, "language_tokens", where=_WHERE, kind=dict)
        placed[1] = next(iter(languages.values()))
    start = read_fact(defaults, "decoder_start_token_id", where=_WHERE, kind=int)
    return (start, *(int(placed[pos]) for pos in sorted(placed))), languages


class Decoder(Protocol):
    def encode(self, mel: np.ndarray) -> int: ...
    def begin(self, n_beams: int = 1) -> None: ...
    def logits(self, ids: Sequence[int], at: Sequence[int], beam: int = 0) -> np.ndarray: ...
    def draw(self, row: np.ndarray, temperature: float) -> int: ...
    def rearrange_kv_cache(self, source_indices: Sequence[int]) -> None: ...
    def align(self, ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]: ...


class Attempt(NamedTuple):
    tokens: List[int]
    temperature: float
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float


def compression_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw))


def written(tokens: Sequence[int], rules: Rules, tokenizer) -> str:
    return tokenizer.decode([t for t in tokens if t < rules.timestamps], skip_special_tokens=True)


def rank_candidates(sequences: Sequence[Sequence[int]], sum_logprobs: Sequence[float], length_penalty: Optional[float]) -> int:
    scores = [
        float(lp) / (float(len(seq)) if length_penalty is None else ((5.0 + len(seq)) / 6.0) ** length_penalty)
        for seq, lp in zip(sequences, sum_logprobs)
    ]
    return int(np.argmax(scores))


def apply_logit_rules(row: np.ndarray, sampled: Sequence[int], rules: Rules) -> np.ndarray:
    if not sampled:
        row[rules.begin_suppress] = _NEG
    row[rules.suppress] = _NEG
    row[rules.no_timestamps] = _NEG
    first = rules.timestamps
    last_was_stamp = len(sampled) >= 1 and sampled[-1] >= first
    before_was_stamp = len(sampled) < 2 or sampled[-2] >= first
    if last_was_stamp:
        if before_was_stamp:
            row[first:] = _NEG
        else:
            row[:rules.eos] = _NEG
    stamps = [t for t in sampled if t >= first]
    if stamps:
        row[first:stamps[-1] + (0 if last_was_stamp and not before_was_stamp else 1)] = _NEG
    if not sampled:
        row[:first] = _NEG
        row[first + rules.max_initial_timestamp + 1:] = _NEG
    likely = _log_softmax(row)
    if np.logaddexp.reduce(likely[first:]) > likely[:first].max():
        row[:first] = _NEG
    return row


def _penalize(row: np.ndarray, ids: Sequence[int], penalty: float) -> None:
    if penalty != 1.0:
        seen = np.unique(np.asarray(ids, dtype=np.int64))
        row[seen] = np.where(row[seen] > 0, row[seen] / penalty, row[seen] * penalty)


def _call_rearrange(decoder: Decoder, source_indices: Sequence[int]) -> None:
    fn = getattr(decoder, "rearrange_kv_cache", None)
    if callable(fn):
        fn(list(source_indices))


def _beam_step_expand(
    step_rows: Sequence[np.ndarray], beam_seqs: Sequence[List[int]], sum_logprobs: Sequence[float],
    prompt_len: int, beam_size: int, rules: Rules,
) -> Tuple[List[List[int]], List[float], List[int], Dict[Tuple[int, ...], float]]:
    scores: Dict[Tuple[int, ...], float] = {}
    sources: Dict[Tuple[int, ...], int] = {}
    finished: Dict[Tuple[int, ...], float] = {}
    for b in range(beam_size):
        row, seq = step_rows[b], beam_seqs[b]
        _penalize(row, seq, rules.repetition_penalty)
        apply_logit_rules(row, seq[prompt_len:], rules)
        logprobs = _log_softmax(row)
        k = min(beam_size + 1, len(logprobs))
        top_idx = np.argpartition(logprobs, -k)[-k:]
        top_idx = top_idx[np.argsort(logprobs[top_idx])[::-1]]
        for tok in top_idx:
            tok_i = int(tok)
            cand = tuple(seq) + (tok_i,)
            new_s = sum_logprobs[b] + float(logprobs[tok_i])
            if cand not in scores or new_s > scores[cand]:
                scores[cand], sources[cand] = new_s, b
    next_seqs, next_lps, src_idx = [], [], []
    for cand in sorted(scores, key=scores.get, reverse=True):
        if cand[-1] == rules.eos:
            finished[cand] = scores[cand]
        else:
            next_seqs.append(list(cand))
            next_lps.append(scores[cand])
            src_idx.append(sources[cand])
            if len(next_seqs) == beam_size:
                break
    return next_seqs, next_lps, src_idx, finished


def _decode_beam(
    decoder: Decoder, rules: Rules, prompt: List[int], start_len: int,
    beam_size: int, patience: Optional[float], tokenizer,
) -> Attempt:
    max_candidates = round(beam_size * (patience or 1.0))
    decoder.begin(beam_size)
    prompt_len = len(prompt)
    rows0 = decoder.logits(prompt, [prompt_len - start_len, prompt_len - 1], beam=0)
    silence = float(np.exp(_log_softmax(rows0[0])[rules.no_speech]))
    if beam_size > 1:
        _call_rearrange(decoder, [0] * beam_size)
    beam_seqs = [list(prompt) for _ in range(beam_size)]
    sum_lps = [0.0 for _ in range(beam_size)]
    finished_all: Dict[Tuple[int, ...], float] = {}

    for step in range(rules.max_tokens):
        step_rows = ([np.array(rows0[-1], dtype=np.float32) for _ in range(beam_size)] if step == 0 else
                     [np.array(decoder.logits(beam_seqs[b], [len(beam_seqs[b]) - 1], beam=b)[-1], dtype=np.float32) for b in range(beam_size)])
        next_seqs, next_lps, src_idx, finished = _beam_step_expand(step_rows, beam_seqs, sum_lps, prompt_len, beam_size, rules)
        if next_seqs:
            beam_seqs, sum_lps = next_seqs, next_lps
            _call_rearrange(decoder, src_idx)
        for seq_t in sorted(finished, key=finished.get, reverse=True):
            if len(finished_all) < max_candidates:
                finished_all[seq_t] = finished[seq_t]
        decode_progress.record(step, step + 1, beam_seqs[0][-1] if beam_seqs else rules.eos, len(finished_all) >= max_candidates)
        if len(finished_all) >= max_candidates or not next_seqs or len(beam_seqs[0]) > rules.positions or decode_stop.requested(step + 1):
            break

    if len(finished_all) < beam_size:
        for b in np.argsort(sum_lps)[::-1]:
            seq_t = tuple(beam_seqs[int(b)]) + (rules.eos,)
            finished_all.setdefault(seq_t, sum_lps[int(b)])
            if len(finished_all) >= beam_size:
                break
    cand_tokens = [[t for t in seq[prompt_len:] if t != rules.eos] for seq in finished_all.keys()]
    cand_lps = list(finished_all.values())
    winner = rank_candidates(cand_tokens, cand_lps, rules.length_penalty)
    tokens = cand_tokens[winner]
    return Attempt(tokens, 0.0, cand_lps[winner] / (len(tokens) + 1), silence, compression_ratio(written(tokens, rules, tokenizer).strip()))


def _decode_best_of(decoder: Decoder, rules: Rules, prompt: List[int], start_len: int, temperature: float, best_of: int, tokenizer) -> Attempt:
    cand_tokens, cand_lps, silence = [], [], 0.0
    for idx in range(best_of):
        toks, total_lp, sil = _decode_single_trajectory(decoder, rules, prompt, start_len, temperature)
        if idx == 0:
            silence = sil
        cand_tokens.append(toks)
        cand_lps.append(total_lp)
        if decode_stop.honoured_at() is not None:
            break
    winner = rank_candidates(cand_tokens, cand_lps, rules.length_penalty)
    tokens = cand_tokens[winner]
    return Attempt(tokens, temperature, cand_lps[winner] / (len(tokens) + 1), silence, compression_ratio(written(tokens, rules, tokenizer).strip()))


def _decode_single_trajectory(decoder: Decoder, rules: Rules, prompt: List[int], start_len: int, temperature: float) -> Tuple[List[int], float, float]:
    ids, total, silence = list(prompt), 0.0, 0.0
    decoder.begin(1)
    for step in range(rules.max_tokens):
        at = [len(ids) - 1] if step else [len(prompt) - start_len, len(prompt) - 1]
        rows = decoder.logits(ids, at, beam=0)
        if not step:
            silence = float(np.exp(_log_softmax(rows[0])[rules.no_speech]))
        row = np.array(rows[-1], dtype=np.float32)
        _penalize(row, ids, rules.repetition_penalty)
        apply_logit_rules(row, ids[len(prompt):], rules)
        token = int(row.argmax()) if temperature == 0 else int(decoder.draw(row, temperature))
        total += float(_log_softmax(row)[token])
        ids.append(token)
        decode_progress.record(step, step + 1, token, token == rules.eos)
        if token == rules.eos or len(ids) > rules.positions or decode_stop.requested(step + 1):
            break
    return [t for t in ids[len(prompt):] if t != rules.eos], total, silence


def decode_once(decoder: Decoder, rules: Rules, start: Sequence[int], before: Sequence[int], temperature: float, tokenizer) -> Attempt:
    prompt = [*((rules.previous, *before[-rules.previous_max:]) if before else ()), *start]
    if temperature == 0.0 and rules.beam_size is not None and (rules.beam_size > 1 or rules.patience is not None):
        return _decode_beam(decoder, rules, prompt, len(start), rules.beam_size, rules.patience, tokenizer)
    if temperature > 0.0 and rules.best_of is not None and rules.best_of > 1:
        return _decode_best_of(decoder, rules, prompt, len(start), temperature, rules.best_of, tokenizer)
    tokens, total, silence = _decode_single_trajectory(decoder, rules, prompt, len(start), temperature)
    return Attempt(tokens, temperature, total / (len(tokens) + 1), silence, compression_ratio(written(tokens, rules, tokenizer).strip()))


def missed(attempt: Attempt, rules: Rules) -> bool:
    unlikely = rules.logprob_threshold is not None and attempt.avg_logprob < rules.logprob_threshold
    if unlikely and rules.no_speech_threshold is not None and attempt.no_speech_prob > rules.no_speech_threshold:
        return False
    return unlikely or (rules.compression_ratio_threshold is not None and attempt.compression_ratio > rules.compression_ratio_threshold)


def nobody_speaks(attempt: Attempt, rules: Rules) -> bool:
    if rules.no_speech_threshold is None or attempt.no_speech_prob <= rules.no_speech_threshold:
        return False
    return not (rules.logprob_threshold is not None and attempt.avg_logprob > rules.logprob_threshold)


def segments_of(tokens: Sequence[int], first_stamp: int) -> Tuple[List[Tuple[int, ...]], Optional[int]]:
    stamp = [t >= first_stamp for t in tokens]
    ends = [i for i in range(1, len(tokens)) if stamp[i - 1] and stamp[i]]
    if not ends:
        return [tuple(tokens)], None
    alone_at_the_end = stamp[-2:] == [False, True]
    cuts = [0, *ends, *([len(tokens)] if alone_at_the_end else [])]
    return ([tuple(tokens[a:b]) for a, b in zip(cuts, cuts[1:])],
            None if alone_at_the_end else tokens[ends[-1] - 1] - first_stamp)


def _says_something(segment: Sequence[int], paired: bool, rules: Rules, tokenizer) -> bool:
    """Whether a segment has a length and a text. `paired`: its first and last tokens are its stamps."""
    if paired and segment[0] == segment[-1]:
        return False
    return bool(tokenizer.decode([t for t in segment if t < rules.eos], skip_special_tokens=True).strip())


def language_of(decoder: Decoder, rules: Rules) -> int:
    decoder.begin(1)
    row = decoder.logits([rules.start[0]], [0], beam=0)[0]
    return max(rules.languages.values(), key=lambda token: row[token])


def _sound_timing(sound: Mapping[str, Any]) -> Tuple[float, float]:
    hop, sr = sound.get("hop_length"), sound.get("sample_rate")
    if hop is None or sr is None:
        raise ContractRefusal("ZERO FALLBACK: sound dict must declare `hop_length` and `sample_rate` from audio_front_end.")
    return float(hop) / float(sr), float(sr) / float(hop)


def _slice_window_segments(
    attempt: Attempt, rules: Rules, tokenizer, previous_seek: int,
    time_offset: float, segment_duration: float, time_precision: float, stride: int, size: int,
) -> Tuple[List[Dict[str, Any]], int, bool]:
    raw_tokens = attempt.tokens
    slices, advance = segments_of(raw_tokens, rules.timestamps)
    single_end = [t >= rules.timestamps for t in attempt.tokens[-2:]] == [False, True]
    paired = len(slices) > 1 or advance is not None
    segs: List[Dict[str, Any]] = []
    for sliced in slices:
        if paired:
            seg_start = time_offset + (sliced[0] - rules.timestamps) * time_precision
            seg_end = time_offset + (sliced[-1] - rules.timestamps) * time_precision
        else:
            ts_list = [t for t in sliced if t >= rules.timestamps]
            dur = (ts_list[-1] - rules.timestamps) * time_precision if (ts_list and ts_list[-1] != rules.timestamps) else segment_duration
            seg_start, seg_end = time_offset, time_offset + dur
        segs.append({
            "seek": previous_seek, "start": seg_start, "end": seg_end,
            "text": tokenizer.decode([t for t in sliced if t < rules.eos], skip_special_tokens=True),
            "tokens": list(sliced), "temperature": attempt.temperature, "avg_logprob": attempt.avg_logprob,
            "compression_ratio": attempt.compression_ratio, "no_speech_prob": attempt.no_speech_prob,
        })
    next_seek = previous_seek + (size if advance is None else advance * stride)
    return segs, next_seek, single_end


def _apply_word_alignment(
    decoder: Decoder, rules: Rules, tokenizer, current_segments: List[Dict[str, Any]],
    start: Tuple[int, ...], detected_language: Optional[str], size: int,
    sec_per_mel: float, time_offset: float, last_speech_ts: float,
) -> float:
    wt_cfg = rules.word_timestamps_cfg
    where_wt = f"{_WHERE} generation.word_timestamps"
    subsampling = read_fact(wt_cfg, "subsampling_factor", where=where_wt, kind=int)
    medfilt_w = read_fact(wt_cfg, "median_filter_width", where=where_wt, kind=int)
    unspaced = read_fact(wt_cfg, "unspaced_languages", where=where_wt, kind=list)
    heads = read_fact(wt_cfg, "alignment_heads", where=where_wt, kind=list)
    text_tokens_all = list(itertools.chain.from_iterable([t for t in seg["tokens"] if t < rules.eos] for seg in current_segments))
    alignment = []
    if text_tokens_all:
        align_logits, align_scores = decoder.align([*start, rules.no_timestamps, *text_tokens_all, rules.eos])
        if align_scores.shape[0] != len(heads):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): alignment_scores has {align_scores.shape[0]} heads, expected {len(heads)} (alignment_heads).")
        alignment = find_alignment(
            align_scores, align_logits, text_tokens_all, tokenizer,
            sot_len=len(start), eot=rules.eos, num_frames=size, subsampling_factor=subsampling,
            seconds_per_frame=float(subsampling * sec_per_mel), median_filter_width=medfilt_w,
            language=detected_language, unspaced_languages=unspaced,
        )
    return add_word_timestamps(
        current_segments, alignment, eot=rules.eos, time_offset=time_offset,
        prepend_punctuations=rules.prepend_punctuations or "",
        append_punctuations=rules.append_punctuations or "", last_speech_timestamp=last_speech_ts,
    )


def _filter_hallucinations(
    current_segments: List[Dict[str, Any]], threshold: float, single_end: bool,
    previous_seek: int, seek: int, size: int, time_offset: float, window_end: float,
    segment_duration: float, content: int, content_duration: float, frames_per_sec: float, last_speech_ts: float,
) -> Tuple[int, bool]:
    if not single_end:
        lwe = get_end(current_segments)
        if lwe is not None and lwe > time_offset:
            seek = round(lwe * frames_per_sec) if (window_end - lwe > threshold) else (previous_seek + size)
    first_seg = next_words_segment(current_segments)
    if first_seg is not None and is_segment_anomaly(first_seg) and (first_seg["start"] - time_offset > threshold):
        return previous_seek + round((first_seg["start"] - time_offset) * frames_per_sec), True
    hal_last_end = last_speech_ts
    for si, seg in enumerate(current_segments):
        if not seg.get("words"):
            continue
        if is_segment_anomaly(seg):
            nxt = next_words_segment(current_segments[si + 1:])
            nxt_start = nxt["words"][0]["start"] if nxt is not None else time_offset + segment_duration
            s_bef = seg["start"] - hal_last_end > threshold or seg["start"] < threshold or seg["start"] - time_offset < 2.0
            s_aft = nxt_start - seg["end"] > threshold or is_segment_anomaly(nxt) or window_end - seg["end"] < 2.0
            if s_bef and s_aft:
                seek = content if (content_duration - seg["end"] < threshold) else round(max(time_offset + 1.0, seg["start"]) * frames_per_sec)
                current_segments[si:] = []
                break
        hal_last_end = seg["end"]
    return seek, False


def _transcribe_window(
    decoder: Decoder, sound: Mapping[str, Any], rules: Rules, tokenizer,
    start: Tuple[int, ...], detected_language: Optional[str],
    seek: int, clip_end: int, content: int, content_duration: float,
    sec_per_mel: float, frames_per_sec: float,
    heard: Optional[np.ndarray], frames: int, before: Sequence[int],
    last_speech_ts: float, log: Callable[[str], None],
) -> Tuple[Optional[np.ndarray], int, int, Optional[List[Dict[str, Any]]], float, float]:
    from neurobrix.core.module.audio.mel_dsp import whisper_window
    mel, win_size = whisper_window(sound, seek)
    size = min(win_size, clip_end - seek)
    if size < win_size:
        raw_mel = sound["mel"][:, seek:seek + size]
        mel = np.pad(raw_mel, ((0, 0), (0, int(sound["frames"]) - raw_mel.shape[1]))) if raw_mel.shape[1] < int(sound["frames"]) else raw_mel
    if heard is None or not np.array_equal(mel, heard):
        heard, frames = mel, decoder.encode(mel)
    stride = _frames_a_stamp(sound["frames"], frames)
    for temp in rules.temperatures:
        attempt = decode_once(decoder, rules, start, before, temp, tokenizer)
        if decode_stop.honoured_at() is not None or not missed(attempt, rules):
            break
    log(f"window at frame {seek}: {len(attempt.tokens)} tokens at temperature {attempt.temperature}")
    if nobody_speaks(attempt, rules):
        return heard, frames, seek + size, None, attempt.temperature, last_speech_ts
    prev_seek, t_off = seek, float(seek * sec_per_mel)
    segs, next_seek, single_end = _slice_window_segments(
        attempt, rules, tokenizer, prev_seek, t_off, float(size * sec_per_mel), float(stride * sec_per_mel), stride, size
    )
    if rules.word_timestamps and segs:
        _apply_word_alignment(decoder, rules, tokenizer, segs, start, detected_language, size, sec_per_mel, t_off, last_speech_ts)
        if not single_end:
            lwe = get_end(segs)
            if lwe is not None and lwe > t_off:
                next_seek = round(lwe * frames_per_sec)
        if rules.hallucination_silence_threshold is not None:
            next_seek, skip_win = _filter_hallucinations(
                segs, rules.hallucination_silence_threshold, single_end, prev_seek, next_seek, size,
                t_off, float((prev_seek + int(sound["frames"])) * sec_per_mel), float(size * sec_per_mel),
                content, content_duration, frames_per_sec, last_speech_ts,
            )
            if skip_win:
                return heard, frames, next_seek, None, attempt.temperature, last_speech_ts
        last_speech_ts = get_end(segs) or last_speech_ts
    return heard, frames, next_seek, segs, attempt.temperature, last_speech_ts


def transcribe_detailed(
    decoder: Decoder, sound: Mapping[str, Any], rules: Rules, tokenizer,
    *, prompt: Optional[str] = None, log: Callable[[str], None] = lambda line: None,
) -> Dict[str, Any]:
    """Full structured transcription matching openai/whisper@86098128 `transcribe.py`."""
    start, heard, frames, detected_language = rules.start, None, 0, rules.language_name
    if rules.languages is not None:
        heard = sound["mel"][:, :sound["frames"]]
        frames = decoder.encode(heard)
        lang_tok = language_of(decoder, rules)
        start = (start[0], lang_tok, *start[2:])
        detected_language = next((str(n) for n, tid in rules.languages.items() if int(tid) == int(lang_tok)), detected_language)
    sec_per_mel, frames_per_sec = _sound_timing(sound)
    content, content_duration = int(sound["content"]), float(int(sound["content"]) * sec_per_mel)
    seek_pts = [round(ts * frames_per_sec) for ts in rules.clip_timestamps] or [0]
    if len(seek_pts) % 2 == 1:
        seek_pts.append(content)
    init_prompt = list(tokenizer.encode(" " + prompt.strip(), add_special_tokens=False)) if prompt else []
    rem_len = rules.previous_max - len(init_prompt)
    tokens, given, kept_from, all_segments, last_speech_ts = list(init_prompt), len(init_prompt), 0, [], 0.0

    for clip_start, clip_end in zip(seek_pts[::2], seek_pts[1::2]):
        seek = clip_start
        while seek < clip_end and decode_stop.honoured_at() is None:
            before = (init_prompt + tokens[max(len(init_prompt), kept_from):][-rem_len:]) if (rules.carry_initial_prompt and init_prompt) else tokens[kept_from:]
            heard, frames, seek, segs, temp, last_speech_ts = _transcribe_window(
                decoder, sound, rules, tokenizer, start, detected_language, seek, clip_end,
                content, content_duration, sec_per_mel, frames_per_sec, heard, frames, before, last_speech_ts, log,
            )
            if segs is None:
                continue
            for seg in segs:
                if seg["start"] == seg["end"] or not _says_something(seg["tokens"], False, rules, tokenizer):
                    seg = {**seg, "text": "", "tokens": [], "words": []}
                all_segments.append({"id": len(all_segments), **seg})
                tokens.extend(seg["tokens"])
            if not rules.keeps_text or temp > rules.previous_max_temperature:
                kept_from = len(tokens)
    out_tokens = tokens[given:]
    return {"tokens": out_tokens, "text": written(out_tokens, rules, tokenizer), "language": detected_language,
            "duration": content_duration, "segments": all_segments, "words": [w for s in all_segments for w in s.get("words", ())]}


def transcribe(decoder: Decoder, sound: Mapping[str, Any], rules: Rules, tokenizer, *, prompt: Optional[str] = None,
               log: Callable[[str], None] = lambda line: None) -> Tuple[List[int], str]:
    res = transcribe_detailed(decoder, sound, rules, tokenizer, prompt=prompt, log=log)
    return res["tokens"], res["text"]


def _frames_a_stamp(mel_frames: int, encoder_frames: int) -> int:
    if encoder_frames <= 0 or mel_frames % encoder_frames:
        raise RuntimeError(f"ZERO FALLBACK: a window of {mel_frames} mel frames is no whole multiple of {encoder_frames}.")
    return mel_frames // encoder_frames
