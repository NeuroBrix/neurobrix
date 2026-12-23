"""How a Whisper-class model writes down a recording, for both branches - numpy and the standard library alone.

The creator's own program (openai/whisper@86098128 `transcribe.py`, `decoding.py`, `timing.py`), whole: the recording
is read in windows of one length (or clipped by `clip_timestamps`), each decoded WITH timestamps after the text already
written (with optional `carry_initial_prompt`), decoded with beam search (`beam_size`, `patience`, `length_penalty`) at
temperature 0 or `best_of` candidates at temperature > 0, decoded again at the next temperature when it came out
repetitive or unlikely, skipped when nobody speaks, optionally aligned per word via cross-attention DTW and filtered
for silence hallucinations (`hallucination_silence_threshold`), and the next window starts at the end of the last
complete segment. The flow of each branch gives the tensor operations (`Decoder`); every rule is here, once.

Every number is the container's (contract 2.7.3 to 2.7.5 + Amendment 50): the `transcription` block, the start and
suppressed tokens, the languages, and `generation.word_timestamps`. Defaults for `beam_size` / `best_of` come from the
container when declared, otherwise `None` (greedy, matching openai/whisper's Python `transcribe()` API; the user may
pass `--beam-size` / `--best-of` to override, e.g. 5 like the creator's CLI)."""
from __future__ import annotations

import itertools
import zlib
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from neurobrix import decode_progress, decode_stop
from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.module.audio.stt_timing import (
    add_word_timestamps,
    find_alignment,
    get_end,
    is_segment_anomaly,
    next_words_segment,
    word_timestamps_contract,
)

_NEG = -float("inf")
_WHERE = "runtime/defaults.json"


def _lookup_special_token_id(token_str: str, tokenizer) -> Optional[int]:
    """Look up a special token like `<|fr|>` in an embedded tokenizer."""
    if tokenizer is None:
        return None
    from neurobrix.core.module.tokenizer.contract import facts_of
    unk_id = facts_of(tokenizer, "stt control token").unk_token_id
    for method in ("token_to_id", "convert_tokens_to_ids"):
        fn = getattr(tokenizer, method, None)
        if not callable(fn):
            continue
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
    """Resolve a language or task special token ID from container metadata or embedded tokenizer."""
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
    raise RuntimeError(
        f"ZERO FALLBACK: --{kind} {name!r} is not supported by this container "
        f"(no <|{key}|> token in tokenizer or {kind}_tokens in runtime/defaults.json){hint}."
    )


def _parse_optional_float(value: Any, name: str) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.strip().lower() == "none":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float or None, got {value!r}") from exc


def _parse_optional_int(value: Any, name: str) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.strip().lower() == "none":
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
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return tuple(float(p) for p in parts)
    if isinstance(value, Sequence):
        return tuple(float(x) for x in value)
    raise ValueError(f"clip_timestamps must be a comma-separated string or list of floats, got {value!r}")


def _resolve_suppress_tokens(
    requested: Any,
    container_suppress: Sequence[int],
    defaults: Mapping[str, Any],
    start: Sequence[int],
    previous: int,
    no_speech: int,
) -> np.ndarray:
    """Resolve `suppress_tokens` matching openai/whisper@86098128 `decoding.py` L615-642.

    `None` or `"-1"` uses the container's declared `suppress_tokens`. An explicit list or comma-separated string
    replaces the non-speech subset while still suppressing the control tokens (`sot`, `transcribe`, `translate`,
    `sot_prev`, `no_speech`); `"-1"` inside a list merges the container's declared set with the extra IDs."""
    if requested is None:
        return np.asarray(container_suppress, dtype=np.int64)
    if isinstance(requested, str):
        raw = [int(t.strip()) for t in requested.split(",") if t.strip()]
    elif isinstance(requested, Sequence):
        raw = [int(t) for t in requested]
    else:
        raise ValueError(f"suppress_tokens must be a comma-separated string or list of ints, got {requested!r}")

    if -1 in raw:
        chosen = [t for t in raw if t >= 0]
        chosen.extend(int(t) for t in container_suppress)
    else:
        chosen = list(raw)

    control: List[int] = [int(start[0]), int(previous), int(no_speech)]
    task_tokens = defaults.get("task_tokens")
    if isinstance(task_tokens, Mapping):
        for tid in task_tokens.values():
            if tid is not None:
                control.append(int(tid))
    chosen.extend(control)
    return np.asarray(sorted(set(chosen)), dtype=np.int64)


class Rules(NamedTuple):
    """What one transcription follows, read once from the container and the request."""
    start: Tuple[int, ...]                    # the start token, then the language's and the task's
    languages: Optional[Dict[str, int]]       # the tokens the language is chosen among, None once it is known
    eos: int
    no_timestamps: int
    suppress: np.ndarray
    begin_suppress: np.ndarray
    max_initial_timestamp: int
    max_tokens: int                           # sampled in one window
    positions: int                            # the decoder's context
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
    # B12/B13/B14 extensions (with defaults so existing callers remain valid)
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
        """The positions one window may hold: the text before it, its start, what it samples."""
        return min(self.positions, prompt_positions(self.previous_max) + len(self.start) + self.max_tokens)


def prompt_positions(previous_max: int) -> int:
    """The positions the text of the windows before takes at most, its own marker included."""
    return 1 + int(previous_max)


def prompt_margin(defaults: Mapping[str, Any]) -> int:
    """The positions a window's prompt takes before what it samples: what a plan adds to the declared `max_tokens` for a
    model that carries its text from window to window; 0 for every other."""
    block = defaults.get("transcription")
    if block is None:
        return 0
    return (prompt_positions(read_fact(block, "previous_text_max_tokens", where=f"{_WHERE} transcription", kind=int))
            + 1 + len(read_fact(defaults, "forced_decoder_ids", where=_WHERE, kind=list)))


def verify_decoding_options(
    *,
    temperatures: Sequence[float],
    beam_size: Optional[int],
    best_of: Optional[int],
    patience: Optional[float],
    length_penalty: Optional[float],
    single_temperature_explicit: bool = False,
) -> None:
    """Validate beam/sampling options with the exact refusals of openai/whisper@86098128 (`decoding.py` L572-585)."""
    if beam_size is not None and beam_size < 1:
        raise ValueError(f"Invalid beam size ({beam_size})")
    if best_of is not None and best_of < 1:
        raise ValueError(f"Invalid best_of ({best_of})")
    if patience is not None and beam_size is None:
        raise ValueError("patience requires beam_size to be given")
    if beam_size is not None and round(beam_size * (patience or 1.0)) <= 0:
        raise ValueError(f"Invalid beam size ({beam_size}) or patience ({patience})")
    if length_penalty is not None and not (0.0 <= length_penalty <= 1.0):
        raise ValueError("length_penalty (alpha) should be a value between 0 and 1")
    if single_temperature_explicit and len(temperatures) == 1:
        t = temperatures[0]
        if t == 0 and best_of is not None:
            raise ValueError("best_of with greedy sampling (T=0) is not compatible")
        if beam_size is not None and best_of is not None:
            raise ValueError("beam_size and best_of can't be given together")
    elif all(t == 0 for t in temperatures) and best_of is not None:
        raise ValueError("best_of with greedy sampling (T=0) is not compatible")


def _language_name_for_token(token_id: int, defaults: Mapping[str, Any]) -> Optional[str]:
    table = defaults.get("language_tokens")
    if isinstance(table, Mapping):
        for lang, tid in table.items():
            if tid is not None and int(tid) == int(token_id):
                return str(lang)
    return None


def rules_of(defaults: Mapping[str, Any], asked: Mapping[str, Any], tokenizer) -> Rules:
    """The rules the container declares, with the request overrides in `asked` (the resolved `global.*` inputs)."""
    from neurobrix.core.module.sampling_contract import sampling_value
    from neurobrix.core.module.tokenizer.contract import facts_of
    from neurobrix.core.runtime.decode_bound import decode_bound
    facts = facts_of(tokenizer, "encoder_decoder")
    block = read_fact(defaults, "transcription", where=_WHERE, kind=dict)

    def fact(key, kind):
        return read_fact(defaults, key, where=_WHERE, kind=kind)

    def said(key, kind):
        return read_fact(block, key, where=f"{_WHERE} transcription", kind=kind)

    no_timestamps = fact("no_timestamps_token_id", int)
    req_lang = asked.get("global.language")
    start, languages = start_tokens(defaults, no_timestamps, language=req_lang,
                                    task=asked.get("global.task"), tokenizer=tokenizer)
    language_name = None
    if languages is None and len(start) >= 2:
        language_name = (str(req_lang).strip().lower() if req_lang and str(req_lang).strip().lower() != "auto"
                         else _language_name_for_token(start[1], defaults))

    temperature = asked.get("global.temperature")
    temperatures = ((fact("temperature", float), *said("retry_temperatures", list)) if temperature is None
                    else (float(temperature),))

    # Required container thresholds, overridable by request
    cr_default = said("compression_ratio_threshold", float)
    lp_default = said("logprob_threshold", float)
    ns_default = said("no_speech_threshold", float)
    keeps_default = said("condition_on_previous_text", bool)
    no_speech = said("no_speech_token_id", int)
    previous = said("previous_text_token_id", int)
    previous_max = said("previous_text_max_tokens", int)
    previous_max_temp = said("previous_text_max_temperature", float)

    cr_thresh = _parse_optional_float(asked["global.compression_ratio_threshold"], "compression_ratio_threshold") if "global.compression_ratio_threshold" in asked else cr_default
    lp_thresh = _parse_optional_float(asked["global.logprob_threshold"], "logprob_threshold") if "global.logprob_threshold" in asked else lp_default
    ns_thresh = _parse_optional_float(asked["global.no_speech_threshold"], "no_speech_threshold") if "global.no_speech_threshold" in asked else ns_default
    keeps_text = bool(asked["global.condition_on_previous_text"]) if asked.get("global.condition_on_previous_text") is not None else keeps_default

    # Max tokens: request override or container default, bounded by decode_bound
    default_max_tokens = fact("max_tokens", int)
    req_max_tokens = _parse_optional_int(asked.get("global.max_tokens"), "max_tokens")
    max_tokens = int(decode_bound(req_max_tokens if req_max_tokens is not None else default_max_tokens))

    # Beam search / best_of / patience / length_penalty (Amendment 50 + RL23):
    # CLI (`from_cli=True`) reads container `generation.search`; Python/HTTP without explicit options stays greedy (None).
    from_cli = bool(asked.get("global.from_cli", False))
    search_cfg: Optional[Mapping[str, Any]] = None
    if from_cli:
        gen = read_fact(defaults, "generation", where=_WHERE, kind=dict)
        search_cfg = read_fact(gen, "search", where=f"{_WHERE} generation", kind=dict)
        where_s = f"{_WHERE} generation.search"
        cfg_beam = read_fact(search_cfg, "beam_size", where=where_s, kind=int, nullable=True)
        cfg_best = read_fact(search_cfg, "best_of", where=where_s, kind=int, nullable=True)
        cfg_pat = read_fact(search_cfg, "patience", where=where_s, kind=float, nullable=True)
        cfg_lp = read_fact(search_cfg, "length_penalty", where=where_s, kind=float, nullable=True)
        cli_beam_default = cfg_beam if any(t == 0 for t in temperatures) else None
        cli_best_default = cfg_best if any(t > 0 for t in temperatures) else None
        cli_pat_default = cfg_pat if cli_beam_default is not None else None
        cli_lp_default = cfg_lp
    else:
        cli_beam_default = cli_best_default = cli_pat_default = cli_lp_default = None

    beam_size = _parse_optional_int(
        asked["global.beam_size"] if "global.beam_size" in asked else cli_beam_default,
        "beam_size",
    )
    best_of = _parse_optional_int(
        asked["global.best_of"] if "global.best_of" in asked else cli_best_default,
        "best_of",
    )
    patience = _parse_optional_float(
        asked["global.patience"] if "global.patience" in asked else cli_pat_default,
        "patience",
    )
    length_penalty = _parse_optional_float(
        asked["global.length_penalty"] if "global.length_penalty" in asked else cli_lp_default,
        "length_penalty",
    )
    verify_decoding_options(
        temperatures=temperatures,
        beam_size=beam_size,
        best_of=best_of,
        patience=patience,
        length_penalty=length_penalty,
        single_temperature_explicit=(temperature is not None),
    )

    clip_timestamps = _parse_clip_timestamps(asked.get("global.clip_timestamps"))
    hallucination_silence_threshold = _parse_optional_float(
        asked.get("global.hallucination_silence_threshold"), "hallucination_silence_threshold"
    )
    carry_initial_prompt = bool(asked.get("global.carry_initial_prompt", False))
    word_timestamps = bool(asked.get("global.word_timestamps", False))
    if hallucination_silence_threshold is not None and not word_timestamps:
        raise ValueError("hallucination_silence_threshold requires word_timestamps=True")

    wt_cfg: Optional[Dict[str, Any]] = None
    prepend_punct = asked.get("global.prepend_punctuations")
    append_punct = asked.get("global.append_punctuations")
    if word_timestamps:
        wt_cfg = word_timestamps_contract(defaults, expected_method="cross_attention_dtw")
        if prepend_punct is None:
            prepend_punct = read_fact(wt_cfg, "prepend_punctuations", where=f"{_WHERE} generation.word_timestamps", kind=str)
        if append_punct is None:
            append_punct = read_fact(wt_cfg, "append_punctuations", where=f"{_WHERE} generation.word_timestamps", kind=str)

    container_suppress = fact("suppress_tokens", list)
    suppress = _resolve_suppress_tokens(
        asked.get("global.suppress_tokens"),
        container_suppress,
        defaults,
        start,
        previous,
        no_speech,
    )

    return Rules(
        start=start, languages=languages, eos=facts.require("eos_token_id"), no_timestamps=no_timestamps,
        suppress=suppress,
        begin_suppress=np.asarray(fact("begin_suppress_tokens", list), dtype=np.int64),
        max_initial_timestamp=fact("max_initial_timestamp_index", int), max_tokens=max_tokens,
        positions=facts.require("model_max_length"), temperatures=tuple(float(t) for t in temperatures),
        repetition_penalty=float(sampling_value(asked, defaults, "repetition_penalty", "encoder_decoder")),
        compression_ratio_threshold=cr_thresh,
        logprob_threshold=lp_thresh, no_speech_threshold=ns_thresh,
        no_speech=no_speech, keeps_text=keeps_text,
        previous=previous, previous_max=previous_max,
        previous_max_temperature=previous_max_temp,
        beam_size=beam_size, best_of=best_of, patience=patience, length_penalty=length_penalty,
        clip_timestamps=clip_timestamps,
        hallucination_silence_threshold=hallucination_silence_threshold,
        carry_initial_prompt=carry_initial_prompt,
        word_timestamps=word_timestamps,
        prepend_punctuations=prepend_punct,
        append_punctuations=append_punct,
        word_timestamps_cfg=wt_cfg,
        language_name=language_name,
    )


def start_tokens(defaults: Mapping[str, Any], no_timestamps: int, *, language: Optional[str], task: Optional[str],
                 tokenizer) -> Tuple[Tuple[int, ...], Optional[Dict[str, int]]]:
    """(the tokens a window's text starts after, the languages to choose among). The container's `forced_decoder_ids`
    place them, `<|notimestamps|>` left out: every window is decoded with timestamps. An unnamed language (null, or
    `auto` in the request) is chosen among `language_tokens`: its place holds a language's id until then."""
    placed = {int(pos): tid for pos, tid in read_fact(defaults, "forced_decoder_ids", where=_WHERE, kind=list, nullable=True) or ()
              if tid != no_timestamps}
    language, task = (str(v).strip().lower() if v else None for v in (language, task))
    if language is not None:
        placed[1] = None if language == "auto" else _resolve_stt_control_token(
            language, defaults.get("language_tokens"), tokenizer, kind="language")
    if task is not None:
        if task not in ("transcribe", "translate"):
            raise RuntimeError(f"ZERO FALLBACK: unsupported --task {task!r} (expected 'transcribe' or 'translate').")
        placed[2] = _resolve_stt_control_token(task, defaults.get("task_tokens"), tokenizer, kind="task")
    unknown = sorted(pos for pos, tid in placed.items() if tid is None and pos != 1)
    if unknown or sorted(placed) != list(range(1, len(placed) + 1)):
        raise RuntimeError(f"ZERO FALLBACK (red line 23): {_WHERE} 'forced_decoder_ids' gives the start tokens "
                           f"{sorted(placed.items())}: one is needed at each place, the language's alone may be null.")
    languages = None
    if 1 in placed and placed[1] is None:
        languages = read_fact(defaults, "language_tokens", where=_WHERE, kind=dict)
        placed[1] = next(iter(languages.values()))
    start = read_fact(defaults, "decoder_start_token_id", where=_WHERE, kind=int)
    return (start, *(int(placed[pos]) for pos in sorted(placed))), languages


class Decoder(Protocol):
    """The tensor operations a branch gives, one window at a time."""

    def encode(self, mel: np.ndarray) -> int:
        """Run the encoder on one window's mel [n_mels, frames]; returns how many frames it gave."""

    def begin(self, n_beams: int = 1) -> None:
        """Start a sequence (or `n_beams` parallel beam sequences) of the decoder."""

    def logits(self, ids: Sequence[int], at: Sequence[int], beam: int = 0) -> np.ndarray:
        """The float32 rows of logits at the positions `at` of sequence `ids` on beam slot `beam`."""

    def draw(self, row: np.ndarray, temperature: float) -> int:
        """One token of `softmax(row / temperature)`."""

    def rearrange_kv_cache(self, source_indices: Sequence[int]) -> None:
        """Reorder/clone per-beam KV caches according to `source_indices` (optional for greedy-only decoders)."""

    def align(self, ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Uncached reread of `ids` returning `(logits[T, V], alignment_scores[H, T, S])` for word timestamps."""


class Attempt(NamedTuple):
    """One window decoded once: its tokens, the start and the end marker left out."""
    tokens: List[int]
    temperature: float
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float


def _log_softmax(row: np.ndarray) -> np.ndarray:
    wide = row.astype(np.float64)
    wide -= wide.max()
    return wide - np.log(np.exp(wide).sum())


def compression_ratio(text: str) -> float:
    """How repetitive a text is: its bytes over those zlib writes it in."""
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw))


def written(tokens: Sequence[int], rules: Rules, tokenizer) -> str:
    """The text of `tokens`, their timestamps left out."""
    return tokenizer.decode([t for t in tokens if t < rules.timestamps], skip_special_tokens=True)


def rank_candidates(
    sequences: Sequence[Sequence[int]],
    sum_logprobs: Sequence[float],
    length_penalty: Optional[float],
) -> int:
    """Index of the highest-scoring sequence (openai/whisper@86098128 `MaximumLikelihoodRanker` L190-214)."""
    scores: List[float] = []
    for seq, logprob in zip(sequences, sum_logprobs):
        length = len(seq)
        if length_penalty is None:
            penalty = float(length)
        else:
            penalty = ((5.0 + length) / 6.0) ** length_penalty
        scores.append(float(logprob) / penalty)
    return int(np.argmax(scores))


def apply_logit_rules(row: np.ndarray, sampled: Sequence[int], rules: Rules) -> np.ndarray:
    """The creator's logit filters, in place on one float row, after the tokens `sampled` in this window: the suppressed
    tokens; then stamps in pairs that never decrease, the first one bounded, and a stamp whenever the stamps together
    are likelier than the best text token."""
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


def _decode_beam(
    decoder: Decoder,
    rules: Rules,
    prompt: List[int],
    start_len: int,
    beam_size: int,
    patience: Optional[float],
    tokenizer,
) -> Attempt:
    """Beam search decoding at T=0 matching openai/whisper@86098128 `BeamSearchDecoder` (decoding.py L301-405)."""
    max_candidates = round(beam_size * (patience or 1.0))
    decoder.begin(beam_size)

    # Step 0: prefill once on beam 0, then duplicate beam 0's KV cache to all beam slots
    prompt_len = len(prompt)
    at0 = [prompt_len - start_len, prompt_len - 1]
    rows0 = decoder.logits(prompt, at0, beam=0)
    silence = float(np.exp(_log_softmax(rows0[0])[rules.no_speech]))
    if beam_size > 1:
        _call_rearrange(decoder, [0] * beam_size)

    beam_seqs: List[List[int]] = [list(prompt) for _ in range(beam_size)]
    sum_logprobs: List[float] = [0.0 for _ in range(beam_size)]
    finished_sequences: Dict[Tuple[int, ...], float] = {}

    for step in range(rules.max_tokens):
        if step == 0:
            step_rows = [np.array(rows0[-1], dtype=np.float32) for _ in range(beam_size)]
        else:
            step_rows = []
            for b in range(beam_size):
                seq = beam_seqs[b]
                r = decoder.logits(seq, [len(seq) - 1], beam=b)
                step_rows.append(np.array(r[-1], dtype=np.float32))

        scores: Dict[Tuple[int, ...], float] = {}
        sources: Dict[Tuple[int, ...], int] = {}
        finished: Dict[Tuple[int, ...], float] = {}

        for b in range(beam_size):
            row = step_rows[b]
            seq = beam_seqs[b]
            _penalize(row, seq, rules.repetition_penalty)
            apply_logit_rules(row, seq[prompt_len:], rules)
            logprobs = _log_softmax(row)
            k = min(beam_size + 1, len(logprobs))
            top_idx = np.argpartition(logprobs, -k)[-k:]
            top_idx = top_idx[np.argsort(logprobs[top_idx])[::-1]]
            for tok in top_idx:
                tok_i = int(tok)
                lp = float(logprobs[tok_i])
                candidate = tuple(seq) + (tok_i,)
                new_score = sum_logprobs[b] + lp
                if candidate not in scores or new_score > scores[candidate]:
                    scores[candidate] = new_score
                    sources[candidate] = b

        next_seqs: List[List[int]] = []
        next_logprobs: List[float] = []
        source_indices: List[int] = []
        for candidate in sorted(scores, key=scores.get, reverse=True):
            if candidate[-1] == rules.eos:
                finished[candidate] = scores[candidate]
            else:
                next_seqs.append(list(candidate))
                next_logprobs.append(scores[candidate])
                source_indices.append(sources[candidate])
                if len(next_seqs) == beam_size:
                    break

        if next_seqs:
            beam_seqs = next_seqs
            sum_logprobs = next_logprobs
            _call_rearrange(decoder, source_indices)

        for seq_t in sorted(finished, key=finished.get, reverse=True):
            if len(finished_sequences) >= max_candidates:
                break
            finished_sequences[seq_t] = finished[seq_t]

        best_tok = beam_seqs[0][-1] if beam_seqs else rules.eos
        decode_progress.record(step, step + 1, best_tok, len(finished_sequences) >= max_candidates)
        if (
            len(finished_sequences) >= max_candidates
            or not next_seqs
            or len(beam_seqs[0]) > rules.positions
            or decode_stop.requested(step + 1)
        ):
            break

    # Finalize: if fewer than beam_size finished, pad with best unfinished beams + EOT
    if len(finished_sequences) < beam_size:
        for b in np.argsort(sum_logprobs)[::-1]:
            b_i = int(b)
            seq_t = tuple(beam_seqs[b_i]) + (rules.eos,)
            if seq_t not in finished_sequences:
                finished_sequences[seq_t] = sum_logprobs[b_i]
            if len(finished_sequences) >= beam_size:
                break

    cand_tokens = [[t for t in seq[prompt_len:] if t != rules.eos] for seq in finished_sequences.keys()]
    # Whisper MaximumLikelihoodRanker uses length including the trailing EOT token (len(seq) - prompt_len)
    cand_with_eot = [list(seq[prompt_len:]) for seq in finished_sequences.keys()]
    cand_logprobs = list(finished_sequences.values())
    winner = rank_candidates(cand_with_eot, cand_logprobs, rules.length_penalty)
    tokens = cand_tokens[winner]
    avg_lp = cand_logprobs[winner] / (len(tokens) + 1)
    return Attempt(tokens, 0.0, avg_lp, silence, compression_ratio(written(tokens, rules, tokenizer).strip()))


def _decode_best_of(
    decoder: Decoder,
    rules: Rules,
    prompt: List[int],
    start_len: int,
    temperature: float,
    best_of: int,
    tokenizer,
) -> Attempt:
    """Sample `best_of` independent trajectories at T > 0 and pick the best via MaximumLikelihoodRanker."""
    cand_with_eot: List[List[int]] = []
    cand_tokens: List[List[int]] = []
    cand_logprobs: List[float] = []
    silence = 0.0
    for idx in range(best_of):
        attempt_tokens, total_lp, sil = _decode_single_trajectory(decoder, rules, prompt, start_len, temperature)
        if idx == 0:
            silence = sil
        cand_tokens.append(attempt_tokens)
        cand_with_eot.append(attempt_tokens + [rules.eos])
        cand_logprobs.append(total_lp)
        if decode_stop.honoured_at() is not None:
            break
    winner = rank_candidates(cand_with_eot, cand_logprobs, rules.length_penalty)
    tokens = cand_tokens[winner]
    avg_lp = cand_logprobs[winner] / (len(tokens) + 1)
    return Attempt(tokens, temperature, avg_lp, silence, compression_ratio(written(tokens, rules, tokenizer).strip()))


def _decode_single_trajectory(
    decoder: Decoder,
    rules: Rules,
    prompt: List[int],
    start_len: int,
    temperature: float,
) -> Tuple[List[int], float, float]:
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
    tokens = [t for t in ids[len(prompt):] if t != rules.eos]
    return tokens, total, silence


def decode_once(decoder: Decoder, rules: Rules, start: Sequence[int], before: Sequence[int], temperature: float,
                tokenizer) -> Attempt:
    """One window decoded at one temperature, after the text `before` it (`[previous, its last tokens, start]`)."""
    prompt = [*((rules.previous, *before[-rules.previous_max:]) if before else ()), *start]
    if temperature == 0.0 and rules.beam_size is not None and rules.beam_size > 1:
        return _decode_beam(decoder, rules, prompt, len(start), rules.beam_size, rules.patience, tokenizer)
    if temperature > 0.0 and rules.best_of is not None and rules.best_of > 1:
        return _decode_best_of(decoder, rules, prompt, len(start), temperature, rules.best_of, tokenizer)
    tokens, total, silence = _decode_single_trajectory(decoder, rules, prompt, len(start), temperature)
    return Attempt(tokens, temperature, total / (len(tokens) + 1), silence,
                   compression_ratio(written(tokens, rules, tokenizer).strip()))


def missed(attempt: Attempt, rules: Rules) -> bool:
    """Whether a window came out repetitive or unlikely, and is no silence."""
    unlikely = rules.logprob_threshold is not None and attempt.avg_logprob < rules.logprob_threshold
    if unlikely and rules.no_speech_threshold is not None and attempt.no_speech_prob > rules.no_speech_threshold:
        return False
    too_repetitive = (
        rules.compression_ratio_threshold is not None
        and attempt.compression_ratio > rules.compression_ratio_threshold
    )
    return unlikely or too_repetitive


def nobody_speaks(attempt: Attempt, rules: Rules) -> bool:
    """Whether a window is passed over: silent, and its text no likelier than the threshold."""
    if rules.no_speech_threshold is None:
        return False
    if attempt.no_speech_prob <= rules.no_speech_threshold:
        return False
    if rules.logprob_threshold is not None and attempt.avg_logprob > rules.logprob_threshold:
        return False
    return True


def segments_of(tokens: Sequence[int], first_stamp: int) -> Tuple[List[Tuple[int, ...]], Optional[int]]:
    """(the window's segments, where the next window starts, in stamps; None: past this window). Two stamps in a row
    close a segment and open the next: what follows the last pair is unfinished and is decoded again from there, unless
    the window ends on one stamp, after which nobody speaks. Without a pair the window is one segment."""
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
    """The language's token the encoded window is likeliest in, among the languages the model declares."""
    decoder.begin(1)
    row = decoder.logits([rules.start[0]], [0], beam=0)[0]
    return max(rules.languages.values(), key=lambda token: row[token])


def _sound_timing(sound: Mapping[str, Any]) -> Tuple[float, float]:
    """Return `(seconds_per_mel_frame, frames_per_second)` from `sound`."""
    hop = sound.get("hop_length")
    sr = sound.get("sample_rate")
    if hop is None or sr is None:
        raise ContractRefusal("ZERO FALLBACK: sound dict must declare `hop_length` and `sample_rate` from audio_front_end.")
    sec_per_mel = float(hop) / float(sr)
    return sec_per_mel, float(sr) / float(hop)


def transcribe_detailed(
    decoder: Decoder,
    sound: Mapping[str, Any],
    rules: Rules,
    tokenizer,
    *,
    prompt: Optional[str] = None,
    log: Callable[[str], None] = lambda line: None,
) -> Dict[str, Any]:
    """Full structured transcription matching openai/whisper@86098128 `transcribe.py`:
    returns `{"tokens", "text", "language", "duration", "segments", "words"}`."""
    from neurobrix.core.module.audio.mel_dsp import whisper_window
    start, heard, frames = rules.start, None, 0
    detected_language = rules.language_name
    if rules.languages is not None:
        heard = sound["mel"][:, :sound["frames"]]
        frames = decoder.encode(heard)
        lang_tok = language_of(decoder, rules)
        start = (start[0], lang_tok, *start[2:])
        for name, tid in rules.languages.items():
            if int(tid) == int(lang_tok):
                detected_language = str(name)
                break
        log(f"language token {start[1]}")

    sec_per_mel, frames_per_sec = _sound_timing(sound)
    content = int(sound["content"])
    content_duration = float(content * sec_per_mel)

    # Clip timestamps (openai/whisper transcribe.py L168-177)
    seek_points = [round(ts * frames_per_sec) for ts in rules.clip_timestamps]
    if not seek_points:
        seek_points.append(0)
    if len(seek_points) % 2 == 1:
        seek_points.append(content)
    seek_clips: List[Tuple[int, int]] = list(zip(seek_points[::2], seek_points[1::2]))

    initial_prompt_tokens: List[int] = (
        list(tokenizer.encode(" " + prompt.strip(), add_special_tokens=False)) if prompt else []
    )
    remaining_prompt_length = max(0, rules.previous_max - len(initial_prompt_tokens))
    tokens: List[int] = list(initial_prompt_tokens)
    given, kept_from = len(tokens), 0
    all_segments: List[Dict[str, Any]] = []
    last_speech_timestamp = 0.0

    clip_idx = 0
    seek = seek_clips[0][0] if seek_clips else 0

    while clip_idx < len(seek_clips):
        seek_clip_start, seek_clip_end = seek_clips[clip_idx]
        if seek < seek_clip_start:
            seek = seek_clip_start
        if seek >= seek_clip_end:
            clip_idx += 1
            if clip_idx < len(seek_clips):
                seek = seek_clips[clip_idx][0]
            continue

        time_offset = float(seek * sec_per_mel)
        window_end_time = float((seek + int(sound["frames"])) * sec_per_mel)
        size = min(int(sound["frames"]), content - seek, seek_clip_end - seek)
        if size <= 0:
            clip_idx += 1
            if clip_idx < len(seek_clips):
                seek = seek_clips[clip_idx][0]
            continue

        # Slice and pad/trim window to sound["frames"]
        raw_mel = sound["mel"][:, seek:seek + size]
        if raw_mel.shape[1] < int(sound["frames"]):
            mel = np.pad(raw_mel, ((0, 0), (0, int(sound["frames"]) - raw_mel.shape[1])))
        else:
            mel = raw_mel
        segment_duration = float(size * sec_per_mel)

        if heard is None or not np.array_equal(mel, heard):
            heard, frames = mel, decoder.encode(mel)
        stride = _frames_a_stamp(sound["frames"], frames)
        time_precision = float(stride * sec_per_mel)

        if rules.carry_initial_prompt and initial_prompt_tokens:
            nignored = max(len(initial_prompt_tokens), kept_from)
            remaining = tokens[nignored:][-remaining_prompt_length:] if remaining_prompt_length > 0 else []
            before_tokens = initial_prompt_tokens + remaining
        else:
            before_tokens = tokens[kept_from:]

        for temperature in rules.temperatures:
            attempt = decode_once(decoder, rules, start, before_tokens, temperature, tokenizer)
            if decode_stop.honoured_at() is not None or not missed(attempt, rules):
                break
        log(f"window at frame {seek}: {len(attempt.tokens)} tokens at temperature {attempt.temperature}, average "
            f"log-probability {attempt.avg_logprob:.3f}, no speech {attempt.no_speech_prob:.3f}, compression "
            f"{attempt.compression_ratio:.2f}")

        if nobody_speaks(attempt, rules):
            seek += size
            if decode_stop.honoured_at() is not None:
                break
            continue

        previous_seek = seek
        current_segments: List[Dict[str, Any]] = []
        raw_tokens = attempt.tokens
        stamp_mask = [t >= rules.timestamps for t in raw_tokens]
        single_timestamp_ending = stamp_mask[-2:] == [False, True]
        consecutive = [i for i in range(1, len(raw_tokens)) if stamp_mask[i - 1] and stamp_mask[i]]

        def _make_segment(seg_start: float, seg_end: float, seg_tokens: Sequence[int]) -> Dict[str, Any]:
            text_toks = [t for t in seg_tokens if t < rules.eos]
            return {
                "seek": previous_seek,
                "start": seg_start,
                "end": seg_end,
                "text": tokenizer.decode(text_toks, skip_special_tokens=True),
                "tokens": list(seg_tokens),
                "temperature": attempt.temperature,
                "avg_logprob": attempt.avg_logprob,
                "compression_ratio": attempt.compression_ratio,
                "no_speech_prob": attempt.no_speech_prob,
            }

        if consecutive:
            slices = list(consecutive)
            if single_timestamp_ending:
                slices.append(len(raw_tokens))
            last_slice = 0
            for cur_slice in slices:
                sliced = raw_tokens[last_slice:cur_slice]
                start_pos = sliced[0] - rules.timestamps
                end_pos = sliced[-1] - rules.timestamps
                current_segments.append(
                    _make_segment(
                        time_offset + start_pos * time_precision,
                        time_offset + end_pos * time_precision,
                        sliced,
                    )
                )
                last_slice = cur_slice
            if single_timestamp_ending:
                seek += size
            else:
                last_ts_pos = raw_tokens[consecutive[-1] - 1] - rules.timestamps
                seek += last_ts_pos * stride
        else:
            duration = segment_duration
            ts_list = [t for t in raw_tokens if t >= rules.timestamps]
            if ts_list and ts_list[-1] != rules.timestamps:
                duration = (ts_list[-1] - rules.timestamps) * time_precision
            current_segments.append(_make_segment(time_offset, time_offset + duration, raw_tokens))
            seek += size

        if rules.word_timestamps and current_segments:
            wt_cfg = rules.word_timestamps_cfg
            subsampling = read_fact(wt_cfg, "subsampling_factor", where=f"{_WHERE} generation.word_timestamps", kind=int)
            medfilt_w = read_fact(wt_cfg, "median_filter_width", where=f"{_WHERE} generation.word_timestamps", kind=int)
            unspaced = read_fact(wt_cfg, "unspaced_languages", where=f"{_WHERE} generation.word_timestamps", kind=list)
            text_tokens_all = list(itertools.chain.from_iterable(
                [t for t in seg["tokens"] if t < rules.eos] for seg in current_segments
            ))
            heads = read_fact(wt_cfg, "alignment_heads", where=f"{_WHERE} generation.word_timestamps", kind=list)
            if text_tokens_all:
                reread_ids = [*start, rules.no_timestamps, *text_tokens_all, rules.eos]
                align_logits, align_scores = decoder.align(reread_ids)
                if align_scores.shape[0] != len(heads):
                    raise ContractRefusal(
                        f"ZERO FALLBACK (red line 23): decoder alignment_scores has {align_scores.shape[0]} heads, "
                        f"but {_WHERE} generation.word_timestamps.alignment_heads declares {len(heads)}."
                    )
                alignment = find_alignment(
                    align_scores,
                    align_logits,
                    text_tokens_all,
                    tokenizer,
                    sot_len=len(start),
                    eot=rules.eos,
                    num_frames=size,
                    subsampling_factor=subsampling,
                    seconds_per_frame=float(subsampling * sec_per_mel),
                    median_filter_width=medfilt_w,
                    language=detected_language,
                    unspaced_languages=unspaced,
                )
            else:
                alignment = []
            last_speech_timestamp = add_word_timestamps(
                current_segments,
                alignment,
                eot=rules.eos,
                time_offset=time_offset,
                prepend_punctuations=rules.prepend_punctuations or "",
                append_punctuations=rules.append_punctuations or "",
                last_speech_timestamp=last_speech_timestamp,
            )
            if not single_timestamp_ending:
                last_word_end = get_end(current_segments)
                if last_word_end is not None and last_word_end > time_offset:
                    seek = round(last_word_end * frames_per_sec)

            if rules.hallucination_silence_threshold is not None:
                threshold = rules.hallucination_silence_threshold
                if not single_timestamp_ending:
                    last_word_end = get_end(current_segments)
                    if last_word_end is not None and last_word_end > time_offset:
                        remaining_duration = window_end_time - last_word_end
                        if remaining_duration > threshold:
                            seek = round(last_word_end * frames_per_sec)
                        else:
                            seek = previous_seek + size

                first_segment = next_words_segment(current_segments)
                if first_segment is not None and is_segment_anomaly(first_segment):
                    gap = first_segment["start"] - time_offset
                    if gap > threshold:
                        seek = previous_seek + round(gap * frames_per_sec)
                        if decode_stop.honoured_at() is not None:
                            break
                        continue

                hal_last_end = last_speech_timestamp
                for si, seg in enumerate(current_segments):
                    if not seg.get("words"):
                        continue
                    if is_segment_anomaly(seg):
                        nxt = next_words_segment(current_segments[si + 1:])
                        hal_next_start = nxt["words"][0]["start"] if nxt is not None else time_offset + segment_duration
                        silence_before = (
                            seg["start"] - hal_last_end > threshold
                            or seg["start"] < threshold
                            or seg["start"] - time_offset < 2.0
                        )
                        silence_after = (
                            hal_next_start - seg["end"] > threshold
                            or is_segment_anomaly(nxt)
                            or window_end_time - seg["end"] < 2.0
                        )
                        if silence_before and silence_after:
                            seek = round(max(time_offset + 1.0, seg["start"]) * frames_per_sec)
                            if content_duration - seg["end"] < threshold:
                                seek = content
                            current_segments[si:] = []
                            break
                    hal_last_end = seg["end"]

            last_word_end = get_end(current_segments)
            if last_word_end is not None:
                last_speech_timestamp = last_word_end

        for seg in current_segments:
            if seg["start"] == seg["end"] or seg["text"].strip() == "":
                seg["text"] = ""
                seg["tokens"] = []
                if "words" in seg:
                    seg["words"] = []

        for seg in current_segments:
            if seg["tokens"]:
                all_segments.append({"id": len(all_segments), **seg})
                tokens.extend(seg["tokens"])

        if not rules.keeps_text or attempt.temperature > rules.previous_max_temperature:
            kept_from = len(tokens)
        if decode_stop.honoured_at() is not None:
            break

    out_tokens = tokens[given:]
    all_words = [w for seg in all_segments for w in seg.get("words", ())]
    return {
        "tokens": out_tokens,
        "text": written(out_tokens, rules, tokenizer),
        "language": detected_language,
        "duration": content_duration,
        "segments": all_segments,
        "words": all_words,
    }


def transcribe(decoder: Decoder, sound: Mapping[str, Any], rules: Rules, tokenizer, *, prompt: Optional[str] = None,
               log: Callable[[str], None] = lambda line: None) -> Tuple[List[int], str]:
    """(the tokens written, their text) of a whole recording (`mel_dsp.whisper_sound`). `prompt`: a text the first
    window is decoded after, as if it had just been written."""
    res = transcribe_detailed(decoder, sound, rules, tokenizer, prompt=prompt, log=log)
    return res["tokens"], res["text"]


def _frames_a_stamp(mel_frames: int, encoder_frames: int) -> int:
    """The mel frames one stamp stands for."""
    if encoder_frames <= 0 or mel_frames % encoder_frames:
        raise RuntimeError(f"ZERO FALLBACK: a window of {mel_frames} mel frames is no whole multiple of the "
                           f"{encoder_frames} frames its encoder gives.")
    return mel_frames // encoder_frames
