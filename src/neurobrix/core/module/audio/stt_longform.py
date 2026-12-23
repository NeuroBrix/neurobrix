"""Long-form STT rules shared by BOTH engines - numpy + stdlib only (R34).

Same house pattern as `mel_dsp`: the compiled flow and its triton mirror
import these functions and differ only at the tensor boundary (a torch
row or an NBXTensor row becomes one numpy vector here). No torch, no
vendor package.

Whisper class (`encoder_decoder` flow) - the vendor's own long-form
algorithm: decode one fixed window WITH timestamps, seek to the end of
the last complete segment, decode again from there. Ported from the
vendor sources read on 2026-09-02:

  transformers/models/whisper/generation_whisper.py  `_retrieve_segment`,
      the init-token handling of `no_timestamps_token_id`
  transformers/generation/logits_process.py          `WhisperTimeStampLogitsProcessor`
  (openai/whisper `transcribe.py` carries the same rule set)

Every identifier is DATA carried by the build: the timestamp base is
`no_timestamps_token_id + 1` (the vendor's definition), the suppression
lists and the initial-timestamp cap come from generation_config.json,
copied into defaults.json by the build toolchain. The seconds per
timestamp index is `input_stride * hop / sr`, with `input_stride` the
mel frames per encoder frame - both measured on the run, never assumed.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

_NEG = -float("inf")


# ---------------------------------------------------------------------------
# Whisper class
# ---------------------------------------------------------------------------
def whisper_timestamp_ids(defaults: dict) -> Optional[Tuple[int, int]]:
    """`(no_timestamps_token_id, timestamp_begin)` from the build's
    defaults, or None when the build carries no timestamp data (a
    container built before the toolchain copied it: long-form refuses
    loudly at the flow, short clips are unaffected)."""
    no_ts = defaults.get("no_timestamps_token_id")
    if no_ts is None:
        return None
    return int(no_ts), int(no_ts) + 1


def _lookup_special_token_id(token_str: str, tokenizer) -> Optional[int]:
    """Look up a special token like `<|fr|>` in an embedded tokenizer."""
    if tokenizer is None:
        return None
    from neurobrix.core.module.tokenizer.contract import facts_of
    unk_id = facts_of(tokenizer, "stt control token").unk_token_id     # null at the creator: no id is the unknown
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


def _container_declares_multilingual(defaults: dict, tokenizer) -> bool:
    if isinstance(defaults.get("language_tokens"), dict) and defaults["language_tokens"]:
        return True
    if _lookup_special_token_id("<|en|>", tokenizer) is not None:
        return True
    if any(int(pos) == 1 and tid is not None for pos, tid in (defaults.get("forced_decoder_ids") or [])):
        return True
    return False


def refuse_unsupported_stt_language_task(resolved: dict, defaults: dict, flow_name: str) -> None:
    """Honesty gate for monolingual STT flows (CTC/RNNT/TDT) that declare no language/task tokens."""
    lang = (resolved.get("global.language") or resolved.get("language") or "").strip()
    task = (resolved.get("global.task") or resolved.get("task") or "").strip().lower()
    if lang and not (isinstance(defaults.get("language_tokens"), dict) and defaults["language_tokens"]):
        raise RuntimeError(
            f"ZERO FALLBACK: --language {lang!r} is not supported by this {flow_name} container "
            f"(no language_tokens declared in runtime/defaults.json)."
        )
    if task == "translate" and not (isinstance(defaults.get("task_tokens"), dict) and "translate" in defaults["task_tokens"]):
        raise RuntimeError(
            f"ZERO FALLBACK: --task translate is not supported by this {flow_name} container "
            f"(no translate task_tokens declared in runtime/defaults.json)."
        )


def whisper_forced_map(defaults: dict, ts_ids: Optional[Tuple[int, int]],
                       *, timestamps: bool, language: Optional[str] = None,
                       task: Optional[str] = None, tokenizer=None) -> Dict[int, int]:
    """Forced decoder positions (`forced_decoder_ids`) as {position: id}.

    With timestamps on, the vendor removes `<|notimestamps|>` from the
    prompt (generation_whisper.py: the init tokens drop
    `no_timestamps_token_id` when timestamps are returned) - a forced
    `<|notimestamps|>` followed by a forced timestamp would be
    out-of-distribution decoding. Positions whose id is None (the
    vendor's "let the model choose") are left to the model.

    When `language` or `task` is provided, positions 1 (language) and 2 (task)
    are resolved dynamically from the container's `language_tokens` / `task_tokens`
    or embedded tokenizer vocabulary (`<|{lang}|>` / `<|{task}|>`). `language="auto"`
    omits position 1 so the decoder predicts the language itself."""
    forced = {int(pos): int(tid) for pos, tid in (defaults.get("forced_decoder_ids") or [])
              if tid is not None}
    if language is not None and str(language).strip():
        lang_norm = str(language).strip().lower()
        if lang_norm == "auto":
            if not _container_declares_multilingual(defaults, tokenizer):
                raise RuntimeError(
                    "ZERO FALLBACK: --language auto requires a multilingual container "
                    "(no language tokens declared in tokenizer or runtime/defaults.json)."
                )
            forced.pop(1, None)
        else:
            forced[1] = _resolve_stt_control_token(
                lang_norm, defaults.get("language_tokens"), tokenizer, kind="language"
            )
    if task is not None and str(task).strip():
        task_norm = str(task).strip().lower()
        if task_norm not in ("transcribe", "translate"):
            raise RuntimeError(
                f"ZERO FALLBACK: unsupported --task {task!r} (expected 'transcribe' or 'translate')."
            )
        forced[2] = _resolve_stt_control_token(
            task_norm, defaults.get("task_tokens"), tokenizer, kind="task"
        )
    if timestamps:
        if ts_ids is not None:
            forced = {pos: tid for pos, tid in forced.items() if int(tid) != ts_ids[0]}
        if not forced and not (language and str(language).strip().lower() == "auto"):
            raise RuntimeError(
                "ZERO FALLBACK: long-form decoding needs the model's prompt "
                "(forced_decoder_ids: language/task tokens) in defaults.json - the "
                "vendor never decodes with timestamps from a bare start token.")
    return forced


def whisper_begin_index(forced_map: Dict[int, int]) -> int:
    """Length of the decoder prompt: the start token plus every forced
    position, i.e. the index of the first token the model chooses -
    the vendor's `begin_index`."""
    return 1 + max(forced_map, default=0)


def apply_whisper_logit_rules(logits: np.ndarray, generated: Sequence[int],
                              defaults: dict, ts_ids: Optional[Tuple[int, int]],
                              begin: int, *, timestamps: bool, eos_token_id: int) -> np.ndarray:
    """Vendor logit rules, in place on one float row (the last position).

    `eos_token_id` is the tokenizer's EOS fact (contract 2.3): the timestamp grammar bounds plain text below it.

    Always: `suppress_tokens`, and `begin_suppress_tokens` at the first
    free position - when the build carries them. In long-form
    (`timestamps=True`): the timestamp grammar of
    `WhisperTimeStampLogitsProcessor` - no `<|notimestamps|>`, stamps in
    pairs, non-decreasing, an initial stamp bounded by
    `max_initial_timestamp_index`, and a stamp whenever the timestamp
    mass beats the best text token. `generated` is the whole decoder
    sequence so far (start token, forced tokens, sampled tokens);
    `begin` its prompt length.
    """
    at_begin = len(generated) == begin
    sup = defaults.get("suppress_tokens") or []
    if sup:
        logits[np.asarray(sup, dtype=np.int64)] = _NEG
    if at_begin:
        bsup = defaults.get("begin_suppress_tokens") or []
        if bsup:
            logits[np.asarray(bsup, dtype=np.int64)] = _NEG
    if not timestamps or ts_ids is None:
        return logits

    no_ts, ts_begin = ts_ids
    eos = int(eos_token_id)
    logits[no_ts] = _NEG

    seq = list(generated[begin:])
    last_was_ts = len(seq) >= 1 and seq[-1] >= ts_begin
    penultimate_was_ts = len(seq) < 2 or seq[-2] >= ts_begin
    if last_was_ts:
        if penultimate_was_ts:      # a segment start: text must follow
            logits[ts_begin:] = _NEG
        else:                       # a segment end: no plain text next
            logits[:eos] = _NEG
    stamps = [t for t in seq if t >= ts_begin]
    if stamps:
        if last_was_ts and not penultimate_was_ts:
            last_allowed = stamps[-1]
        else:
            last_allowed = stamps[-1] + 1   # never the same stamp twice
        logits[ts_begin:last_allowed] = _NEG
    if at_begin:
        logits[:ts_begin] = _NEG
        max_initial = defaults.get("max_initial_timestamp_index")
        if max_initial is not None:
            logits[ts_begin + int(max_initial) + 1:] = _NEG

    # A stamp whenever the timestamp mass beats the best text token
    # (log-softmax over the masked row, as the vendor does it).
    lp = logits.astype(np.float64)
    lp = lp - lp.max()
    lp = lp - np.log(np.exp(lp).sum())
    ts_mass = np.logaddexp.reduce(lp[ts_begin:])
    if ts_mass > lp[:ts_begin].max():
        logits[:ts_begin] = _NEG
    return logits


def whisper_seek(generated: Sequence[int], begin: int, ts_begin: int,
                 eos: int) -> Tuple[Optional[int], int]:
    """The vendor's seek rule on one decoded window.

    Returns `(advance, keep)`: `advance` in TIMESTAMP INDEX units
    (None = consume the whole window), `keep` = how many tokens of
    `generated` belong to complete segments. With consecutive stamps
    (`…text <|t|><|t|> text…`) and no single stamp at the very end, the
    unfinished trailing segment is dropped and the next window starts
    at the last complete segment's end; a single stamp at the end means
    no speech after it (whole window); no pairs at all: whole window.
    """
    seq = list(generated[begin:])
    if seq and seq[-1] == eos:
        seq = seq[:-1]
    is_ts = [t >= ts_begin for t in seq]
    single_ending = is_ts[-2:] == [False, True]
    consecutive = [i + 1 for i in range(len(seq) - 1) if is_ts[i] and is_ts[i + 1]]
    if consecutive and not single_ending:
        last_slice = consecutive[-1] + 1
        advance = seq[last_slice - 2] - ts_begin
        return advance, begin + last_slice
    return None, len(generated)


def whisper_advance_samples(advance_index: int, mel_frames_window: int,
                            encoder_frames: int, hop: int) -> int:
    """Timestamp index -> audio samples: one index is `input_stride` mel
    frames, `input_stride` being the mel frames per encoder frame
    (measured: window mel frames / encoder output frames)."""
    if encoder_frames <= 0 or mel_frames_window % encoder_frames:
        raise RuntimeError(
            f"ZERO FALLBACK: {mel_frames_window} mel frames per window is not a whole "
            f"multiple of the {encoder_frames} encoder frames - the vendor's input "
            "stride is an integer by construction (conv strides).")
    input_stride = mel_frames_window // encoder_frames
    return advance_index * input_stride * hop
