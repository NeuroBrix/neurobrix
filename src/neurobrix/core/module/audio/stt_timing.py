"""Word and segment timestamp alignment for speech-to-text flows - pure Python and numpy, shared by both branches.

Two alignment methods, each declared by the container (`runtime/defaults.json` `generation.word_timestamps.method`):
- `cross_attention_dtw`: openai/whisper@86098128 (`whisper/timing.py` and `whisper/tokenizer.py`). Slices alignment
  scores to `num_frames // subsampling_factor` BEFORE softmax, standardizes across tokens (`ddof=0`), applies an odd
  reflect-padded median filter, averages across alignment heads, drops `sot_sequence` and the final EOT row, runs DTW
  on the negated matrix, splits tokens into words (Unicode for unspaced languages, spaces otherwise), merges
  punctuations, and refines segment boundaries.
- `transducer_frames`: NVIDIA/NeMo@7192a2c94 (2.2.0, `rnnt_decoding.py` L963-1239). Each non-blank token starts at its
  emission frame and ends at `start + predicted_duration`; punctuation tokens snap to the previous token end; each word
  ends at the end of ITS last token (never the start of the next word); segments group words by sentence delimiters or
  `segment_gap_threshold`. Frame offsets convert to seconds through the container declared `subsampling_factor` and
  mel stride (no hardcoded frame rate)."""
from __future__ import annotations

import string
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

_WHERE = "runtime/defaults.json"
_SENTENCE_END_MARKS = ".。!！?？"
_PUNCTUATION_FOR_ANOMALY = "\"'“¿([{-""\x27\x22.。,，!！?？:：”)]}、"
_ANOMALY_PUNCTUATION = "\"'“¿([{-\"'.。,，!！?？:：”)]}、"


@dataclass
class WordTiming:
    """One aligned word from cross-attention DTW."""
    word: str
    tokens: List[int]
    start: float
    end: float
    probability: float


def median_filter(x: np.ndarray, filter_width: int) -> np.ndarray:
    """Apply a median filter of odd width `filter_width` along the last axis of `x` (reflect-padded, whisper/timing.py)."""
    if filter_width <= 0 or filter_width % 2 != 1:
        raise ValueError(f"`filter_width` must be a positive odd integer, got {filter_width}")
    pad_width = filter_width // 2
    if x.shape[-1] <= pad_width:
        return x.copy()
    pad_spec = [(0, 0)] * (x.ndim - 1) + [(pad_width, pad_width)]
    padded = np.pad(x, pad_spec, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, filter_width, axis=-1)
    sorted_windows = np.sort(windows, axis=-1)
    return np.ascontiguousarray(sorted_windows[..., pad_width])


def log_softmax(row: np.ndarray) -> np.ndarray:
    """Numerically stable float64 log-softmax over a 1D score vector."""
    wide = np.asarray(row, dtype=np.float64)
    shifted = wide - np.max(wide)
    return shifted - np.log(np.sum(np.exp(shifted)))


def _backtrack(moves: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Backtrack a DTW move matrix (whisper/timing.py L58-79)."""
    i = moves.shape[0] - 1
    j = moves.shape[1] - 1
    moves[0, :] = 2
    moves[:, 0] = 1
    result: List[Tuple[int, int]] = []
    while i > 0 or j > 0:
        result.append((i - 1, j - 1))
        step = moves[i, j]
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        elif step == 2:
            j -= 1
        else:
            raise ValueError(f"Unexpected moves[{i}, {j}] = {step}")
    arr = np.asarray(result, dtype=np.int64)[::-1]
    return arr[:, 0].copy(), arr[:, 1].copy()


def dtw(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dynamic time warping on cost matrix `x` of shape [N, M] (whisper/timing.py `dtw_cpu` L83-106)."""
    arr = np.asarray(x, dtype=np.float64)
    n, m = arr.shape
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    moves = np.full((n + 1, m + 1), -1, dtype=np.int8)
    cost[0, 0] = 0.0
    for j in range(1, m + 1):
        for i in range(1, n + 1):
            c0 = cost[i - 1, j - 1]
            c1 = cost[i - 1, j]
            c2 = cost[i, j - 1]
            if c0 < c1 and c0 < c2:
                c, t = c0, 0
            elif c1 < c0 and c1 < c2:
                c, t = c1, 1
            else:
                c, t = c2, 2
            cost[i, j] = np.float32(arr[i - 1, j - 1] + c)
            moves[i, j] = t
    return _backtrack(moves)


def _decode_with_specials(tokenizer: Any, tokens: Sequence[int]) -> str:
    """Decode token IDs without stripping special tokens, matching Whisper `decode_with_timestamps`."""
    return tokenizer.decode(list(tokens), skip_special_tokens=False)


def split_tokens_on_unicode(tokens: Sequence[int], tokenizer: Any) -> Tuple[List[str], List[List[int]]]:
    """Split `tokens` at every valid UTF-8 character boundary (whisper/tokenizer.py L286-309)."""
    decoded_full = _decode_with_specials(tokenizer, tokens)
    replacement_char = "\ufffd"
    words: List[str] = []
    word_tokens: List[List[int]] = []
    current_tokens: List[int] = []
    unicode_offset = 0
    for token in tokens:
        current_tokens.append(int(token))
        decoded = _decode_with_specials(tokenizer, current_tokens)
        if (
            replacement_char not in decoded
            or (
                unicode_offset + decoded.index(replacement_char) < len(decoded_full)
                and decoded_full[unicode_offset + decoded.index(replacement_char)] == replacement_char
            )
        ):
            words.append(decoded)
            word_tokens.append(current_tokens)
            current_tokens = []
            unicode_offset += len(decoded)
    return words, word_tokens


def split_tokens_on_spaces(tokens: Sequence[int], tokenizer: Any, eot: int) -> Tuple[List[str], List[List[int]]]:
    """Group subwords into space-delimited words (whisper/tokenizer.py L311-327)."""
    subwords, subword_tokens_list = split_tokens_on_unicode(tokens, tokenizer)
    words: List[str] = []
    word_tokens: List[List[int]] = []
    for subword, subword_tokens in zip(subwords, subword_tokens_list):
        special = subword_tokens[0] >= eot
        with_space = subword.startswith(" ")
        punctuation = subword.strip() in string.punctuation
        if special or with_space or punctuation or len(words) == 0:
            words.append(subword)
            word_tokens.append(list(subword_tokens))
        else:
            words[-1] = words[-1] + subword
            word_tokens[-1].extend(subword_tokens)
    return words, word_tokens


def split_to_word_tokens(
    tokens: Sequence[int],
    tokenizer: Any,
    *,
    eot: int,
    language: Optional[str],
    unspaced_languages: Sequence[str],
) -> Tuple[List[str], List[List[int]]]:
    """Split token IDs into words according to whether `language` uses spaces (whisper/tokenizer.py L277-284)."""
    if language is not None and language.lower() in {lang.lower() for lang in unspaced_languages}:
        return split_tokens_on_unicode(tokens, tokenizer)
    return split_tokens_on_spaces(tokens, tokenizer, eot)


def _softmax_last(x: np.ndarray) -> np.ndarray:
    wide = np.asarray(x, dtype=np.float64)
    shifted = wide - np.max(wide, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def find_alignment(
    alignment_scores: np.ndarray,
    logits: np.ndarray,
    text_tokens: Sequence[int],
    tokenizer: Any,
    *,
    sot_len: int,
    eot: int,
    num_frames: int,
    subsampling_factor: int,
    seconds_per_frame: float,
    median_filter_width: int,
    language: Optional[str],
    unspaced_languages: Sequence[str],
) -> List[WordTiming]:
    """Align `text_tokens` against encoder frames using cross-attention scores before softmax (whisper/timing.py L163-246).

    `alignment_scores` has shape `[H, T, S]` (float32, pre-softmax `q @ k^T / sqrt(d)`), and `logits` has shape `[T, V]`,
    where `T = sot_len + 1 (no_timestamps) + len(text_tokens) + 1 (eot)`.
    """
    if len(text_tokens) == 0:
        return []
    sampled_logits = np.asarray(logits[sot_len:, :eot], dtype=np.float64)
    token_probs = _softmax_last(sampled_logits)
    text_token_probs = [float(token_probs[idx, tok]) for idx, tok in enumerate(text_tokens)]

    frames_out = num_frames // subsampling_factor
    weights = np.asarray(alignment_scores[:, :, :frames_out], dtype=np.float32)
    weights = _softmax_last(weights)
    mean = np.mean(weights, axis=-2, keepdims=True, dtype=np.float64).astype(np.float32)
    std = np.std(weights, axis=-2, keepdims=True, ddof=0, dtype=np.float64).astype(np.float32)
    weights = (weights - mean) / std
    weights = median_filter(weights, median_filter_width)

    matrix = np.mean(weights, axis=0)
    matrix = matrix[sot_len:-1]
    text_indices, time_indices = dtw(-matrix)

    words, word_tokens = split_to_word_tokens(
        [*text_tokens, eot],
        tokenizer,
        eot=eot,
        language=language,
        unspaced_languages=unspaced_languages,
    )
    if len(word_tokens) <= 1:
        return []
    word_boundaries = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))
    jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
    jump_times = time_indices[jumps] * seconds_per_frame
    start_times = jump_times[word_boundaries[:-1]]
    end_times = jump_times[word_boundaries[1:]]
    word_probabilities = [
        float(np.mean(text_token_probs[i:j]))
        for i, j in zip(word_boundaries[:-1], word_boundaries[1:])
    ]
    return [
        WordTiming(word, tokens, float(start), float(end), prob)
        for word, tokens, start, end, prob in zip(words, word_tokens, start_times, end_times, word_probabilities)
    ]


def merge_punctuations(alignment: List[WordTiming], prepended: str, appended: str) -> None:
    """Merge standalone punctuation tokens into adjacent words in place (whisper/timing.py L245-276)."""
    i = len(alignment) - 2
    j = len(alignment) - 1
    while i >= 0:
        previous = alignment[i]
        following = alignment[j]
        if previous.word.startswith(" ") and previous.word.strip() in prepended:
            following.word = previous.word + following.word
            following.tokens = previous.tokens + following.tokens
            previous.word = ""
            previous.tokens = []
        else:
            j = i
        i -= 1

    i = 0
    j = 1
    while j < len(alignment):
        previous = alignment[i]
        following = alignment[j]
        if not previous.word.endswith(" ") and following.word in appended:
            previous.word = previous.word + following.word
            previous.tokens = previous.tokens + following.tokens
            following.word = ""
            following.tokens = []
        else:
            i = j
        j += 1


def _snap_segment_boundaries(
    segment: Dict[str, Any],
    words: List[Dict[str, Any]],
    median_duration: float,
    max_duration: float,
    last_speech_timestamp: float,
) -> float:
    """Truncate long boundary words and align segment start/end to word edges (whisper/timing.py L346-386)."""
    if words[0]["end"] - last_speech_timestamp > median_duration * 4 and (
        words[0]["end"] - words[0]["start"] > max_duration
        or (len(words) > 1 and words[1]["end"] - words[0]["start"] > max_duration * 2)
    ):
        if len(words) > 1 and words[1]["end"] - words[1]["start"] > max_duration:
            boundary = max(words[1]["end"] / 2.0, words[1]["end"] - max_duration)
            words[0]["end"] = words[1]["start"] = boundary
        words[0]["start"] = max(0.0, words[0]["end"] - max_duration)
    if segment["start"] < words[0]["end"] and segment["start"] - 0.5 > words[0]["start"]:
        words[0]["start"] = max(0.0, min(words[0]["end"] - median_duration, segment["start"]))
    else:
        segment["start"] = words[0]["start"]
    if segment["end"] > words[-1]["start"] and segment["end"] + 0.5 < words[-1]["end"]:
        words[-1]["end"] = max(words[-1]["start"] + median_duration, segment["end"])
    else:
        segment["end"] = words[-1]["end"]
    return segment["end"]


def add_word_timestamps(
    segments: List[Dict[str, Any]],
    alignment: List[WordTiming],
    *,
    eot: int,
    time_offset: float,
    prepend_punctuations: str,
    append_punctuations: str,
    last_speech_timestamp: float,
) -> float:
    """Attach `words` to each segment in place and refine segment boundaries (whisper/timing.py L279-388)."""
    if not segments:
        return last_speech_timestamp
    text_tokens_per_segment = [
        [token for token in segment["tokens"] if token < eot]
        for segment in segments
    ]
    word_durations = np.array([t.end - t.start for t in alignment], dtype=np.float64)
    word_durations = word_durations[word_durations.nonzero()]
    median_duration = float(np.median(word_durations)) if len(word_durations) > 0 else 0.0
    median_duration = min(0.7, median_duration)
    max_duration = median_duration * 2.0

    if len(word_durations) > 0:
        for i in range(1, len(alignment)):
            if alignment[i].end - alignment[i].start > max_duration:
                if alignment[i].word in _SENTENCE_END_MARKS:
                    alignment[i].end = alignment[i].start + max_duration
                elif alignment[i - 1].word in _SENTENCE_END_MARKS:
                    alignment[i].start = alignment[i].end - max_duration

    merge_punctuations(alignment, prepend_punctuations, append_punctuations)

    word_index = 0
    for segment, text_tokens in zip(segments, text_tokens_per_segment):
        saved_tokens = 0
        words: List[Dict[str, Any]] = []
        while word_index < len(alignment) and saved_tokens < len(text_tokens):
            timing = alignment[word_index]
            if timing.word:
                words.append(
                    {
                        "word": timing.word,
                        "start": round(time_offset + timing.start, 2),
                        "end": round(time_offset + timing.end, 2),
                        "probability": timing.probability,
                    }
                )
            saved_tokens += len(timing.tokens)
            word_index += 1

        if words:
            last_speech_timestamp = _snap_segment_boundaries(
                segment, words, median_duration, max_duration, last_speech_timestamp
            )

        segment["words"] = words

    return last_speech_timestamp


def word_anomaly_score(word: Mapping[str, Any]) -> float:
    """Whisper hallucination anomaly score for one word (whisper/transcribe.py L293-303)."""
    probability = float(word.get("probability", 0.0))
    duration = float(word["end"]) - float(word["start"])
    score = 0.0
    if probability < 0.15:
        score += 1.0
    if duration < 0.133:
        score += (0.133 - duration) * 15.0
    if duration > 2.0:
        score += duration - 2.0
    return score


def is_segment_anomaly(segment: Optional[Mapping[str, Any]]) -> bool:
    """Whether a segment looks like a hallucination (whisper/transcribe.py L305-311)."""
    if segment is None or not segment.get("words"):
        return False
    words = [w for w in segment["words"] if w["word"] not in _ANOMALY_PUNCTUATION]
    words = words[:8]
    score = sum(word_anomaly_score(w) for w in words)
    return score >= 3.0 or score + 0.01 >= len(words)


def next_words_segment(segments: Sequence[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    """First segment in `segments` that carries non-empty `words` (whisper/transcribe.py L313-314)."""
    return next((s for s in segments if s.get("words")), None)


def get_end(segments: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Latest word end across `segments`, or the last segment end (whisper/utils.py L78-82)."""
    return next(
        (w["end"] for s in reversed(segments) for w in reversed(s.get("words", ()))),
        segments[-1]["end"] if segments else None,
    )


def word_timestamps_contract(defaults: Mapping[str, Any], *, expected_method: str) -> Dict[str, Any]:
    """Read and validate `generation.word_timestamps` from `runtime/defaults.json` (Amendment 50, RL23)."""
    generation = defaults.get("generation")
    block = None
    if isinstance(generation, Mapping) and "word_timestamps" in generation:
        block = generation.get("word_timestamps")
    elif "word_timestamps" in defaults:
        block = defaults.get("word_timestamps")
    if not isinstance(block, Mapping):
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {_WHERE} declares no `generation.word_timestamps` block; "
            f"rebuild the container with Amendment 50 to enable word timestamps."
        )
    method = read_fact(block, "method", where=f"{_WHERE} generation.word_timestamps", kind=str)
    if method != expected_method:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {_WHERE} generation.word_timestamps.method is {method!r}, "
            f"expected {expected_method!r}."
        )
    return dict(block)


# ---- Parakeet / TDT timestamps (NVIDIA/NeMo@7192a2c94, 2.2.0, rnnt_decoding.py L963-1239) ----


def tdt_token_offsets(
    tokens: Sequence[int],
    start_frames: Sequence[int],
    durations: Sequence[int],
) -> List[Dict[str, Any]]:
    """Per-token frame offsets for TDT (NeMo 2.2.0 `_compute_offsets_tdt` L963-979)."""
    return [
        {"char": [int(t), -1], "start_offset": int(s), "end_offset": int(s + d)}
        for t, s, d in zip(tokens, start_frames, durations)
    ]


def refine_timestamps_tdt(
    encoded_char_offsets: List[Dict[str, Any]],
    char_offsets: List[Dict[str, Any]],
    supported_punctuation: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Snap punctuation token timestamps to the end of the preceding token (NeMo 2.2.0 L993-1012)."""
    if not supported_punctuation:
        return encoded_char_offsets, char_offsets
    for i, offset in enumerate(char_offsets):
        if offset["char"][0] in supported_punctuation and i > 0:
            prev_end = char_offsets[i - 1]["end_offset"]
            encoded_char_offsets[i]["start_offset"] = offset["start_offset"] = prev_end
            encoded_char_offsets[i]["end_offset"] = offset["end_offset"] = prev_end
    return encoded_char_offsets, char_offsets


def word_offsets_subwords(
    offsets: Sequence[Mapping[str, Any]],
    decode_ids_to_tokens: Callable[[List[int]], List[str]],
    decode_tokens_to_str: Callable[[List[int]], str],
) -> List[Dict[str, Any]]:
    """Build word frame offsets from subword token offsets (NeMo 2.2.0 `_get_word_offsets_subwords` L1091-1151).

    Each word ends at `offsets[i - 1]["end_offset"]` (the end of ITS last token), never the start of the next word."""
    word_offsets: List[Dict[str, Any]] = []
    built_token: List[int] = []
    previous_token_index = 0
    for i, offset in enumerate(offsets):
        for char in offset["char"][:-1]:
            char = int(char)
            token = decode_ids_to_tokens([char])[0]
            token_text = decode_tokens_to_str([char])
            if token != token_text:
                if built_token:
                    word_offsets.append(
                        {
                            "word": decode_tokens_to_str(built_token),
                            "start_offset": int(offsets[previous_token_index]["start_offset"]),
                            "end_offset": int(offsets[i - 1]["end_offset"]),
                        }
                    )
                built_token.clear()
                built_token.append(char)
                previous_token_index = i
            else:
                built_token.append(char)
    if offsets and word_offsets:
        word_offsets[0]["start_offset"] = int(offsets[0]["start_offset"])
    if built_token:
        word_offsets.append(
            {
                "word": decode_tokens_to_str(built_token),
                "start_offset": int(offsets[previous_token_index]["start_offset"]),
                "end_offset": int(offsets[-1]["end_offset"]),
            }
        )
    return word_offsets


def segment_offsets_from_words(
    offsets: Sequence[Mapping[str, Any]],
    segment_delimiter_tokens: Sequence[str] = (".", "?", "!"),
    supported_punctuation: Optional[Set[str]] = None,
    segment_gap_threshold: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Group word offsets into sentence/segment offsets (NeMo 2.2.0 `_get_segment_offsets` L1154-1238)."""
    segment_offsets: List[Dict[str, Any]] = []
    segment_words: List[str] = []
    previous_word_index = 0
    for i, offset in enumerate(offsets):
        word = str(offset["word"])
        if segment_gap_threshold and segment_words:
            gap_between_words = int(offset["start_offset"]) - int(offsets[i - 1]["end_offset"])
            if gap_between_words >= segment_gap_threshold:
                segment_offsets.append(
                    {
                        "segment": " ".join(segment_words),
                        "start_offset": int(offsets[previous_word_index]["start_offset"]),
                        "end_offset": int(offsets[i - 1]["end_offset"]),
                        "_word_range": (previous_word_index, i),
                    }
                )
                segment_words = [word]
                previous_word_index = i
                continue
        elif word and (word[-1] in segment_delimiter_tokens or word in segment_delimiter_tokens):
            segment_words.append(word)
            if segment_words:
                segment_offsets.append(
                    {
                        "segment": " ".join(segment_words),
                        "start_offset": int(offsets[previous_word_index]["start_offset"]),
                        "end_offset": int(offset["end_offset"]),
                        "_word_range": (previous_word_index, i + 1),
                    }
                )
            segment_words = []
            previous_word_index = i + 1
            continue
        segment_words.append(word)
    if segment_words:
        segment_offsets.append(
            {
                "segment": " ".join(segment_words),
                "start_offset": int(offsets[previous_word_index]["start_offset"]),
                "end_offset": int(offsets[-1]["end_offset"]),
                "_word_range": (previous_word_index, len(offsets)),
            }
        )
    return segment_offsets


def build_transducer_timestamps(
    tokens: Sequence[int],
    start_frames: Sequence[int],
    durations: Sequence[int],
    *,
    decode_ids_to_tokens: Callable[[List[int]], List[str]],
    decode_tokens_to_str: Callable[[List[int]], str],
    seconds_per_frame: float,
    supported_punctuation: Optional[Set[str]] = None,
    segment_delimiter_tokens: Sequence[str] = (".", "?", "!"),
    segment_gap_threshold: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute `(segments, words)` in seconds from TDT token emissions and durations (NeMo 2.2.0)."""
    if not tokens:
        return [], []
    encoded = tdt_token_offsets(tokens, start_frames, durations)
    char_offsets = [
        {
            "char": [decode_tokens_to_str([entry["char"][0]]), -1],
            "start_offset": entry["start_offset"],
            "end_offset": entry["end_offset"],
        }
        for entry in encoded
    ]
    encoded, _ = refine_timestamps_tdt(encoded, char_offsets, supported_punctuation)
    word_frames = word_offsets_subwords(encoded, decode_ids_to_tokens, decode_tokens_to_str)
    seg_frames = segment_offsets_from_words(
        word_frames,
        segment_delimiter_tokens=segment_delimiter_tokens,
        supported_punctuation=supported_punctuation,
        segment_gap_threshold=segment_gap_threshold,
    )
    words = [
        {
            "word": wf["word"],
            "start": round(wf["start_offset"] * seconds_per_frame, 4),
            "end": round(wf["end_offset"] * seconds_per_frame, 4),
        }
        for wf in word_frames
    ]
    segments: List[Dict[str, Any]] = []
    for seg_id, sf in enumerate(seg_frames):
        w_start, w_end = sf["_word_range"]
        seg_words = words[w_start:w_end]
        segments.append(
            {
                "id": seg_id,
                "start": round(sf["start_offset"] * seconds_per_frame, 4),
                "end": round(sf["end_offset"] * seconds_per_frame, 4),
                "text": sf["segment"],
                "words": seg_words,
            }
        )
    return segments, words
