"""How a Whisper-class model writes down a recording, for both branches - numpy and the standard library alone.

The creator's own program (openai/whisper `transcribe.py` and `decoding.py`), whole: the recording is read in windows of
one length, each decoded WITH timestamps after the text already written, decoded again at the next temperature when it
came out repetitive or unlikely, skipped when nobody speaks, and the next window starts at the end of the last complete
segment. The flow of each branch gives three tensor operations (`Decoder`); every rule is here, once.

Every number is the container's (contract 2.7.3 to 2.7.5): the `transcription` block, the start and suppressed tokens,
the languages. The mel frames per timestamp come from the run: the window's frames over the encoder's."""
from __future__ import annotations

import zlib
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple

import numpy as np

from neurobrix import decode_progress, decode_stop
from neurobrix.core.config.container_contract import read_fact

_NEG = -float("inf")
_WHERE = "runtime/defaults.json"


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
    compression_ratio_threshold: float
    logprob_threshold: float
    no_speech_threshold: float
    no_speech: int
    keeps_text: bool
    previous: int
    previous_max: int
    previous_max_temperature: float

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


def rules_of(defaults: Mapping[str, Any], asked: Mapping[str, Any], tokenizer) -> Rules:
    """The rules the container declares, with the language, the task, the temperature and the repetition penalty the
    request asks for (`asked`, the resolved `global.*` inputs)."""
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
    start, languages = start_tokens(defaults, no_timestamps, language=asked.get("global.language"),
                                    task=asked.get("global.task"), tokenizer=tokenizer)
    temperature = asked.get("global.temperature")
    temperatures = ((fact("temperature", float), *said("retry_temperatures", list)) if temperature is None
                    else (temperature,))                    # one the user chose is alone: no retry
    return Rules(
        start=start, languages=languages, eos=facts.require("eos_token_id"), no_timestamps=no_timestamps,
        suppress=np.asarray(fact("suppress_tokens", list), dtype=np.int64),
        begin_suppress=np.asarray(fact("begin_suppress_tokens", list), dtype=np.int64),
        max_initial_timestamp=fact("max_initial_timestamp_index", int), max_tokens=int(decode_bound(fact("max_tokens", int))),
        positions=facts.require("model_max_length"), temperatures=tuple(float(t) for t in temperatures),
        repetition_penalty=float(sampling_value(asked, defaults, "repetition_penalty", "encoder_decoder")),
        compression_ratio_threshold=said("compression_ratio_threshold", float),
        logprob_threshold=said("logprob_threshold", float), no_speech_threshold=said("no_speech_threshold", float),
        no_speech=said("no_speech_token_id", int), keeps_text=said("condition_on_previous_text", bool),
        previous=said("previous_text_token_id", int), previous_max=said("previous_text_max_tokens", int),
        previous_max_temperature=said("previous_text_max_temperature", float))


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

    def begin(self) -> None:
        """Start a sequence of the decoder: nothing of the one before is kept."""

    def logits(self, ids: Sequence[int], at: Sequence[int]) -> np.ndarray:
        """The float32 rows of logits at the positions `at` of the sequence `ids`, which grows from one call to the next."""

    def draw(self, row: np.ndarray, temperature: float) -> int:
        """One token of `softmax(row / temperature)`."""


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
        if before_was_stamp:        # a segment starts: text follows
            row[first:] = _NEG
        else:                       # a segment ends: no text follows
            row[:rules.eos] = _NEG
    stamps = [t for t in sampled if t >= first]
    if stamps:                      # a segment has a length: its end is past its start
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


def decode_once(decoder: Decoder, rules: Rules, start: Sequence[int], before: Sequence[int], temperature: float,
                tokenizer) -> Attempt:
    """One window decoded at one temperature, after the text `before` it (`[previous, its last tokens, start]`)."""
    prompt = [*((rules.previous, *before[-rules.previous_max:]) if before else ()), *start]
    ids, total, silence = list(prompt), 0.0, 0.0
    decoder.begin()
    for step in range(rules.max_tokens):
        at = [len(ids) - 1] if step else [len(prompt) - len(start), len(prompt) - 1]
        rows = decoder.logits(ids, at)
        if not step:                # before any rule, where the text starts
            silence = float(np.exp(_log_softmax(rows[0])[rules.no_speech]))
        row = np.array(rows[-1], dtype=np.float32)
        _penalize(row, ids, rules.repetition_penalty)
        apply_logit_rules(row, ids[len(prompt):], rules)
        token = int(row.argmax()) if temperature == 0 else int(decoder.draw(row, temperature))
        total += float(_log_softmax(row)[token])      # the temperature moves the draw, never the likelihood
        ids.append(token)
        decode_progress.record(step, step + 1, token, token == rules.eos)
        if token == rules.eos or len(ids) > rules.positions or decode_stop.requested(step + 1):
            break
    tokens = [t for t in ids[len(prompt):] if t != rules.eos]
    return Attempt(tokens, temperature, total / (len(tokens) + 1), silence,
                   compression_ratio(written(tokens, rules, tokenizer).strip()))


def missed(attempt: Attempt, rules: Rules) -> bool:
    """Whether a window came out repetitive or unlikely, and is no silence."""
    unlikely = attempt.avg_logprob < rules.logprob_threshold
    if unlikely and attempt.no_speech_prob > rules.no_speech_threshold:
        return False
    return unlikely or attempt.compression_ratio > rules.compression_ratio_threshold


def nobody_speaks(attempt: Attempt, rules: Rules) -> bool:
    """Whether a window is passed over: silent, and its text no likelier than the threshold."""
    return attempt.no_speech_prob > rules.no_speech_threshold and not attempt.avg_logprob > rules.logprob_threshold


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
    decoder.begin()
    row = decoder.logits([rules.start[0]], [0])[0]
    return max(rules.languages.values(), key=lambda token: row[token])


def transcribe(decoder: Decoder, sound: Mapping[str, Any], rules: Rules, tokenizer, *, prompt: Optional[str] = None,
               log: Callable[[str], None] = lambda line: None) -> Tuple[List[int], str]:
    """(the tokens written, their text) of a whole recording (`mel_dsp.whisper_sound`). `prompt`: a text the first
    window is decoded after, as if it had just been written."""
    from neurobrix.core.module.audio.mel_dsp import whisper_window
    start, heard, frames = rules.start, None, 0
    if rules.languages is not None:
        heard = sound["mel"][:, :sound["frames"]]
        frames = decoder.encode(heard)
        start = (start[0], language_of(decoder, rules), *start[2:])
        log(f"language token {start[1]}")
    tokens: List[int] = list(tokenizer.encode(" " + prompt.strip(), add_special_tokens=False)) if prompt else []
    given, kept_from = len(tokens), 0
    seek, content = 0, sound["content"]
    while seek < content:
        mel, size = whisper_window(sound, seek)
        if heard is None or not np.array_equal(mel, heard):
            heard, frames = mel, decoder.encode(mel)
        stride = _frames_a_stamp(sound["frames"], frames)
        for temperature in rules.temperatures:
            attempt = decode_once(decoder, rules, start, tokens[kept_from:], temperature, tokenizer)
            if decode_stop.honoured_at() is not None or not missed(attempt, rules):
                break
        log(f"window at frame {seek}: {len(attempt.tokens)} tokens at temperature {attempt.temperature}, average "
            f"log-probability {attempt.avg_logprob:.3f}, no speech {attempt.no_speech_prob:.3f}, compression "
            f"{attempt.compression_ratio:.2f}")
        if nobody_speaks(attempt, rules):
            seek += size
        else:
            segments, advance = segments_of(attempt.tokens, rules.timestamps)
            paired = len(segments) > 1 or advance is not None
            for segment in segments:
                if _says_something(segment, paired, rules, tokenizer):
                    tokens.extend(segment)
            seek += size if advance is None else advance * stride
            if not rules.keeps_text or attempt.temperature > rules.previous_max_temperature:
                kept_from = len(tokens)
        if decode_stop.honoured_at() is not None:
            break                   # no further window is decoded
    return tokens[given:], written(tokens[given:], rules, tokenizer)


def _frames_a_stamp(mel_frames: int, encoder_frames: int) -> int:
    """The mel frames one stamp stands for."""
    if encoder_frames <= 0 or mel_frames % encoder_frames:
        raise RuntimeError(f"ZERO FALLBACK: a window of {mel_frames} mel frames is no whole multiple of the "
                           f"{encoder_frames} frames its encoder gives.")
    return mel_frames // encoder_frames
