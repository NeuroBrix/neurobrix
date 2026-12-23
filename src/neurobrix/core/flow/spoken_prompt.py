"""What a talker reads to say a text, for both branches: the speech contract `condition_type` "prompt_embeds_plus_hidden"
(contract 2.6 `flow.speech`), in Python and numpy.

A text is cut into pieces, each written in the words its creator's voice reads. A piece is said on its own, from two rows
of tokens of one length, embedded by one table and added: the row of SOUNDS (marks, then the voice's own sound as tokens)
and the row of WORDS (the same marks, then the voice's text, the piece, its end, padding). Two places are left in the
marks for vectors: the condition (the whole question as the language model embedded it, plus its last hidden rows) and the
voice's print. A token the talker draws is a group of sound codes.

Every value is the container's, refused by name when missing."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.components.zh_verbalizer import verbalize
from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact, read_member

WHERE = "topology.json flow.speech"
CONDITION = "prompt_embeds_plus_hidden"
#: what the talker says when it drew nothing but its end
NO_SOUND = (0, 0, 0)

_CHINESE = re.compile("[\u4e00-\u9fff]")
_COUNTED = re.compile("[\u4e00-\u4e27\u4e29-\u4e3e\u4e42-\u9fa4]")
_CLOSING = "\uff01\uff1f\uff0c\u3002!?,."
_PAUSES = "\uff01\uff1f\uff0c\u3002!?,"


def answers_a_whole_prompt(speech: Optional[Mapping[str, Any]]) -> bool:
    """Whether the container's speech leg is conditioned on the whole question (this module's contract)."""
    return (speech or {}).get("condition_type") == CONDITION


def says_a_given_text(speech: Optional[Mapping[str, Any]], resolved: Mapping[str, Any]) -> bool:
    """Whether a request for speech gives the voice of a sound to a model of this contract: the voice then says the prompt
    as it is, and the language model does not run."""
    from neurobrix.core.flow.audio_utils import reference_audio_path
    from neurobrix.core.flow.base import requests_speech
    return (answers_a_whole_prompt(speech) and requests_speech(resolved.get("global.mode"))
            and reference_audio_path(dict(resolved)) is not None)


def language_of(text: str) -> str:
    """The key of `speaker_by_language` a text is said in."""
    return "zh" if _CHINESE.search(text) else "en"


# -- the pieces of a text ---------------------------------------------------------------------------------------------

def _line_end(held: List[str], word: str) -> List[str]:
    """What a word that ends a line adds to those `held`."""
    if not held:
        return []
    if _CHINESE.search("".join(held)):
        return ["\uff0c"] if _CHINESE.match(held[-1][-1:]) else []
    return [word[:-1] + "." if re.search("[a-zA-Z]", word[-2:-1]) else word[:-1]]


def _sentences(words: Sequence[str], first_min: int, next_min: int) -> List[str]:
    """`words` (the characters of a Chinese text, the words of another) gathered until a mark closes enough of them:
    `first_min` for the first sentence, `next_min` for the others."""
    said: List[List[str]] = []
    held: List[str] = []
    for word in words:
        full = len(held) >= (min(first_min, next_min) if said else first_min)
        if full and (word[-1] in _PAUSES or word[-1] == "." and not re.search("[0-9]", held[-1][-1:])):
            held.append(word)
        elif word[-1] == "\n":
            held += _line_end(held, word)
            full = len(held) >= (min(first_min, next_min) if said else first_min)
        else:
            held += [word] if word != " " else []
            full = False
        if full:
            said.append(held)
            held = []
    if re.search("[a-zA-Z\u4e00-\u9fff1-9]", "".join(held)):
        said.append(held)
    return [("" if _CHINESE.search("".join(words)) else " ").join(words) for words in said]


def _closed_parts(text: str, mark: str) -> List[str]:
    """The parts of `text` between two `mark`s, without their outer spaces, each closed by a mark."""
    parts = [part for part in (raw.strip() for raw in text.split(mark)) if part]
    return [part if part[-1] in _CLOSING else part + mark for part in parts]


def _fitted(text: str, longest: int, tail_min: int) -> List[str]:
    """`text`, already in words, cut into pieces of at most `longest` signs at its marks; an end shorter than `tail_min`
    after a closed sentence stands alone."""
    if len(text) <= longest:
        return [text]
    count = lambda part: len(_COUNTED.findall(part))
    pieces: List[str] = []
    for sentence in _closed_parts(text.replace(".", "\u3002").replace(",", "\uff0c"), "\u3002"):
        for part in _closed_parts(sentence, "\uff0c"):
            part = part.replace("\u3002\uff0c", "\u3002")
            step = longest if count(part) > longest else len(part)
            for cut in (part[at:at + step] for at in range(0, len(part), step)):
                alone = not pieces or len(pieces[-1]) + count(cut) > longest or (
                    pieces[-1].endswith("\u3002") and count(cut) < tail_min)
                if alone:
                    pieces.append(cut.lstrip("\uff0c") if pieces else cut)
                else:
                    pieces[-1] += cut
    return pieces


def spoken_pieces(speech: Mapping[str, Any], text: str) -> List[str]:
    """`text` as the voice reads it, one string per piece said on its own, by the container's `sentences` and
    `text_rules`. A text with nothing to say is refused."""
    cut, where = read_fact(speech, "sentences", where=WHERE, kind=dict), f"{WHERE}.sentences"
    read_fact(cut, "rule", where=where, kind=str, allowed=("count_then_punctuation",))
    first, following, longest, tail = (read_count(cut, key, where) for key in ("first_min", "next_min", "max_length", "tail_min_length"))
    rules, where = read_fact(speech, "text_rules", where=WHERE, kind=dict), f"{WHERE}.text_rules"
    read_fact(rules, "brick", where=where, kind=str, allowed=("zh_verbalizer",))
    groups = read_fact(rules, "postprocess", where=where, kind=list)
    pieces = []
    for sentence in _sentences(text if _CHINESE.search(text) else text.split(), first, following):
        words = verbalize(sentence.replace("\n", " "), groups).replace("\u3002\uff0c", "\u3002")
        pieces += [piece[1:] if piece.startswith("\uff0c") else piece for piece in _fitted(words, longest, tail)]
    pieces = [piece for piece in pieces if piece]              # a sentence of signs alone leaves nothing to read
    if not pieces:
        raise RuntimeError(f"ZERO FALLBACK: nothing to say in the text {text!r}: it holds no word its voice reads.")
    return pieces


# -- the two rows -----------------------------------------------------------------------------------------------------

class Rows(NamedTuple):
    """`sounds` and `words`, the two rows of tokens; `condition`, the place its vectors begin at; `speaker`, the place of
    the voice's print."""
    sounds: List[int]
    words: List[int]
    condition: int
    speaker: int


def talker_rows(speech: Mapping[str, Any], heard: int, voice: Sequence[int], voice_words: Sequence[int],
                piece: Sequence[int]) -> Rows:
    """The rows that make the talker say `piece` (its tokens) in the voice whose sound is the tokens `voice` and whose
    words are `voice_words`, conditioned on `heard` vectors (0: on none)."""
    layout, where = read_fact(speech, "prompt_layout", where=WHERE, kind=dict), f"{WHERE}.prompt_layout"
    marks = {key: read_fact(layout, key, where=where, kind=list) for key in ("before_condition", "after_condition", "after_speaker")}
    one = {key: read_fact(layout, key, where=where, kind=int)
           for key in ("condition_pad_id", "speaker_pad_id", "audio_start_id", "text_eos_id", "text_pad_id")}
    padding = len(voice) - len(voice_words) - len(piece)
    if padding < 0:
        raise RuntimeError(f"ZERO FALLBACK: a piece of the text is too long for this voice: its sound leaves room for "
                           f"{len(voice) - len(voice_words)} tokens and the piece has {len(piece)}. A longer sound of the "
                           f"voice, with its text, leaves more.")
    before = [*marks["before_condition"], *[one["condition_pad_id"]] * heard, *marks["after_condition"]]
    opening = [*before, one["speaker_pad_id"], *marks["after_speaker"]]
    return Rows([*opening, one["audio_start_id"], *voice],
                [*opening, *voice_words, *piece, one["text_eos_id"], *[one["text_pad_id"]] * padding],
                len(marks["before_condition"]), len(before))


def print_dtype(speech: Mapping[str, Any]) -> str:
    """The dtype the voice's print is rounded to before its projection (`speaker_print_dtype`, contract amendment 40)."""
    return read_fact(speech, "speaker_print_dtype", where=WHERE, kind=str, allowed=("bfloat16",))


# -- the draw and its codes -------------------------------------------------------------------------------------------

def talker_choices(speech: Mapping[str, Any], logits: np.ndarray, step: int) -> np.ndarray:
    """The logits [V] the talker's token of `step` is drawn from: the `top_k` highest, then, before `min_new_token`
    tokens, without the end (the end counts among the k, so one less is left). A sampling the creator does not make is
    written null; the engine makes no other for this contract."""
    said, where = read_fact(speech, "talker_sampling", where=WHERE, kind=dict), f"{WHERE}.talker_sampling"
    for key in ("temperature", "top_p", "repetition_penalty"):
        if read_fact(said, key, where=where, kind=float, nullable=True) is not None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {said[key]}; the talker of a whole "
                                  f"prompt draws by top_k alone.")
    kept = min(read_count(said, "top_k", where), logits.size)
    choices = np.where(logits < np.partition(logits, -kept)[-kept], -np.inf, logits)
    if step < read_fact(speech, "min_new_token", where=WHERE, kind=int):
        choices[read_fact(speech, "codec_eos_token_id", where=WHERE, kind=int)] = -np.inf
    return choices


class CodeGroups:
    """A talker's tokens and the sound codes they group (`code_grouping`): each code is written as a sign of a text, and
    the module's tokenizer writes that text in tokens."""

    def __init__(self, speech: Mapping[str, Any], cache_path):
        block, where = read_fact(speech, "code_grouping", where=WHERE, kind=dict), f"{WHERE}.code_grouping"
        self._offset = read_fact(block, "offset", where=where, kind=int)
        self._folder = Path(cache_path) / "modules" / read_fact(block, "tokenizer", where=where, kind=str)
        self._tokenizer, self._signs = _grouping_module(str(self._folder))
        self._codes = {sign: code for code, sign in self._signs.items()}

    def tokens_of(self, codes: Sequence[int]) -> List[int]:
        """The tokens that write `codes`."""
        unwritten = sorted({int(code) for code in codes} - set(self._signs))
        if unwritten:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {self._folder}/char_mapping.json writes no sign for the "
                                  f"sound codes {unwritten[:5]}.")
        return [i + self._offset for i in self._tokenizer.encode("".join(self._signs[int(code)] for code in codes)).ids]

    def codes_of(self, tokens: Sequence[int]) -> List[int]:
        """The codes the talker's `tokens` say; none at all is `NO_SOUND`."""
        signs = [self._tokenizer.decode([int(token) - self._offset], skip_special_tokens=True).replace(" ", "") for token in tokens]
        lost = sorted({int(token) for token, text in zip(tokens, signs) if set(text) - self._codes.keys()}
                      | {int(token) for token in tokens if not 0 <= token - self._offset < self._tokenizer.get_vocab_size()})
        if lost:
            raise RuntimeError(f"ZERO FALLBACK: the talker drew the tokens {lost[:5]}, which group no sound codes "
                               f"({self._folder}).")
        return [self._codes[sign] for text in signs for sign in text] or list(NO_SOUND)


@lru_cache(maxsize=2)
def _grouping_module(folder: str) -> Tuple[Any, Dict[int, str]]:
    from neurobrix.core.module.tokenizer.json_bpe import PyTokenizer
    signs = {int(code): sign for code, sign in read_member(Path(folder) / "char_mapping.json").items()}
    return PyTokenizer(read_member(Path(folder) / "tokenizer.json")), signs


# -- a text said in a voice -------------------------------------------------------------------------------------------

def spoken_answer(tokenizer, generated_ids: Sequence[int]) -> str:
    """The text of an answer as its voice says it: without the language model's marks, nor any hyphen."""
    return tokenizer.decode([int(i) for i in generated_ids], skip_special_tokens=True).replace("-", "")


class TalkerText:
    """`text` said in a voice of the container `ctx` runs: `pieces`, each said on its own (`rows`), and the sound codes
    of what the talker drew (`codes_of`). `speaker` is the container's voice, None for the one of the request's sound,
    whose words the request gives; `voice` holds the sound codes of that voice."""

    def __init__(self, ctx, speech: Mapping[str, Any], text: str, speaker: Optional[str], voice: Sequence[int]):
        self._speech, self._groups = speech, CodeGroups(speech, ctx.pkg.cache_path)
        self.pieces = [_written(ctx, speech, piece) for piece in spoken_pieces(speech, text)]
        self._voice = self._groups.tokens_of(voice)
        self._words = _written(ctx, speech, _words_of(speech, speaker, ctx.variable_resolver.resolved))
        self.pad_id = read_fact(speech["prompt_layout"], "text_pad_id", where=f"{WHERE}.prompt_layout", kind=int)
        self.codes_of = self._groups.codes_of

    def rows(self, piece: Sequence[int], heard: int) -> Rows:
        return talker_rows(self._speech, heard, self._voice, self._words, piece)


def _words_of(speech: Mapping[str, Any], speaker: Optional[str], resolved: Mapping[str, Any]) -> str:
    if speaker is not None:
        texts = read_fact(speech, "speaker_texts", where=WHERE, kind=dict)
        return read_fact(texts, speaker, where=f"{WHERE}.speaker_texts", kind=str)
    words = resolved.get("global.reference_text")
    if not words:
        raise RuntimeError("ZERO FALLBACK: a voice is copied from its sound and the words said in it: pass --reference-text.")
    return str(words)


def _written(ctx, speech: Mapping[str, Any], text: str) -> List[int]:
    """`text` in the talker's own tokens (`flow.speech.tokenizer`)."""
    name = read_fact(speech, "tokenizer", where=WHERE, kind=str)
    if ctx.modules.get(name) is None:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE} 'tokenizer' names '{name}' and the container holds no "
                              f"such module.")
    return [int(i) for i in ctx.modules[name].encode(text, padding=False, add_special_tokens=False)]
