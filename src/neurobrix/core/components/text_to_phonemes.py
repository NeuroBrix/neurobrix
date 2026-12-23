"""From a text to the phonemes a voice model reads: the engine's text brick (container contract 2.6
`flow.text_front_end`), for both branches.

The words, the numbers, the lexicon and the letters of an unknown word are misaki's and eSpeak NG's, the programs the
model's creator calls, installed with the engine and run in a process of their own (`misaki_process`); the nature of each
English word is named by a network of the container, which the branch runs. The container says which versions decide,
which languages it serves and how a long text is cut into segments; every one of them is refused by its name when it is
absent. Pure Python: no tensor passes here."""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import neurobrix
from neurobrix.core.components import dictionaries
from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact, read_member

#: contract 2.6 `languages`, the letter the creator gives a language -> the name the programs know it by
LANGUAGES = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "j": "ja", "p": "pt-br", "z": "cmn"}
ENGLISH = ("a", "b")
#: the tokens a segment is closed in: one mark before its phonemes, one after
ENDS = 2
#: the member of `flow.text_front_end` that names the tagger a request may choose
TRANSFORMER = "transformer_tagger"
#: how long an answer of the process is waited for: its first one loads a language
PATIENCE = 60.0
#: how long the process is left to end by itself, once nothing more is asked of it
FAREWELL = 5.0

#: the words of a text, as their rows (`tagger`) or as `[text, blank after, made of blanks]` -> what each one is named
Tag = Callable[[List[List[Any]]], Sequence[Any]]


class Word(NamedTuple):
    """An English word or mark: how it is written, its phonemes ("" for none), whether a blank follows it."""
    text: str
    phonemes: str
    space: bool


class Segment(NamedTuple):
    """What is spoken at once: the text read, None where the request gave phonemes, its phonemes, and its words where the
    language gives them one by one."""
    text: Optional[str]
    phonemes: str
    words: Tuple[Word, ...] = ()


class FrontEnd(NamedTuple):
    """The container's settings: the `versions` of the programs that decide of the phonemes and the dictionary of
    each language that is read with one, the letters of its `languages`, how a text is cut, the `tagger` component
    with the path of its words, and the one a request may choose in its place (None: the container has none)."""
    versions: Dict[str, str]
    dictionaries: Dict[str, str]
    languages: Tuple[str, ...]
    split_pattern: str
    max_phonemes: int
    cut_marks: Tuple[str, ...]
    cut_closers: Tuple[str, ...]
    chunk_chars: int
    tagger: str
    words: Path
    transformer_tagger: Optional[str]


def _strings(member: Mapping[str, Any], key: str, where: str) -> Tuple[str, ...]:
    value = read_fact(member, key, where=where, kind=list)
    if not value or not all(isinstance(v, str) and v for v in value):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {value!r}; it is a list of texts.")
    return tuple(value)


def front_end_of(topology: Mapping[str, Any], cache_path: Any) -> FrontEnd:
    """The settings `flow.text_front_end` states."""
    where = "topology.json flow.text_front_end"
    flow = read_fact(topology, "flow", where="topology.json", kind=dict)
    block = read_fact(flow, "text_front_end", where="topology.json flow", kind=dict)
    read_fact(block, "brick", where=where, kind=str, allowed=("misaki",))
    versions = read_fact(block, "versions", where=where, kind=dict)
    languages = _strings(block, "languages", where)
    unknown = sorted(set(languages) - set(LANGUAGES))
    if unknown:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'languages' names {unknown}; this engine's text "
                              f"brick reads {sorted(LANGUAGES)}.")
    tagger = read_fact(block, "tagger", where=where, kind=str)
    return FrontEnd(
        versions={key: read_fact(versions, key, where=f"{where} versions", kind=str) for key in ("misaki", "espeak_ng")},
        dictionaries=dict(zip((letter for letter in dictionaries.OF_LANGUAGE if letter in languages),
                              dictionaries.asked_by(topology))),
        languages=languages,
        split_pattern=read_fact(block, "split_pattern", where=where, kind=str),
        max_phonemes=read_count(block, "max_phonemes", where), cut_marks=_strings(block, "cut_marks", where),
        cut_closers=_strings(block, "cut_closers", where), chunk_chars=read_count(block, "chunk_chars", where),
        tagger=tagger, words=Path(cache_path) / "components" / tagger / "words.json",
        transformer_tagger=block.get(TRANSFORMER) and read_fact(block, TRANSFORMER, where=where, kind=str))


def tagger_asked(asked: Optional[str], facts: FrontEnd) -> str:
    """The component that names the words of a request: the one `--tagger` chooses, else the creator's own choice."""
    if asked in (None, "", "default"):
        return facts.tagger
    if asked != "transformer":
        raise RuntimeError(f"ZERO FALLBACK: --tagger {asked!r}: it is default or transformer.")
    if facts.transformer_tagger is None:
        raise RuntimeError(f"ZERO FALLBACK: --tagger transformer: topology.json flow.text_front_end states no "
                           f"'{TRANSFORMER}', the component that names the words this way.")
    return facts.transformer_tagger


def split_pattern_asked(pattern: str) -> str:
    """`--split-pattern` once it is known to be an expression; "" cuts nothing."""
    try:
        re.compile(pattern)
    except re.error as wrong:
        raise RuntimeError(f"ZERO FALLBACK: --split-pattern {pattern!r} is no regular expression: {wrong}.") from None
    return pattern


def longest_segment(topology: Mapping[str, Any], cache_path: Any) -> Optional[int]:
    """The ids of the longest segment a model that reads phonemes speaks at once, its phonemes between two pads; None for
    any other model. A plan is made at that length: a request's own segments are known only by the network that reads its
    words."""
    if (topology.get("flow") or {}).get("text_front_end") is None:
        return None
    return front_end_of(topology, cache_path).max_phonemes + ENDS


def language_asked(asked: str, facts: FrontEnd) -> str:
    """The letter of the language named (`fr-fr`, or its letter). A language read with a dictionary that is not installed
    is refused with the command that installs it."""
    letter = _letter_asked(asked, facts)
    if letter in facts.dictionaries:
        dictionaries.installed(facts.dictionaries[letter])
    return letter


def _letter_asked(asked: str, facts: FrontEnd) -> str:
    letter = {name: letter for letter, name in LANGUAGES.items()}.get(str(asked).lower(), str(asked).lower())
    if letter not in facts.languages:
        served = ", ".join(f"{LANGUAGES[known]} ({known})" for known in facts.languages)
        raise RuntimeError(f"ZERO FALLBACK: --language {asked!r}: this model speaks {served}.")
    return letter


def _listen(lines, answers: queue.Queue) -> None:
    for line in lines:
        answers.put(line)
    answers.put(None)


def _ended(process: subprocess.Popen, folder: tempfile.TemporaryDirectory) -> None:
    """The process ends when it is asked nothing more, killed if it does not; what its programs wrote goes with it."""
    try:
        process.stdin.close()
    except OSError:
        pass                                         # it has ended before its last question was read
    try:
        process.wait(FAREWELL)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    folder.cleanup()


class Misaki:
    """The process that holds the creator's programs: opened once, it ends with this object. They write in a folder of its
    own (eSpeak NG's library is copied there, a dictionary cache read back as code objects are), never in a shared one."""

    def __init__(self, facts: FrontEnd, patience: float = PATIENCE):
        self._patience, self._answers, self._dictionaries = patience, queue.Queue(), facts.dictionaries
        self._refuse_a_table_the_programs_cannot_read(facts.words)
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        folder = tempfile.TemporaryDirectory(prefix="neurobrix-phonemes-")
        self._process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("misaki_process.py"))],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, encoding="utf-8", **flags,
                                         env={**os.environ, **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), folder.name)})
        self.close = weakref.finalize(self, _ended, self._process, folder)
        threading.Thread(target=_listen, args=(self._process.stdout, self._answers), daemon=True).start()
        found = self._asked({"words": str(facts.words)})["ready"]
        for name, wanted in facts.versions.items():
            if re.sub(r"\.post\d+$", "", found[name]) != wanted:
                self.close()
                raise RuntimeError(f"ZERO FALLBACK: the phonemes of this model are those of {name} {wanted}, and {name} "
                                   f"{found[name]} is installed; it is installed with neurobrix: reinstall it.")

    @staticmethod
    def _refuse_a_table_the_programs_cannot_read(words: Path) -> None:
        member, where = read_member(words), f"components/{words.parent.name}/words.json"
        for key, kind in (("attributes", list), ("rows", list), ("seeds", list), ("labels", list), ("norms", dict)):
            if not read_fact(member, key, where=where, kind=kind):
                raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' is empty.")
        if not len(member["attributes"]) == len(member["rows"]) == len(member["seeds"]):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} states {len(member['attributes'])} attributes, "
                                  f"{len(member['rows'])} tables and {len(member['seeds'])} seeds.")

    def _asked(self, question: Mapping[str, Any]) -> Dict[str, Any]:
        try:
            if self.is_open:
                self._process.stdin.write(json.dumps(question) + "\n")
                self._process.stdin.flush()
        except OSError:
            pass                                     # it has ended: what it said last is read below
        try:
            line = self._answers.get(timeout=self._patience)
        except queue.Empty:
            self.close()
            raise RuntimeError(f"ZERO FALLBACK: the text-to-phoneme program did not answer in {self._patience:.0f} "
                               f"seconds.") from None
        if line is None:
            self._answers.put(None)                   # the next question is told the same
            self.close()
            raise RuntimeError(f"ZERO FALLBACK: the text-to-phoneme program ended (exit code {self._process.wait()}); it "
                               f"needs the packages installed with neurobrix {neurobrix.__version__}: reinstall it.")
        answer = json.loads(line)
        if "refused" in answer:
            raise RuntimeError(f"ZERO FALLBACK: the text-to-phoneme program refused: {answer['refused']}")
        return answer

    def split(self, text: str, pattern: str) -> List[str]:
        """`text` cut by the expression of a request: one that never ends stops this process, not the engine's."""
        return self._asked({"split": pattern, "text": text})["parts"]

    def read(self, text: str, language: str, tag: Tag, whole_words: bool = False) -> Dict[str, Any]:
        """`text` in the language of the letter `language`: `{"tokens": [[text, phonemes, whitespace], ...]}` for
        English, whose words `tag` names from their rows, or from themselves with `whole_words`; `{"phonemes": str}`
        for another."""
        question = {"text": text, "language": LANGUAGES[language], **({"whole_words": True} if whole_words else {})}
        if language in self._dictionaries:
            question["dictionary"] = str(dictionaries.installed(self._dictionaries[language]))
        answer = self._asked(question)
        asked = next((kind for kind in ("rows", "words") if kind in answer), None)
        if asked:
            try:
                labels = [(int if asked == "rows" else str)(label) for label in tag(answer[asked])]
            except BaseException:
                self.close()                          # it waits for the labels: the next text would be read as them
                raise
            answer = self._asked({"labels": labels})
        return answer

    @property
    def is_open(self) -> bool:
        return self._process.poll() is None


def given_phonemes(phonemes: str, facts: FrontEnd) -> Segment:
    """The one segment of a request that gives its phonemes, refused past what the model reads."""
    if len(phonemes) > facts.max_phonemes:
        raise RuntimeError(f"ZERO FALLBACK: --phonemes: {len(phonemes)} phonemes were given and this model speaks "
                           f"{facts.max_phonemes} at most at once.")
    return Segment(None, phonemes)


def segments(text: str, language: str, facts: FrontEnd, read: Callable[[str], Dict[str, Any]],
             parts: Optional[Sequence[Optional[str]]] = None) -> Iterator[Segment]:
    """The segments of `text`, in order, none longer than the model reads; `read` is `Misaki.read` for this language,
    `parts` the text as the request had it cut, None for the model's own cut. The creator's own rules (hexgrad/kokoro
    `kokoro/pipeline.py` `__call__`, `en_tokenize`)."""
    for part in re.split(facts.split_pattern, text.strip()) if parts is None else parts:
        if not (part and part.strip()):
            continue
        if language in ENGLISH:
            found = _english_segments(read(part)["tokens"], facts)
        else:
            found = (Segment(chunk, read(chunk)["phonemes"]) for chunk in _chunks(part, facts.chunk_chars))
        for segment in found:
            if segment.phonemes:
                yield Segment(segment.text, segment.phonemes[:facts.max_phonemes], segment.words)


def _chunks(text: str, limit: int) -> List[str]:
    """A text of another language than English, cut after its sentences into pieces of `limit` characters; a sentence
    longer than that stays whole."""
    parts, chunks, current = re.split(r"([.!?]+)", text), [], ""
    for i in range(0, len(parts), 2):
        sentence = "".join(parts[i:i + 2])
        if len(current) + len(sentence) <= limit:
            current += sentence
        else:
            chunks.append(current)
            current = sentence
    return [chunk.strip() for chunk in (*chunks, current) if chunk.strip()]


def _spoken(words: Sequence[Word]) -> str:
    return "".join(w.phonemes + (" " if w.space else "") for w in words).strip()


def _said(words: Sequence[Word]) -> Segment:
    return Segment("".join(w.text + (" " if w.space else "") for w in words).strip(), _spoken(words), tuple(words))


def _english_segments(tokens: Sequence[Sequence[Optional[str]]], facts: FrontEnd) -> Iterator[Segment]:
    """English words gathered up to the model's length; a segment that would pass it is cut after the strongest
    punctuation it holds."""
    held: List[Word] = []
    count = 0
    for text, phonemes, space in tokens:
        word = Word(text, phonemes or "", bool(space))
        said = word.phonemes + (" " if space else "")
        if count + len(said.rstrip()) > facts.max_phonemes:
            cut = _cut(held, count + len(said.rstrip()), facts)
            yield _said(held[:cut])
            held = held[cut:]
            count = len(_spoken(held))
            if not held:
                said = said.lstrip()
        held.append(word)
        count += len(said)
    if held:
        yield _said(held)


def _cut(tokens: Sequence[Word], count: int, facts: FrontEnd) -> int:
    for marks in facts.cut_marks:
        last = next((i for i in range(len(tokens) - 1, -1, -1) if tokens[i].phonemes in set(marks)), None)
        if last is None:
            continue
        cut = last + 1
        if cut < len(tokens) and tokens[cut].phonemes in facts.cut_closers:
            cut += 1
        if count - len(_spoken(tokens[:cut])) <= facts.max_phonemes:
            return cut
    return len(tokens)
