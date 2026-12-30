"""The program that turns a text into phonemes, run by `text_to_phonemes.Misaki` in a process of its own, kept open.

It holds what the engine's process never loads: misaki (the `misaki-ng` package), spaCy's splitter and, through
phonemizer, the eSpeak NG library. It speaks JSON, one object a line: on its input the first line opens it, every other
line is one text; on its output one answer a line. It cuts nothing and chooses nothing: the settings are the caller's.

    <- {"words": <path of the tagger's words.json>}
    -> {"ready": {"misaki": <version>, "espeak_ng": <version>}}
    <- {"text": <str>, "language": "en-us" | "en-gb" | "cmn" | "ja" | <an eSpeak language>}
                                              Japanese also gives "dictionary", the folder of its own
                                              English may give "whole_words": true
    -> {"rows": [n][attributes][4]}           English alone: the words the container's network names, once a text
    <- {"labels": [n]}
    -> {"words": [[text, blank after, made of blanks], ...]}  in the place of "rows" where the words are asked whole
    <- {"labels": [name, ...]}
    -> {"tokens": [[text, phonemes, whitespace], ...]}   English
    -> {"phonemes": <str>}                               another language
    <- {"split": <expression>, "text": <str>}
    -> {"parts": [<str>, ...]}                the text cut by it, whole for an empty one
    -> {"refused": <sentence>}                in the place of any answer

It ends with its input, and writes in the temporary folder its caller gives it. It imports nothing of neurobrix."""
import atexit
import json
import os
import shutil
import sys
import tempfile

ENGLISH = {"en-us": False, "en-gb": True}
_ESPEAK_DATA_PATH_LIMIT = 120
MANDARIN = "cmn"
JAPANESE = "ja"


class Widths:
    """The two calls misaki's Japanese makes of `mojimoji` (0.0.13, whose wheels stop at Python 3.12 and at x86 Linux):
    the letters, digits and signs of full width in half width, and the katakana of half width in full width."""

    NARROW = {**{0xFF01 + i: 0x21 + i for i in range(94) if i not in (1, 6, 63)}, 0x3000: 0x20, 0xFFE5: 0xA5,
              0x2018: 0x60, 0x2019: 0x27, 0x201D: 0x22}
    KATAKANA = dict(zip(range(0xFF61, 0xFFA0), (
        "\u3002\u300c\u300d\u3001\u30fb\u30f2\u30a1\u30a3\u30a5\u30a7\u30a9\u30e3\u30e5\u30e7\u30c3\u30fc\u30a2\u30a4\u30a6\u30a8\u30aa"
        "\u30ab\u30ad\u30af\u30b1\u30b3\u30b5\u30b7\u30b9\u30bb\u30bd\u30bf\u30c1\u30c4\u30c6\u30c8\u30ca\u30cb\u30cc\u30cd\u30ce\u30cf"
        "\u30d2\u30d5\u30d8\u30db\u30de\u30df\u30e0\u30e1\u30e2\u30e4\u30e6\u30e8\u30e9\u30ea\u30eb\u30ec\u30ed\u30ef\u30f3\u309b\u309c")))
    MARKED = {"\uff9e": "\uff73\uff76\uff77\uff78\uff79\uff7a\uff7b\uff7c\uff7d\uff7e\uff7f\uff80\uff81\uff82\uff83\uff84\uff8a\uff8b\uff8c\uff8d\uff8e",
              "\uff9f": "\uff8a\uff8b\uff8c\uff8d\uff8e"}

    @classmethod
    def zen_to_han(cls, text, kana):
        return text.translate(cls.NARROW)

    @classmethod
    def han_to_zen(cls, text, digit, ascii):
        for mark, letters in cls.MARKED.items():
            for letter in letters:
                whole = cls.KATAKANA[ord(letter)]
                voiced = "\u30f4" if whole == "\u30a6" else chr(ord(whole) + (1 if mark == "\uff9e" else 2))
                text = text.replace(letter + mark, voiced)
        return text.translate(cls.KATAKANA)


class Tagger:
    """The splitter of spaCy's English and, in the place of the network `en_core_web_sm` carries, the container's: its
    input rows are made here, by spaCy's own strings and thinc's own hash, and its answers come back as labels."""

    whole_words = False                              # asked with each text

    def __init__(self, words, ask):
        from spacy.lang.en import English
        from spacy.lookups import Lookups
        from spacy.vocab import create_vocab
        from thinc.api import NumpyOps
        self.attributes, self.rows, self.seeds, self.labels = (words[k] for k in ("attributes", "rows", "seeds", "labels"))
        vocab = create_vocab("en", English.Defaults)
        vocab.lookups = Lookups()
        vocab.lookups.add_table("lexeme_norm", {int(k): v for k, v in words["norms"].items()})
        self.split, self.hash, self.ask = English(vocab=vocab), NumpyOps().hash, ask

    def __call__(self, text):
        import numpy as np
        doc = self.split(text)
        if len(doc) and self.whole_words:
            words = [[token.text, token.whitespace_, token.is_space] for token in doc]
            for token, name in zip(doc, self.ask({"words": words})["labels"], strict=True):
                token.tag_ = name
        elif len(doc):
            facts = doc.to_array(self.attributes).astype("uint64").reshape(len(doc), -1)
            keys = [self.hash(np.ascontiguousarray(facts[:, i]), seed) % rows
                    for i, (seed, rows) in enumerate(zip(self.seeds, self.rows))]
            named = self.ask({"rows": np.stack(keys, axis=1).tolist()})["labels"]
            for token, label in zip(doc, named, strict=True):
                token.tag_ = self.labels[label]
        return doc


def _japanese(dictionary):
    """misaki's own Japanese, with MeCab on the dictionary given: `fugashi` opens the one a package `unidic` names."""
    from types import SimpleNamespace
    sys.modules["unidic"] = SimpleNamespace(DICDIR=dictionary)
    sys.modules["mojimoji"] = SimpleNamespace(zen_to_han=Widths.zen_to_han, han_to_zen=Widths.han_to_zen)
    from misaki.cutlet import Cutlet                 # what `misaki.ja.JAG2P` calls, without the program it opens beside
    return Cutlet()


def _short_espeak_data_path(data_path):
    """Return a short path (< 120 UTF-8 bytes) to `espeak-ng-data` via a symlink in a short temp directory when
    `data_path` would exceed libespeak-ng's internal path buffer."""
    raw = str(data_path)
    if len(raw.encode("utf-8")) < _ESPEAK_DATA_PATH_LIMIT:
        return raw
    temp_base = tempfile.gettempdir()
    if len(os.path.join(temp_base, "nbx-es-12345678", "d").encode("utf-8")) < _ESPEAK_DATA_PATH_LIMIT:
        base = temp_base
    elif os.name == "posix" and os.path.isdir("/tmp") and os.access("/tmp", os.W_OK | os.X_OK):
        base = "/tmp"
    else:
        base = temp_base
    cleanup_dir = tempfile.mkdtemp(prefix="nbx-es-", dir=base)
    target_link = os.path.join(cleanup_dir, "d")
    try:
        if os.name == "posix":
            os.symlink(raw, target_link)
        else:
            os.symlink(raw, target_link, target_is_directory=True)
    except OSError:
        shutil.rmtree(cleanup_dir, ignore_errors=True)
        return raw
    atexit.register(shutil.rmtree, cleanup_dir, True)
    return target_link


def _configure_espeak_data_path(data_path=None):
    """Ensure `EspeakWrapper` and `ESPEAK_DATA_PATH` point to a short path (< 120 UTF-8 bytes) for `espeak-ng-data`."""
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    if data_path is None:
        raw = getattr(EspeakWrapper, "_ESPEAK_DATA_PATH", None)
        if not raw:
            try:
                import espeakng_loader
                raw = espeakng_loader.get_data_path()
            except ImportError:
                return None
    else:
        raw = data_path
    short = _short_espeak_data_path(raw)
    if short != raw or data_path is not None:
        EspeakWrapper.set_data_path(short)
        os.environ["ESPEAK_DATA_PATH"] = short
    return short


def _speaker(language, words, ask, dictionary):
    """The creator's converter for one language, a function of a question that gives the caller's answer."""
    from misaki import espeak
    _configure_espeak_data_path()
    if language in ENGLISH:
        from misaki import en
        british, tagger = ENGLISH[language], Tagger(words, ask)
        convert = en.G2P(british=british, fallback=espeak.EspeakFallback(british=british), unk="", nlp=tagger)

        def tokens(asked):
            tagger.whole_words = asked.get("whole_words", False)
            return {"tokens": [[t.text, t.phonemes, t.whitespace] for t in convert(asked["text"])[1]]}
        return tokens
    if language == MANDARIN:
        from misaki import zh
        convert = zh.ZHG2P(version=None)
    elif language == JAPANESE:
        convert = _japanese(dictionary)
    else:
        convert = espeak.EspeakG2P(language=language)
    return lambda asked: {"phonemes": convert(asked["text"])[0]}


def _split(pattern, text):
    """The creator's cut: an empty expression leaves the text as it is, blanks at its ends included."""
    import re
    return re.split(pattern, text.strip()) if pattern else [text]


def _versions():
    from importlib.metadata import version
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    import misaki.espeak  # noqa: F401 - it names the library of `espeakng_loader` to phonemizer
    _configure_espeak_data_path()
    return {"misaki": version("misaki-ng"), "espeak_ng": ".".join(str(n) for n in EspeakWrapper().version)}


def main():
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)                                   # what a library prints is not an answer
    questions = os.fdopen(os.dup(0), "r", encoding="utf-8")

    def say(answer):
        answers.write(json.dumps(answer) + "\n")
        answers.flush()

    def ask(question):
        say(question)
        return json.loads(questions.readline())

    try:
        with open(json.loads(questions.readline())["words"], encoding="utf-8") as f:
            words = json.load(f)
        say({"ready": _versions()})
    except Exception as exc:
        say({"refused": f"{type(exc).__name__}: {exc} (its packages are installed with neurobrix: reinstall it)"})
        return
    speakers = {}
    for line in iter(questions.readline, ""):
        asked = json.loads(line)
        try:
            if "split" in asked:
                say({"parts": _split(asked["split"], asked["text"])})
                continue
            language = asked["language"]
            if language not in speakers:
                speakers[language] = _speaker(language, words, ask, asked.get("dictionary"))
            say(speakers[language](asked))
        except Exception as exc:
            say({"refused": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
    main()
