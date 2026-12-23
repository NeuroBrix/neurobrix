"""The program that turns a text into phonemes, run by `text_to_phonemes.Misaki` in a process of its own, kept open.

It holds what the engine's process never loads: misaki (the `misaki-ng` package), spaCy's splitter and, through
phonemizer, the eSpeak NG library. It speaks JSON, one object a line: on its input the first line opens it, every other
line is one text; on its output one answer a line. It cuts nothing and chooses nothing: the settings are the caller's.

    <- {"words": <path of the tagger's words.json>}
    -> {"ready": {"misaki": <version>, "espeak_ng": <version>}}
    <- {"text": <str>, "language": "en-us" | "en-gb" | "cmn" | <an eSpeak language>}
    -> {"rows": [n][attributes][4]}           English alone: the words the container's network names, once a text
    <- {"labels": [n]}
    -> {"tokens": [[text, phonemes, whitespace], ...]}   English
    -> {"phonemes": <str>}                               another language
    -> {"refused": <sentence>}                in the place of any answer

It imports nothing of neurobrix."""
import json
import os
import sys
import tempfile

ENGLISH = {"en-us": False, "en-gb": True}
MANDARIN = "cmn"


class Tagger:
    """The splitter of spaCy's English and, in the place of the network `en_core_web_sm` carries, the container's: its
    input rows are made here, by spaCy's own strings and thinc's own hash, and its answers come back as labels."""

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
        if len(doc):
            facts = doc.to_array(self.attributes).astype("uint64").reshape(len(doc), -1)
            keys = [self.hash(np.ascontiguousarray(facts[:, i]), seed) % rows
                    for i, (seed, rows) in enumerate(zip(self.seeds, self.rows))]
            named = self.ask({"rows": np.stack(keys, axis=1).tolist()})["labels"]
            for token, label in zip(doc, named, strict=True):
                token.tag_ = self.labels[label]
        return doc


def _speaker(language, words, ask):
    """The creator's converter for one language, a function of a text that gives the caller's answer."""
    from misaki import espeak
    if language in ENGLISH:
        from misaki import en
        british = ENGLISH[language]
        convert = en.G2P(british=british, fallback=espeak.EspeakFallback(british=british), unk="", nlp=Tagger(words, ask))
        return lambda text: {"tokens": [[t.text, t.phonemes, t.whitespace] for t in convert(text)[1]]}
    if language == MANDARIN:
        import jieba
        from misaki import zh
        jieba.dt.tmp_dir = _private_folder()        # its dictionary cache is read back as code objects are: no shared folder
        convert = zh.ZHG2P(version=None)
    else:
        convert = espeak.EspeakG2P(language=language)
    return lambda text: {"phonemes": convert(text)[0]}


def _private_folder():
    import atexit
    folder = tempfile.TemporaryDirectory()
    atexit.register(folder.cleanup)
    return folder.name


def _versions():
    from importlib.metadata import version
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    import misaki.espeak  # noqa: F401 - it names the library of `espeakng_loader` to phonemizer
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
            language = asked["language"]
            if language not in speakers:
                speakers[language] = _speaker(language, words, ask)
            say(speakers[language](asked["text"]))
        except Exception as exc:
            say({"refused": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
    main()
