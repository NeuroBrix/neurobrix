"""The programs a Chinese and a Japanese text go through before some speech models, run by `language_steps` in a process of
its own, kept open: spacy-pkuseg, which cuts Chinese into words, and pykakasi (GPL-3.0), which gives the kana of Japanese.
The engine's process loads neither. It speaks JSON, one object a line:

    -> {"ready": {"spacy_pkuseg": <version>, "pykakasi": <version>}}
    <- {"cut": <str>, "model": <the folder of spacy-pkuseg's model>}
    -> {"words": [<str>, ...]}
    <- {"kana": <str>}
    -> {"pieces": [[as written, in hiragana], ...]}
    -> {"refused": <sentence>}                in the place of any answer

It ends with its input. It imports nothing of neurobrix."""
import json
import os
import sys


def _cutter(model):
    from spacy_pkuseg import pkuseg
    return pkuseg(model).cut


def _reader():
    import pykakasi
    convert = pykakasi.kakasi().convert
    return lambda text: [[piece["orig"], piece["hira"]] for piece in convert(text)]


def main():
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)                                   # what a library prints is not an answer
    questions = os.fdopen(os.dup(0), "r", encoding="utf-8")

    def say(answer):
        answers.write(json.dumps(answer) + "\n")
        answers.flush()

    try:
        from importlib.metadata import version
        say({"ready": {"spacy_pkuseg": version("spacy-pkuseg"), "pykakasi": version("pykakasi")}})
    except Exception as exc:
        say({"refused": f"{type(exc).__name__}: {exc} (its packages are installed with neurobrix: reinstall it)"})
        return
    held = {}
    for line in iter(questions.readline, ""):
        asked = json.loads(line)
        try:
            if "cut" in asked:
                if "cut" not in held:
                    held["cut"] = _cutter(asked["model"])
                say({"words": list(held["cut"](asked["cut"]))})
            else:
                if "kana" not in held:
                    held["kana"] = _reader()
                say({"pieces": held["kana"](asked["kana"])})
        except Exception as exc:
            say({"refused": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
    main()
