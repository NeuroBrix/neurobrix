"""The program that writes the stresses of a Russian text, run by `language_steps` in a process of its own, kept open: the
tool of github.com/Vuizur/add-stress-to-epub (AGPL-3.0), whole and unmodified, and the packages it asks for, in the two
folders given as this script's arguments (`outside_programs`). None of the engine's own packages is on its path. JSON, one
object a line:

    -> {"ready": {}}
    <- {"text": <str>}
    -> {"text": <str>}                        with U+0301 after each stressed vowel
    -> {"refused": <sentence>}                in the place of any answer

It ends with its input. It imports nothing of neurobrix."""
import json
import os
import sys


def main(source, packages):
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)                                   # the tool prints: that is not an answer
    questions = os.fdopen(os.dup(0), "r", encoding="utf-8")

    def say(answer):
        answers.write(json.dumps(answer) + "\n")
        answers.flush()

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path = [source, packages, *(p for p in sys.path if os.path.abspath(p or ".") != here)]
    try:
        from russian_text_stresser.text_stresser import RussianTextStresser
        stress = RussianTextStresser().stress_text
        say({"ready": {}})
    except Exception as exc:
        say({"refused": f"{type(exc).__name__}: {exc}"})
        return
    for line in iter(questions.readline, ""):
        try:
            say({"text": stress(json.loads(line)["text"])})
        except Exception as exc:
            say({"refused": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main(*sys.argv[1:3])
