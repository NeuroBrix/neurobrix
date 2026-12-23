"""The text of a speech model that reads many languages, as its creator writes it before the tokenizer (container contract
`language_rules`, amendments 48 and 68): lower case, one Unicode form, the step of the language, the mark of the language.

The container names each step; what it does is here: `cangjie` writes a Chinese sign as the codes of its shape, `hiragana`
gives the kana of Japanese, `jamo` takes a Korean syllable apart, `russian_stress` writes the stresses. The words of
Chinese, the kana and the stresses come from programs of other authors, each in a process of its own. A step that cannot
be done refuses the request: the text is never spoken without it. A creator who wrote several programs reads one text in
several ways: the others are the container's `alternatives` (amendment 76), and a request names the one it wants."""
from __future__ import annotations

import json
import sys
import unicodedata
from copy import copy
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.components import dictionaries, outside_programs
from neurobrix.core.components.program_apart import ProgramApart, script_beside

UNICODE_FORMS = ("NFC", "NFD", "NFKC", "NFKD")
#: how long one text is waited for: the first loads the model or the dictionary of its language
PATIENCE = 300.0
#: the packages of `language_rules.versions`; the first cuts with a model that is installed as a dictionary is
CUTTER, READER = "spacy_pkuseg", "pykakasi"
#: the signs whose reading replaces them, and the two letters a blank is written before
KANJI, PARTICLES = ("\u4e00", "\u9fff"), ("\u306f", "\u3078")
SYLLABLES = ("\uac00", "\ud7af")
#: what another reading states (`language_rules.alternatives`), every key required, each in the place of the same key
READING = {"models": list, "capitalize_first": bool, "lowercase": bool, "steps": dict, "before_unicode_form": list}


class _Ready(ProgramApart):
    """A program that says first that it is ready, and with what (`ready`)."""

    def __init__(self, command, name: str, remedy: str):
        super().__init__(command, name, remedy, PATIENCE)
        try:
            self.ready = self.answer()["ready"]
        except BaseException:
            self.close()
            raise


class LanguageRules:
    """`language_rules` of the tokenizer module `module` of the container at `cache_path`. `kept` holds the programs its
    steps open, for the next text of the session."""

    def __init__(self, cache_path, module: str, kept: Optional[MutableMapping[str, Any]] = None):
        self.folder, member = Path(cache_path) / "modules" / module, f"modules/{module}/tokenizer_config.json"
        self.where, self._kept = f"{member} language_rules", {} if kept is None else kept
        self.rules = read_fact(read_member(self.folder / "tokenizer_config.json"), "language_rules", where=member, kind=dict)

    def fact(self, key: str, kind, **how) -> Any:
        return read_fact(self.rules, key, where=self.where, kind=kind, **how)

    def readings(self) -> Mapping[str, Mapping[str, Any]]:
        """{name: what it states} of the other ways the creator reads a text; a key one does not state is refused by its name."""
        return {name: {key: read_fact(other, key, where=f"{self.where} alternatives.{name}", kind=kind) for key, kind in READING.items()}
                for name, other in self.fact("alternatives", dict).items()}

    def read_as(self, reading: Optional[str], model: Optional[str]) -> "LanguageRules":
        """These rules as the program `reading` of the creator has them, for the speech model `model`; its own with None."""
        if reading is None:
            return self
        others = self.readings()
        if reading not in others:
            raise RuntimeError(f"ZERO FALLBACK: --text-reading {reading}: this model reads its text as "
                               f"{', '.join(others)}, or, without the option, in its own way.")
        other = others[reading]
        if model not in (models := other["models"]):
            raise RuntimeError(f"ZERO FALLBACK: --text-reading {reading} is of the speech model {' and '.join(models)}: name it "
                               f"with --tts-model.")
        read = copy(self)
        read.where = f"{self.where} alternatives.{reading}"
        read.rules = {**self.rules, **other, "before_unicode_form": {model: other["before_unicode_form"]}}
        return read

    def steps(self) -> Mapping[str, str]:
        """{language: its step}; a language its creator reads as it is written has none."""
        steps = self.fact("steps", dict)
        unknown = sorted(set(steps.values()) - set(STEPS))
        if unknown:
            raise ContractRefusal(f"ZERO FALLBACK: {self.where} steps: {', '.join(unknown)}: the engine has no such step; "
                                  f"it has {', '.join(STEPS)}.")
        return steps

    def version(self, package: str) -> str:
        return read_fact(self.fact("versions", dict), package, where=f"{self.where} versions", kind=str)

    def cutting_model(self) -> str:
        """The dictionary that holds the model Chinese is cut with, that of the package's version."""
        return f"{CUTTER}-{self.version(CUTTER)}"

    def tool(self, step: str) -> outside_programs.Program:
        where = f"{self.where} tools"
        return outside_programs.program_of(read_fact(self.fact("tools", dict), step, where=where, kind=dict), f"{where}.{step}")

    def is_read(self, language: str) -> None:
        """Refuse a language whose step needs what is not installed, by the command that installs it."""
        step = self.steps().get(language)
        if step == "cangjie":
            dictionaries.installed(self.cutting_model())
        elif step == "russian_stress":
            self.tool(step).installed()

    def written(self, text: str, model: str, language: Optional[str]) -> str:
        """`text` as the speech model `model` reads it in `language`; with no language, neither step nor mark."""
        if self.fact("lowercase", bool):
            text = text.lower()
        form, step = self.fact("unicode_form", str, allowed=UNICODE_FORMS), self.steps().get(language)
        early = read_fact(self.fact("before_unicode_form", dict), model, where=f"{self.where} before_unicode_form", kind=list)
        if step and language in early:
            text = STEPS[step](text, self)
        text = unicodedata.normalize(form, text)
        if step and language not in early:
            text = STEPS[step](text, self)
        return self.fact("prefix", str).replace("{language}", language) + text if language else text

    def packages(self) -> ProgramApart:
        """The process of the Chinese and the Japanese program, of the versions the container names."""
        wanted = {name: self.version(name) for name in (CUTTER, READER)}
        program = self._open("the program that reads Chinese and Japanese", script_beside(__file__, "language_process.py"),
                             "the packages installed with neurobrix: reinstall it")
        for name, version in wanted.items():
            if program.ready[name] != version:
                raise RuntimeError(f"ZERO FALLBACK: this model reads its text with {name} {version}, and {name} "
                                   f"{program.ready[name]} is installed; it is installed with neurobrix: reinstall it.")
        return program

    def stresser(self) -> ProgramApart:
        """The process of the tool that writes the stresses, isolated from the engine's own packages."""
        source, packages = self.tool("russian_stress").installed()
        command = [sys.executable, "-I", "-S", script_beside(__file__, "stress_process.py")[1], source, packages]
        return self._open("the program that writes the stresses of Russian", command, "its files whole: neurobrix setup")

    def _open(self, name: str, command, remedy: str) -> ProgramApart:
        program = self._kept.get(name)
        if program is None or not program.is_open:
            program = self._kept[name] = _Ready(command, name, remedy)
        return program


def _kana(text: str, rules: LanguageRules) -> str:
    """`text` with each piece that holds a kanji in hiragana, a blank before a reading that begins with one of the two
    particles; the other pieces as they are written."""
    out = []
    for written, reading in rules.packages().ask({"kana": text})["pieces"]:
        if any(KANJI[0] <= sign <= KANJI[1] for sign in written):
            out.append(f" {reading}" if reading.startswith(PARTICLES) else reading)
        else:
            out.append(written)
    return unicodedata.normalize("NFKD", "".join(out))


def _shapes(text: str, rules: LanguageRules) -> str:
    """The words of `text`, a blank between two, each sign as the codes of its shape, the signs of one shape told apart by
    their rank in the container's table; a sign the table does not hold stays."""
    where = f"{rules.folder.name}/cangjie.json"
    table = json.loads((rules.folder / "cangjie.json").read_text(encoding="utf-8"))
    if not isinstance(table, list) or not table:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): modules/{where} holds no table of shapes.")
    code_of: Dict[str, str] = {}
    signs_of: Dict[str, List[str]] = {}
    for sign, code in (line.split("\t")[:2] for line in table):
        code_of[sign] = code
        signs_of.setdefault(code, []).append(sign)

    def shape(sign: str) -> str:
        code = code_of.get(sign) if unicodedata.category(sign) == "Lo" else None
        if code is None:
            return sign
        rank = signs_of[code].index(sign)
        return "".join(f"[cj_{letter}]" for letter in f"{code}{rank or ''}") + "[cj_.]"
    model = str(dictionaries.installed(rules.cutting_model()))
    return "".join(map(shape, " ".join(rules.packages().ask({"cut": text, "model": model})["words"])))


def _jamo(text: str, _rules: LanguageRules) -> str:
    """`text` with each Korean syllable as its first, middle and last letter, the blanks at its ends taken off."""
    def apart(sign: str) -> str:
        if not SYLLABLES[0] <= sign <= SYLLABLES[1]:
            return sign
        at = ord(sign) - 0xAC00
        last = chr(0x11A7 + at % 28) if at % 28 else ""
        return chr(0x1100 + at // 588) + chr(0x1161 + at % 588 // 28) + last
    return "".join(map(apart, text)).strip()


def _stressed(text: str, rules: LanguageRules) -> str:
    return rules.stresser().ask({"text": text})["text"]


#: the steps a container can name -> what each does of a text
STEPS = {"cangjie": _shapes, "hiragana": _kana, "jamo": _jamo, "russian_stress": _stressed}


def read_with(topology: Mapping[str, Any], cache_path) -> Tuple[List[str], List[outside_programs.Program]]:
    """(the dictionaries, the programs) the languages of a container's speech models are read with, installed with it."""
    from neurobrix.core.runtime.speech_model import language_rules, of_many_languages
    if of_many_languages(topology) is None:
        return [], []
    rules = language_rules(topology, cache_path)
    steps = {step for ways in (rules.steps(), *(other["steps"] for other in rules.readings().values())) for step in ways.values()}
    return ([rules.cutting_model()] if "cangjie" in steps else [],
            [rules.tool("russian_stress")] if "russian_stress" in steps else [])
