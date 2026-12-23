"""The text of a speech model of many languages, before its tokenizer (`core/components/language_steps.py`): each text of
`data/texts_of_23_languages.json` was given to the creator's own code, executed on the processor, and is compared sign for
sign. The programs of other authors (the cutter of Chinese, the reader of Japanese, the stresses of Russian) answer here
what they answered there, so nothing is downloaded and nothing is installed.

What would these do if the code were wrong? A step left out, or done on the wrong side of the Unicode form -> the texts of
its language RED; the mark of the language written where none is said -> the texts without a language RED; a program absent
or of another version read as if it were there -> its refusal RED; a step the engine lacks passed over -> its refusal RED."""
import json
import shutil
from pathlib import Path

import pytest

from neurobrix.core.components import dictionaries, language_steps as steps, outside_programs
from neurobrix.core.components.program_apart import ProgramApart
from neurobrix.core.flow.tts_llm import spoken_text
from neurobrix.core.runtime.speech_model import SpeechModel

CELL = json.loads((Path(__file__).parent / "data" / "texts_of_23_languages.json").read_text(encoding="utf-8"))
SAID = {json.dumps(asked, sort_keys=True): answer for asked, answer in CELL["programs"]}
TOKENIZER = "tokenizer_multilingual"


def _container(root, **rules):
    folder = root / "modules" / TOKENIZER
    folder.mkdir(parents=True)
    (folder / "tokenizer_config.json").write_text(json.dumps(
        {"text_rules": CELL["text_rules"], "language_rules": {**CELL["language_rules"], **rules}}), encoding="utf-8")
    (folder / "cangjie.json").write_text(json.dumps(CELL["cangjie"], ensure_ascii=False), encoding="utf-8")
    return root


class Programs:
    """The programs as they answered the creator; `opened` counts the processes a session would start."""

    def __init__(self, monkeypatch, **versions):
        self.opened = []
        versions = {**CELL["language_rules"]["versions"], **versions}

        class Program:
            is_open, ready = True, versions

            def __init__(program, command, name, remedy):
                self.opened.append((name, [str(part) for part in command]))

            def ask(program, question):
                return SAID[json.dumps({key: value for key, value in question.items() if key != "model"}, sort_keys=True)]
        monkeypatch.setattr(steps, "_Ready", Program)
        monkeypatch.setattr(dictionaries, "installed", lambda name: Path("/dictionaries") / name)
        monkeypatch.setattr(outside_programs.Program, "installed", lambda program: (Path("/source"), Path("/packages")))


def _spoken(name, language, reading=None):
    return SpeechModel("lm", "cond", tokenizer=TOKENIZER, name=name, language=language, reading=reading)


def test_the_text_of_each_language_is_its_creator_s(tmp_path, monkeypatch):
    programs, root, kept = Programs(monkeypatch), _container(tmp_path), {}
    for language, model, given, read in CELL["texts"]:
        assert spoken_text(given, _spoken(model, language), root, kept) == read, (language, model, given)
    assert {language for language, *_ in CELL["texts"]} - {None} == {
        "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv",
        "sw", "tr", "zh"}
    assert len(programs.opened) == 2 and len(kept) == 2, "each program is opened once and kept for the session's next text"


def test_a_text_is_read_as_the_other_program_of_its_creator_reads_it(tmp_path, monkeypatch):
    """`--text-reading capitals_kept`: his demonstration of v3, on the same texts. Its Russian and its Chinese are cut and
    stressed with their capitals, its Japanese and its Korean go through no program."""
    programs, root, kept = Programs(monkeypatch), _container(tmp_path), {}
    for language, given, read in CELL["capitals_kept"]:
        assert spoken_text(given, _spoken("v3", language, "capitals_kept"), root, kept) == read, (language, given)
    assert {language for language, *_ in CELL["capitals_kept"]} == {language for language, *_ in CELL["texts"]}
    assert any(read[4:5].islower() for language, given, read in CELL["capitals_kept"] if language == "fr"), "one begins in lower case"
    assert len(programs.opened) == 2


@pytest.mark.parametrize("reading, model, why", [
    ("shouted", "v3", "reads its text as capitals_kept, or, without the option, in its own way"),
    ("capitals_kept", "v2", "is of the speech model v3: name it with --tts-model"),
    ("capitals_kept", None, "is of the speech model v3")])
def test_a_reading_the_container_does_not_name_or_of_another_model_is_refused(reading, model, why, tmp_path):
    with pytest.raises(RuntimeError, match=why):
        steps.LanguageRules(_container(tmp_path), TOKENIZER).read_as(reading, model)


@pytest.mark.parametrize("key", ["models", "capitalize_first", "lowercase", "steps", "before_unicode_form"])
def test_a_reading_that_does_not_say_its_own_rules_is_refused_by_their_name(key, tmp_path):
    other = {name: value for name, value in CELL["language_rules"]["alternatives"]["capitals_kept"].items() if name != key}
    root = _container(tmp_path, alternatives={"capitals_kept": other})
    for read in (lambda: steps.LanguageRules(root, TOKENIZER).read_as("capitals_kept", "v3"),
                 lambda: steps.read_with({"flow": {"multilingual": {"tokenizer": TOKENIZER}}}, root)):
        with pytest.raises(RuntimeError, match=f"alternatives.capitals_kept.*{key}"):
            read()


def test_what_any_reading_runs_is_installed_with_the_container(tmp_path):
    other = {**CELL["language_rules"]["alternatives"]["capitals_kept"], "steps": {"ru": "russian_stress"}}
    root = _container(tmp_path, steps={"ko": "jamo"}, alternatives={"stressed": other})
    dictionaries_, programs = steps.read_with({"flow": {"multilingual": {"tokenizer": TOKENIZER}}}, root)
    assert dictionaries_ == [] and [program.name for program in programs] == ["add-stress-to-epub-9e064c815373"]


def test_the_stresses_are_written_before_or_after_the_unicode_form_as_the_model_was_taught():
    v2, v3 = ([read for language, model, _, read in CELL["texts"] if (language, model) == ("ru", name)] for name in ("v2", "v3"))
    assert v2[2] != v3[2], "the cell must tell one order from the other"


@pytest.mark.parametrize("language, opens", [("zh", 1), ("ja", 1), ("ru", 1), ("ko", 0), ("fr", 0), (None, 0)])
def test_only_the_languages_that_need_a_program_start_one(language, opens, tmp_path, monkeypatch):
    programs = Programs(monkeypatch)
    given = next(text for said, _, text, _ in CELL["texts"] if said == language)
    spoken_text(given, _spoken("v2", language), _container(tmp_path), {})
    assert len(programs.opened) == opens


def test_a_program_of_another_version_is_refused(tmp_path, monkeypatch):
    Programs(monkeypatch, pykakasi="2.2.1")
    with pytest.raises(RuntimeError, match="pykakasi 2.3.0, and pykakasi 2.2.1 is installed"):
        spoken_text("今日", _spoken("v2", "ja"), _container(tmp_path), {})


def test_a_step_the_engine_does_not_have_is_refused_by_its_name(tmp_path):
    with pytest.raises(RuntimeError, match="steps: nikud: the engine has no such step"):
        spoken_text("text", _spoken("v2", "he"), _container(tmp_path, steps={"he": "nikud"}), {})


@pytest.mark.parametrize("key", sorted(set(CELL["language_rules"]) - {"tools", "versions", "alternatives"}))
def test_a_rule_the_container_does_not_state_is_refused_by_its_name(key, tmp_path):
    root = _container(tmp_path)
    member = root / "modules" / TOKENIZER / "tokenizer_config.json"
    said = json.loads(member.read_text(encoding="utf-8"))
    del said["language_rules"][key]
    member.write_text(json.dumps(said), encoding="utf-8")
    with pytest.raises(RuntimeError, match=key):
        spoken_text("text", _spoken("v2", "fr"), root, {})


@pytest.mark.parametrize("language, command", [("zh", "setup --dictionary spacy_pkuseg-1.0.2"), ("ru", "neurobrix setup")])
def test_a_language_whose_program_is_not_installed_is_refused_by_the_command_that_installs_it(language, command, tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_STORE", str(tmp_path / "store"))
    (tmp_path / "store").mkdir()
    rules = steps.LanguageRules(_container(tmp_path), TOKENIZER)
    for asked in ("fr", "ko", "ja"):
        rules.is_read(asked)
    with pytest.raises(RuntimeError, match=command):
        rules.is_read(language)


CUTTER = "class pkuseg:\n    def __init__(self, model): print('a line of the library'); self.model = model\n" \
         "    def cut(self, text): return [self.model, *text.split('/')]\n"
READER = "class kakasi:\n    def convert(self, text):\n        if text == 'bad': raise ValueError('cannot read')\n" \
         "        return [{'orig': text, 'hira': text.upper(), 'kana': ''}]\n"


def _installed(folder, monkeypatch):
    for package, name, source, version in (("spacy_pkuseg", "spacy_pkuseg", CUTTER, "1.0.2"), ("pykakasi", "pykakasi", READER, "2.3.0")):
        (folder / package).mkdir(parents=True)
        (folder / package / "__init__.py").write_text(source, encoding="utf-8")
        about = folder / f"{name}-{version}.dist-info"
        about.mkdir()
        (about / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(folder))


def test_the_process_of_the_packages_answers_what_they_give_and_nothing_they_print(tmp_path, monkeypatch):
    _installed(tmp_path / "packages", monkeypatch)
    program = steps.LanguageRules(_container(tmp_path), TOKENIZER).packages()
    assert program.ready == {"spacy_pkuseg": "1.0.2", "pykakasi": "2.3.0"}
    assert program.ask({"cut": "un/deux é", "model": "/m"}) == {"words": ["/m", "un", "deux é"]}
    assert program.ask({"kana": "é"}) == {"pieces": [["é", "É"]]}
    with pytest.raises(RuntimeError, match="refused: ValueError: cannot read"):
        program.ask({"kana": "bad"})
    assert program.ask({"kana": "a"}) == {"pieces": [["a", "A"]]}, "a text refused does not end the program"
    program.close()
    assert not program.is_open


def test_the_process_of_the_stresses_reads_its_own_packages_and_none_of_the_engine_s(tmp_path, monkeypatch):
    source, packages = tmp_path / "source", tmp_path / "packages"
    (source / "russian_text_stresser").mkdir(parents=True)
    packages.mkdir()
    (packages / "its_package.py").write_text("MARK = '\\u0301'\n", encoding="utf-8")
    (source / "russian_text_stresser" / "__init__.py").write_text("", encoding="utf-8")
    (source / "russian_text_stresser" / "text_stresser.py").write_text(
        "import importlib.util\nfrom its_package import MARK\nprint('loaded')\nclass RussianTextStresser:\n"
        "    def stress_text(self, text):\n        assert importlib.util.find_spec('numpy') is None\n        return text + MARK\n",
        encoding="utf-8")
    monkeypatch.setattr(outside_programs.Program, "installed", lambda program: (source, packages))
    program = steps.LanguageRules(_container(tmp_path), TOKENIZER).stresser()
    assert isinstance(program, ProgramApart) and program.ask({"text": "да"}) == {"text": "да\u0301"}
    program.close()
    shutil.rmtree(source)
    with pytest.raises(RuntimeError, match="refused: ModuleNotFoundError"):
        steps.LanguageRules(tmp_path, TOKENIZER).stresser()


def test_the_dictionary_of_chinese_does_not_wait_for_the_reader_of_japanese(tmp_path, monkeypatch):
    monkeypatch.setattr(dictionaries, "find_spec", lambda name: None)
    assert dictionaries.reader_missing("spacy_pkuseg-1.0.2") is None and dictionaries.reader_missing("unidic-3.1.0") == "fugashi"
