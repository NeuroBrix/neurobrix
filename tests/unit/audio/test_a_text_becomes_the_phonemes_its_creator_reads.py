"""The engine's text brick (`core/components/text_to_phonemes`, container contract 2.6 `flow.text_front_end`): the
settings come from the container and each is refused by its name; the creator's programs run in a process of their own,
kept open, whose versions must be the container's; a long text is cut where the creator cuts it."""
import copy
import gc
import os
from importlib.metadata import distributions
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from neurobrix.core.components import program_apart as apart, text_to_phonemes as brick

BLOCK = {"brick": "misaki", "versions": {"misaki": "0.9.4", "espeak_ng": "1.52.0"}, "languages": ["a", "b", "f"],
         "split_pattern": "\\n+", "max_phonemes": 10, "cut_marks": ["!.?", ":;", ","], "cut_closers": [")"],
         "chunk_chars": 12, "tagger": "text_tagger"}
WORDS = {"attributes": ["NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE"], "rows": [5000, 1000, 2500, 2500, 50, 50],
         "seeds": [8, 9, 10, 11, 12, 13], "labels": [".", "NN", "VB", "VBD"], "norms": {"1": "one"}}
#: the rows of "Hello world!" in the creator's own network (en_core_web_sm 3.8.0)
HELLO = [[[510, 382, 3265, 1925], [713, 29, 155, 215], [1375, 2056, 544, 1942], [714, 447, 1963, 1109], [6, 13, 20, 22], [14, 41, 15, 38]],
         [[1518, 1664, 4777, 4996], [268, 188, 273, 624], [950, 314, 1530, 1997], [1331, 314, 2013, 1719], [38, 25, 37, 40], [14, 41, 15, 38]],
         [[4118, 4853, 29, 3632], [176, 743, 258, 266], [709, 1296, 711, 1518], [1362, 1221, 426, 2221], [38, 25, 37, 40], [14, 41, 15, 38]]]
needs_misaki = pytest.mark.skipif("misaki-ng" not in {d.metadata["Name"] for d in distributions()},
                                  reason="misaki-ng is not installed here")


def _facts(tmp_path, block=None, **changed):
    path = tmp_path / "components" / "text_tagger" / "words.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(WORDS))
    return brick.front_end_of({"flow": {"text_front_end": {**(block or BLOCK), **changed}}}, tmp_path)


# ---- the settings ----

@pytest.mark.parametrize("key", sorted(BLOCK))
def test_each_setting_is_the_container_s_or_refused_by_its_name(tmp_path, key):
    block = copy.deepcopy(BLOCK)
    del block[key]
    with pytest.raises(RuntimeError, match=f"flow.text_front_end.*{key}"):
        brick.front_end_of({"flow": {"text_front_end": block}}, tmp_path)


@pytest.mark.parametrize("changed, said", [({"brick": "other"}, "brick"), ({"languages": ["a", "x"]}, "'x'"),
                                           ({"max_phonemes": 0}, "max_phonemes"), ({"cut_marks": []}, "cut_marks"),
                                           ({"versions": {"misaki": "0.9.4"}}, "espeak_ng")])
def test_a_setting_this_brick_cannot_follow_is_refused(tmp_path, changed, said):
    with pytest.raises(RuntimeError, match=said):
        _facts(tmp_path, **changed)


def test_each_letter_is_the_language_of_its_creator():
    """hexgrad/kokoro `pipeline.py` LANG_CODES, and the names misaki gives its Japanese and Mandarin."""
    assert brick.LANGUAGES == dict(a="en-us", b="en-gb", e="es", f="fr-fr", h="hi", i="it", j="ja", p="pt-br", z="cmn")


def test_a_language_is_asked_by_its_name_or_its_letter(tmp_path):
    facts = _facts(tmp_path)
    assert [brick.language_asked(a, facts) for a in ("fr-fr", "FR-FR", "b", "en-gb")] == ["f", "f", "b", "b"]
    with pytest.raises(RuntimeError, match=r"--language 'es'.*en-us \(a\), en-gb \(b\), fr-fr \(f\)"):
        brick.language_asked("es", facts)


def test_the_longest_segment_is_priced_with_its_two_pads(tmp_path):
    _facts(tmp_path)
    assert brick.longest_segment({"flow": {"text_front_end": BLOCK}}, tmp_path) == 12
    assert brick.longest_segment({"flow": {"type": "audio"}}, tmp_path) is None


# ---- the cut ----

def _english(*words):
    return lambda text: {"tokens": [list(w) for w in words]}


@pytest.mark.parametrize("words, cut", [
    # under the limit: one segment, its outer spaces gone
    ([("a", "aaaa", " "), ("b", "bbb", " ")], ["aaaa bbb"]),
    # over it: after the strongest mark held, not the last one
    ([("a", "aa", ""), (".", ".", " "), ("b", "bb", ""), (",", ",", " "), ("c", "cccc", "")], ["aa.", "bb, cccc"]),
    # a closing mark stays with what it closes
    ([("a", "aa", ""), (".", ".", ""), (")", ")", " "), ("b", "bbbb", " "), ("c", "ccc", "")], ["aa.)", "bbbb ccc"]),
    # a cut that leaves too much is passed over for a weaker mark
    ([("a", "a", ""), (".", ".", " "), ("b", "bbbb", ""), (",", ",", " "), ("c", "cccccccc", "")], ["a. bbbb,", "cccccccc"]),
    # no mark at all: before the word that does not fit
    ([("a", "aaaa", " "), ("b", "bbbb", " "), ("c", "cccc", "")], ["aaaa bbbb", "cccc"]),
    # a word with no phonemes says nothing; a word longer than the model reads is cut at its length
    ([("a", None, " "), ("b", "bb", "")], ["bb"]),
    # the space that ends a segment is not counted, and a space that would open one is dropped
    ([("a", "aaaa", " "), ("b", "bbbbb", " ")], ["aaaa bbbbb"]),
    ([("a", "a" * 10, " "), ("b", None, " "), ("c", "cccc", " "), ("d", "ddddd", "")], ["a" * 10, "cccc ddddd"]),
    # what is left after a cut counts toward the next one
    ([("a", "aa", ""), (".", ".", " "), ("b", "bbbb", " "), ("c", "cccc", " "), ("d", "dddd", "")], ["aa.", "bbbb cccc", "dddd"]),
    # the last of the marks of one strength
    ([("a", "a", ""), (".", ".", " "), ("b", "b", ""), (".", ".", " "), ("c", "c" * 6, "")], ["a. b.", "c" * 6]),
    ([("a", "a" * 14, "")], ["a" * 10]), ([("a", None, "")], []),
])
def test_an_english_segment_is_cut_after_the_strongest_mark_it_holds(tmp_path, words, cut):
    assert [s.phonemes for s in brick.segments("x", "a", _facts(tmp_path), _english(*words))] == cut


def test_another_language_is_cut_after_its_sentences(tmp_path):
    read = []
    out = list(brick.segments("  un deux. trois!! quatre cinq six sept huit?\n\n \nneuf ", "f", _facts(tmp_path),
                              lambda text: read.append(text) or {"phonemes": text.replace(" ", "")}))
    assert read == ["un deux.", "trois!!", "quatre cinq six sept huit?", "neuf"]
    assert [s.phonemes for s in out] == ["undeux.", "trois!!", "quatrecinq", "neuf"]          # never past the model's length
    read.clear()
    list(brick.segments("un. deux. ab. cd.", "f", _facts(tmp_path), lambda text: read.append(text) or {"phonemes": text}))
    assert read == ["un. deux.", "ab. cd."]                             # as many sentences as the piece holds
    read.clear()
    list(brick.segments("abcde. fghi.", "f", _facts(tmp_path), lambda text: read.append(text) or {"phonemes": text}))
    assert read == ["abcde. fghi."]                                     # twelve characters are not too many
    list(brick.segments("\n one \n", "a", _facts(tmp_path), lambda text: read.append(text) or {"tokens": []}))
    assert read[1:] == ["one"]


# ---- the process ----

CHILD = """
import json, sys
json.loads(sys.stdin.readline())
print(json.dumps({"ready": {"misaki": "%s", "espeak_ng": "1.52.0"}}), flush=True)
for line in sys.stdin:
    asked = json.loads(line)
    if asked["text"] == "end": sys.exit(3)
    if asked["text"] == "wait": sys.stdin.read()
    if asked["text"] == "bad": print(json.dumps({"refused": "KeyError: x"}), flush=True); continue
    if asked["language"] != "en-us": print(json.dumps({"phonemes": asked["language"]}), flush=True); continue
    print(json.dumps({"rows": [[[1, 2, 3, 4]]]}), flush=True)
    print(json.dumps({"tokens": [["x", str(json.loads(sys.stdin.readline())["labels"]), ""]]}), flush=True)
"""


@pytest.fixture
def child(tmp_path, monkeypatch):
    def with_version(version):
        (tmp_path / "misaki_process.py").write_text(CHILD % version)
        monkeypatch.setattr(brick, "__file__", str(tmp_path / "text_to_phonemes.py"))
        return tmp_path
    return with_version


def test_the_process_answers_each_text_and_ends_with_its_owner(tmp_path, child):
    child("0.9.4.post1")                            # our own packaging suffix is not the creator's version
    programs = brick.Misaki(_facts(tmp_path))
    assert programs.read("t", "a", lambda rows: [len(rows)]) == {"tokens": [["x", "[1]", ""]]}
    assert programs.read("t", "f", None) == {"phonemes": "fr-fr"}
    with pytest.raises(RuntimeError, match="KeyError: x"):
        programs.read("bad", "f", None)
    assert programs.is_open and programs.read("t", "b", None) == {"phonemes": "en-gb"}
    process = programs._process
    del programs
    gc.collect()
    assert process.wait(timeout=20) is not None


def test_a_text_whose_words_could_not_be_named_leaves_the_next_one_its_place(tmp_path, child):
    """The process waits for the labels: left open, it read the next text as them and refused it (`KeyError: labels`)."""
    child("0.9.4")

    def fails(_rows):
        raise MemoryError("no room for the network")
    for tag in (fails, lambda rows: ["no label"]):
        programs = brick.Misaki(_facts(tmp_path))
        with pytest.raises((MemoryError, ValueError)):
            programs.read("t", "a", tag)
        assert not programs.is_open                                      # the flow opens another for the next request
    assert brick.Misaki(_facts(tmp_path)).read("t", "a", lambda rows: [7]) == {"tokens": [["x", "[7]", ""]]}


LEAVES = """
import atexit, os, tempfile
own = tempfile.mkdtemp()
open(os.path.join(tempfile.gettempdir(), "cache"), "w").write("x" * 1000)
open("beside", "w").write("x")
said = os.environ["SAID_BY_THE_CHILD"]
atexit.register(lambda: open(said, "a").write("ended by itself"))
open(said, "w").write(own + "\\n")
"""


@pytest.mark.filterwarnings("error:Implicitly cleaning up:ResourceWarning", "error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("asked, last", [("t", "ended by itself"), ("wait for ever", "")])
def test_a_process_ends_by_itself_or_is_killed_and_what_it_wrote_is_gone(asked, last, tmp_path, child, monkeypatch):
    monkeypatch.setenv("SAID_BY_THE_CHILD", str(tmp_path / "said"))
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setattr(apart.tempfile, "tempdir", str(shared))
    monkeypatch.setattr(apart, "FAREWELL", 20.0 if last else 0.5)
    stays = "\nimport time\n" + CHILD.replace('if asked["text"] == "wait": sys.stdin.read()', 'if asked["text"] == "wait for ever": time.sleep(600)')
    (child("0.9.4") / "misaki_process.py").write_text(LEAVES + stays % "0.9.4")
    programs = brick.Misaki(_facts(tmp_path), patience=20.0 if last else 1.0)
    own = Path((tmp_path / "said").read_text().splitlines()[0])
    assert own.is_dir() and shared in own.parents and (own.parent / "cache").is_file()
    assert (own.parent / "beside").is_file() and not Path("beside").exists(), "nothing is written where the engine was called from"
    if last:
        programs.read(asked, "f", None)
        programs.close()
    else:
        with pytest.raises(RuntimeError, match="did not answer"):
            programs.read(asked, "f", None)
    assert not programs.is_open and list(shared.iterdir()) == []
    assert (tmp_path / "said").read_text().splitlines()[1:] == ([last] if last else [])


def test_another_version_is_refused_and_leaves_no_process(tmp_path, child, monkeypatch):
    child("0.9.5")
    opened = []
    real = apart.subprocess.Popen
    monkeypatch.setattr(apart.subprocess, "Popen", lambda *a, **k: opened.append(real(*a, **k)) or opened[-1])
    with pytest.raises(RuntimeError, match="misaki 0.9.4, and misaki 0.9.5"):
        brick.Misaki(_facts(tmp_path))
    assert opened[0].poll() is not None


def test_a_process_that_ends_or_does_not_answer_is_said(tmp_path, child):
    child("0.9.4")
    ended = brick.Misaki(_facts(tmp_path))
    with pytest.raises(RuntimeError, match="exit code 3"):
        ended.read("end", "f", None)
    assert not ended.is_open
    with pytest.raises(RuntimeError, match="exit code 3"):
        ended.read("t", "f", None)
    slow = brick.Misaki(_facts(tmp_path), patience=1.0)
    with pytest.raises(RuntimeError, match="did not answer in 1 seconds"):
        slow.read("wait", "f", None)
    assert not slow.is_open


@pytest.mark.parametrize("key", sorted(WORDS))
def test_an_empty_table_of_the_tagger_is_refused_before_any_process(tmp_path, monkeypatch, key):
    facts = _facts(tmp_path)
    monkeypatch.setattr(apart.subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    facts.words.write_text(json.dumps({**WORDS, key: type(WORDS[key])()}))
    with pytest.raises(RuntimeError, match=f"words.json '{key}' is empty"):
        brick.Misaki(facts)
    facts.words.write_text(json.dumps({**WORDS, "seeds": [1]}))
    with pytest.raises(RuntimeError, match="6 attributes, 6 tables and 1 seeds"):
        brick.Misaki(facts)


def test_the_program_answers_alone_on_its_output_and_imports_nothing_beside_it(tmp_path, monkeypatch):
    """What a library prints is not an answer, and a file of the program's own folder is no library."""
    real = Path(brick.__file__).with_name("misaki_process.py")
    folder, libraries = tmp_path / "program", tmp_path / "libraries"
    (folder / "phonemizer").mkdir(parents=True)
    (folder / "phonemizer" / "__init__.py").write_text("raise ImportError('the neighbour')")
    (folder / "misaki_process.py").write_text(real.read_text())
    (libraries / "phonemizer").mkdir(parents=True)
    (libraries / "phonemizer" / "__init__.py").write_text("print('a greeting', flush=True)\nraise ImportError('the library')")
    monkeypatch.setenv("PYTHONPATH", str(libraries))
    monkeypatch.setattr(brick, "__file__", str(folder / "text_to_phonemes.py"))
    with pytest.raises(RuntimeError, match="refused: ImportError: the library .*reinstall it"):
        brick.Misaki(_facts(tmp_path))


STAND_INS = {
    "phonemizer/backend/espeak/wrapper.py": "class EspeakWrapper:\n    version = (1, 52, 0)\n",
    "misaki/espeak.py": "class EspeakG2P:\n    made = 0\n    def __init__(self, language):\n        EspeakG2P.made += 1\n"
                        "        self.name = f'{language} {EspeakG2P.made}'\n    def __call__(self, text):\n"
                        "        return f'{self.name}: {text}', None\n",
    "misaki_ng-0.9.4.dist-info/METADATA": "Metadata-Version: 2.1\nName: misaki-ng\nVersion: 0.9.4\n"}


def test_one_process_reads_a_text_after_another_with_the_programs_it_opened(tmp_path, monkeypatch):
    libraries = tmp_path / "libraries"
    for name, text in STAND_INS.items():
        (libraries / name).parent.mkdir(parents=True, exist_ok=True)
        for folder in (libraries / name).relative_to(libraries).parents:
            if folder.name and "dist-info" not in folder.name:
                (libraries / folder / "__init__.py").touch()
        (libraries / name).write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(libraries))
    programs = brick.Misaki(_facts(tmp_path))
    read = [programs.read(text, "f", None)["phonemes"] for text in ("un", "deux", "un")]
    assert read == ["fr-fr 1: un", "fr-fr 1: deux", "fr-fr 1: un"]       # one converter a language, opened once
    programs.close()
    assert programs._process.returncode == 0


def test_a_word_takes_the_label_the_network_gives_its_place():
    from neurobrix.core.components.misaki_process import Tagger

    class Doc(list):
        def to_array(self, attributes):
            assert attributes == ["NORM", "SHAPE"]
            return np.array([[1, 2], [3, 4], [5, 6]])
    words = Doc(SimpleNamespace(tag_="") for _ in range(3))
    tagger, asked = object.__new__(Tagger), []
    tagger.attributes, tagger.rows, tagger.seeds, tagger.labels = ["NORM", "SHAPE"], [7, 100], [10, 20], [".", "NN", "VB"]
    tagger.split, tagger.hash = lambda text: words, lambda column, seed: column.astype(int)[:, None] * [1, 10, 100, 1000] + seed
    tagger.ask = lambda question: asked.append(question) or {"labels": [2, 0, 1]}
    assert tagger("a b c") is words and [word.tag_ for word in words] == ["VB", ".", "NN"]
    assert asked == [{"rows": [[[(k * 10 ** p + 10) % 7 for p in range(4)], [((k + 1) * 10 ** p + 20) % 100 for p in range(4)]]
                               for k in (1, 3, 5)]}]


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_the_process_opens_no_window_on_windows(platform, tmp_path, monkeypatch):
    class Opened(Exception):
        pass

    def popen(*_a, **said):
        raise Opened(said.get("creationflags"))
    monkeypatch.setattr(apart, "sys", SimpleNamespace(platform=platform, executable="python"))
    monkeypatch.setattr(apart.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(apart.subprocess, "Popen", popen)
    with pytest.raises(Opened) as opened:
        brick.Misaki(_facts(tmp_path))
    assert opened.value.args == ((0x08000000,) if platform == "win32" else (None,))


@needs_misaki
def test_the_creator_s_programs_read_a_sentence(tmp_path):
    """The real programs: the values are those of the creator's own pipeline (kokoro 0.9.4)."""
    facts = _facts(tmp_path, max_phonemes=510, chunk_chars=400)
    programs, seen = brick.Misaki(facts), []

    def tag(rows):
        seen.append(rows)
        return [1] * len(rows)
    said = list(s.phonemes for s in brick.segments("Hello world!", "a", facts, lambda t: programs.read(t, "a", tag)))
    assert said == ["h\u0259l\u02c8O w\u02c8\u025c\u0279ld!"]
    assert seen == [HELLO]
    read = {label: list(s.phonemes for s in brick.segments("I read it.", "a", facts, lambda t: programs.read(t, "a", lambda rows: [label] * len(rows))))
            for label in (2, 3)}
    assert read == {2: ["\u02c8I \u0279\u02c8id \u026at"], 3: ["\u02c8I \u0279\u02c8\u025bd \u026at"]}      # to read, and what was read
    assert list(s.phonemes for s in brick.segments("Bonjour.", "f", facts, lambda t: programs.read(t, "f", None))) == ["b\u0254\u0303\u0292\u02c8u\u0281."]
    programs.close()
    assert not programs.is_open and programs._process.returncode == 0          # it ended, it was not killed


# ---- Japanese, read with a dictionary ----

#: what the creator's own pipeline reads (hexgrad/misaki 0.9.4 `ja.JAG2P`, MeCab on UniDic 3.1.0, mojimoji 0.0.13)
JAPANESE = {
    "\u3053\u3093\u306b\u3061\u306f\u3001\u4e16\u754c\uff01\u4eca\u65e5\u306f2026\u5e7412\u670823\u65e5\u3067\u3059\u3002":
        "ko\u0272\u0272i\u02a8i\u03b2a sekai! k\u02b2o\u02d0 \u03b2a \u0272ise\u0274 \u0272i\u02a5\u0268\u02d0\u027eok\u026f ne\u0274 \u02a5\u0268\u02d0\u0272i \u0261a\u02a6\u0268 \u0272i\u02a5\u0268\u02d0sa\u0274 \u00e7i des\u0268",
    "\uff21\uff22\uff23\u3068\uff11\uff12\uff13\u306e\u300c\u30c6\u30b9\u30c8\u300d\u3092\uff76\uff9e\uff77\uff9e\u884c\u3046\u3002":
        "ABC to \u00e7ak\u026f \u0272i\u02a5\u0268\u02d0sa\u0274 no tes\u0268to o \u0261a\u0261\u02b2i okona\u026f"}
JAPANESE_BLOCK = {"languages": ["a", "j"], "versions": {**BLOCK["versions"], "unidic": "3.1.0"}}


def test_a_language_read_with_a_dictionary_names_its_version(tmp_path):
    with pytest.raises(RuntimeError, match="versions.*unidic"):
        _facts(tmp_path, languages=["a", "j"])
    assert _facts(tmp_path, **JAPANESE_BLOCK).dictionaries == {"j": "unidic-3.1.0"}
    assert _facts(tmp_path).dictionaries == {}


def test_japanese_is_refused_without_its_dictionary_and_another_language_is_not(tmp_path, child, monkeypatch):
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(brick.dictionaries, "reader_missing", lambda name: None)
    child("0.9.4")
    facts = _facts(tmp_path, **JAPANESE_BLOCK)
    assert brick.language_asked("en-us", facts) == "a"
    for named in ("ja", "j"):
        with pytest.raises(RuntimeError, match="neurobrix setup --dictionary unidic-3.1.0"):
            brick.language_asked(named, facts)
    folder = tmp_path / "home" / "store" / "dictionaries" / "unidic-3.1.0"
    folder.mkdir(parents=True)
    (folder / "mecabrc").touch()
    assert brick.language_asked("ja", facts) == "j"
    assert brick.Misaki(facts).read("t", "j", None) == {"phonemes": "ja"}


def test_the_program_is_told_the_folder_of_the_dictionary(tmp_path, monkeypatch):
    monkeypatch.setattr(brick.dictionaries, "installed", lambda name: Path("/d") / name)
    asked = object.__new__(brick.Misaki)
    asked._dictionaries, asked.ask = {"j": "unidic-3.1.0"}, lambda question: question
    assert asked.read("t", "j", None) == {"text": "t", "language": "ja", "dictionary": "/d/unidic-3.1.0"}
    assert asked.read("t", "f", None) == {"text": "t", "language": "fr-fr"}


def test_the_widths_are_those_of_the_program_misaki_calls():
    """Each letter read beside mojimoji 0.0.13 over every character, and over every three letters of half width."""
    from neurobrix.core.components.misaki_process import Widths
    assert Widths.zen_to_han("\uff21\uff42\uff10\uff01\uff5e\u3000\uffe5\u2018\u2019\u201d\u30ac\uff76", kana=False) == "Ab0!~ \u00a5`'\"\u30ac\uff76"
    assert Widths.zen_to_han("\uff02\uff07\uff40", kana=False) == "\uff02\uff07\uff40"
    assert Widths.han_to_zen("\uff76\uff9e\uff8a\uff9f\uff8a\uff9e\uff73\uff9e\uff71\uff9e\uff70\uff61A1", digit=False, ascii=False) == (
        "\u30ac\u30d1\u30d0\u30f4\u30a2\u309b\u30fc\u3002A1")
    mojimoji = pytest.importorskip("mojimoji")
    letters = [chr(code) for code in range(0xFF61, 0xFFA0)]
    for text in [chr(code) for code in range(1, 0x30000) if not 0xD800 <= code < 0xE000] + [a + b for a in letters for b in letters]:
        assert Widths.zen_to_han(text, kana=False) == mojimoji.zen_to_han(text, kana=False), hex(ord(text[0]))
        assert Widths.han_to_zen(text, digit=False, ascii=False) == mojimoji.han_to_zen(text, digit=False, ascii=False), hex(ord(text[0]))


@needs_misaki
@pytest.mark.skipif("UNIDIC_3_1_0" not in os.environ, reason="UNIDIC_3_1_0 names no folder of an installed dictionary")
def test_the_creator_s_programs_read_japanese(tmp_path, monkeypatch):
    monkeypatch.setattr(brick.dictionaries, "installed", lambda name: Path(os.environ["UNIDIC_3_1_0"]))
    programs = brick.Misaki(_facts(tmp_path, max_phonemes=510, chunk_chars=400, **JAPANESE_BLOCK))
    assert {text: programs.read(text, "j", None)["phonemes"] for text in JAPANESE} == JAPANESE
    programs.close()


def test_a_request_names_each_language_as_its_creator_does():
    """`ALIASES` of kokoro `pipeline.py`, in any case; the name the programs give Mandarin is taken too."""
    creators = {"en-us": "a", "en-gb": "b", "es": "e", "fr-fr": "f", "hi": "h", "it": "i", "pt-br": "p", "ja": "j", "zh": "z"}
    assert {name: letter for letter, name in brick.ASKED.items()} == creators
    facts = type("Facts", (), {"languages": list(creators.values()), "dictionaries": {}})
    assert {name: brick.language_asked(name.upper(), facts) for name in creators} == creators and brick.language_asked("cmn", facts) == "z"
