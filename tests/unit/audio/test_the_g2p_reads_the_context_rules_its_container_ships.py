"""The g2p reader applies the context rules a container ships as data next to its lexicon, and reads a lexicon shipped
without them exactly as before.

A phonemizer model was trained on its vendor g2p, which changes a word's lexicon value by its context: a function word
takes another form before a vowel, a consonant or a pause; a Capitalized word gets a stress mark; an inflection of a
known stem is written by rules of the stem's last sounds; an unknown word is guessed by letter-to-sound in another
alphabet. The container carries these rules as data (`modules/g2p/<lang>_context.json`, named by
`modules/g2p/index.json` with the alphabet of its lexicon) and the engine's one g2p (core/module/audio/g2p.py, both
branches) applies them: lexicon value (word, hyphen parts, inflection), then the next-sound form, then the case stress;
a word no rule reads goes to the letter-to-sound guess, converted into the lexicon's alphabet.

Each test builds a small synthetic container in tmp_path and reads text through `load_runner`, the path both engines'
preprocessing takes. What this test does if the code is wrong: before the reader applied the data, every form below
read as its lexicon value, the container's suffix rules were ignored for the ones written in the engine, the guess
stayed in the fallback's alphabet and a context file in a foreign alphabet was read silently - red.

Run: python -m pytest tests/unit/audio/test_the_g2p_reads_the_context_rules_its_container_ships.py
"""
import json

import pytest

from neurobrix.core.module.audio import g2p as G

ALPHABET = "test-alphabet-1"

LEXICON = {"the": "ðə", "apple": "ˈæpəl", "dog": "dˈɔɡ", "be": "bi", "it": "ɪt", "well": "wˈɛl", "cat": "kˈæt",
           "walk": "wˈɔk", "wait": "wˈAt", "wet": "wˈɛt", "box": "bˈɑks", "to": "tə", "ok": "ˌokA", "read": "ɹˈid"}

CONTEXT = {
    "format": "nbx-g2p-context", "version": "1", "alphabet": ALPHABET,
    "sound_classes": {"vowels": "aeiouæɛɔəɪʊAI", "consonants": "bdfhklmnpstvzðɡwɹ", "boundary": ",.!?"},
    "next_sound": {"the": {"vowel": "ði", "consonant": "ðə"},
                   "be": {"boundary": "bˈi"},
                   "to": {"vowel": "tʊ", "consonant": "tə", "boundary": "tˈu"}},
    "case_stress": {"capitalized": "ˌ", "all_caps": "ˈ", "secondary": "ˌ", "primary": "ˈ", "except": ["the"]},
    "stems": {"s": [{"min_len": 3, "ends": "s", "not_ends": "ss", "strip": 1},
                    {"min_len": 5, "ends": "es", "not_ends": "ies", "strip": 2}],
              "ed": [{"min_len": 4, "ends": "d", "not_ends": "dd", "strip": 1},
                     {"min_len": 5, "ends": "ed", "not_ends": "eed", "strip": 2}],
              "ing": [{"min_len": 6, "ends": "ing", "strip": 3},
                      {"min_len": 6, "regex": r"([bcdgklmnprstvxz])\1ing$", "strip": 4}]},
    "suffixes": {"s": [{"last": "szʃ", "append": "ɪz"}, {"last": "pkt", "append": "s"}, {"append": "z"}],
                 "ed": [{"last": "t", "before_last": "A", "drop_last": 1, "append": "Tᵻd"},
                        {"last": "t", "append": "ᵻd"}, {"last": "k", "append": "t"}, {"append": "d"}],
                 "ing": [{"last": "t", "before_last": "A", "drop_last": 1, "append": "Tɪŋ"}, {"append": "ɪŋ"}]},
    "from_fallback_alphabet": {"tie": "^", "replace": [["a^ɪ", "I"], ["ɑː", "ɑ"]],
                               "syllabic": {"regex": "(\\S)̩", "replace": "ᵊ\\1"},
                               "then": [["ʃ", "S"], ["^", ""]]},
    "tagged": {"read": {"VBD": "ɹˈɛd"}},
}


def _container(root, context=CONTEXT, alphabets=None, contexts=True, index_fields=None):
    """A container holding the lexicon, its g2p index (`index_fields` over its own) and (when `contexts`) the context
    file the index names."""
    g2p = root / "modules" / "g2p"
    g2p.mkdir(parents=True)
    (g2p / "en_lexicon.txt").write_text("# a test lexicon\n" + "".join(f"{w}\t{p}\n" for w, p in LEXICON.items()),
                                        encoding="utf-8")
    index = {"format": "nbx-g2p-lexicons", "version": "1", "lexicons": {"en-us": "modules/g2p/en_lexicon.txt"}}
    if contexts:
        index["contexts"] = {"en-us": "modules/g2p/en-us_context.json"}
        index["alphabets"] = {"en-us": ALPHABET} if alphabets is None else alphabets
        (g2p / "en-us_context.json").write_text(json.dumps(context, ensure_ascii=False), encoding="utf-8")
    index.update(index_fields or {})
    (g2p / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return G.load_runner(str(root))


def test_a_function_word_takes_the_form_of_the_next_sound(tmp_path):
    g = _container(tmp_path)
    assert g.convert("the apple") == "ði ˈæpəl"
    assert g.convert("the dog") == "ðə dˈɔɡ"
    assert g.convert("it will be.").endswith("bˈi.")      # punctuation after it: the boundary form
    assert g.convert("be") == "bˈi"                         # the end of the text is a boundary
    assert g.convert("be it") == "bi ɪt"                    # a form it does not list: the lexicon value
    assert g.convert("to it, to dog, to.") == "tʊ ɪt, tə dˈɔɡ, tˈu."


def test_the_next_sound_is_the_next_word_as_read_from_the_right(tmp_path):
    g = _container(tmp_path)
    # the second "the" reads "ði" before the vowel; the first reads the consonant ð of that form
    assert g.convert("the the apple") == "ðə ði ˈæpəl"


def test_each_inflection_is_written_by_the_container_s_suffix_rules(tmp_path):
    g = _container(tmp_path)
    assert g.convert("cats dogs boxes") == "kˈæts dˈɔɡz bˈɑksɪz"   # -s by the stem's last sound, -es stem
    assert g.convert("walked waited") == "wˈɔkt wˈATᵻd"            # -ed, and drop_last + before_last
    assert g.convert("walking waiting dogging") == "wˈɔkɪŋ wˈATɪŋ dˈɔɡɪŋ"   # -ing, a doubled consonant (regex)


def test_a_word_no_rule_reads_is_guessed_then_converted_into_the_lexicon_alphabet(tmp_path):
    g = _container(tmp_path)
    assert g.convert("high") == "hI"           # the guess "haɪ": the tied source a^ɪ matched untied
    assert g.convert("shop") == "Sɑp"          # replace (ɑː) then the ordered `then` pairs (ʃ)
    assert g.convert("frobs") == "fɹɑbs"       # an unknown stem is no inflection: the guess, converted


def test_a_capitalized_word_takes_the_case_stress_after_its_next_sound_form(tmp_path):
    g = _container(tmp_path)
    assert g.convert("It") == "ˌɪt"            # Capitalized, no stress mark: the mark before its first vowel
    assert g.convert("IT") == "ˈɪt"            # ALL CAPS
    assert g.convert("OK") == "ˈokA"           # ALL CAPS with a lone secondary mark: it becomes the primary one
    assert g.convert("Ok") == "ˌokA"           # Capitalized and already marked: unchanged
    assert g.convert("Well") == "wˈɛl"
    assert g.convert("The apple") == "ði ˈæpəl"   # an `except` word keeps its next-sound form unmarked
    assert g.convert("To it") == "tˌʊ ɪt"       # the next-sound form first, then the case stress
    assert g.convert("High") == "hI"            # the guess takes no case stress


def test_a_tagged_form_is_informative_and_the_lexicon_value_is_read(tmp_path):
    assert _container(tmp_path).convert("read") == "ɹˈid"


@pytest.mark.parametrize("layout", ["no_index", "index_without_context"])
def test_a_lexicon_shipped_without_context_rules_reads_as_before(tmp_path, layout):
    """The reading of every lexicon published before context files existed: no next-sound form, no case stress, the
    guess in the fallback's own alphabet, and the inflection rules this reader has always written."""
    if layout == "no_index":
        g2p = tmp_path / "modules" / "g2p"
        g2p.mkdir(parents=True)
        (g2p / "en_lexicon.txt").write_text("".join(f"{w}\t{p}\n" for w, p in LEXICON.items()), encoding="utf-8")
        g = G.load_runner(str(tmp_path))
    else:
        g = _container(tmp_path, contexts=False)
    assert g.convert("the apple, to it. It be") == "ðə ˈæpəl, tə ɪt. ɪt bi"
    assert g.convert("cats dogs boxes dog's") == "kˈæts dˈɔɡz bˈɑksᵻz dˈɔɡz"
    assert g.convert("walked waited walking") == "wˈɔkt wˈAtᵻd wˈɔkɪŋ"
    assert g.convert("high shop") == "haɪ ʃɑːp"
    # -es is dropped only before a hissing sound, else the word is stem + s (here unknown: the guess), and a
    # possessive is read as its word's plural
    assert g.convert("doges boxe's") == "dɑːɡɛs bˈɑksᵻz"


def test_a_context_file_in_another_alphabet_is_refused_by_name(tmp_path):
    with pytest.raises(RuntimeError, match="'misread-9'.*'test-alphabet-1'"):
        _container(tmp_path, context=dict(CONTEXT, alphabet="misread-9"))


def test_a_context_file_whose_lexicon_alphabet_is_undeclared_is_refused_by_name(tmp_path):
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*'test-alphabet-1'.*None"):
        _container(tmp_path, alphabets={})


def test_the_syllabic_substitution_converts_the_guess_between_its_replace_and_then_pairs(tmp_path):
    table = {"replace": [["ɛl", "l̩"]], "syllabic": {"regex": "(\\S)̩", "replace": "ᵊ\\1"}, "then": [["ɹ", "r"]]}
    g = _container(tmp_path, context=dict(CONTEXT, from_fallback_alphabet=table))
    assert g.convert("frel") == "frᵊl"         # the guess "fɹɛl": replace writes "l̩", syllabic "ᵊl", then "r"


def test_a_context_file_missing_a_required_key_is_refused_by_name(tmp_path):
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*holds no \\['sound_classes'\\]"):
        _container(tmp_path, context={k: v for k, v in CONTEXT.items() if k != "sound_classes"})


def test_a_refusing_suffix_rule_sends_the_inflected_word_to_the_guess(tmp_path):
    suffixes = dict(CONTEXT["suffixes"], s=[{"last": "ɡ", "refuse": True}, {"append": "z"}])
    g = _container(tmp_path, context=dict(CONTEXT, suffixes=suffixes))
    assert g.convert("dogs cats") == "dɑɡs kˈætz"   # "dogs" is the guess "dɑːɡs" converted, not "dˈɔɡz"


def test_a_before_last_rule_chooses_the_ending_by_the_stem_s_before_last_sound(tmp_path):
    g = _container(tmp_path)
    # wˈAt and wˈɛt differ only before their last sound: the before_last rule takes the first, not the second
    assert g.convert("waited weted") == "wˈATᵻd wˈɛtᵻd"
    assert g.convert("waiting weting") == "wˈATɪŋ wˈɛtɪŋ"


def test_a_context_file_named_outside_the_container_is_refused_unread(tmp_path, monkeypatch):
    (tmp_path / "outside.json").write_text(json.dumps(CONTEXT, ensure_ascii=False), encoding="utf-8")
    read = []
    read_text = G.Path.read_text
    monkeypatch.setattr(G.Path, "read_text", lambda self, *a, **k: read.append(self.name) or read_text(self, *a, **k))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*'../outside.json'.*does not hold"):
        _container(tmp_path / "box", index_fields={"contexts": {"en-us": "../outside.json"}})
    assert read == ["index.json"]


@pytest.mark.parametrize("build, named", [
    (dict(context=dict(CONTEXT, version="2")), "'nbx-g2p-context' version '2'"),
    (dict(index_fields={"version": "2"}), "'nbx-g2p-lexicons' version '2'"),
], ids=["context", "index"])
def test_a_g2p_file_of_another_version_is_refused_by_name(tmp_path, build, named):
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{named}"):
        _container(tmp_path, **build)


def test_stems_for_an_inflection_without_suffix_rules_are_refused_by_name(tmp_path):
    suffixes = {k: v for k, v in CONTEXT["suffixes"].items() if k != "ed"}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*finds stems for \\['ed'\\]"):
        _container(tmp_path, context=dict(CONTEXT, suffixes=suffixes))
