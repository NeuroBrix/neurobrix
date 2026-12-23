"""What a speech-token TTS makes of its text before its speech LM reads it (chatterbox-tts 0.1.7 `tts.py:22-61`, its
`punc_norm`, whose own answers `ANSWERS` holds), and the places its learned position tables hold."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.speech_model import SpeechModel, tts_llm_stages
from neurobrix.core.flow.tts_llm import holds_positions, ruled_text, tts_llm_text_ids

RULES = {"empty_text": "You need to add some text for me to talk.", "capitalize_first": True, "collapse_whitespace": True,
         "replacements": [["...", ", "], ["\u2026", ", "], [":", ","], [" - ", ", "], [";", ", "], ["\u2014", "-"], ["\u2013", "-"],
                          [" ,", ","], ["\u201c", "\""], ["\u201d", "\""], ["\u2018", "'"], ["\u2019", "'"]],
         "sentence_enders": [".", "!", "?", "-", ","], "final_mark": "."}
ANSWERS = {
    "": "You need to add some text for me to talk.",
    "hello   world": "Hello world.",
    "wait... what; now": "Wait,  what,  now.",
    "\u201cquoted\u201d \u2014 it\u2019s": "\"quoted\" - it's.",
    "a list:": "A list,",
    "well\u2026": "Well,",
    "  lead": "lead.",
    "one , two - three": "One, two, three.",
    "Done!  ": "Done!",
    "\u00e9cole": "\u00c9cole.",
}
OWN = SpeechModel("lm", "cond_enc")
DEFAULTS = {"start_text_token": 255, "stop_text_token": 0, "text_space_marker": "[SPACE]"}


@pytest.mark.parametrize("text", list(ANSWERS))
def test_the_text_is_rewritten_as_its_creator_rewrites_it(text):
    assert ruled_text(text, RULES, "rules") == ANSWERS[text]


@pytest.mark.parametrize("key", list(RULES))
def test_a_missing_rule_is_refused_by_name(key):
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        ruled_text("hello", {k: v for k, v in RULES.items() if k != key}, "rules")


def _container(root, member):
    path = root / "modules" / "tokenizer" / "tokenizer_config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(member), encoding="utf-8")
    return root


class _Tokenizer:
    def __init__(self, wrap):
        self.wrap, self.seen = wrap, []

    def encode(self, text, padding, add_special_tokens):
        assert padding is False and add_special_tokens is False
        self.seen.append(text)
        return self.wrap([7, 8])


@pytest.mark.parametrize("wrap", [list, lambda ids: [ids], np.array, lambda ids: np.array([ids])])
def test_the_ruled_text_is_tokenized_between_its_marks_with_its_spaces_written(wrap, tmp_path):
    tokenizer = _Tokenizer(wrap)
    assert tts_llm_text_ids({"tokenizer": tokenizer}, "hello  world", DEFAULTS, _container(tmp_path, {"text_rules": RULES}), OWN) == [255, 7, 8, 0]
    assert tokenizer.seen == ["Hello[SPACE]world."]


def test_a_container_without_a_text_fact_is_refused_by_name(tmp_path):
    root = _container(tmp_path, {})
    with pytest.raises(ContractRefusal, match="has no 'text_rules'"):
        tts_llm_text_ids({"tokenizer": _Tokenizer(list)}, "hi", DEFAULTS, root, OWN)
    for key in DEFAULTS:
        with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
            tts_llm_text_ids({"tokenizer": _Tokenizer(list)}, "hi", {k: v for k, v in DEFAULTS.items() if k != key}, root, OWN)


def test_the_stages_are_found_by_their_role_wherever_they_stand():
    ve, lm = {"component": "a", "role": "speaker_embedding"}, {"component": "b", "role": "speech_lm"}
    other = {"component": "c", "execution": "forward", "role": "other"}
    assert tts_llm_stages({"flow": {"stages": [other, lm, ve]}}) == (ve, lm)
    for stages, name in (([ve], "speech_lm"), ([lm, other], "speaker_embedding")):
        with pytest.raises(ContractRefusal, match=name):
            tts_llm_stages({"flow": {"stages": stages}})
    with pytest.raises(ContractRefusal, match="has no 'role'"):
        tts_llm_stages({"flow": {"stages": [{"component": "a", "execution": "forward"}]}})


def test_a_place_the_table_does_not_hold_is_refused():
    table = SimpleNamespace(shape=(4, 8))
    holds_positions(table, 4, "the text")
    with pytest.raises(RuntimeError, match="the text takes 5 positions and this model's table holds 4"):
        holds_positions(table, 5, "the text")
