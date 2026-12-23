"""What a talker conditioned on the whole question reads (`core/flow/spoken_prompt`): the pieces of a text, the two rows of
tokens, the candidates of a draw, the sound codes. The pieces are the ones the creator's own functions made of these texts
(`BailingTalker.omni_audio_generation`, `cut_text`, played on 20000 drawn texts too)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import spoken_prompt as sp
from tests.unit.talker_facts import END, LAYOUT, OFFSET, SPEECH, VOICES, Words, write_module

TEN = "我们今天去公园看花好"
PIECES = {
    "Hello world. How are you today my friend? I am fine and the tower is 330 metres tall, built in 1889.":
        ["Hello world How are you today my friend？ I am fine and the tower is 三三零 metres tall，", "built in 幺八八九"],
    "One two three four five six seven eight nine ten eleven twelve 3. thirteen fourteen fifteen, yes.":
        ["One two three four five six seven eight nine ten eleven twelve 三。", "thirteen fourteen fifteen， yes"],
    "a b c d e f g h i j k l m. n o p q r s t u, v w x y z": ["a b c d e f g h i j k l m", "n o p q r s t u， v w x y z"],
    "first line\nsecond line here\nand a third one that goes on and on until the end\n":
        ["first line second line here and a third one that goes on and on until the end。"],
    "你好，我是一个助手。今天是2024年5月1日，天气很好。": ["你好，我是一个助手。今天是二零二四年五月一日，", "天气很好。"],
    "我们今天去公园看花好吗这是一条测试语句巴黎铁塔很高" * 2 + "我们今天去公园看花好吗这是一条测试":
        ["我们今天去公园看花好吗这是一条测试语句巴黎铁塔很高" * 2, "我们今天去公园看花好吗这是一条测试。"],
    "我们今天去公园看花好吗这是一条测试语句，巴黎铁塔很高我们今天去公园看花好吗这是一条测试语句巴黎，去公园。好的。再见朋友们，我们走":
        ["我们今天去公园看花好吗这是一条测试语句，", "巴黎铁塔很高我们今天去公园看花好吗这是一条测试语句巴黎，", "去公园。好的。再见朋友们，", "我们走"],
    "今天天气\n很好我们去公园看花吧\n好": ["今天天气，很好我们去公园看花吧，", "好"],
    "我们今天去公园看花，好吗。这是一条测试语句。": ["我们今天去公园看花，好吗。", "这是一条测试语句。"],
    "。，你好，世界。": ["。你好，世界。"],
    "ok": ["ok"],
    TEN + "我们今，" + TEN + "，我们今": [TEN + "我们今，", TEN + "，", "我们今"],                        # the later sentences' own length
    TEN + "我们今5.去好": [TEN + "我们今五去好"],                                                     # a point after a figure ends nothing
    TEN + ";我们\t" + TEN * 4: [TEN + "。", "我们，" + TEN * 4 + "。"],                              # a short end stands alone
    TEN * 5 + "我" + "a" * 99 + "\t" + TEN * 2 + "\t" + TEN * 2 + TEN[:9]:                          # a comma cut off alone
        [TEN * 5, "我" + "a" * 99, TEN * 2 + "，" + TEN * 2 + TEN[:9] + "。"],
}


@pytest.mark.parametrize("text", PIECES)
def test_a_text_is_cut_where_its_creator_cuts_it(text):
    assert sp.spoken_pieces(SPEECH, text) == PIECES[text]


def test_a_comma_cut_off_alone_at_the_end_is_no_piece():
    """The creator's own function stops there on an IndexError."""
    assert sp.spoken_pieces(SPEECH, TEN * 5 + "我" + "a" * 99 + "\t") == [TEN * 5, "我" + "a" * 99]


@pytest.mark.parametrize("text", ["", " \n ", "...", "()"])
def test_a_text_with_nothing_to_say_is_refused(text):
    with pytest.raises(RuntimeError, match="nothing to say"):
        sp.spoken_pieces(SPEECH, text)


def test_one_chinese_sign_makes_a_text_chinese():
    assert [sp.language_of(t) for t in ("hello 你", "hello", "\u9fff", "\ua000")] == ["zh", "en", "zh", "en"]


def _without(path):
    speech = copy.deepcopy(SPEECH)
    *parents, key = path.split(".")
    block = speech
    for name in parents:
        block = block[name]
    del block[key]
    return speech


@pytest.mark.parametrize("path", ["sentences", *(f"sentences.{k}" for k in SPEECH["sentences"]), "text_rules",
                                  "text_rules.brick", "text_rules.postprocess"])
def test_a_fact_the_cut_needs_is_refused_by_its_name(path):
    with pytest.raises(ContractRefusal, match=f"has no '{path.split('.')[-1]}'"):
        sp.spoken_pieces(_without(path), "ok")


@pytest.mark.parametrize("block,key,value", [("sentences", "rule", "by_ear"), ("text_rules", "brick", "other")])
def test_a_rule_the_engine_does_not_have_is_refused(block, key, value):
    with pytest.raises(ContractRefusal, match=value):
        sp.spoken_pieces({**SPEECH, block: {**SPEECH[block], key: value}}, "ok")


@pytest.mark.parametrize("heard", [0, 3])
def test_the_two_rows_are_of_one_length_and_leave_the_vectors_their_places(heard):
    rows = sp.talker_rows(SPEECH, heard, [31, 32, 33, 34, 35, 36], [41, 42], [51, 52, 53])
    opening = [11, 12, 13, *[7] * heard, 14, 15, 8, 16]
    assert rows.sounds == [*opening, 5, 31, 32, 33, 34, 35, 36]
    assert rows.words == [*opening, 41, 42, 51, 52, 53, 9, 10]
    assert (rows.condition, rows.speaker) == (3, 5 + heard)


def test_a_piece_fills_the_room_its_voice_leaves_and_no_more():
    full = sp.talker_rows(SPEECH, 0, [1] * 5, [2, 2], [3] * 3)
    assert len(full.sounds) == len(full.words) and full.words[-1] == LAYOUT["text_eos_id"]
    with pytest.raises(RuntimeError, match="too long for this voice.*3 tokens and the piece has 4"):
        sp.talker_rows(SPEECH, 0, [1] * 5, [2, 2], [3] * 4)


@pytest.mark.parametrize("key", ["", *LAYOUT])
def test_a_mark_the_container_does_not_write_is_refused_by_its_name(key):
    with pytest.raises(ContractRefusal, match=f"has no '{key or 'prompt_layout'}'"):
        sp.talker_rows(_without(f"prompt_layout.{key}" if key else "prompt_layout"), 0, [1] * 5, [2], [3])


def _candidates(logits, step, **sampling):
    speech = {**SPEECH, "talker_sampling": {**SPEECH["talker_sampling"], **sampling}}
    return np.flatnonzero(np.isfinite(sp.talker_choices(speech, np.asarray(logits, np.float64), step))).tolist()


def test_the_end_counts_among_the_k_and_is_not_drawn_too_soon():
    logits = [0, 1, 5, 4, 3, 2, 9, 0]                      # the end (6) is the highest
    assert _candidates(logits, 1, top_k=3) == [2, 3]
    assert _candidates(logits, 2, top_k=3) == [2, 3, END]
    assert _candidates(logits, 2, top_k=99) == list(range(8))
    assert sp.talker_choices(SPEECH, np.array(logits, float), 2)[END] == 9


@pytest.mark.parametrize("key", ["temperature", "top_p", "repetition_penalty"])
def test_a_sampling_this_talker_does_not_make_is_refused(key):
    with pytest.raises(ContractRefusal, match=f"'{key}' = 0.5"):
        _candidates([0.0] * 8, 0, **{key: 0.5})


@pytest.mark.parametrize("path", ["talker_sampling", "talker_sampling.top_k", "talker_sampling.temperature", "talker_sampling.top_p",
                                  "talker_sampling.repetition_penalty", "min_new_token", "codec_eos_token_id"])
def test_a_fact_of_the_draw_is_refused_by_its_name(path):
    with pytest.raises(ContractRefusal, match=f"has no '{path.split('.')[-1]}'"):
        sp.talker_choices(_without(path), np.zeros(8), 0)


def test_a_token_is_a_group_of_sound_codes(tmp_path):
    write_module(tmp_path)
    groups = sp.CodeGroups(SPEECH, tmp_path)
    assert groups.tokens_of([0, 0, 1, 2, 0, 0, 4]) == [OFFSET + i for i in (6, 2, 5, 4)]
    assert groups.codes_of([OFFSET + i for i in (6, 2, 5, 4)]) == [0, 0, 1, 2, 0, 0, 4]
    assert groups.codes_of([]) == [0, 0, 0]
    with pytest.raises(ContractRefusal, match=r"no sign for the sound codes \[5, 6\]"):
        groups.tokens_of([6, 0, 5])
    for lost in (OFFSET - 1, OFFSET + 7):
        with pytest.raises(RuntimeError, match=rf"\[{lost}\], which group no sound codes"):
            groups.codes_of([OFFSET, lost])
    for key in ("offset", "tokenizer"):
        with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
            sp.CodeGroups(_without(f"code_grouping.{key}"), tmp_path)


def test_an_answer_is_said_without_its_marks_nor_its_hyphens():
    class Tokenizer:
        def decode(self, ids, skip_special_tokens):
            assert skip_special_tokens is True and ids == [1, 2]
            return "a well-known tower"
    assert sp.spoken_answer(Tokenizer(), np.array([1, 2])) == "a wellknown tower"


def _text(tmp_path, text, speaker, speech=SPEECH, resolved=None, modules=None):
    from types import SimpleNamespace
    write_module(tmp_path)
    ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=str(tmp_path)), variable_resolver=SimpleNamespace(resolved=resolved or {}),
                          modules={"speech_text": Words()} if modules is None else modules)
    return sp.TalkerText(ctx, speech, text, speaker, VOICES["ami"][0])


def test_a_voice_says_a_text_after_its_own_words(tmp_path):
    said = _text(tmp_path, "one two three", "ami")
    assert said.pieces == [[103, 103, 105]] and said.pad_id == LAYOUT["text_pad_id"]
    rows = said.rows(said.pieces[0], 0)
    assert rows.words[-7:] == [102, 104, 103, 103, 105, 9, 10]
    assert rows.sounds[-6:] == [OFFSET + i for i in (6, 2, 3, 4, 2, 3)]


def test_a_copied_voice_says_the_words_the_request_gives(tmp_path):
    said = _text(tmp_path, "one", None, resolved={"global.reference_text": "abcde"})
    assert said.rows([103], 0).words[7:10] == [105, 103, 9]
    with pytest.raises(RuntimeError, match="pass --reference-text"):
        _text(tmp_path, "one", None)


def test_the_words_of_a_voice_and_the_tokenizer_are_the_container_s(tmp_path):
    with pytest.raises(ContractRefusal, match="has no 'ami'"):
        _text(tmp_path, "one", "ami", {**SPEECH, "speaker_texts": {"ben": "one"}})
    for key in ("speaker_texts", "tokenizer"):
        with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
            _text(tmp_path, "one", "ami", _without(key))
    with pytest.raises(ContractRefusal, match="names 'speech_text'.*holds no such module"):
        _text(tmp_path, "one", "ami", modules={})
