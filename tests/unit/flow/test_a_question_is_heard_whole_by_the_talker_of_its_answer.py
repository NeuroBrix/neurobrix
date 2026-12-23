"""A vision-language model whose talker is conditioned on the whole question (`condition_type`
"prompt_embeds_plus_hidden"), on both branches: the text and the vectors its flow hands the talker, what it runs when the
voice of a recording says a given text, and the run of tokens its answer never writes twice."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.sampling_contract import NoRepeatedRun
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import H, HEARD, LM, SEEN, Walk
from tests.unit.talker_facts import SPEECH

A, B, HYPHEN, END = 1097, 1098, 1045, 1
CACHED = pytest.mark.parametrize("cached", [True, False], ids=["cached", "recomputed"])


def _walk(side, tmp_path, monkeypatch, visuals=(), sound=False, speech=SPEECH, resolved=None, **more):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, "ming", visuals, sound, topology={"speech": speech},
                resolved={"global.mode": "audio", **(resolved or {})}, max_tokens=6, **more)
    if side == "triton":                                               # the library moves a tensor to a card only
        monkeypatch.setattr("neurobrix.triton.flow.vlm.needs_move", lambda _tensor, _device: False)
    walk.said, decode = [], walk.tokenizer.decode
    walk.tokenizer.decode = lambda ids, *, skip_special_tokens: decode(
        [i for i in ids if not (skip_special_tokens and i < 1000)], skip_special_tokens=False)
    walk.flow._talk = lambda text, condition: (walk.calls.append(("talk", text)), walk.said.append((text, condition)))
    return walk


@SIDES
@CACHED
@pytest.mark.parametrize("sense", ["text", "image", "video", "audio"])
def test_the_talker_hears_the_question_with_its_vectors_plus_the_rows_of_its_first_run(sense, cached, side, tmp_path, monkeypatch):
    visuals = {"image": [("image", [4])], "video": [("video", [8])]}.get(sense, [])
    walk = _walk(side, tmp_path, monkeypatch, visuals, sense == "audio").decode(monkeypatch, [A, HYPHEN, B, END], cached)
    ((text, condition),), (prompt, positions) = walk.said, walk.steps[0]
    assert text == "ab" and walk.side.dtype_of(condition) == "float32"
    rows = np.asarray(condition.numpy())
    assert rows.shape == (1, len(positions[0]), H) and (rows == rows[..., :1]).all()
    # the rows of the first run are their positions (`_vlm_walk`); what is left is the question as it was read
    posed = rows[0, :, 0] - np.array(positions[0], np.float32)
    assert walk._text(posed) == prompt
    first = {"image": SEEN, "video": SEEN, "audio": HEARD}.get(sense)
    assert first is None or first in posed.tolist()


@SIDES
@pytest.mark.parametrize("persistent", [True, False])
def test_the_language_model_is_let_go_before_its_talker_runs(persistent, side, tmp_path, monkeypatch):
    walk = _walk(side, tmp_path, monkeypatch)
    walk.flow.ctx.persistent_mode = persistent
    walk.decode(monkeypatch, [A, END])
    after = walk.calls[max(i for i, call in enumerate(walk.calls) if call == ("run", LM)) + 1:]
    assert after == ([] if persistent else [("unload", LM)]) + [("talk", "a")]


@SIDES
def test_an_answer_in_text_is_not_spoken(side, tmp_path, monkeypatch):
    walk = _walk(side, tmp_path, monkeypatch, resolved={"global.mode": "text"})
    walk.flow.ctx.persistent_mode = False
    walk.decode(monkeypatch, [A, END])
    assert walk.said == [] and walk.calls[-1] == ("unload", LM)


@SIDES
@pytest.mark.parametrize("speech,said", [(None, "declares None"), ({"condition_type": "hidden_tap"}, "declares 'hidden_tap'")])
def test_an_answer_no_talker_of_the_build_can_speak_is_refused_before_it_is_written(speech, said, side, tmp_path, monkeypatch):
    walk = _walk(side, tmp_path, monkeypatch, speech=speech)
    with pytest.raises(RuntimeError, match=said):
        walk.decode(monkeypatch, [A, END])
    assert walk.calls == []


@SIDES
def test_the_voice_of_a_recording_says_the_prompt_and_nothing_answers(side, tmp_path, monkeypatch):
    given = {"global.reference_audio": "voice.wav", "global.reference_text": "words"}
    walk = _walk(side, tmp_path, monkeypatch, resolved=given)
    walk.flow.execute()
    assert walk.calls == [("talk", "say")] and walk.said == [("say", None)]
    walk = _walk(side, tmp_path, monkeypatch, resolved={**given, "global.prompt": ""})
    with pytest.raises(RuntimeError, match="pass --prompt"):
        walk.flow.execute()


@SIDES
def test_a_language_model_that_gives_one_row_alone_is_refused(side, tmp_path, monkeypatch):
    walk = _walk(side, tmp_path, monkeypatch)
    output = walk.flow._get_component_output
    walk.flow._get_component_output = lambda name: output(name)[:, -1:] if name == LM else output(name)
    with pytest.raises(RuntimeError, match=r"hidden rows \(1, 1, 4\) for a question of"):
        walk.decode(monkeypatch, [A, END])


# -- the run of tokens an answer never writes twice --------------------------------------------------------------------
# The creator hands the question's ids to the library with its vectors (modeling_bailingmm.py:697-702,
# `self.model.generate(input_ids=input_ids, .., inputs_embeds=words_embeddings`; the rule is test_audio_tasks.py:206,
# `"no_repeat_ngram_size": 10`). transformers 4.52.4, the one it pins (requirements.txt:23), keeps them
# (generation/utils.py:737, 2426) and its loop filters on the question and the answer (utils.py:3576
# `next_token_scores = logits_processor(input_ids, next_token_logits)`; logits_process.py:861-926, 970-986).

def _banned_by_the_library(size, ids):
    """`_calc_banned_ngram_tokens` for one sequence, in its own words."""
    if len(ids) + 1 < size:
        return []
    runs = {}
    for run in zip(*[ids[i:] for i in range(size)]):
        runs[tuple(run[:-1])] = runs.get(tuple(run[:-1]), []) + [run[-1]]
    return runs.get(tuple(ids[len(ids) + 1 - size:]), [])


@pytest.mark.parametrize("size", [1, 2, 3, 10])
def test_the_tokens_held_back_are_the_library_s_on_the_question_and_the_answer(size):
    rng = np.random.default_rng(size)
    for start in (0, 1, 2, 40):
        question, answer = rng.integers(0, 3, start).tolist(), []
        rule = NoRepeatedRun({"no_repeat_ngram_size": size}, question, "test")
        for token in rng.integers(0, 3, 40).tolist():
            assert sorted(rule.refused(answer)) == sorted(_banned_by_the_library(size, question + answer))
            answer.append(token)


@pytest.mark.parametrize("defaults,said", [({}, "has no 'no_repeat_ngram_size'"), ({"no_repeat_ngram_size": 0}, "no_repeat_ngram_size"),
                                           ({"no_repeat_ngram_size": None}, "no_repeat_ngram_size")])
def test_the_length_of_the_run_is_the_container_s(defaults, said):
    with pytest.raises(ContractRefusal, match=said):
        NoRepeatedRun(defaults, [], "test")


@SIDES
@CACHED
def test_the_draw_is_told_what_the_question_and_the_answer_hold_back(cached, side, tmp_path, monkeypatch):
    """The question reads `U<i>[I][I][I][I]</i>\nsayA`; a run of two is held back from it, then from the answer."""
    walk = _walk(side, tmp_path, monkeypatch, [("image", [4])], resolved={"global.mode": "text"}, no_repeat_ngram_size=2)
    say = [1000 + ord(sign) for sign in "say"]
    walk.decode(monkeypatch, [say[0], say[0], say[1], END], cached)
    image = walk.tokenizer.encode("[I]", padding=False, add_special_tokens=False)[0]
    assert walk.host("global.input_ids")[0].tolist().count(image) == 4
    assert walk.held_back == [[], [say[1]], sorted([say[0], say[1]]), [say[2]]]
