"""A talker that draws its codes a frame at a time (contract 2.6 `flow.speech.components.predictor`) is planned at the
longest answer it can say: the question's rows it reads again, the head of the answer, a frame a step to its creator's most
(`talker_sampling.max_new_tokens`), and a sound made in windows.

Before: the plan of a request answered aloud asked such a container for `max_new_token`, which the contract gives to other
voices, and was refused. The numbers are counted by hand; every graph is built at other lengths. Both branches, no card."""
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.prism.test_each_part_of_a_voice_is_planned_at_what_the_flow_hands_it import BRANCHES, _bindings, _graph

QUESTION, SAID, MOST, GROUPS = 30, 12, 50, 16
PARTS = {"text_projection": "text", "hidden_projection": "seen", "backbone": "draw", "codec_head": "head",
         "codec_embedding": "codes", "predictor": "rest", "predictor_embedding": "tables", "vocoder": "sound"}
GRAPHS = {
    "text": _graph(hidden_state=[7, 23, 64]), "seen": _graph(hidden_state=[7, 23, 64]),
    "draw": _graph(inputs_embeds=[14, 23, 32], position_ids=[3, 14, 23]), "head": _graph(input=[7, 23, 32]),
    "codes": _graph(input=[7, 23]), "rest": _graph(inputs_embeds=[6, 23, 32], position_ids=[6, 23], head_index=[1]),
    "tables": _graph(input=[7, 9], table_index=[1]), "sound": _graph(codes=[7, 16, 79]),
}
SPEECH = {"components": PARTS, "num_code_groups": GROUPS, "talker_sampling": {"max_new_tokens": MOST},
          "assistant_layout": {"keep_prefix": 3, "pad_count": 4, "first_text_index": 3,
                               "codec_specials_order": ["a", "b", "c", "SPEAKER", "d", "e"]},
          "vocoder": {"chunk_size": 30, "left_context_size": 5}}


@pytest.fixture
def planned(tmp_path):
    def shapes(branch, tokens=SAID, question=QUESTION, mode="audio", **speech):
        held = _bindings(branch, tmp_path, GRAPHS, {"components": dict.fromkeys([*GRAPHS, "lm"], {}), "flow": {
            "type": "vlm", "generation": {"lm_component": "lm", "head_component": None}, "speech": {**SPEECH, **speech}}}, {"global.mode": mode})
        asked = SimpleNamespace(decode_tokens=tokens, seq_len=question)

        def shape(comp):
            got = held._received(comp, held.graph(comp), asked)
            return [[got.get(f"{t['input_name']}{axis}") for axis in range(len(t["shape"]))]
                    for t in held.graph(comp)["tensors"].values()]
        return shape
    return shapes


@BRANCHES
def test_each_part_is_planned_at_the_most_it_reads(branch, planned):
    shape = planned(branch)
    context = QUESTION + (3 + 4 + 1 + 1) + MOST - 1              # the question, the head of the answer, the frames but the last
    assert shape("draw") == [[1, context, 32], [3, 1, context]]
    assert shape("text") == shape("seen") == [[1, QUESTION, 64]]
    assert shape("codes") == [[1, 6]], "the codes that open the speech; then one a frame"
    assert shape("head") == [[1, 1, 32]] and shape("tables") == [[1, 1], [1]]
    assert shape("rest") == [[1, GROUPS, 32], [1, GROUPS], [1]], "the frame but its last code, behind the row it starts from"
    assert shape("sound") == [[1, 16, 30 + 5]]


@BRANCHES
def test_a_long_answer_is_projected_whole_and_a_short_sound_is_one_pass(branch, planned):
    shape = planned(branch, tokens=45, talker_sampling={"max_new_tokens": 20})
    assert shape("seen") == [[1, QUESTION, 64]] and shape("text") == [[1, QUESTION, 64]]    # said in 20 frames: 20 tokens
    assert shape("sound") == [[1, 16, 20]]


@BRANCHES
def test_the_text_projection_reads_the_head_of_the_answer_before_its_tokens(branch, planned):
    assert planned(branch, tokens=45)("text") == [[1, 3 + 45 - 1, 64]]


@BRANCHES
def test_a_text_answer_sizes_no_talker(branch, planned):
    shape = planned(branch, mode="text")
    assert {n for comp in GRAPHS for dims in shape(comp) for n in dims} == {None}


@BRANCHES
def test_a_talker_without_its_most_frames_is_refused_by_name(branch, planned):
    with pytest.raises(ContractRefusal, match="talker_sampling.*max_new_tokens"):
        planned(branch, talker_sampling={})("draw")
