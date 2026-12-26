"""Two sites of the derivation: the head a decoding flow runs on the last position of every step, and the decoder a
recording's flow runs one token at a time over the encoder's frames. Both components are the ones the container names."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import derived_census as D  # noqa: E402

GRAPHS = {
    "head": {"tensors": {"input::hidden": {"input_name": "hidden_states", "shape": [1, 7, 24]},
                         "param::w": {"shape": [24, 99]}}},
    "encoder": {"tensors": {"op::frames": {"shape": [1, 1500, 24]}}, "output_tensor_ids": ["op::frames"]},
    "decoder": {"tensors": {"param::w": {"shape": [24, 24]}, "input::input_ids": {"shape": [1, 4]},
                            "input::encoder_hidden_states": {"shape": [1, 1500, 24]},
                            "op::last": {"output_name": "last_hidden_state"}},
                "output_tensor_ids": ["op::last"]},
}


def _topology(head, stages=({"component": "encoder", "execution": "forward"},)):
    return {"components": dict.fromkeys(GRAPHS, {}),
            "flow": {"type": "encoder_decoder", "stages": list(stages),
                     "generation": {"lm_component": "decoder", "head_component": head}}}


#: a recording's flow that carries its text from window to window
LISTENS = {"max_tokens": 448, "transcription": {"previous_text_max_tokens": 224}, "forced_decoder_ids": [[1, 5], [2, 6]]}


@pytest.fixture
def graphs(monkeypatch):
    from neurobrix.core.flow import decoder_kv
    plan = {"arange_uids": ["op::positions"], "self_attn_uids": ["op::self"], "num_heads": 6}
    monkeypatch.setattr(D, "raw_graph", lambda model, comp: GRAPHS[comp])
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: comp)
    monkeypatch.setattr(decoder_kv, "decoder_self_attention_plan", lambda graph: plan if graph == "decoder" else None)
    return plan


def test_the_head_is_keyed_on_one_row_of_the_decoder_s_width(graphs):
    ((name, low, high, step),) = D._text_head_sites("m", _topology("head"))
    assert (low, high) == (1, 1) and "head" in name
    assert step(1) == [("head", {"hidden_states": [1, 1, 24]})]


def test_a_decoder_whose_graph_gives_the_logits_has_no_head_site(graphs):
    assert D._text_head_sites("m", _topology(None)) == []


def test_the_decoder_is_keyed_from_its_first_token_to_its_last_and_its_head_after_it(graphs):
    before, decoder, head = D._encoder_decoder_sites("m", _topology("head"), LISTENS,
                                             {"components": [{"name": "decoder", "dtype": "float16"}], "kv_cache": {"max_cache_len": 900}})
    margin = 1 + 224 + 1 + 2                   # the text before and its marker, the start token, the forced two
    assert before[1:3] == (1, margin) and decoder[1:3] == (2, margin + 448)      # the text before a window, then its tokens
    first, later = before[3](1), decoder[3](9)
    assert first == [("decoder", {"input_ids": [1, 1], "encoder_hidden_states": [1, 1500, 24],
                                  "__kv__": {"prefill": True, "dtype": "float16", "uids": {"op::self"}}})]
    assert later[0][1]["__kv__"] == {"len": 9, "dtype": "float16", "heads": 6, "uids": {"op::self"}}
    assert head[1:3] == (1, 1) and head[3](1) == [("head", {"hidden_states": [1, 1, 24]})]


def test_a_decoder_that_times_its_words_rereads_the_whole_text_in_one_pass(graphs, monkeypatch):
    """`EncoderDecoderFlow.align` hands every token at once: the prefill is keyed up to the last length of the cache."""
    timed = {**GRAPHS["decoder"], "tensors": {**GRAPHS["decoder"]["tensors"], "op::scores": {"output_name": "alignment_scores"}},
             "output_tensor_ids": ["op::last", "op::scores"]}
    monkeypatch.setitem(GRAPHS, "decoder", timed)
    plan = {"components": [{"name": "decoder", "dtype": "float16"}], "kv_cache": {"max_cache_len": 900}}
    before, decoder, head = D._encoder_decoder_sites("m", _topology("head"), LISTENS, plan)
    assert before[1:3] == head[1:3] == (1, decoder[2])          # and the head reads every row of that text
    assert head[3](9) == [("head", {"hidden_states": [1, 9, 24]})]


def test_a_flow_with_no_encoder_or_no_cache_keys_no_step(graphs):
    plan = {"components": [{"name": "decoder", "dtype": "float16"}]}
    assert D._encoder_decoder_sites("m", _topology("head", stages=()), {"max_tokens": 448}, plan) == []
    graphs["arange_uids"] = []
    assert D._encoder_decoder_sites("m", _topology("head"), {"max_tokens": 448}, plan) == []


@pytest.mark.parametrize("args, value", [
    ([{"type": "int", "value": 3}], 3), ([{"type": "tensor", "value": 3}], None), ([], None), ([5], None)])
def test_an_argument_is_read_where_the_graph_states_a_value(args, value):
    assert D._arg({"attributes": {"args": args}}, 0) == value
