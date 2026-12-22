"""The prompt that holds the places of an image and of a sound (core/flow/placed_prompt.py), both branches' one brick:
the parts in the order the container declares, each mark opened, spread and closed as the creator's processor writes
it, and every fact it needs refused by name when absent."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import placed_prompt as brick
from tests.unit.tokenizer_facts import config, facts

ORDER = {"prompt_order": ["image", "audio", "text"]}
IDS = {"image_token_id": 9, "audio_token_id": 8, "audio_start_token_id": 11, "audio_end_token_id": 12}


class _Tokenizer:
    facts = facts(pad_token_id=0)
    chat_template_text = ""

    def __init__(self, marks=1):
        self.marks, self.seen = marks, []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        self.seen.append(messages)
        content = messages[0]["content"]
        parts = [{"type": "text"}] if isinstance(content, str) else content
        written = [i for p in parts for i in ([5] if p["type"] == "text" else [IDS[p["type"] + "_token_id"]] * self.marks)]
        return [2, *written, 3]

    def encode(self, text, padding, add_special_tokens):
        assert not padding and not add_special_tokens
        return {"<b>": [6], "<e>": [7]}[text]


def _ctx(root, tokenizer=None, ids=IDS, **texts):
    path = root / "modules" / "tokenizer" / "tokenizer_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config(**{"boi_token": "<b>", "eoi_token": "<e>", **texts})))
    return SimpleNamespace(modules={"tokenizer": tokenizer or _Tokenizer()}, variable_resolver=SimpleNamespace(
        get=lambda *a, **k: None), pkg=SimpleNamespace(cache_path=str(root), defaults={"lm_config": dict(ids)}))


@pytest.mark.parametrize("order,parts,ids", [
    (["image", "audio", "text"], ["image", "audio", "text"], [2, 6, 9, 9, 7, 11, 8, 8, 8, 12, 5, 3]),
    (["audio", "text", "image"], ["audio", "text", "image"], [2, 11, 8, 8, 8, 12, 5, 6, 9, 9, 7, 3]),
    (["image", "text", "audio"], ["image", "text", "audio"], [2, 6, 9, 9, 7, 5, 11, 8, 8, 8, 12, 3])])
def test_the_parts_are_written_in_the_declared_order(order, parts, ids, tmp_path):
    tokenizer = _Tokenizer()
    turn = brick.placed_prompt(_ctx(tmp_path, tokenizer), {"prompt_order": order}, "say", {"audio": 3, "image": 2})
    ((message,),) = tokenizer.seen
    assert [p["type"] for p in message["content"]] == parts and {"type": "text", "text": "say"} in message["content"]
    assert turn.ids == ids and turn.row_ids == [0 if i in (8, 9) else i for i in ids]
    assert {s: ids[a:b] for s, (a, b) in turn.spans.items()} == {"image": [9, 9], "audio": [8, 8, 8]}
    pieces = turn.pieces()
    assert [i for _s, a, b in pieces for i in ids[a:b]] == ids
    assert [s for s, _a, _b in pieces] == ["text", [p for p in parts if p != "text"][0], "text",
                                           [p for p in parts if p != "text"][1], "text"]


@pytest.mark.parametrize("sense,ids", [("image", [2, 6, 9, 9, 7, 5, 3]), ("audio", [2, 5, 11, 8, 8, 12, 3])])
def test_a_request_without_a_sense_keeps_the_order_of_the_others(sense, ids, tmp_path):
    turn = brick.placed_prompt(_ctx(tmp_path), {"prompt_order": ["image", "text", "audio"]}, "say", {sense: 2})
    assert turn.ids == ids


def test_a_text_alone_asks_for_no_fact_of_a_sense(tmp_path):
    tokenizer = _Tokenizer()
    turn = brick.placed_prompt(_ctx(tmp_path, tokenizer, ids={}, boi_token=None), {}, "say", {})
    assert tokenizer.seen == [[{"role": "user", "content": "say"}]]
    assert turn == ([2, 5, 3], [2, 5, 3], {}) and turn.pieces() == [("text", 0, 3)]


@pytest.mark.parametrize("order", [["audio", "text"], ["image", "audio"], ["image", "image", "text"],
                                   ["image", "text", "video"]], ids="-".join)
def test_an_order_that_does_not_place_the_request_is_refused(order, tmp_path):
    with pytest.raises(ContractRefusal, match="prompt_order"):
        brick.placed_prompt(_ctx(tmp_path), {"prompt_order": order}, "say", {"image": 2})


@pytest.mark.parametrize("sense,key", [("image", "image_token_id"), ("audio", "audio_token_id"),
                                       ("audio", "audio_start_token_id"), ("audio", "audio_end_token_id")])
def test_an_id_the_container_does_not_give_is_refused(sense, key, tmp_path):
    ctx = _ctx(tmp_path, ids={k: v for k, v in IDS.items() if k != key})
    with pytest.raises(ContractRefusal, match=key):
        brick.placed_prompt(ctx, ORDER, "say", {sense: 1})


@pytest.mark.parametrize("key", ["boi_token", "eoi_token"])
def test_an_image_text_the_creator_does_not_write_is_refused(key, tmp_path):
    with pytest.raises(ContractRefusal, match=key):
        brick.placed_prompt(_ctx(tmp_path, **{key: None}), ORDER, "say", {"image": 1})


@pytest.mark.parametrize("marks", [0, 2])
def test_a_mark_the_template_does_not_write_once_is_refused(marks, tmp_path):
    with pytest.raises(RuntimeError, match=f"wrote {marks} mark"):
        brick.placed_prompt(_ctx(tmp_path, _Tokenizer(marks)), ORDER, "say", {"audio": 2})


def test_the_one_input_of_a_component_is_read_on_its_graph(tmp_path):
    graph = tmp_path / "components" / "c" / "graph.json"
    graph.parent.mkdir(parents=True)
    spec = {"input::x": {"is_input": True, "input_name": "x"}, "weight": {}}
    graph.write_text(json.dumps({"tensors": spec}))
    assert brick.sole_input(tmp_path, "c") == "x"
    graph.write_text(json.dumps({"tensors": {**spec, "input::y": {"is_input": True, "input_name": "y"}}}))
    with pytest.raises(ContractRefusal, match="components/c/graph.json"):
        brick.sole_input(tmp_path, "c")


@pytest.mark.parametrize("mask", [np.ones((1, 4), bool), np.ones((1, 5), np.int64)], ids=["length", "dtype"])
def test_a_mask_that_is_not_one_flag_per_vector_is_refused(mask):
    with pytest.raises(RuntimeError, match="over 5 vectors"):
        brick.kept_places(mask, 5, "'tower' output 1")


def test_the_flow_is_chosen_by_the_declared_front_end(tmp_path):
    member = tmp_path / "modules" / "processor" / "preprocessor_config.json"
    with pytest.raises(ContractRefusal, match="preprocessor_config.json"):
        brick.places_patches_and_sounds(tmp_path)
    member.parent.mkdir(parents=True)
    for kind, placed in (("patch_pos_grid", True), ("native_patch_grid", False)):
        member.write_text(json.dumps({"type": kind}))
        assert brick.places_patches_and_sounds(tmp_path) is placed
