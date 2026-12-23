"""A tokenizer learns every fact from its module's tokenizer_config.json, as the container contract types it
(section 2.3, red line 23), and invents none.

What this would catch: a key read with a default again (a missing `pad_token_id` padding with 0, a missing
`padding_side` padding right), a runner chosen by which files happen to be in the folder instead of the declared
`tokenizer_class`, a special token whose text and id disagree reconciled silently, the framing dropping the creator's
EOS on truncation, an image's prompt built without its image-start id."""
import importlib
import json
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.tokenizer.contract import tokenizer_facts
from neurobrix.core.module.tokenizer.sp_tokenizer import HFTokenizer, frame_ids, load_tokenizer_from_path
from neurobrix.core.runtime.prompt_length import image_creation_ids
from tests.unit.decoder_facts import decoding
from tests.unit.tokenizer_facts import BASE, config, facts

#: null at the contract: the keys the base writes null, and the length of a tokenizer its creator sets none
NULLABLE = {k for k, v in BASE.items() if v is None} | {"model_max_length"}


#: read by the prompt written through the chat template, and refused there (`test_a_sense_is_read_at_places_of_the_prompt`)
OF_THE_TEMPLATE = {"chat_template_kwargs"}


@pytest.mark.parametrize("key", sorted(set(BASE) - OF_THE_TEMPLATE))
def test_every_contract_key_absent_is_refused_by_its_name(key):
    cfg = config()
    del cfg[key]
    with pytest.raises(ContractRefusal, match=f"'{key}'"):
        tokenizer_facts(cfg, "m modules/tokenizer/tokenizer_config.json")


@pytest.mark.parametrize("key", sorted(set(BASE) - NULLABLE))
def test_a_key_the_contract_never_types_null_is_refused_null(key):
    with pytest.raises(ContractRefusal, match=f"'{key}' is null"):
        facts(**{key: None})


@pytest.mark.parametrize("key,value", [
    ("tokenizer_class", "LlamaTokenizerFast"),     # a vendor class name is not a runner of the engine
    ("padding_side", "center"),
    ("truncation_side", "middle"),
    ("add_bos_token", 1),                          # an int is not the contract's bool
    ("model_max_length", 10 ** 30),                # the vendor's sentinel is no length
    ("eos_token_id", [2, "x"]),
])
def test_a_value_outside_its_type_or_closed_set_is_refused(key, value):
    with pytest.raises(ContractRefusal, match=key):
        facts(**{key: value})


def test_a_nullable_fact_a_use_needs_is_refused_when_null():
    f = facts(pad_token_id=None)
    with pytest.raises(ContractRefusal, match="'pad_token_id' is null"):
        frame_ids([5, 6], f, 4, padding=True, add_special_tokens=False)


@pytest.mark.parametrize("side,kept", [("right", [5, 6]), ("left", [7, 8])])
def test_truncation_keeps_the_creators_special_tokens_and_cuts_on_its_side(side, kept):
    f = facts(bos_token_id=1, eos_token_id=2, add_bos_token=True, add_eos_token=True, truncation_side=side)
    assert frame_ids([5, 6, 7, 8], f, 4, padding=False, add_special_tokens=True)["input_ids"] == [1, *kept, 2]


@pytest.mark.parametrize("side,ids,mask", [("right", [5, 0, 0], [1, 0, 0]), ("left", [0, 0, 5], [0, 0, 1])])
def test_padding_goes_on_the_creators_side_with_its_pad_id(side, ids, mask):
    out = frame_ids([5], facts(pad_token_id=0, padding_side=side), 3, padding=True, add_special_tokens=True)
    assert (out["input_ids"], out["attention_mask"]) == (ids, mask)


def test_a_tokenizer_its_creator_sets_no_length_cuts_and_pads_nothing():
    """`model_max_length` null (contract 2.3): the whole text between its special tokens, whatever the padding asked."""
    f = facts(model_max_length=None, bos_token_id=1, eos_token_id=2, add_bos_token=True, add_eos_token=True,
              pad_token_id=0)
    long = list(range(5, 5005))
    assert frame_ids(long, f, f.model_max_length, padding=True, add_special_tokens=True) == {
        "input_ids": [1, *long, 2], "attention_mask": [1] * 5002}


def test_a_list_of_stop_ids_is_not_an_eos_to_append():
    with pytest.raises(ContractRefusal, match="list of stop ids"):
        frame_ids([5], facts(eos_token_id=[2, 3], add_eos_token=True), 4, False, True)


def _hf_folder(tmp_path, **cfg):
    tok_json = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": 9, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True}],
        "normalizer": None, "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                                             "use_regex": True},
        "post_processor": None, "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                                            "use_regex": True},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config(**cfg)), encoding="utf-8")
    return tmp_path


def test_the_runner_is_the_declared_class_not_the_files_present(tmp_path):
    folder = _hf_folder(tmp_path)
    (folder / "spiece.model").write_bytes(b"not read: the module declares HFTokenizer")
    assert isinstance(load_tokenizer_from_path(folder), HFTokenizer)


def test_a_declared_class_without_its_data_file_is_refused(tmp_path):
    folder = _hf_folder(tmp_path, tokenizer_class="SentencePiece")
    with pytest.raises(ContractRefusal, match=r"ONE \*\.model"):
        load_tokenizer_from_path(folder)


def test_a_special_token_whose_text_and_id_disagree_is_refused(tmp_path):
    folder = _hf_folder(tmp_path, bos_token="<s>", bos_token_id=1)
    with pytest.raises(ContractRefusal, match="'bos_token' '<s>' is id 9"):
        load_tokenizer_from_path(folder)


IMAGE = {"content": "<|image|>", "lstrip": False, "rstrip": False, "normalized": False, "single_word": False,
         "special": True}


def test_a_null_added_tokens_decoder_is_the_creator_declaring_none():
    assert facts(added_tokens_decoder=None).added_tokens_decoder is None


def test_the_added_tokens_decoder_entries_join_the_vocabulary(tmp_path):
    tok = load_tokenizer_from_path(_hf_folder(tmp_path, added_tokens_decoder={"50": IMAGE}))
    assert tok._tokenizer.token_to_id("<|image|>") == 50
    assert [(s, a.id if a else None) for s, a in tok._tokenizer._split_added("a<|image|>b")] == [
        ("a", None), ("", 50), ("b", None)]


@pytest.mark.parametrize("table,named", [
    ([IMAGE], "'added_tokens_decoder' = "),                         # a list is not the contract's dict
    ("<|image|>", "'added_tokens_decoder' = "),
    ({"image": IMAGE}, "key 'image' is not a token id"),
    ({"50": "<|image|>"}, r"\['50'\] is not an object"),
    ({"50": {k: v for k, v in IMAGE.items() if k != "special"}}, r"\['50'\] has no 'special'"),
    ({"50": {**IMAGE, "lstrip": 0}}, r"\['50'\] 'lstrip' = 0"),
])
def test_an_added_tokens_decoder_outside_its_type_is_refused_by_name(table, named):
    with pytest.raises(ContractRefusal, match=named):
        facts(added_tokens_decoder=table)


def test_a_config_still_carrying_add_prefix_space_is_not_read_for_it():
    """Amendment 2: `add_prefix_space` left 2.3 (no engine reader); a file that still carries it is not refused."""
    f = facts(add_prefix_space=True)
    assert not hasattr(f, "add_prefix_space")


def test_the_missing_config_file_is_refused(tmp_path):
    folder = _hf_folder(tmp_path)
    (folder / "tokenizer_config.json").unlink()
    with pytest.raises(ContractRefusal, match="tokenizer_config.json does not exist"):
        load_tokenizer_from_path(folder)


class _Turn(HFTokenizer):
    """One id a character, and the texts it was asked."""

    def __init__(self, f):
        self._facts, self._max_length, self.said = f, f.model_max_length, []

    def encode(self, text, max_length=None, padding=True, add_special_tokens=True):
        self.said.append(text)
        return frame_ids([ord(c) for c in text], self._facts, self._max_length, padding, add_special_tokens)["input_ids"]


JANUS = facts(bos_token="<s>", bos_token_id=100000, pad_token_id=100015, add_bos_token=True)
CREATES = {"prompt_template": "U: {text}\n\nA:", "system_prompt": "", "lm_config": {"image_start_token_id": 100016}}


def test_an_image_s_prompt_is_the_container_s_turn_closed_by_its_start_id_and_its_cfg_twin_pads_between():
    tok = _Turn(JANUS)
    turn = [ord(c) for c in "U: a fox\n\nA:"]
    assert image_creation_ids(tok, "a fox", CREATES) == [100000, *turn, 100016]
    assert image_creation_ids(tok, "a fox", CREATES, is_unconditional=True) == [100000, *[100015] * len(turn), 100016]
    no_bos = _Turn(facts(bos_token="<s>", bos_token_id=100000, pad_token_id=100015, add_bos_token=False))
    assert image_creation_ids(no_bos, "a fox", CREATES) == [*turn, 100016], "a creator that writes no BOS"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("scale", [1.0, 5.0], ids=["one pass", "guided"])
def test_the_flow_that_creates_an_image_prefills_its_turn_and_when_guided_the_one_without_its_prompt(branch, scale, tmp_path, monkeypatch):
    (tmp_path / "components" / "gen_head").mkdir(parents=True)
    (tmp_path / "components" / "gen_head" / "profile.json").write_text(json.dumps(
        {"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}}))
    asked = {"global.prompt": "a fox", "global.guidance_scale": scale, "global.system": "Be brief."}
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler as engine
    else:
        module = importlib.import_module("neurobrix.triton.flow.autoregressive")
        engine = module.TritonAutoregressiveHandler
        monkeypatch.setattr(module._nbx_device, "select", lambda device: None)
        monkeypatch.setattr(module, "Tensor", SimpleNamespace(from_numpy=lambda ids: ids))
    flow = object.__new__(engine)
    flow.ctx = SimpleNamespace(
        modules={"tokenizer": _Turn(JANUS)}, variable_resolver=SimpleNamespace(resolved=asked, get=lambda key, default=None: asked.get(key, default)),
        pkg=SimpleNamespace(defaults={**CREATES, "chat_mode": False}, cache_path=tmp_path, topology=decoding(
            "autoregressive_generation", "lm", generation={"type": "autoregressive_image", "head_component": "gen_head"})))
    turn = [ord(c) for c in "Be brief.\n\nU: a fox\n\nA:"]
    rows = [[100000, *turn, 100016], [100000, *[100015] * len(turn), 100016]]
    assert flow._tokenize({"type": "autoregressive_image"}, "cpu" if branch == "pytorch" else 0).tolist() == rows[:1 + (scale != 1.0)]


def test_an_image_s_prompt_opens_with_the_system_text_the_request_gives_or_its_container_s():
    tok = _Turn(JANUS)
    image_creation_ids(tok, "p", {**CREATES, "system_prompt": "Be kind."})
    image_creation_ids(tok, "p", {**CREATES, "system_prompt": "Be kind."}, system="Be brief.")
    assert tok.said == ["Be kind.\n\nU: p\n\nA:", "Be brief.\n\nU: p\n\nA:"]


@pytest.mark.parametrize("key,named", [("lm_config", "lm_config"), ("prompt_template", "prompt_template"), ("start", "image_start_token_id")])
def test_an_image_s_prompt_without_its_facts_is_refused(key, named):
    defaults = {k: v for k, v in CREATES.items() if k != key} if key != "start" else {**CREATES, "lm_config": {}}
    with pytest.raises(ContractRefusal, match=named):
        image_creation_ids(_Turn(JANUS), "p", defaults)
