"""Contract amendment 4 (2.3 and 2.7.5): three ids and texts a flow writes first are the creator's own facts, each read
by the container contract and refused by name when absent, never filled from a neighbour:

- the Whisper decoder starts with `decoder_start_token_id` (the creator's generation_config), never with the EOS id;
- the chatterbox T3 speech stream starts and stops with `speech_start_token_id` and `speech_stop_token_id` (T3Config,
  a vocabulary apart from the text tokenizer), never with the text BOS and EOS;
- a VLM prompt with an image is opened and closed by the `boi_token` and `eoi_token` of its tokenizer_config.json, never
  an empty string and never the text decoded from the image id.

Both branches where the flow is twinned. No card."""
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.tokenizer.contract import image_prompt_texts

IMAGE_TEXTS = {"boi_token": "<BOI>", "eoi_token": "<EOI>"}


# ---- encoder_decoder: decoder_start_token_id -------------------------------------------------------------------

def _rules(**over):
    from neurobrix.core.module.audio.stt_longform import rules_of
    from tests.unit.transcription_facts import Words, declared
    return rules_of(declared(**over), {}, Words())


def test_a_decoder_without_its_start_id_is_refused_by_name():
    """The EOS id never stands in for the decoder's first id."""
    with pytest.raises(ContractRefusal, match="decoder_start_token_id"):
        _rules(drop="decoder_start_token_id")


def test_a_decoder_start_id_of_the_wrong_kind_is_refused():
    with pytest.raises(ContractRefusal, match="decoder_start_token_id"):
        _rules(decoder_start_token_id="50258")


# ---- tts_llm: speech_start_token_id / speech_stop_token_id -----------------------------------------------------

@pytest.mark.parametrize("missing", ["speech_start_token_id", "speech_stop_token_id"])
def test_a_t3_without_its_speech_ids_is_refused_by_name(missing, monkeypatch):
    """The text tokenizer's BOS and EOS, even when the defaults still carry them, never stand in for the T3 speech
    vocabulary's start and stop."""
    pytest.importorskip("torch")
    import neurobrix.core.module.sampling_contract as rules
    import neurobrix.pytorch.core.flow.tts_llm as flow
    monkeypatch.setattr(rules, "enforce_sampling_support", lambda *a, **k: None)
    monkeypatch.setattr(flow, "_effective_sampling", lambda c, d: ({}, set()))
    defaults = {"max_tokens": 8, "bos_token_id": 255, "eos_token_id": 0,
                "speech_start_token_id": 6561, "speech_stop_token_id": 6562,
                "temperature": 0.8, "top_p": 0.95, "min_p": 0.05, "repetition_penalty": 1.2}
    del defaults[missing]
    engine = flow.TTSLLMEngine.__new__(flow.TTSLLMEngine)
    engine.ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved={}))
    with pytest.raises(ContractRefusal, match=missing):
        engine._resolve_t3_sampling_and_cfg("t3_cfg", {}, defaults)


def test_both_t3_twins_read_the_speech_ids_by_the_contract():
    """The Triton twin reads the same two keys by `read_fact` (its read sits inside the generation, behind the voice
    encoder, so its behaviour is pinned by the compiled twin above and its spelling here)."""
    from pathlib import Path
    import neurobrix
    root = Path(neurobrix.__file__).resolve().parent
    for rel in ("pytorch/core/flow/tts_llm.py", "triton/flow/tts_llm.py"):
        text = (root / rel).read_text(encoding="utf-8")
        for key in ("speech_start_token_id", "speech_stop_token_id"):
            assert f'read_fact(defaults, "{key}"' in text, (rel, key)
        assert 'defaults.get("eos_token_id")' not in text and 'defaults.get("bos_token_id")' not in text, rel


# ---- VLM prompt: boi_token / eoi_token ------------------------------------------------------------------------

def test_the_image_texts_are_read_as_the_creator_wrote_them():
    assert image_prompt_texts(IMAGE_TEXTS, "t") == ("<BOI>", "<EOI>")


@pytest.mark.parametrize("key", sorted(IMAGE_TEXTS))
@pytest.mark.parametrize("how", ["absent", "null", "not a string"])
def test_an_image_text_absent_null_or_mistyped_is_refused_by_name(key, how):
    config = dict(IMAGE_TEXTS)
    if how == "absent":
        del config[key]
    else:
        config[key] = None if how == "null" else 7
    with pytest.raises(ContractRefusal, match=key):
        image_prompt_texts(config, "t")
