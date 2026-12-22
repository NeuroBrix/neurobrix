"""Contract amendment 4 (2.3 and 2.7.5): three ids and texts a flow writes first are the creator's own facts, each read
by the container contract and refused by name when absent, never filled from a neighbour:

- the Whisper decoder starts with `decoder_start_token_id` (the creator's generation_config), never with the EOS id;
- the chatterbox T3 speech stream starts and stops with `speech_start_token_id` and `speech_stop_token_id` (T3Config,
  a vocabulary apart from the text tokenizer), never with the text BOS and EOS;
- a VLM prompt with an image writes `image_token`, `boi_token` and `eoi_token` from its tokenizer_config.json, never
  an empty string and never the text decoded from the image id.

Both branches where the flow is twinned. No card."""
import json
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.shared_steps import prepare_patch_pos_vlm_prompt_ids
from neurobrix.core.module.tokenizer.contract import image_prompt_texts
from tests.unit.flow.test_a_re_planned_decoder_reads_its_reloaded_embedding import _ctx
from tests.unit.tokenizer_facts import facts as _facts

IMAGE_TEXTS = {"image_token": "<IMG>", "boi_token": "<BOI>", "eoi_token": "<EOI>"}


# ---- encoder_decoder: decoder_start_token_id -------------------------------------------------------------------

def _decoder_engine(branch, defaults, monkeypatch):
    import neurobrix.core.module.audio.stt_longform as longform
    import neurobrix.core.module.sampling_contract as rules
    monkeypatch.setattr(rules, "enforce_sampling_support", lambda *a, **k: None)
    monkeypatch.setattr(longform, "whisper_forced_map", lambda *a, **k: {})
    monkeypatch.setattr(longform, "whisper_begin_index", lambda m: 1)
    stage = {"component": "dec", "execution": "autoregressive", "logits_source": "embed_weight_tied"}
    ctx = _ctx([stage], defaults)
    if branch == "triton":
        import neurobrix.triton.flow.encoder_decoder as flow
        # the refusal comes before any device work: a decode that reached the card would end as a skip, not a failure
        def _reached(*a, **k):
            raise AssertionError("the decode reached the device without its start id")
        monkeypatch.setattr(flow, "_nbx_device", SimpleNamespace(select=_reached))
        monkeypatch.setattr(flow, "Tensor", SimpleNamespace(from_numpy=_reached))
        engine = flow.TritonEncoderDecoderEngine(ctx, lambda *a: None, None, lambda n: None, lambda n: None)
    else:
        pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.encoder_decoder as flow
        engine = flow.EncoderDecoderEngine(ctx, lambda *a: None, None, lambda n: None, lambda n: None)
    monkeypatch.setattr(flow, "_effective_sampling", lambda c, d: ({}, set()))
    return engine, stage


@pytest.mark.parametrize("branch", ["triton", "compiled"])
def test_a_decoder_without_its_start_id_is_refused_by_name(branch, monkeypatch):
    """The EOS id (0 here) never stands in for the decoder's first id."""
    engine, stage = _decoder_engine(branch, {"max_tokens": 4, "temperature": 0.0}, monkeypatch)
    with pytest.raises(ContractRefusal, match="decoder_start_token_id"):
        engine._decode_one_window(stage, "dec", engine.ctx.pkg.defaults, [], [])


@pytest.mark.parametrize("branch", ["triton", "compiled"])
def test_a_decoder_start_id_of_the_wrong_kind_is_refused(branch, monkeypatch):
    engine, stage = _decoder_engine(branch, {"max_tokens": 4, "temperature": 0.0, "decoder_start_token_id": "50258"},
                                    monkeypatch)
    with pytest.raises(ContractRefusal, match="decoder_start_token_id"):
        engine._decode_one_window(stage, "dec", engine.ctx.pkg.defaults, [], [])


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
        engine._resolve_t3_sampling_and_cfg("t3_cfg", defaults)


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


# ---- VLM prompt: image_token / boi_token / eoi_token -----------------------------------------------------------

def test_the_image_texts_are_read_as_the_creator_wrote_them():
    assert image_prompt_texts(IMAGE_TEXTS, "t") == ("<IMG>", "<BOI>", "<EOI>")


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


def _vlm_ctx(tmp_path, config):
    tok_dir = tmp_path / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")

    class _Tok:
        facts = _facts(pad_token_id=0)

        def decode(self, ids, skip_special_tokens=False):
            raise AssertionError("the image text is never decoded from its id")

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
            return [1, 99, 99, 2]

    return SimpleNamespace(modules={"tokenizer": _Tok()}, pkg=SimpleNamespace(cache_path=str(tmp_path)),
                           variable_resolver=SimpleNamespace(get=lambda *a, **kw: None))


@pytest.mark.parametrize("key", sorted(IMAGE_TEXTS))
def test_a_vlm_prompt_with_an_image_refuses_a_missing_image_text(tmp_path, key):
    config = dict(IMAGE_TEXTS)
    del config[key]
    with pytest.raises(ContractRefusal, match=key):
        prepare_patch_pos_vlm_prompt_ids(_vlm_ctx(tmp_path, config), "p", has_image=True, image_token_id=99, n_soft=2)


def test_a_text_only_vlm_prompt_does_not_ask_for_the_image_texts(tmp_path):
    ids, pad_id, lo, hi = prepare_patch_pos_vlm_prompt_ids(_vlm_ctx(tmp_path, {}), "p", has_image=False,
                                                           image_token_id=None, n_soft=0)
    assert pad_id is None and (lo, hi) == (0, 0)
