"""A flow that draws at random draws under the seed of the run (`run_seed.seed_of`), in both branches: the dual decoder's
sampler, the talker's stream, and the codec draws and first noise of the speech decoder.

What this file does if the code is wrong: a flow draws under a constant, or under a seed of its own, and two requests
that ask for two seeds speak with the same voice; a run that records no seed draws one in silence."""
import types

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.flow.denoising_loop import BRANCHES, put_under_the_triton_flows, tensor

SEED = 4711
SPEECH = {
    "components": {k: k for k in ("text_projection", "hidden_projection", "codec_embedding", "backbone", "codec_head",
                                  "predictor", "predictor_embedding", "vocoder", "text_embedding")},
    "speakers": {"Ana": 3}, "default_speaker": "ana", "num_code_groups": 4, "codec_eos_token_id": 9,
    "tts_bos_token_id": 1, "tts_eos_token_id": 2, "tts_pad_token_id": 3, "im_start_token_id": 4, "system_token_id": 5,
    "user_token_id": 6, "assistant_token_id": 7, "audio_bos_token_id": 8, "text_eos_token_id": 10,
    "normalize_projected_hidden": True, "min_new_token": 1, "max_new_token": 2,
    "talker_sampling": {"temperature": 1.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 2,
                        "top_min_tokens_to_keep": 1, "repetition_window": 1},
    "predictor": {"temperature": 1.0, "top_k": 1, "top_p": 1.0},
    "vocoder": {"chunk_size": 2, "left_context_size": 1, "upsample_rates": [2], "upsampling_ratios": [2],
                "sample_rate": 24000}}


class _Drawn(Exception):
    pass


def _draws(seed):
    raise _Drawn(seed)


@pytest.fixture(params=BRANCHES)
def branch(request, monkeypatch):
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", [request.param])
    put_under_the_triton_flows(monkeypatch)
    return request.param


def _module(branch, name):
    from importlib import import_module
    return import_module(f"neurobrix.{'pytorch.core' if branch == 'pytorch' else 'triton'}.flow.{name}")


def _ctx(resolved):
    return types.SimpleNamespace(
        pkg=types.SimpleNamespace(topology={"flow": {"speech": SPEECH, "audio": {"stages": [{"component": "slow"}]}}},
                                  defaults={}, cache_path="."),
        variable_resolver=types.SimpleNamespace(resolved=resolved), primary_device="cuda:0", modules={}, executors={},
        compute_dtype=lambda component: None)


def _dual_ar(branch, resolved, monkeypatch):
    module = _module(branch, "dual_ar")
    monkeypatch.setattr(np.random, "RandomState", _draws)
    monkeypatch.setattr(module, "dual_ar_sampling", lambda *_: {"temperature": 1.0, "top_p": 1.0, "codebook_size": 4})
    if branch == "pytorch":
        engine = object.__new__(module.DualAREngine)
        engine.ctx = _ctx(resolved)
        return lambda: engine._run_dual_ar_loop("slow", None, None, [1], 3, 2, 10, (3,), 2, 1.0, 1.0, {}, "cpu")
    from neurobrix.triton.core.flow import audio_utils
    monkeypatch.setattr(audio_utils, "preprocess_text_input", lambda ctx: None)
    monkeypatch.setattr(module, "_nbx_device", types.SimpleNamespace(select=lambda index: None))
    engine = object.__new__(module.TritonDualAREngine)
    engine.ctx = _ctx(resolved)
    return lambda: module.TritonDualAREngine.execute.__wrapped__(engine)


def _leg(module, name, resolved):
    leg = object.__new__(getattr(module, name))
    ctx = _ctx(resolved)
    leg.__dict__.update(ctx=ctx, resolved=resolved, engine=types.SimpleNamespace(ctx=ctx))
    return leg


def _on_a_card(branch, array):
    made = tensor(branch, array)
    return made if branch == "pytorch" else types.SimpleNamespace(device=types.SimpleNamespace(index=0), data=made)


def _speech(branch, resolved, monkeypatch):
    module = _module(branch, "speech")
    monkeypatch.setattr(module, "SeededDrawStream", _draws)
    leg = _leg(module, "SpeechLeg", resolved)
    return lambda: leg.run({"hidden_tap": _on_a_card(branch, np.zeros((1, 2, 4), np.float32))})


def _speech_cfm(branch, resolved, monkeypatch):
    module = _module(branch, "speech_cfm")
    leg = _leg(module, "SpeechCFMLeg", resolved)
    seeds = []
    leg._extract_tts_span = lambda *_: ([1], None, 0, 1) if branch == "pytorch" else ([1], None)
    leg._build_speech_prefix = lambda *_: None
    leg._generate_codec_codes = lambda *a: seeds.append(a[-2] if branch == "pytorch" else a[-1])
    leg.token2wav = lambda codes, seed, *_: (seeds.append(seed), _draws(seeds))

    def run():
        leg.run({"device": "cpu", "full_ids": [1], "lm_hidden": _on_a_card(branch, np.zeros((1, 2, 4), np.float32))})
    return run


@pytest.mark.parametrize("flow, seeds", [(_dual_ar, SEED), (_speech, SEED), (_speech_cfm, [SEED, SEED])],
                         ids=["dual_ar", "speech", "speech_cfm"])
def test_a_flow_draws_under_the_seed_of_the_run(branch, monkeypatch, flow, seeds):
    with pytest.raises(_Drawn) as drawn:
        flow(branch, {"global.seed": SEED}, monkeypatch)()
    assert drawn.value.args == (seeds,)


@pytest.mark.parametrize("flow", [_dual_ar, _speech, _speech_cfm], ids=["dual_ar", "speech", "speech_cfm"])
def test_a_flow_that_draws_refuses_a_run_without_a_seed(branch, monkeypatch, flow):
    with pytest.raises(ContractRefusal, match="seed"):
        flow(branch, {}, monkeypatch)()
