"""What a speech-token TTS runs for a request, on both branches: the model of the language asked, whose last code is not
heard, or, for a sound said again in another voice, the codes of that sound and no speech model at all; how strongly the voice acts
its text; and what the draws keep.

What would these do if the code were wrong? The model of one language decoding a French text, the last code's sound kept,
a text read or a code drawn for a sound that is said again, the strength asked left
out of the voice or put in place of the container's when none is asked, a draw from a token its creator masks -> RED."""
import json
import sys
import types

import numpy as np
import pytest

from tests.unit.flow import test_the_speech_cfm_leg_speaks_a_tts_llm_s_codes_from_the_container_s_keys as K

MANY = {"languages": ["en", "fr"], "default_model": "v2", "tokenizer": "tokenizer_many", "dropped_last_tokens": 1,
        "models": {"v2": {"speech_lm": "lm_v2", "cond_encoder": "cond_v2"}}}


def _run(run, tmp_path, monkeypatch, asked, persistent=True):
    flow, rec = run(tmp_path, monkeypatch, {"global.seed": 3, **asked}, {}, persistent=persistent)
    rec["said"] = []

    class Leg:
        def __init__(self, engine):
            pass

        def token2wav(self, codes, seed, device, span_ids, dropped=0):
            rec["log"].append("token2wav")
            rec["said"].append((list(codes), seed, len(span_ids), dropped))
    leg = "pytorch.core" if run is K._pytorch_run else "triton"
    monkeypatch.setattr(sys.modules[f"neurobrix.{leg}.flow.speech_cfm"], "SpeechCFMLeg", Leg)
    ctx = flow.ctx
    ctx.pkg.topology["flow"].update(multilingual=MANY, generation={"type": "autoregressive_text", "lm_component": "t3_cfg"})
    ctx.executors["lm_v2"] = ctx.executors["t3_cfg"]
    (tmp_path / "components" / "lm_v2").mkdir(parents=True)
    (tmp_path / "components" / "lm_v2" / "profile.json").write_text(json.dumps({"config": {"guidance_mode": "none"}}))
    if hasattr(ctx, "compute_dtype"):
        import torch
        ctx.compute_dtype = {"t3_cfg": torch.float32, "lm_v2": torch.float32}.__getitem__
    return flow, rec


@K.RUNS
@pytest.mark.parametrize("asked, lm, dropped", [({}, "t3_cfg", 0), ({"global.language": "fr"}, "lm_v2", 1)])
def test_the_model_of_the_language_decodes_and_its_last_code_is_not_heard(run, asked, lm, dropped, tmp_path, monkeypatch):
    flow, rec = _run(run, tmp_path, monkeypatch, asked)
    flow.execute()
    assert set(rec["lm"]) == {lm} and rec["said"] == [([5, 6], 3, 3, dropped)]


@K.RUNS
@pytest.mark.parametrize("persistent", [True, False])
def test_a_sound_said_again_is_its_own_codes_spoken(run, persistent, tmp_path, monkeypatch):
    flow, rec = _run(run, tmp_path, monkeypatch, {"global.audio_path": "said.wav", "global.language": "fr"}, persistent)
    module, heard = sys.modules[type(flow).__module__], []
    monkeypatch.setattr(module, "source_token_mel", lambda path, topology: heard.append((path, topology)) or "its mel")
    monkeypatch.setattr(flow, "_codes_of_a_sound", lambda mel: heard.append(mel) or [40, 6560, 0])
    flow.execute()
    assert heard == [("said.wav", flow.ctx.pkg.topology), "its mel"]
    assert rec["said"] == [([40, 6560, 0], 3, 0, 0)], "every code of the sound, none dropped, and no text"
    assert rec["lm"] == rec["draw"] == rec["tok"] == []
    unloaded = [entry for entry in rec["log"] if isinstance(entry, tuple)]
    assert bool(unloaded) is not persistent


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("asked, given", [(None, 0.5), (0.7, 0.7), ("0", 0.0)])
def test_the_strength_asked_is_what_the_voice_is_conditioned_on(branch, asked, given, tmp_path, monkeypatch):
    """`emotion_adv=exaggeration * torch.ones(1, 1, 1)`, resemble-ai/chatterbox@ab55923c mtl_tts.py:276 and 306-312."""
    heard = {}
    graph = {"input_tensor_ids": ["e"], "tensors": {"e": {"input_name": "emotion_adv", "dtype": "float32", "shape": [1, 1, 1]}}}
    own = {"t3.cond_prompt_speech_tokens": np.array([[1, 2]]), "t3.speaker_emb": np.zeros((1, 4), np.float32),
           "t3.emotion_adv": np.full((1, 1, 1), 0.5, np.float32)}
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.tts_llm import TTSLLMEngine as Engine
        made, table = torch.zeros(1, 2, 4), torch.zeros(8, 4)
        own = {name: torch.from_numpy(value) for name, value in own.items()}
        build = lambda flow: flow._build_conditioning("cond_enc", None, table, table, "cpu")
    else:
        from neurobrix.triton.flow import tts_llm as module
        Engine, made, table = module.TritonTTSLLMEngine, np.zeros((1, 2, 4), np.float32), np.zeros((8, 4), np.float32)
        monkeypatch.setattr(module, "Tensor", K._T)
        monkeypatch.setattr(module, "float32_host", np.asarray)
        monkeypatch.setattr(module, "_load_default_conditioning_np", lambda ctx: own)
        build = lambda flow: flow._build_conditioning_via_graph("cond_enc", table, table, None)
    flow = object.__new__(Engine)
    flow.ctx = types.SimpleNamespace(
        pkg=types.SimpleNamespace(topology={"flow": {"speech": {"components": {}}}}, cache_path=tmp_path), primary_device="cpu",
        persistent_mode=True, variable_resolver=types.SimpleNamespace(resolved={} if asked is None else {"global.exaggeration": asked}),
        executors={"cond_enc": types.SimpleNamespace(_dag=graph, device="cpu", run=lambda inputs: heard.update(inputs) or {"out": made})},
        compute_dtype=lambda component: made.dtype)
    flow._default_conditioning_cache, flow._ensure_weights_loaded = own, lambda component: None
    build(flow)
    (strength,) = heard.values()
    strength = np.asarray(strength.numpy())
    assert strength.dtype == np.float32 and np.array_equal(strength, np.full((1, 1, 1), given, np.float32))


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_draw_keeps_what_the_warpers_of_its_creator_keep(branch):
    """The creator's chain is transformers' own: the repetition penalty, the temperature, min-p, then top-p."""
    torch, generation = pytest.importorskip("torch"), pytest.importorskip("transformers.generation.logits_process")
    if branch == "pytorch":
        from neurobrix.pytorch.seeded_draw import draw_from_masked_logits as draw
    else:
        from nbxtensor.random.seeded_draw import draw_from_masked_logits as draw
    rng, held = np.random.default_rng(0), []
    keep = types.SimpleNamespace(choice=lambda n, p: held.append(p) or 0)
    for _ in range(60):
        row, seen = rng.normal(0, 3, 300), rng.integers(0, 300, 20)
        penalty, temperature = rng.choice([1.0, 1.2, 2.0]), rng.choice([0.5, 0.8, 1.0, 1.3])
        min_p, top_p = rng.choice([0.0, 0.05, 0.3, 1.0]), rng.choice([0.6, 0.95, 1.0])
        draw(row, temperature, top_p=top_p, min_p=min_p, seen_ids=seen.tolist(), repetition_penalty=penalty, rng=keep)
        ids, want = torch.from_numpy(seen)[None], torch.from_numpy(row)[None]
        want = generation.RepetitionPenaltyLogitsProcessor(penalty=float(penalty))(ids, want) / temperature
        want = generation.MinPLogitsWarper(min_p=float(min_p))(ids, want)
        want = torch.softmax(generation.TopPLogitsWarper(top_p=float(top_p))(ids, want), -1)[0].numpy()
        assert np.array_equal(held[-1] > 0, want > 0) and np.allclose(held[-1], want, atol=1e-12)
