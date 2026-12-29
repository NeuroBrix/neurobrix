"""The speech flows make each component's tensors at that component's own dtype.

The talker's context is the talker's and the special text embeddings are the text projection's (both branches); a
next-token-diffusion model's language model, diffusion head, tokenizers and connectors, a speech LM's conditioning
encoder and an audio model's first stage are each fed at their own (the compiled flows: their Triton twins hand
float32 host arrays to the executor's input boundary).

What a cell does if the code is wrong: a component fed at a neighbour's dtype is red under a plan that separates the
two; where a later cast would hide the wrong dtype, the value it rounded away is missing from what the component was
handed; a component the plan does not place is refused by the door the context answers through.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.decoder_facts import TABLE, Executor, decoding
from tests.unit.flow._component_dtypes import NARROW, SIDES, WIDE, Side, only_wide, plans_apart, walk
from tests.unit.run_draws import Stream, unarmed  # noqa: F401
from tests.unit.scheduler.scheduler_configs import config
from tests.unit.tokenizer_facts import runner
from neurobrix.core.flow.placed_prompt import PlacedPrompt

F32 = np.float32
FINE = 2.0 ** -12               # float16 holds it, and holds 1.0, and rounds their sum back to 1.0

# -- the talker leg ------------------------------------------------------------------------------------------------

SLOTS = {"backbone": "talker", "codec_head": "codec_head", "predictor": "predictor", "codec_embedding": "codec_embed",
         "predictor_embedding": "predictor_embed", "text_projection": "text_proj",
         "hidden_projection": "hidden_proj", "vocoder": "vocoder"}
LEG = [*SLOTS.values(), "lm"]
IM_START, SYSTEM, USER, ASSISTANT = 1, 2, 3, 4
SPEECH = {
    "components": SLOTS, "num_code_groups": 2, "codec_eos_token_id": 9, "codec_suppress_range": [8, 12], "speakers": {"a": 7}, "default_speaker": "a",
    "talker_sampling": {"max_new_tokens": 1, "temperature": 1.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0},
    "predictor": {"temperature": 1.0, "top_k": 1, "top_p": 1.0},
    "vocoder": {"chunk_size": 1, "left_context_size": 1, "upsample_rates": [1], "upsampling_ratios": [1],
                "sample_rate": 24000},
    "im_start_token_id": IM_START, "system_token_id": SYSTEM, "user_token_id": USER, "assistant_token_id": ASSISTANT,
    "tts_bos_token_id": 5, "tts_eos_token_id": 6, "tts_pad_token_id": 7, "codec_a": 1, "codec_b": 2,
    "assistant_layout": {"keep_prefix": 1, "pad_count": 1, "first_text_index": 2, "trailing_from": 3,
                         "codec_zeros_prefix": 1, "codec_specials_order": ["codec_a", "SPEAKER", "codec_b"]}}
WIDTH = 2


def _leg(side, tmp_path, monkeypatch, plan, embedding):
    """The branch's talker leg over an assistant turn, its engine's components stand-ins."""
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow.speech import SpeechLeg
    else:
        import neurobrix.triton.flow.speech as module
        from neurobrix.triton.flow.speech import SpeechLeg
        monkeypatch.setattr(module, "needs_move", lambda tensor, device: False)          # one host, nothing to move
    engine = SimpleNamespace(ctx=side.context(tmp_path, plan, decoding("vlm", "lm", components=("vision",), speech=SPEECH), {}, {"global.seed": 0}, {},
                                              {"lm": {TABLE: side.tensor(np.full((16, WIDTH), embedding, F32))}}))
    engine._ensure_weights_loaded = lambda component: None
    leg = SpeechLeg(engine)
    ids = [IM_START, ASSISTANT, 11, 12, 13]
    rows = side.tensor(np.zeros((1, len(ids), WIDTH), F32))
    state = {"prompt": PlacedPrompt(ids, ()), "generated_ids": [14], "context_embeds": rows, "hidden_tap": rows}
    return engine, lambda: leg.run(state)


@SIDES
def test_the_special_text_embeddings_reach_the_text_projection_as_its_dtype_holds_them(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    text = SLOTS["text_projection"]
    engine, run = _leg(side, tmp_path, monkeypatch, only_wide(text, LEG), embedding=1.0 + FINE)
    assert walk(side, engine, run, {}, text) == {text: {"hidden_state": WIDE}}
    handed = engine.ctx.variable_resolver.resolved[f"{text}.hidden_state"].numpy()
    assert (handed == F32(1.0 + FINE)).all()


@SIDES
@pytest.mark.parametrize("persistent", [False, True])
def test_the_decoder_leaves_before_the_talker_loads(side, persistent, tmp_path, monkeypatch):
    """The decoder's rows are read, then its weights go, unless the session keeps them."""
    side = Side(side, monkeypatch)
    if side.name == "pytorch":
        import neurobrix.core.memory.manager as memory
    else:
        import nbxtensor.memory as memory
    monkeypatch.setattr(memory, "release_flow_memory", lambda device: None)
    text = SLOTS["text_projection"]
    engine, run = _leg(side, tmp_path, monkeypatch, only_wide(text, LEG), embedding=0.0)
    engine.ctx.persistent_mode, unloaded = persistent, []

    def recorded():
        engine._unload_component_weights = unloaded.append
        run()
    walk(side, engine, recorded, {}, text)
    assert unloaded == ([] if persistent else ["lm"])


@SIDES
def test_the_talker_s_context_is_summed_in_the_talker_s_dtype(side, tmp_path, monkeypatch):
    """The assistant rows add a text half (1.0) and a codec half (2**-12): a context made at any narrower
    component's dtype has lost the codec half before the talker reads it."""
    side = Side(side, monkeypatch)
    talker, text, codec = (SLOTS[s] for s in ("backbone", "text_projection", "codec_embedding"))
    engine, run = _leg(side, tmp_path, monkeypatch, only_wide(talker, LEG), embedding=0.0)

    def filled():
        outputs = {text: lambda rows: side.tensor(np.ones((1, rows, WIDTH), F32), NARROW),
                   codec: lambda rows: side.tensor(np.full((1, rows, WIDTH), FINE, F32), NARROW)}
        read = {text: "hidden_state", codec: "input"}
        resolved = engine.ctx.variable_resolver.resolved
        engine._get_component_output = lambda c: outputs[c](int(resolved[f"{c}.{read[c]}"].shape[1]))
        run()
    fed = walk(side, engine, filled, {}, talker)
    assert fed[talker] == {"inputs_embeds": WIDE}
    context = engine.ctx.variable_resolver.resolved[f"{talker}.inputs_embeds"].numpy()
    assert context[0, :, 0].tolist() == [1.0, 1.0 + FINE, 1.0 + FINE, 1.0 + FINE]


# -- the next-token-diffusion model ----------------------------------------------------------------------------------

DIFFUSED, START, END, EOS = 3, 1, 2, 4                       # token ids, and the rows of an identity embedding
LATENT, EMBED = 4, 8


class _Session:
    """The decode session the default path opens on the language model: what it is fed goes to the model's record."""

    def __init__(self, model):
        self.model = model

    branch_state = new_branch = use_branch = lambda self, *_a: None

    def prefill(self, ids, _slots, embeds=None):
        return self.model.hidden()

    def decode_step(self, _ids, inputs_embeds):
        return self.model.run({"inputs_embeds": inputs_embeds})


def _diffusion_model(torch, plan, flow):
    """Executors that record the dtypes they are handed, and answer in their own: the language model asks for one
    diffusion step, then ends."""
    fed = {}

    class Component:
        _dag = {"tensors": {"input::features": {"input_name": "features"}}, "input_tensor_ids": ["input::features"]}

        def __init__(self, name, shape):
            self.name, self.shape, self.dtype = name, shape, getattr(torch, plan[name])

        def run(self, inputs):
            for key, value in inputs.items():
                if value.is_floating_point() and key != "timesteps":        # the head's timestep is float32 by contract
                    fed.setdefault(self.name, {}).setdefault(key, set()).add(str(value.dtype).replace("torch.", ""))
            return self.answer()

        def answer(self):
            return torch.zeros(self.shape, dtype=self.dtype)

    class Stream(Component):
        """A tokenizer, open as a stream."""
        input_name, step = "chunk", Component.run

        def width(self, _kind, frames):
            return frames

    class LanguageModel(Component, Executor):
        embed = torch.eye(EMBED)
        _weights = {TABLE: embed}

        def hidden(self):
            return self.embed[DIFFUSED if flow._parts.diffusion_head not in fed else EOS].reshape(1, 1, EMBED).to(self.dtype)
        answer = hidden
    shapes = {flow._parts.diffusion_head: (2, LATENT), flow._parts.acoustic_connector: (1, 1, EMBED), flow._parts.semantic_connector: (1, 1, EMBED)}
    streams = {flow._parts.acoustic_tokenizer: Stream(flow._parts.acoustic_tokenizer, (1, 1, 6)),
               flow._parts.semantic_tokenizer: Stream(flow._parts.semantic_tokenizer, (1, 1, 5))}
    flow.ctx.open_stream = lambda name, _lengths: nullcontext(streams[name])
    return fed, {flow._lm: LanguageModel(flow._lm, None), **{c: Component(c, s) for c, s in shapes.items()}}


DIFFUSION_PARTS = [f"model.{p}" for p in ("language_model", "prediction_head", "acoustic_tokenizer",
                                          "semantic_tokenizer", "acoustic_connector", "semantic_connector")]


@pytest.mark.parametrize("plan", plans_apart(DIFFUSION_PARTS), ids=["plan-0", "plan-1", "plan-2"])
def test_each_part_of_a_next_token_diffusion_model_is_fed_at_its_own_dtype(plan, tmp_path, monkeypatch, unarmed):  # noqa: F811
    side = Side("pytorch", monkeypatch)
    import neurobrix.pytorch.core.flow.autoregressive as autoregressive
    import neurobrix.pytorch.core.flow.next_token_diffusion as module
    from neurobrix.core.flow.speaker_voices import SpokenScript

    for path, content in (
            ("components/model.acoustic_tokenizer/profile.json", {"config": {
                "latent_channels": LATENT, "speech_scaling_factor": 1.0, "speech_bias_factor": 0.0}}),
            ("components/model.prediction_head/profile.json", {"config": {
                "timestep_scale": 1.0, "timestep_convention": "identity", "output_sign": 1,
                "cfg_formula": "uncond_plus_scale_diff", "guidance_schedule": "constant",
                "timestep_dtype": "bfloat16"}}),
            ("modules/scheduler/scheduler_config.json", config("FlowMatchEulerDiscreteScheduler"))):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(content))
    Stream("pytorch").arm(0)
    monkeypatch.setattr(module, "speech_diffusion_ids", lambda *a: (START, END, DIFFUSED))
    monkeypatch.setattr(module, "spoken_script", lambda *a: SpokenScript([5, 6, START], None, (), []))

    flow = object.__new__(module.NextTokenDiffusionEngine)
    flow.ctx = side.context(tmp_path, plan, decoding("next_token_diffusion", DIFFUSION_PARTS[0], components=("model.prediction_head",)), {}, {"global.prompt": "hi", "global.max_tokens": 4},
                            {"num_inference_steps": 1, "guidance_scale": 2.0, "max_length_times": 1})
    flow.ctx.modules["tokenizer"] = runner(eos_token_id=EOS)
    fed, flow.ctx.executors = _diffusion_model(side.torch, plan, flow)
    monkeypatch.setattr(autoregressive, "AutoregressiveHandler", lambda *a: SimpleNamespace(
        _create_session=lambda: _Session(flow.ctx.executors[flow._lm])))
    flow._ensure_weights_loaded = flow._unload_component_weights = flow._execute_component = lambda *a: None
    flow.execute()
    inputs = {flow._lm: ["inputs_embeds"], flow._parts.diffusion_head: ["noisy_images", "condition"], flow._parts.acoustic_tokenizer: ["chunk"],
              flow._parts.semantic_tokenizer: ["chunk"], flow._parts.acoustic_connector: ["features"], flow._parts.semantic_connector: ["features"]}
    assert fed == {c: {key: {plan[c]} for key in keys} for c, keys in inputs.items()}


# -- the speech LM's conditioning encoder, and an audio model's first stage ------------------------------------------

@pytest.mark.parametrize("wide", ["cond_enc", "speech_lm"])
def test_the_prompt_s_speech_rows_reach_the_conditioning_encoder_at_its_dtype(wide, tmp_path, monkeypatch):
    plan = only_wide(wide, ["cond_enc", "speech_lm"])
    side = Side("pytorch", monkeypatch)
    torch = side.torch
    from neurobrix.pytorch.core.flow.tts_llm import TTSLLMEngine
    handed = {}
    flow = object.__new__(TTSLLMEngine)
    flow.ctx = side.context(tmp_path, plan, {"flow": {"speech": {"components": {}}}},
                            {"cond_enc": {"cond_prompt_speech_emb": [1, "S", 4]}}, {}, {})
    flow.ctx.executors["cond_enc"].run = lambda inputs: handed.update(inputs) or {"output": torch.zeros(1, 2, 4)}
    flow._ensure_weights_loaded = lambda component: None
    flow._default_conditioning_cache = {"t3.cond_prompt_speech_tokens": torch.tensor([[1, 2, 3]]),
                                        "t3.speaker_emb": torch.zeros(1, 4), "t3.emotion_adv": torch.zeros(1, 1, 1)}
    flow._build_conditioning("cond_enc", None, torch.zeros(8, 4), torch.zeros(8, 4), "cpu")
    assert {n: side.dtype_of(v) for n, v in handed.items()} == {"cond_prompt_speech_emb": plan["cond_enc"]}


@pytest.mark.parametrize("wide", ["encoder", "lm"])
def test_an_audio_model_s_features_are_made_at_its_first_stage_s_dtype(wide, tmp_path, monkeypatch):
    plan = only_wide(wide, ["encoder", "lm"])
    side = Side("pytorch", monkeypatch)
    from neurobrix.core.module.audio import mel_dsp
    from neurobrix.pytorch.core.flow.audio_utils import preprocess_audio_input
    clip = tmp_path / "clip.wav"
    clip.touch()
    monkeypatch.setattr(mel_dsp, "audio_front_end", lambda path: {"type": "conformer_mel"})
    monkeypatch.setattr(mel_dsp, "extract_features_np", lambda *a: (np.zeros((1, 6, 4), F32), 6))
    resolved = {"global.audio_path": str(clip)}
    ctx = side.context(tmp_path, plan, {"flow": {"type": "audio_llm"}}, {"encoder": {"input_features": [1, "T", 4]}},
                       resolved, {})
    preprocess_audio_input(ctx, {"input": {"variable": "global.input_features"}},
                           [{"component": "encoder"}, {"component": "lm"}])
    assert side.dtype_of(resolved["global.input_features"]) == plan["encoder"]


@SIDES
@pytest.mark.parametrize("held", [NARROW, WIDE])
def test_a_leg_hands_a_component_its_floating_tensors_at_the_dtype_it_computes_in(side, held, monkeypatch):
    """Whatever dtype the tensor was made in; ids and plain values pass as they are."""
    from neurobrix.core.flow.base import FlowContext, FlowLeg
    side = Side(side, monkeypatch)
    ctx = SimpleNamespace(mode=side.mode, variable_resolver=SimpleNamespace(resolved={}),
                          plan=SimpleNamespace(components={"wide": SimpleNamespace(dtype=WIDE),
                                                           "narrow": SimpleNamespace(dtype=NARROW)}))
    ctx.compute_dtype = FlowContext.compute_dtype.__get__(ctx)
    leg = FlowLeg(SimpleNamespace(ctx=ctx))
    x, ids = side.tensor(np.ones((1, 2), np.float32), held), side.tensor(np.arange(3))
    for component, dtype in (("wide", WIDE), ("narrow", NARROW)):
        handed = leg._at_component_dtype(component, {"x": x, "ids": ids, "steps": 4})
        assert side.dtype_of(handed["x"]) == dtype
        assert handed["ids"] is ids and handed["steps"] == 4
