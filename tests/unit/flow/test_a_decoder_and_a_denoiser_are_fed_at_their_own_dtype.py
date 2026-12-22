"""The state a denoiser is handed, the context a decoder is handed and the cache it keeps are made at that component's
own dtype, on both branches.

A guided denoiser's state was cast to its text encoder's dtype: Sana's float16 transformer read a latent rounded to
bfloat16 at every step, its text encoder's dtype. A decoder's cache took float16 when its executor named no dtype, and
the compiled session float32 when the plan placed no such component. Each cell states a plan whose components differ,
the wider on each side in turn, walks the flow to the tensor and reads its dtype; a component the plan does not place
is refused by name."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.flow import test_every_decoding_flow_opens_the_one_cache as one_cache
from tests.unit.flow._component_dtypes import MODES, NARROW, SIDES, WIDE, Reached, Side, only_wide
from tests.unit.tokenizer_facts import runner

F32 = np.float32
BF16 = "bfloat16"


def _named(dtype):
    return getattr(dtype, "name", None) or str(dtype).replace("torch.", "")


# -- the guided denoiser ---------------------------------------------------------------------------------------------

ENCODER, HIGH, LOW, STATE = "text_encoder", "transformer", "transformer_2", "global.latents"


def _guided_step(side, tmp_path, plan, denoiser, latent):
    """The state `denoiser` is handed by one guided step of the loop both branches share, over `latent`."""
    if side.name == "pytorch":
        from neurobrix.pytorch.core.cfg.engine import CFGEngine as Engine
        tensor_class = side.torch.Tensor
    else:
        from nbxtensor import Tensor as tensor_class
        from neurobrix.triton.cfg.engine import TritonCFGEngine as Engine
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    text = np.ones((1, 2, 4), F32)
    topology = {"flow": {"pre_loop": [ENCODER], "loop": {"components": [HIGH, LOW], "state_variable": STATE}},
                "connections": [{"from": f"{ENCODER}.hidden_states", "to": f"{d}.encoder_hidden_states"} for d in (HIGH, LOW)]}
    ctx = side.context(tmp_path, plan, topology, {}, {
        f"{ENCODER}.hidden_states": side.tensor(text, plan[ENCODER]),
        f"{ENCODER}.negative_hidden_state": side.tensor(text, plan[ENCODER])}, {})
    ctx.loop_id = "loop"
    resolver, handed = ctx.variable_resolver, []
    resolver.loop_state = {}

    def staged(key, value):
        if key == STATE:
            handed.append(value)
            raise Reached
        resolver.resolved[key] = value
    resolver.set = staged
    engine = Engine.__new__(Engine)
    engine._ctx = ctx
    flow = SimpleNamespace(ctx=ctx, _cfg_engine=engine, _is_loop_component=lambda c: True)
    with pytest.raises(Reached):
        IterativeSteps._run_loop_step_component(
            flow, denoiser, STATE, side.tensor(latent), side.tensor(np.array([1.0], F32)), True, 4.5, None, None, None,
            tensor_class)
    return handed[0]


@SIDES
@pytest.mark.parametrize("denoiser", [HIGH, LOW])
@pytest.mark.parametrize("plan", [
    {ENCODER: BF16, HIGH: NARROW, LOW: NARROW}, {ENCODER: NARROW, HIGH: WIDE, LOW: WIDE},
    {ENCODER: WIDE, HIGH: NARROW, LOW: NARROW}, {ENCODER: BF16, HIGH: WIDE, LOW: NARROW},
    {ENCODER: BF16, HIGH: NARROW, LOW: WIDE}, {ENCODER: NARROW, HIGH: BF16, LOW: BF16}],
    ids=lambda plan: "-".join(plan.values()))
def test_a_guided_denoiser_is_handed_its_state_at_its_own_dtype(side, plan, denoiser, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    latent = np.array([[1.2345678, 0.3333333, -2.7182817, 0.1000001]], F32)
    state = _guided_step(side, tmp_path, plan, denoiser, latent)
    assert side.dtype_of(state) == plan[denoiser]
    kept = np.asarray(side.tensor(np.concatenate([latent, latent]), plan[denoiser]).to(side.tensor(latent).dtype).numpy())
    assert (np.asarray(state.to(side.tensor(latent).dtype).numpy()) == kept).all()   # rounded once, to its own dtype


@SIDES
def test_a_guided_denoiser_the_plan_does_not_place_is_refused_by_name(side, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match=f"no compute dtype for component '{LOW}'"):
        _guided_step(Side(side, monkeypatch), tmp_path, {ENCODER: NARROW, HIGH: NARROW}, LOW, np.ones((1, 4), F32))


# -- the decoder's cache ---------------------------------------------------------------------------------------------

def _cache_context(branch, dtype, executor_dtype):
    from neurobrix.core.flow.base import FlowContext
    ctx = one_cache._ctx(one_cache._Executor(one_cache._decoder_dag("input")))
    ctx.executors["dec"].dtype = executor_dtype
    ctx.mode = MODES[branch]
    ctx.plan.components = {"dec": SimpleNamespace(dtype=dtype)} if dtype else {}
    ctx.compute_dtype = FlowContext.compute_dtype.__get__(ctx)
    return ctx


def _open(branch, ctx):
    if branch == "triton":
        from neurobrix.triton.flow.decoder_cache import open_decoder_cache
    else:
        pytest.importorskip("torch")
        from neurobrix.core.flow.decoder_cache import open_decoder_cache
    return open_decoder_cache(ctx, "dec", 64)


@SIDES
@pytest.mark.usefixtures("branch_side")
@pytest.mark.parametrize("executor_dtype", [None, NARROW])
@pytest.mark.parametrize("dtype", [NARROW, WIDE])
def test_a_decoder_s_cache_holds_its_keys_at_the_decoder_s_dtype(side, dtype, executor_dtype, monkeypatch):
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    opened = _open(side, _cache_context(side, dtype, executor_dtype))
    held = opened.cache.dtype if side == "triton" else opened.config.dtype
    assert _named(held) == dtype


@SIDES
@pytest.mark.usefixtures("branch_side")
def test_the_cache_of_a_decoder_the_plan_does_not_place_is_refused_by_name(side, monkeypatch):
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    with pytest.raises(RuntimeError, match="no compute dtype for component 'dec'"):
        _open(side, _cache_context(side, None, NARROW))


def _compiled_session(plan, monkeypatch):
    """The dtype the compiled session makes its language model's cache at."""
    pytest.importorskip("torch")
    from neurobrix.core.flow.base import FlowContext
    import neurobrix.pytorch.core.flow.autoregressive as module
    handler = object.__new__(module.AutoregressiveHandler)
    executor = SimpleNamespace(dag={"tensors": {}, "ops": {}})
    handler.ctx = ctx = SimpleNamespace(
        mode="compiled", plan=SimpleNamespace(components={c: SimpleNamespace(dtype=d) for c, d in plan.items()}),
        pkg=SimpleNamespace(cache_path="/none", defaults={"lm_config": {}}, topology={}), executors={"lm": executor},
        primary_device="cpu")
    ctx.compute_dtype = FlowContext.compute_dtype.__get__(ctx)
    handler._parse_device = lambda: "cpu"
    handler._resolve_or_create_executor = lambda name, dag: executor
    handler._ensure_weights_loaded = lambda name: None
    asked = []

    def kv_cache(_executor, _config, _dag, _device, dtype):
        asked.append(dtype)
        raise Reached
    handler._setup_kv_cache = kv_cache
    with pytest.raises(Reached):
        handler._create_session({"lm_component": "lm"})
    return _named(asked[0])


@pytest.mark.parametrize("wide", ["lm", "head"])
def test_the_compiled_session_s_cache_is_made_at_its_language_model_s_dtype(wide, monkeypatch):
    plan = only_wide(wide, ["lm", "head"])
    assert _compiled_session(plan, monkeypatch) == plan["lm"]


def test_the_compiled_session_of_a_model_the_plan_does_not_place_is_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="no compute dtype for component 'lm'"):
        _compiled_session({"head": NARROW}, monkeypatch)


# -- the decoder's context -------------------------------------------------------------------------------------------

LM, VISION = "lm", "vision"
H = 4
CONTEXTS = {
    "one row per position": {"inputs_embeds": ["B", "S", H], "position_ids": ["B", "S"]},
    "images spliced by a mask": {"inputs_embeds": ["B", "S", H], "position_ids": ["B", "S"]},
    "patches at stated positions": {"inputs_embeds": ["B", "S", H], "position_ids": ["B", "S"]},
    "sections of positions spliced by a mask": {
        "inputs_embeds": ["B", "S", H], "position_ids": [3, "B", "S"], "image_pos_masks": ["B", "S", H],
        "image_embeds": ["N", H], "audio_pos_masks": ["B", "S", H], "audio_embeds": ["N", H]}}
TOWERS = {"images spliced by a mask": {"all_pixel_values": [1, "N", H], "patch_attention_mask": [1, 1, "N"], "tgt_sizes": [1, 2]},
          "patches at stated positions": {"pixel_values": [1, "N", H], "pixel_position_ids": [1, "N", 2]}}
SAMPLED = {"max_tokens": 2, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0, "lm_config": {}}


def _rows_asked_at(side, flow, module, monkeypatch, run):
    """The dtype `flow` first gathers its language model's token rows at."""
    asked = []

    def gathered(*_a, dtype=None, **_k):
        asked.append(dtype if dtype is not None else _a[-1])
        raise Reached
    table = side.tensor(np.zeros((16, H), F32))
    if side.name == "pytorch":
        monkeypatch.setattr(module, "gather_rows", gathered)
        monkeypatch.setattr(side.torch.nn.functional, "embedding", lambda ids, table: SimpleNamespace(to=gathered))
    else:
        flow._embed_ids = gathered
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda component: None
    flow._get_embed_weight = lambda name: table
    with pytest.raises(Reached):
        run()
    return _named(asked[0])


@SIDES
@pytest.mark.parametrize("wide", [LM, VISION])
@pytest.mark.parametrize("kind", CONTEXTS)
def test_a_vision_language_model_s_context_is_made_at_the_language_model_s_dtype(side, kind, wide, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    if side.name == "pytorch":
        import neurobrix.pytorch.core.flow.vlm as module
        flow = object.__new__(module.VLMEngine)
    else:
        import neurobrix.triton.flow.vlm as module
        flow = object.__new__(module.TritonVLMEngine)
    plan = only_wide(wide, [LM, VISION])
    vlm = {"vision_component": VISION, "lm_component": LM, "image_token_id": 9, "spatial_merge_size": 1,
           "prompt_template": "{modality}{text}"}
    graphs = {LM: CONTEXTS[kind], VISION: TOWERS.get(kind, {"hidden_states": ["N", H], "grid_thw": [1, 3]})}
    flow.ctx = side.context(tmp_path, plan, {"flow": {"type": "vlm", "vlm": vlm}}, graphs, {"global.prompt": "hi"}, SAMPLED)
    flow.ctx.modules["tokenizer"] = runner(eos_token_id=0, pad_token_id=0, bos_token_id=1)
    flow.ctx.modules["tokenizer"].apply_chat_template = lambda *a, **k: [5, 6]
    flow.ctx.modules["tokenizer"].encode = lambda *a, **k: [5, 6]
    assert _rows_asked_at(side, flow, module, monkeypatch, flow.execute) == plan[LM]


@SIDES
@pytest.mark.parametrize("wide", [LM, "proj"])
def test_an_audio_model_s_context_is_made_at_the_language_model_s_dtype(side, wide, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    if side.name == "pytorch":
        import neurobrix.pytorch.core.flow.audio_llm as module
        import neurobrix.pytorch.core.flow.audio_utils as front
        flow, reader = object.__new__(module.AudioLLMEngine), "preprocess_audio_input"
    else:
        import neurobrix.triton.audio_frontend as front
        import neurobrix.triton.flow.audio_llm as module
        flow, reader = object.__new__(module.TritonAudioLLMEngine), "preprocess_audio_input_np"
    monkeypatch.setattr(front, reader, lambda *a: None)
    plan = only_wide(wide, [LM, "proj"])
    flow.ctx = side.context(
        tmp_path, plan, {"flow": {"type": "audio_llm", "audio": {"stages": [
            {"component": "proj", "execution": "forward", "length_output": None},
            {"component": LM, "execution": "autoregressive", "logits_source": "embed_weight_tied"}]}}}, {}, {},
        {**SAMPLED, "stt_prefix_ids": [5], "stt_suffix_ids": [6]})
    flow._execute_component = lambda *a: None
    flow._get_component_output = lambda name: side.tensor(np.zeros((1, 2, H), F32), plan["proj"])
    assert _rows_asked_at(side, flow, module, monkeypatch, flow.execute) == plan[LM]


BACKBONE, HEAD, CODES = "backbone", "codec_head", "codec_embed"


@SIDES
@pytest.mark.parametrize("wide", [BACKBONE, HEAD, CODES])
def test_a_codec_decoder_s_context_is_made_at_the_backbone_s_dtype(side, wide, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    plan, slots = only_wide(wide, [BACKBONE, HEAD, CODES]), {"backbone": BACKBONE, "codec_head": HEAD, "codec_embedding": CODES}
    ctx, handed = side.context(tmp_path, plan, {}, {}, {}, {}), []
    prefix = side.tensor(np.zeros((1, 3, H), F32), plan[CODES])

    def reached(component, **inputs):
        handed.append((component, side.dtype_of(inputs["inputs_embeds"])))
        raise Reached
    if side.name == "pytorch":
        import neurobrix.pytorch.core.flow.speech_cfm as module
        leg = object.__new__(module.SpeechCFMLeg)
        leg.ctx = ctx

        def run():
            leg._generate_codec_codes(9, 0, 1, (1.0, 1.0, 1, 1, 1.0, 1), slots, prefix, 0, "cpu")
    else:
        import neurobrix.triton.flow.speech_cfm as module
        leg = object.__new__(module.SpeechCFMLeg)
        leg.ctx, leg.engine = ctx, SimpleNamespace(_ensure_weights_loaded=lambda name: None)
        speech = {"codec_eos_token_id": 9, "min_new_token": 0, "max_new_token": 1, "talker_sampling": {
            "temperature": 1.0, "top_p": 1.0, "top_k": 1, "top_min_tokens_to_keep": 1, "repetition_penalty": 1.0,
            "repetition_window": 1}}

        def run():
            leg._generate_codec_codes(speech, slots, prefix, 0)
    leg._run = reached
    with pytest.raises(Reached):
        run()
    assert handed == [(BACKBONE, plan[BACKBONE])]


@pytest.mark.parametrize("wide", ["speech_lm", "cond_enc"])
def test_the_compiled_speech_model_s_context_is_made_at_the_speech_model_s_dtype(wide, tmp_path, monkeypatch):
    """Its Triton twin makes its context in host float32 and leaves the dtype to the executor's input boundary."""
    import neurobrix.pytorch.core.flow.tts_llm as module
    side = Side("pytorch", monkeypatch)
    plan, asked = only_wide(wide, ["speech_lm", "cond_enc"]), []
    flow = object.__new__(module.TTSLLMEngine)
    flow.ctx = side.context(tmp_path, plan, {"flow": {"audio": {"stages": []}}}, {}, {}, {"seed": 0})
    monkeypatch.setattr(module, "speech_contract", lambda ctx: None)
    flow._resolve_tts_stages = lambda stages: ({"component": "cond_enc"}, {"component": "speech_lm"})
    flow._tokenize_tts_prompt = lambda defaults, device: side.tensor(np.array([[5]]))
    flow._run_voice_encoder = lambda stage: None

    def decode(*args):
        asked.append(args[-1])
        raise Reached
    flow._run_t3_decode_loop = decode
    with pytest.raises(Reached):
        flow.execute()
    assert _named(asked[0]) == plan["speech_lm"]
