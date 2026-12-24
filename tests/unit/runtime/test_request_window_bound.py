"""Context window & decode bound checks use `defaults_of_the_request` and `image_token_count` (#3953).

Covers:
  (a) autoregressive_image + flow.vlm (Janus-Pro-7B contract: no root max_tokens, understanding.max_tokens: null,
      image_size=384 / patch_size=16 -> 576 VQ codes) across text, image+text, and image creation in both `run`
      and `serving` (including holds_decode_session() == True without injecting global.max_tokens in image mode).
  (b) audio_llm (Voxtral contract: distinct root max_tokens for transcription vs conversation.max_tokens).
  (c) classic autoregressive LLM without max_tokens: still refused by MissingRuntimeValue naming max_tokens.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.prompt_length import (
    ContextLengthExceeded,
    refuse_past_window,
    run_prompt_tokens,
)
from neurobrix.core.runtime_values import MissingRuntimeValue


def _write_char_tokenizer(root: Path, *, image_start_id: int = 100) -> None:
    tok_dir = root / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, "<img_start>": image_start_id}
    next_id = 4
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 <|>:.,!?-\n/{}_":
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    (tok_dir / "tokenizer.json").write_text(json.dumps({
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<bos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<eos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": image_start_id, "content": "<img_start>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "."}, "behavior": "Isolated", "invert": False},
        "post_processor": None,
        "decoder": {"type": "Fuse"},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }), encoding="utf-8")
    from tests.unit.tokenizer_facts import config as tokenizer_config
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config(
        tokenizer_class="HFTokenizer",
        model_max_length=16384,
        chat_template=None,
        bos_token="<bos>",
        bos_token_id=0,
        eos_token="<eos>",
        eos_token_id=1,
        pad_token="<pad>",
        pad_token_id=2,
        unk_token="<unk>",
        unk_token_id=3,
        add_bos_token=True,
        add_eos_token=False,
    )), encoding="utf-8")


def _janus_topology() -> dict:
    return {
        "flow": {
            "type": "autoregressive_generation",
            "order": ["vision_model", "aligner", "language_model", "gen_head", "gen_embed", "gen_aligner", "gen_vision_model"],
            "generation": {
                "type": "autoregressive_image",
                "lm_component": "language_model",
                "head_component": "gen_head",
                "decoder_component": "gen_vision_model",
                "embed_component": "gen_embed",
                "aligner_component": "gen_aligner",
            },
            "vlm": {
                "vision_component": "vision_model",
                "vision_projection_component": "aligner",
                "audio_component": None,
                "audio_projection_component": None,
                "image_variable": "global.images",
                "prompt_variable": "global.prompt",
                "head_component": None,
            },
        },
        "modules": {"tokenizer": {"path": "modules/tokenizer"}},
        "components": {
            "language_model": {},
            "vision_model": {},
            "aligner": {},
            "gen_head": {},
            "gen_embed": {},
            "gen_aligner": {},
            "gen_vision_model": {},
        },
    }


def _janus_defaults(*, window: int = 1024, understanding_max_tokens=None) -> dict:
    return {
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "guidance_scale": 5.0,
        "image_size": 384,
        "patch_size": 16,
        "codebook_size": 16384,
        "codebook_dim": 8,
        "prompt_template": "<|User|>: {modality}\n{text}\n\n<|Assistant|>:",
        "system_prompt": "",
        "understanding": {
            "system_prompt": "You are a helpful assistant.",
            "temperature": 0.0,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "max_tokens": understanding_max_tokens,
        },
        "lm_config": {
            "max_position_embeddings": window,
            "image_token_id": 99,
            "image_start_token_id": 100,
            "image_end_token_id": 101,
        },
        "chat_mode": False,
        "context": {"keeps": True},
    }


def _make_janus_container(tmp_path: Path, *, window: int = 1024, understanding_max_tokens=None):
    root = tmp_path / "janus"
    root.mkdir()
    _write_char_tokenizer(root)
    topo = _janus_topology()
    defaults = _janus_defaults(window=window, understanding_max_tokens=understanding_max_tokens)
    (root / "topology.json").write_text(json.dumps(topo), encoding="utf-8")
    (root / "runtime").mkdir()
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    gen_head_dir = root / "components" / "gen_head"
    gen_head_dir.mkdir(parents=True, exist_ok=True)
    (gen_head_dir / "profile.json").write_text(json.dumps({
        "config": {"cfg_formula": "uncond_plus_scale_diff", "guidance_mode": "cfg"},
    }), encoding="utf-8")
    manifest = {"model_name": "Janus-Pro-7B", "family": "multimodal", "modules": {"tokenizer": {"path": "modules/tokenizer"}}}
    return root, topo, defaults, manifest


def _base_cli_args(**overrides):
    base = dict(
        prompt=None, max_tokens=None, chat_mode=None, max_context=None, rope_factor=None,
        height=None, width=None, num_frames=None, input_image=None, last_image=None,
        input_video=None, audio=None, fps=None, reference_audio=None, reference_text=None,
        speaker=None, no_voice=None, speed=None, language=None, guidance_scale=None,
        mode=None, thinking=None, system=None, steps=None, speculative=None,
        quantize_weights=None, lora_path=None, set=None, messages=None,
        beam_size=None, best_of=None, temperature=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _make_engine(root: Path, topo: dict, defaults: dict, family: str, *, reach: int = 1024, has_session: bool = True):
    from neurobrix.core.module.tokenizer.sp_tokenizer import load_tokenizer_from_path
    from neurobrix.serving.engine import InferenceEngine

    tok = load_tokenizer_from_path(root / "modules" / "tokenizer", root.name)
    eng = object.__new__(InferenceEngine)
    eng._family = family
    eng._container = SimpleNamespace(_cache_path=root)
    eng._pkg = SimpleNamespace(cache_path=root, topology=topo, defaults=defaults, manifest={"model_name": root.name})
    eng._executor = SimpleNamespace(modules={"tokenizer": tok}, yarn_plan=None, set_yarn_plan=lambda p: None)
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=reach)) if has_session else None
    eng.session_reach = lambda rope_factor=None: (reach, "session KV cache")
    eng.max_context = None
    eng._rope_factor = None
    eng._input_config = None
    return eng


# ---------------------------------------------------------------------------
# 1. refuse_past_window: fixed_decode_tokens & classic MissingRuntimeValue
# ---------------------------------------------------------------------------

def test_refuse_past_window_fixed_decode_tokens_and_classic_missing():
    janus_defaults = _janus_defaults(window=600)
    # 24 + 576 == 600 -> accepted without root max_tokens
    refuse_past_window(24, janus_defaults, None, fixed_decode_tokens=576)
    # 25 + 576 == 601 > 600 -> ContextLengthExceeded
    with pytest.raises(ContextLengthExceeded) as exc:
        refuse_past_window(25, janus_defaults, None, fixed_decode_tokens=576)
    assert "601" in str(exc.value) and "576" in str(exc.value) and "600" in str(exc.value)

    # Classic autoregressive LLM without max_tokens -> still MissingRuntimeValue naming max_tokens
    classic_defaults = {"lm_config": {"max_position_embeddings": 1024}}
    with pytest.raises(MissingRuntimeValue) as m_exc:
        refuse_past_window(10, classic_defaults, None)
    assert "max_tokens" in str(m_exc.value)


# ---------------------------------------------------------------------------
# 2. Janus-Pro-7B: run_prompt_tokens, request_input_config, request_decode_bound
# ---------------------------------------------------------------------------

def test_janus_run_prompt_tokens_image_and_text(tmp_path):
    root, _topo, defaults, _manifest = _make_janus_container(tmp_path, window=620)
    # Image mode: prompt_len + 576 <= 620 -> accepted without root max_tokens
    seq_ok = run_prompt_tokens(root, "cat", defaults, None, voice={"global.mode": "image"})
    assert seq_ok is not None and seq_ok + 576 <= 620
    # Image mode past window: prompt_len + 576 > 620 -> ContextLengthExceeded
    with pytest.raises(ContextLengthExceeded) as exc:
        run_prompt_tokens(root, "a" * 60, defaults, None, voice={"global.mode": "image"})
    assert "576" in str(exc.value) and "620" in str(exc.value)


def test_janus_cli_run_image_text_and_image_plus_text(tmp_path, monkeypatch):
    from neurobrix.cli.commands.run import _rows_seen_or_heard, request_decode_bound, request_input_config
    from neurobrix.triton.prism.flow_bindings import FlowBindings as TrFB
    try:
        from neurobrix.pytorch.prism.flow_bindings import FlowBindings as PtFB
    except ImportError:
        PtFB = None

    root, topo, defaults, manifest = _make_janus_container(tmp_path, window=620)

    # (a) --mode image without --max-tokens: passes under window, planned max_tokens == seq_len + 576
    args_img = _base_cli_args(prompt="cat", mode="image")
    cfg_img = request_input_config(args_img, manifest, "multimodal", root)
    assert cfg_img.seq_len is not None
    assert cfg_img.max_tokens == cfg_img.seq_len + 576

    # --mode image past window (seq_len + 576 > max_context=590) -> ContextLengthExceeded
    args_img_over = _base_cli_args(prompt="a" * 30, mode="image", max_context=590)
    with pytest.raises(ContextLengthExceeded) as exc:
        request_input_config(args_img_over, manifest, "multimodal", root)
    assert "576" in str(exc.value) and "590" in str(exc.value)

    # (b) --mode text (understanding.max_tokens: null) without --max-tokens
    fake_rows = {"n": 619}
    if PtFB is not None:
        monkeypatch.setattr(PtFB, "prompt_rows", lambda self, asked: fake_rows["n"])
    monkeypatch.setattr(TrFB, "prompt_rows", lambda self, asked: fake_rows["n"])
    args_txt = _base_cli_args(prompt="hello", mode="text")
    cfg_txt = request_input_config(args_txt, manifest, "multimodal", root)
    assert cfg_txt.seq_len == 619
    assert cfg_txt.max_tokens is None  # understanding.max_tokens is null

    # At exact window (620 >= 620) -> ContextLengthExceeded (no room left to generate)
    fake_rows["n"] = 620
    with pytest.raises(ContextLengthExceeded):
        request_input_config(args_txt, manifest, "multimodal", root)

    # (c) image+text in --mode text with understanding.max_tokens: 100
    defaults_100 = _janus_defaults(window=620, understanding_max_tokens=100)
    flow_txt = SimpleNamespace(flow=topo["flow"], topology=topo, voice={"global.mode": "text"}, messages=None,
                               prompt_rows=lambda asked: 520)
    assert _rows_seen_or_heard(_base_cli_args(prompt="describe", mode="text"), flow_txt, defaults_100) == 520
    assert request_decode_bound(_base_cli_args(prompt="describe", mode="text"), defaults_100, flow_txt, "text", 520) == 620

    flow_txt_over = SimpleNamespace(flow=topo["flow"], topology=topo, voice={"global.mode": "text"}, messages=None,
                                    prompt_rows=lambda asked: 521)
    with pytest.raises(ContextLengthExceeded):
        _rows_seen_or_heard(_base_cli_args(prompt="describe", mode="text"), flow_txt_over, defaults_100)


# ---------------------------------------------------------------------------
# 3. Janus-Pro-7B: serving/engine.py (_check_generate_context, _max_tokens)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("has_session", [True, False])
def test_janus_serving_image_and_text(tmp_path, monkeypatch, has_session):
    from neurobrix.serving import request_plan

    root, topo, defaults, _manifest = _make_janus_container(tmp_path, window=620)
    eng = _make_engine(root, topo, defaults, "multimodal", reach=620, has_session=has_session)

    # Image creation: must NOT enter VLM flow_of branch, must NOT inject global.max_tokens
    def _forbid_vlm(*a, **kw):
        raise AssertionError("image creation must not use VLM flow_of / prompt_rows")

    monkeypatch.setattr(request_plan, "flow_of", _forbid_vlm)
    inputs_img = {"global.mode": "image", "global.prompt": "cat"}
    eng._check_generate_context("cat", {"prompt": "cat", "mode": "image"}, inputs_img)
    assert "global.max_tokens" not in inputs_img

    # Image creation exceeding window/reach (seq_len + 576 > 620) -> ContextLengthExceeded
    with pytest.raises(ContextLengthExceeded) as exc:
        eng._check_generate_context("a" * 60, {"prompt": "a" * 60, "mode": "image"},
                                    {"global.mode": "image", "global.prompt": "a" * 60})
    assert "576" in str(exc.value) and "620" in str(exc.value)

    # Text / image+text understanding: uses VLM flow_of / prompt_rows and understanding.max_tokens (null)
    fake_rows = {"n": 100}
    monkeypatch.setattr(request_plan, "flow_of", lambda *a, **kw: SimpleNamespace(prompt_rows=lambda inp: fake_rows["n"]))
    inputs_txt = {"global.mode": "text", "global.prompt": "describe"}
    eng._check_generate_context("describe", {"prompt": "describe", "mode": "text"}, inputs_txt)
    if has_session:
        assert inputs_txt["global.max_tokens"] == 620 - 100
    assert eng._max_tokens({"global.mode": "text"}) is None

    # Past window in text mode -> ContextLengthExceeded
    fake_rows["n"] = 620
    with pytest.raises(ContextLengthExceeded):
        eng._check_generate_context("describe", {"prompt": "describe", "mode": "text"},
                                    {"global.mode": "text", "global.prompt": "describe"})


# ---------------------------------------------------------------------------
# 4. audio_llm (Voxtral): transcription (root) vs conversation (conversation.*)
# ---------------------------------------------------------------------------

def test_audio_llm_transcription_vs_conversation_run_and_serve(tmp_path, monkeypatch):
    from neurobrix.cli.commands.run import _rows_seen_or_heard, request_decode_bound
    from neurobrix.serving import request_plan

    root = tmp_path / "voxtral"
    root.mkdir()
    _write_char_tokenizer(root)
    topo = {
        "flow": {"type": "audio_llm", "generation": {"type": "autoregressive_text", "lm_component": "lm"}},
        "modules": {"tokenizer": {"path": "modules/tokenizer"}},
        "components": {"lm": {}},
    }
    defaults = {
        "max_tokens": 100,
        "conversation": {"max_tokens": 20},
        "lm_config": {"max_position_embeddings": 120},
        "chat_mode": True,
    }
    (root / "topology.json").write_text(json.dumps(topo), encoding="utf-8")
    (root / "runtime").mkdir()
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    # (a) CLI run: transcription (audio alone -> root max_tokens=100)
    args_stt = _base_cli_args(audio="clip.wav", prompt=None, system=None)
    flow_20 = SimpleNamespace(flow=topo["flow"], topology=topo, voice={}, messages=None, prompt_rows=lambda a: 20)
    flow_21 = SimpleNamespace(flow=topo["flow"], topology=topo, voice={}, messages=None, prompt_rows=lambda a: 21)
    assert _rows_seen_or_heard(args_stt, flow_20, defaults) == 20
    assert request_decode_bound(args_stt, defaults, flow_20, None, 20) == 120
    with pytest.raises(ContextLengthExceeded):
        _rows_seen_or_heard(args_stt, flow_21, defaults)

    # (b) CLI run: conversation (audio + prompt -> conversation.max_tokens=20)
    args_conv = _base_cli_args(audio="clip.wav", prompt="summarize")
    flow_100 = SimpleNamespace(flow=topo["flow"], topology=topo, voice={}, messages=None, prompt_rows=lambda a: 100)
    flow_101 = SimpleNamespace(flow=topo["flow"], topology=topo, voice={}, messages=None, prompt_rows=lambda a: 101)
    assert _rows_seen_or_heard(args_conv, flow_100, defaults) == 100
    assert request_decode_bound(args_conv, defaults, flow_100, None, 100) == 120
    with pytest.raises(ContextLengthExceeded):
        _rows_seen_or_heard(args_conv, flow_101, defaults)

    # (c) Serving: _max_tokens & _check_generate_context (both session & no-session)
    eng_sess = _make_engine(root, topo, defaults, "audio_llm", reach=120, has_session=True)
    assert eng_sess._max_tokens({"global.audio_path": "clip.wav"}) == 100
    assert eng_sess._max_tokens({"global.audio_path": "clip.wav", "global.prompt": "summarize"}) == 20

    monkeypatch.setattr(request_plan, "flow_of", lambda *a, **kw: SimpleNamespace(prompt_rows=lambda inp: 10))
    inp_stt = {"global.audio_path": "clip.wav"}
    eng_sess._check_generate_context("", {"audio_path": "clip.wav"}, inp_stt)
    assert inp_stt["global.max_tokens"] == 100

    inp_conv = {"global.audio_path": "clip.wav", "global.prompt": "summarize"}
    eng_sess._check_generate_context("summarize", {"audio_path": "clip.wav", "prompt": "summarize"}, inp_conv)
    assert inp_conv["global.max_tokens"] == 20

    eng_nosess = _make_engine(root, topo, defaults, "audio_llm", reach=120, has_session=False)
    monkeypatch.setattr(request_plan, "flow_of", lambda *a, **kw: SimpleNamespace(prompt_rows=lambda inp: 100))
    # Conversation (100 + 20 == 120) passes; transcription (100 + 100 == 200 > 120) refuses
    eng_nosess._check_generate_context("summarize", {"audio_path": "clip.wav", "prompt": "summarize"},
                                       {"global.audio_path": "clip.wav", "global.prompt": "summarize"})
    with pytest.raises(ContextLengthExceeded):
        eng_nosess._check_generate_context("", {"audio_path": "clip.wav"}, {"global.audio_path": "clip.wav"})


# ---------------------------------------------------------------------------
# 5. Classic LLM without max_tokens: still refused by MissingRuntimeValue
# ---------------------------------------------------------------------------

def test_classic_llm_missing_max_tokens_still_refused(tmp_path):
    root = tmp_path / "classic_llm"
    root.mkdir()
    _write_char_tokenizer(root)
    topo = {
        "flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text", "lm_component": "lm"}},
        "modules": {"tokenizer": {"path": "modules/tokenizer"}},
        "components": {"lm": {}},
    }
    defaults = {"lm_config": {"max_position_embeddings": 1024}, "chat_mode": False}
    (root / "topology.json").write_text(json.dumps(topo), encoding="utf-8")
    (root / "runtime").mkdir()
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    with pytest.raises(MissingRuntimeValue) as exc:
        run_prompt_tokens(root, "hello", defaults, None)
    assert "max_tokens" in str(exc.value)

    eng = _make_engine(root, topo, defaults, "llm", reach=1024, has_session=False)
    with pytest.raises(MissingRuntimeValue) as exc2:
        eng._check_generate_context("hello", {"prompt": "hello"}, {"global.prompt": "hello"})
    assert "max_tokens" in str(exc2.value)


def test_triton_autoregressive_image_passes_image_token_count_as_decode_budget(monkeypatch):
    """Triton autoregressive_image passes image_token_count(defaults) as decode_budget (no root max_tokens)."""
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    handler = object.__new__(TritonAutoregressiveHandler)
    defaults = _janus_defaults(window=1024)
    topo = _janus_topology()
    handler.ctx = SimpleNamespace(
        primary_device="cuda:0",
        pkg=SimpleNamespace(defaults=defaults, topology=topo),
        variable_resolver=SimpleNamespace(resolved={}),
        modules={"tokenizer": None},
        constraint=None,
        plan=None,
    )
    seen = {}

    class _Stop(Exception):
        pass

    handler._tokenize = lambda gen_info, device_idx: SimpleNamespace(shape=(1, 11))
    handler._read_ids_to_list = lambda ids: list(range(11))

    def _capture_session(*, decode_budget=None):
        seen["decode_budget"] = decode_budget
        raise _Stop()

    handler._create_session = _capture_session
    monkeypatch.setattr("neurobrix.triton.flow.autoregressive._nbx_device.count", lambda: 0)
    with pytest.raises(_Stop):
        next(handler.execute_steps())
    assert seen["decode_budget"] == 576
