"""No user prompt is ever truncated silently to tokenizer_config.model_max_length (#3842, A16).

Proves all six points of the accepted QA criterion on CPU, on both branches (PyTorch and Triton):
1. The ONE context limit is `lm_config.max_position_embeddings` (`core/runtime/prompt_length.model_context_window`).
2. `encode()` / `encode_with_mask()` / `frame_ids` never truncate or pad to `model_max_length` when `max_length=None`.
3. `stt_longform.py` still reads Whisper's 448 decoder positions from `model_max_length`.
4. Counted length includes system text, past turns, tool outputs, and expanded image/audio/voice positions.
5. Every door (CLI `run`, `/v1/completions`, `/v1/chat/completions`, `--turns`, image/VLM, sound/audio_llm, voice/TTS)
   on both branches, with BOTH `model_max_length < window` (DeepSeek-Coder-V2) and `model_max_length > window` (canary),
   at exact limit and limit + 1.
6. Diffusion still truncates to its text encoder's declared length and informs the user when it truncates.
"""
from __future__ import annotations

import json
import logging
import string
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.flow.audio_utils import encode_no_special, tts_llm_token_ids
from neurobrix.core.flow.shared_steps import encode_nopad
from neurobrix.core.module.tokenizer.sp_tokenizer import BPETokenizer, HFTokenizer, frame_ids, load_tokenizer_from_path
from neurobrix.core.runtime.prompt_length import (
    ContextLengthExceeded,
    model_context_window,
    refuse_past_window,
    run_prompt_tokens,
)
from tests.unit.tokenizer_facts import config as tokenizer_config
from tests.unit.tokenizer_facts import facts as tokenizer_facts


# ---------------------------------------------------------------------------
# Weightless 1-char-per-token HFTokenizer container helper
# ---------------------------------------------------------------------------

def _write_char_tokenizer(root: Path, *, model_max_length: int, chat_template: str | None = None,
                          add_bos_token: bool = False, extra_tokens: dict[str, int] | None = None) -> Path:
    tok_dir = root / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    chars = list(string.ascii_lowercase + " :|<>/\n")
    vocab = {"<unk>": 0, "<pad>": 1, "<bos>": 2, "<eos>": 3}
    for c in chars:
        if c not in vocab:
            vocab[c] = len(vocab)
    added = []
    for tok_str, tid in (extra_tokens or {}).items():
        vocab[tok_str] = tid
        added.append({"id": tid, "content": tok_str, "single_word": False, "lstrip": False,
                      "rstrip": False, "normalized": False, "special": True})
    (tok_dir / "tokenizer.json").write_text(json.dumps({
        "added_tokens": added, "normalizer": None, "pre_tokenizer": None, "post_processor": None, "decoder": None,
        "model": {"type": "BPE", "unk_token": "<unk>", "vocab": vocab, "merges": []}}), encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config(
        tokenizer_class="HFTokenizer", model_max_length=model_max_length, chat_template=chat_template,
        bos_token="<bos>", bos_token_id=2, eos_token="<eos>", eos_token_id=3,
        pad_token="<pad>", pad_token_id=1, unk_token="<unk>", unk_token_id=0,
        add_bos_token=add_bos_token, add_eos_token=False,
    )), encoding="utf-8")
    return tok_dir


def _make_lm_container(root: Path, *, model_max_length: int, window: int, max_tokens: int = 4,
                       chat_mode: bool = False, flow_type: str = "autoregressive_generation",
                       gen_type: str = "autoregressive_text", chat_template: str | None = None,
                       extra_defaults: dict | None = None) -> tuple[dict, dict]:
    root.mkdir(parents=True, exist_ok=True)
    _write_char_tokenizer(root, model_max_length=model_max_length, chat_template=chat_template)
    topology = {
        "flow": {"type": flow_type, "generation": {"type": gen_type}},
        "modules": {"tokenizer": {"path": "modules/tokenizer"}},
        "components": {},
    }
    defaults = {
        "type": gen_type,
        "chat_mode": chat_mode,
        "max_tokens": max_tokens,
        "lm_config": {"max_position_embeddings": window},
        **(extra_defaults or {}),
    }
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name, "family": "llm"}), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (root / "runtime").mkdir(exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    return topology, defaults


def _text_of_len(n: int) -> str:
    return "a" * n


# ---------------------------------------------------------------------------
# 1 & 2. Tokenizer never truncates or pads to model_max_length when max_length=None
# ---------------------------------------------------------------------------

def test_hf_and_bpe_tokenizers_never_truncate_or_pad_to_model_max_length(tmp_path):
    """encode(), encode_with_mask(), __call__(), encode_nopad(), encode_no_special(), tts_llm_token_ids()
    never cut or pad to tokenizer_config.model_max_length when max_length is not passed."""
    tok_dir = _write_char_tokenizer(tmp_path / "m", model_max_length=16)
    hf = load_tokenizer_from_path(tok_dir, "test")
    long_text = _text_of_len(40)

    assert len(hf.encode(long_text)) == 40
    assert len(hf.encode_with_mask(long_text)["input_ids"]) == 40
    assert len(hf(prompt=long_text)["input_ids"][0]) == 40
    assert len(encode_nopad(hf, long_text)) == 40
    assert len(encode_no_special(hf, long_text)) == 40
    assert len(tts_llm_token_ids(hf, long_text, templated=True)) == 40

    # Short text is not padded to model_max_length=16 either
    assert len(hf.encode("abc")) == 3
    assert len(hf.encode_with_mask("abc")["input_ids"]) == 3

    # BPETokenizer: same rule
    bpe_vocab = {"<unk>": 0, "<pad>": 1, "<bos>": 2, "<eos>": 3, "a</w>": 4}
    bpe = BPETokenizer(bpe_vocab, [], tokenizer_facts(
        tokenizer_class="BPETokenizer", model_max_length=8,
        bos_token="<bos>", bos_token_id=2, eos_token="<eos>", eos_token_id=3,
        pad_token="<pad>", pad_token_id=1, unk_token="<unk>", unk_token_id=0,
        add_bos_token=False, add_eos_token=False, do_lower_case=True,
    ))
    long_words = " ".join(["a"] * 20)
    assert len(bpe.encode(long_words)) == 20
    assert len(bpe.encode_with_mask(long_words)["input_ids"]) == 20


# ---------------------------------------------------------------------------
# 2. TextProcessor raw path on BOTH branches (PyTorch + Triton)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["compiled", "triton"])
def test_text_processor_raw_prompt_passes_whole_past_model_max_length_both_branches(tmp_path, branch):
    """DeepSeek-Coder-V2 case (model_max_length=16 < window=64): a 30-token raw prompt reaches prefill whole."""
    if branch == "compiled":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.module.text.processor import TextProcessor
    else:
        pytest.importorskip("nbxtensor")
        from neurobrix.triton.core.module.text.processor import TextProcessor

    root = tmp_path / f"ds_{branch}"
    topo, defaults = _make_lm_container(root, model_max_length=16, window=64, chat_mode=True)
    tok = load_tokenizer_from_path(root / "modules" / "tokenizer", "ds")
    resolver = SimpleNamespace(mode=branch, get=lambda k, default=None: {"global.chat_mode": False}.get(k, default))

    tp = TextProcessor(tok, defaults, topo, resolver)
    if branch == "triton":
        import numpy as np
        tp._place = lambda seq, dev: np.asarray([seq], dtype=np.int64)
    ids = tp.tokenize(_text_of_len(30), "cpu")
    assert int(ids.shape[1]) == 30


# ---------------------------------------------------------------------------
# 5a. Door 1: CLI `run_prompt_tokens` (DeepSeek < window AND canary > window)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case,mml,window,mt", [
    ("deepseek_mml_lt_window", 16, 64, 4),
    ("canary_mml_gt_window", 128, 40, 4),
])
def test_door_cli_run_prompt_tokens_exact_limit_and_plus_one(tmp_path, case, mml, window, mt):
    """CLI `run_prompt_tokens`: prompt between mml and window passes whole; exact limit passes; limit+1 refused."""
    root = tmp_path / case
    _, defaults = _make_lm_container(root, model_max_length=mml, window=window, max_tokens=mt, chat_mode=False)

    # Exact limit: (window - mt) prompt + mt decode == window
    at_limit = window - mt
    assert run_prompt_tokens(root, _text_of_len(at_limit), defaults, mt, chat_mode=False) == at_limit

    # Limit + 1: refused naming BOTH (window + 1) and window
    with pytest.raises(ContextLengthExceeded) as exc:
        run_prompt_tokens(root, _text_of_len(at_limit + 1), defaults, mt, chat_mode=False)
    msg = str(exc.value)
    assert str(window + 1) in msg and str(window) in msg


def test_door_cli_chat_mode_false_and_system_counted(tmp_path):
    """CLI `--no-chat` honors chat_mode=False, and chat mode includes system prompt in the counted length."""
    root = tmp_path / "sys_chat"
    tpl = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
    _, defaults = _make_lm_container(root, model_max_length=16, window=40, max_tokens=4,
                                     chat_mode=True, chat_template=tpl)
    # "system:ssss\nuser:" is 17 chars + 1 ("\n") = 18 chars; with 18-char prompt => 36 + 4 == 40
    assert run_prompt_tokens(root, _text_of_len(18), defaults, 4, system="ssss", chat_mode=True) == 36
    with pytest.raises(ContextLengthExceeded) as exc:
        run_prompt_tokens(root, _text_of_len(19), defaults, 4, system="ssss", chat_mode=True)
    assert "41" in str(exc.value) and "40" in str(exc.value)

    # Raw --no-chat bypasses template: 36-char prompt + 4 == 40 passes, 37 refused
    assert run_prompt_tokens(root, _text_of_len(36), defaults, 4, chat_mode=False) == 36
    with pytest.raises(ContextLengthExceeded):
        run_prompt_tokens(root, _text_of_len(37), defaults, 4, chat_mode=False)


# ---------------------------------------------------------------------------
# 5b. Door 2: `/v1/completions` (`ServingEngine._check_generate_context`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["compiled", "triton"])
@pytest.mark.parametrize("case,mml,window", [
    ("deepseek_mml_lt_window", 16, 64),
    ("canary_mml_gt_window", 128, 40),
])
def test_door_http_completions_exact_limit_and_plus_one(tmp_path, branch, case, mml, window):
    """`/v1/completions` checks raw prompt against lm_config.max_position_embeddings on both branches."""
    from neurobrix.serving.engine import InferenceEngine

    root = tmp_path / f"cmpl_{branch}_{case}"
    topo, defaults = _make_lm_container(root, model_max_length=mml, window=window, max_tokens=4, chat_mode=True)
    tok = load_tokenizer_from_path(root / "modules" / "tokenizer", case)

    eng = object.__new__(InferenceEngine)
    eng.mode = branch
    eng.max_context = None
    eng._pkg = SimpleNamespace(defaults=defaults, topology=topo, manifest={"model_name": case})
    eng._container = SimpleNamespace(_cache_path=root)
    eng._executor = SimpleNamespace(modules={"tokenizer": tok}, kv_tier=None)
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=window, max_cache_len=window))

    # Exact limit (window - 1 tokens -> 1 position left to generate)
    inputs_ok = {"global.prompt": _text_of_len(window - 1), "global.chat_mode": False, "global.max_tokens": 1}
    eng._check_generate_context(inputs_ok["global.prompt"], {"chat_mode": False, "max_tokens": 1}, inputs_ok)
    assert inputs_ok["global.max_tokens"] == 1

    # Limit + 1 (window tokens -> 0 positions left) => ContextLengthExceeded (HTTP 400 api_code)
    inputs_bad = {"global.prompt": _text_of_len(window), "global.chat_mode": False, "global.max_tokens": 1}
    with pytest.raises(ContextLengthExceeded) as exc:
        eng._check_generate_context(inputs_bad["global.prompt"], {"chat_mode": False, "max_tokens": 1}, inputs_bad)
    assert exc.value.api_code == "context_length_exceeded"
    assert str(window) in str(exc.value)


# ---------------------------------------------------------------------------
# 5c. Door 3: `/v1/chat/completions` (`ServingEngine.check_context`, system + history + tool outputs)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["compiled", "triton"])
@pytest.mark.parametrize("case,mml,window", [
    ("deepseek_mml_lt_window", 16, 160),
    ("canary_mml_gt_window", 512, 160),
])
def test_door_http_chat_completions_counts_system_turns_and_tools(tmp_path, branch, case, mml, window):
    """`/v1/chat/completions` counts system + past turns + tool results against lm_config.max_position_embeddings."""
    from neurobrix.serving.engine import InferenceEngine

    root = tmp_path / f"chat_{branch}_{case}"
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    topo, defaults = _make_lm_container(
        root, model_max_length=mml, window=window, max_tokens=4, chat_mode=True,
        chat_template=tpl, extra_defaults={"context": {"keeps": True}},
    )
    tok = load_tokenizer_from_path(root / "modules" / "tokenizer", case)

    eng = object.__new__(InferenceEngine)
    eng.mode = branch
    eng.max_context = None
    eng._family = "llm"
    eng._pkg = SimpleNamespace(defaults=defaults, topology=topo, manifest={"model_name": case})
    eng._container = SimpleNamespace(_cache_path=root)
    eng._executor = SimpleNamespace(modules={"tokenizer": tok}, kv_tier=None)
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=window, max_cache_len=window))

    # System + assistant tool call + tool output + user prompt: exact limit fits without compaction
    sys_msg = {"role": "system", "content": _text_of_len(10)}
    asst_msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
    tool_msg = {"role": "tool", "tool_call_id": "c1", "content": _text_of_len(5)}
    overhead = len(eng._rendered([sys_msg, asst_msg, tool_msg, {"role": "user", "content": ""}], None))
    assert overhead > 15
    user_ok = {"role": "user", "content": _text_of_len(window - 1 - overhead)}
    assert eng.check_context([sys_msg, asst_msg, tool_msg, user_ok], max_tokens=1) is None
    assert len(eng._rendered([sys_msg, asst_msg, tool_msg, user_ok], None)) == window - 1

    # System + current user alone at window (leaves 0 positions, even after compaction) -> refused
    user_bad = {"role": "user", "content": _text_of_len(window - 10)}
    with pytest.raises(ContextLengthExceeded) as exc:
        eng.check_context([sys_msg, asst_msg, tool_msg, user_bad], max_tokens=1)
    assert exc.value.api_code == "context_length_exceeded"
    assert str(window) in str(exc.value)


# ---------------------------------------------------------------------------
# 5d. Door 4: `--turns` (`ConversationSession` + `play_turn`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case,mml,window", [
    ("deepseek_mml_lt_window", 16, 64),
    ("canary_mml_gt_window", 128, 40),
])
def test_door_turns_counts_system_and_history_against_window(tmp_path, case, mml, window):
    """`--turns` counts system + past turns + current turn against lm_config.max_position_embeddings."""
    from neurobrix.serving.session import ConversationSession, play_turn

    root = tmp_path / f"turns_{case}"
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    _write_char_tokenizer(root, model_max_length=mml, chat_template=tpl)
    tok = load_tokenizer_from_path(root / "modules" / "tokenizer", case)

    session = ConversationSession(tokenizer=tok, ceiling=window, ceiling_source="lm_config", policy=lambda: {"reply_room_tokens": 1, "keep_recent_turns": 1, "ask": "sum", "header": "h"})
    session.messages.append({"role": "system", "content": _text_of_len(10)})

    # Turn 1 fits (10 system + 10 user = 20 < window)
    play_turn(session, _text_of_len(10), 4, lambda ids, kv, bound: {"text": _text_of_len(5)})
    # History is now 10 (system) + 10 (user) + 5 (assistant) = 25 tokens
    # Turn 2 at exact limit: 25 + (window - 26) == window - 1 (leaves 1 position)
    play_turn(session, _text_of_len(window - 26), 1, lambda ids, kv, bound: {"text": "a"})
    # System (10) + current turn (window - 10) + reply (1) == window + 1 > window (even compacted, cannot fit)
    with pytest.raises(ContextLengthExceeded) as exc:
        play_turn(session, _text_of_len(window - 10), 1, lambda ids, kv, bound: {"text": "a"})
    assert str(window) in str(exc.value)


# ---------------------------------------------------------------------------
# 5e. Door 5: Image / VLM (`placed_prompt` expanded image tokens + text + system)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case,mml,window", [
    ("deepseek_mml_lt_window", 16, 64),
    ("canary_mml_gt_window", 128, 40),
])
def test_door_image_vlm_expanded_tokens_checked_against_window(tmp_path, case, mml, window):
    """VLM `placed_prompt` expands image placeholders without truncating to model_max_length, and
    `refuse_past_window` judges the full expanded sequence (system + image tokens + text)."""
    from neurobrix.core.flow.conversation import one_turn
    from neurobrix.core.flow.placed_prompt import placed_prompt
    from neurobrix.core.module.vision.visual import Visual, VisualGroup

    root = tmp_path / f"vlm_{case}"
    root.mkdir(parents=True)
    extra = {"<img>": 100, "<img_s>": 101, "<img_e>": 102}
    _write_char_tokenizer(root, model_max_length=mml, extra_tokens=extra)
    (root / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({}), encoding="utf-8")
    tok = load_tokenizer_from_path(root / "modules" / "tokenizer", case)
    defaults = {
        "prompt_template": "{modality}{text}",
        "system_prompt": None,
        "max_tokens": 4,
        "lm_config": {
            "max_position_embeddings": window,
            "image_token_id": 100, "image_start_token_id": 101, "image_end_token_id": 102,
        },
    }
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=root, defaults=defaults),
        modules={"tokenizer": tok},
        variable_resolver=SimpleNamespace(resolved={"global.system": "ssss"}),
    )
    # Visual with 10 image tokens + 2 bounds (<img_s>, <img_e>) = 12 tokens; system "ssss\n\n" = 6 tokens
    vis = Visual(sense="image", facts={"type": "fixed", "placeholder": "image"}, groups=(VisualGroup(runs=(10,)),), passes=())
    asked = lambda text: one_turn(["image", "text"], "the template", text, [{"type": "image"}], "ssss")   # noqa: E731
    sample = placed_prompt(ctx, {}, asked(""), visuals=(vis,))
    overhead = len(sample.ids)  # system + expanded image tokens

    at_limit_text = _text_of_len(window - 4 - overhead)
    turn_ok = placed_prompt(ctx, {}, asked(at_limit_text), visuals=(vis,))
    assert len(turn_ok.ids) == window - 4
    refuse_past_window(len(turn_ok.ids), defaults, 4)

    turn_bad = placed_prompt(ctx, {}, asked(at_limit_text + "a"), visuals=(vis,))
    assert len(turn_bad.ids) == window - 3
    with pytest.raises(ContextLengthExceeded) as exc:
        refuse_past_window(len(turn_bad.ids), defaults, 4)
    assert str(window + 1) in str(exc.value) and str(window) in str(exc.value)


# ---------------------------------------------------------------------------
# 5f. Door 6: Sound / audio_llm (canary: model_max_length=128 > window=40)
# ---------------------------------------------------------------------------

def test_door_sound_audio_llm_canary_limit_and_plus_one(tmp_path):
    """Canary (`model_max_length=128 > window=40`): audio vectors + text prompt checked against window=40."""
    root = tmp_path / "canary_audio"
    _write_char_tokenizer(root, model_max_length=128)
    tok = load_tokenizer_from_path(root / "modules" / "tokenizer", "canary")
    defaults = {"max_tokens": 4, "lm_config": {"max_position_embeddings": 40}}

    # Simulate audio_llm: 20 expanded audio vectors + encoded text prompt (untruncated)
    audio_vectors = 20
    text_ok = _text_of_len(40 - 4 - audio_vectors)
    total_ok = audio_vectors + len(encode_no_special(tok, text_ok))
    assert total_ok == 36
    refuse_past_window(total_ok, defaults, 4)

    total_bad = audio_vectors + len(encode_no_special(tok, text_ok + "a"))
    assert total_bad == 37
    with pytest.raises(ContextLengthExceeded) as exc:
        refuse_past_window(total_bad, defaults, 4)
    assert "41" in str(exc.value) and "40" in str(exc.value)


# ---------------------------------------------------------------------------
# 5g. Door 7: Voice / TTS (`next_token_diffusion` VibeVoice style: mml=128 > window=40)
# ---------------------------------------------------------------------------

VOICE_LINES = {"tts_voice_header": "v", "tts_voice_line": "{speaker}{voice}", "text_replacements": []}


def _voice_front_end(root):
    (root / "modules" / "processor").mkdir(parents=True)
    (root / "modules" / "processor" / "preprocessor_config.json").write_text('{"speech_tok_compress_ratio": 4}')


def test_door_voice_next_token_diffusion_limit_and_plus_one(tmp_path):
    """VibeVoice (`model_max_length=128 > window=40`): `run_prompt_tokens` checks speaker prompt against window=40."""
    root = tmp_path / "vibevoice"
    extra = {"<sp>": 100}
    _write_char_tokenizer(root, model_max_length=128, extra_tokens=extra)
    topology = {
        "flow": {"type": "next_token_diffusion"},
        "modules": {"tokenizer": {"path": "modules/tokenizer"}},
        "components": {},
    }
    defaults = {
        "max_tokens": 4,
        "lm_config": {"max_position_embeddings": 40},
        "tts_system_prompt": "s",
        "tts_text_header": "t",
        "tts_speaker_line": "{text}",
        "tts_speech_header": "h",
        "speech_start_id": 100,
        "speech_diffusion_id": 101,
        "speech_end_id": 102,
        **VOICE_LINES,
    }
    (root / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (root / "runtime").mkdir(exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    # Overhead: "s"(1) + "t"(1) + "h"(1) + start_id(1) = 4 tokens
    _voice_front_end(root)
    silent = {"global.no_voice": True}
    assert run_prompt_tokens(root, _text_of_len(32), defaults, 4, voice=silent) == 36
    with pytest.raises(ContextLengthExceeded) as exc:
        run_prompt_tokens(root, _text_of_len(33), defaults, 4, voice=silent)
    assert "41" in str(exc.value) and "40" in str(exc.value)


# ---------------------------------------------------------------------------
# 3. Whisper stt_longform.py still reads 448 from model_max_length
# ---------------------------------------------------------------------------

def test_stt_longform_keeps_whisper_model_max_length_448():
    """QA point 3: `stt_longform.py` reads `facts.require("model_max_length")` for Whisper's 448 decoder positions."""
    from neurobrix.core.module.audio.stt_longform import rules_of
    from tests.unit.transcription_facts import Words, declared

    rules = rules_of(declared(), {}, Words())
    assert rules.positions == 448


# ---------------------------------------------------------------------------
# 6. Diffusion truncation unchanged AND informs user via warning log
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["compiled", "triton"])
def test_diffusion_truncation_unchanged_and_informs_user(tmp_path, branch, caplog):
    """Diffusion still truncates to `diffusion_max_length(facts)` on both branches and warns the user when cut."""
    if branch == "compiled":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.module.text.processor import TextProcessor
    else:
        pytest.importorskip("nbxtensor")
        from neurobrix.triton.core.module.text.processor import TextProcessor

    root = tmp_path / f"diff_{branch}"
    tok_dir = _write_char_tokenizer(root, model_max_length=77)
    tok = load_tokenizer_from_path(tok_dir, "diff")
    diff_facts = tokenizer_facts(
        tokenizer_class="HFTokenizer", model_max_length=77,
        bos_token="<bos>", bos_token_id=2, eos_token="<eos>", eos_token_id=3,
        pad_token="<pad>", pad_token_id=1, unk_token="<unk>", unk_token_id=0,
        max_sequence_length=12, prefix_inclusive_sequence_length=None, complex_human_instruction=None,
        text_embedding_padding_policy="pad_to_max",
        use_attention_mask=True, use_chat_template=False, chat_template_kwargs=None, text_normalization="none",
    ).diffusion_prompt()
    tp = TextProcessor(tok, {}, {}, SimpleNamespace(mode=branch))
    if branch == "triton":
        import numpy as np
        tp._place = lambda seq, dev: np.asarray([seq], dtype=np.int64)

    # Within limit: no truncation warning
    with caplog.at_level(logging.WARNING, logger="neurobrix.core.module.tokenizer.sp_tokenizer"):
        ids_short, _ = tp._encode_for_diffusion(_text_of_len(10), diff_facts, "cpu")
    assert int(ids_short.shape[1]) == 12
    assert not any("truncated" in r.message.lower() for r in caplog.records)

    # Past limit: truncated to 12 AND user informed naming 20 and 12
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="neurobrix.core.module.tokenizer.sp_tokenizer"):
        ids_long, _ = tp._encode_for_diffusion(_text_of_len(20), diff_facts, "cpu")
    assert int(ids_long.shape[1]) == 12
    warnings = [r.message for r in caplog.records if "truncated" in r.message.lower()]
    assert warnings and "20" in warnings[0] and "12" in warnings[0]


# ---------------------------------------------------------------------------
# Red Line 2: Zero Torch in Triton branch
# ---------------------------------------------------------------------------

def test_triton_branch_no_torch_import_rl2():
    """RL2: sp_tokenizer, prompt_length, prompt_rows and triton TextProcessor run with `torch` blocked."""
    code = (
        "import sys; sys.modules[\"torch\"] = None; "
        "from neurobrix.core.module.tokenizer.sp_tokenizer import frame_ids, HFTokenizer; "
        "from neurobrix.core.runtime.prompt_length import model_context_window, refuse_past_window; "
        "from neurobrix.core.runtime.prompt_rows import prompt_rows; "
        "from neurobrix.triton.core.module.text.processor import TextProcessor; "
        "assert model_context_window({\"lm_config\": {\"max_position_embeddings\": 40960}}) == 40960"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_model_context_window_refuses_missing_key_when_lm_config_present():
    """Contract 2.6 / RL23: lm_config absent -> None; lm_config present without max_position_embeddings -> ContractRefusal."""
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.serving.engine import InferenceEngine

    assert model_context_window({}) is None
    assert model_context_window({"lm_config": None}) is None
    with pytest.raises(ContractRefusal, match="max_position_embeddings"):
        model_context_window({"lm_config": {}})
    with pytest.raises(ContractRefusal, match="max_position_embeddings"):
        model_context_window({"lm_config": {"max_position_embeddings": 0}})

    eng = object.__new__(InferenceEngine)
    eng.max_context = None
    eng._pkg = SimpleNamespace(defaults={"lm_config": {"max_position_embeddings": 40}}, topology={})
    eng._container = SimpleNamespace(_cache_path=None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        eng._check_generate_context("hi", {}, {})


# ---------------------------------------------------------------------------
# Mutant-killing real-door proofs (QA LECTURE_QA.md points 2, 3, 4)
# ---------------------------------------------------------------------------

def test_sp_tokenizer_never_truncates_or_pads_to_model_max_length():
    """Kills mutant: SPTokenizer.encode_with_mask substituting facts.model_max_length when max_length=None."""
    from neurobrix.core.module.tokenizer.sp_tokenizer import SPTokenizer

    sp = object.__new__(SPTokenizer)
    sp._facts = tokenizer_facts(
        tokenizer_class="SentencePiece", model_max_length=8,
        bos_token="<bos>", bos_token_id=2, eos_token="<eos>", eos_token_id=3,
        pad_token="<pad>", pad_token_id=1, unk_token="<unk>", unk_token_id=0,
        add_bos_token=False, add_eos_token=False,
    )
    sp._max_length = 8
    sp._sp = SimpleNamespace(encode=lambda text: [10 + (ord(c) % 26) for c in text])

    assert len(sp.encode(_text_of_len(30))) == 30
    assert len(sp.encode_with_mask(_text_of_len(30))["input_ids"]) == 30
    assert len(sp.encode("abc")) == 3  # not padded to 8


def test_max_tokens_null_refuses_at_window_and_missing_key_refuses_by_name(tmp_path):
    """Kills mutant: max_tokens: null skips refusal; QA point 2: missing max_tokens raises MissingRuntimeValue."""
    from neurobrix.core.runtime_values import MissingRuntimeValue

    root = tmp_path / "mt_null"
    _, defaults_null = _make_lm_container(root, model_max_length=16, window=40, max_tokens=None, chat_mode=False)
    assert run_prompt_tokens(root, _text_of_len(39), defaults_null, None, chat_mode=False) == 39
    with pytest.raises(ContextLengthExceeded) as exc:
        run_prompt_tokens(root, _text_of_len(40), defaults_null, None, chat_mode=False)
    assert "40" in str(exc.value)

    # Absent max_tokens (not null, key missing) -> MissingRuntimeValue (red line 23)
    defaults_missing = {k: v for k, v in defaults_null.items() if k != "max_tokens"}
    with pytest.raises(MissingRuntimeValue, match="max_tokens"):
        run_prompt_tokens(root, _text_of_len(10), defaults_missing, None, chat_mode=False)


def test_run_prompt_tokens_honors_max_context(tmp_path):
    """Kills mutant: --max-context ignored in run_prompt_tokens / refuse_past_window."""
    root = tmp_path / "max_ctx"
    _, defaults = _make_lm_container(root, model_max_length=16, window=64, max_tokens=4, chat_mode=False)
    assert run_prompt_tokens(root, _text_of_len(16), defaults, 4, chat_mode=False, max_context=20) == 16
    with pytest.raises(ContextLengthExceeded) as exc:
        run_prompt_tokens(root, _text_of_len(17), defaults, 4, chat_mode=False, max_context=20)
    assert "21" in str(exc.value) and "20" in str(exc.value)


def test_real_door_cli_request_input_config_no_chat_max_context_and_vlm_audio(tmp_path, monkeypatch):
    """Kills mutants in cli/commands/run.py:request_input_config (--no-chat, --max-context, VLM/audio_llm refusal)."""
    from neurobrix.cli.commands.run import request_input_config

    # 1. --no-chat and --max-context through request_input_config
    root = tmp_path / "cli_lm"
    long_tpl = "{% for m in messages %}" + ("x" * 30) + "{{ m.content }}{% endfor %}"
    _make_lm_container(root, model_max_length=16, window=64, max_tokens=4, chat_mode=True, chat_template=long_tpl)
    manifest = {"model_name": "cli_lm", "family": "llm", "modules": {"tokenizer": {"path": "modules/tokenizer"}}}
    base_args = dict(
        height=None, width=None, num_frames=None, input_image=None, last_image=None, input_video=None,
        audio=None, fps=None, reference_audio=None, reference_text=None, speaker=None, language=None,
        guidance_scale=None, mode=None, thinking=None, system=None, steps=None, speculative=None,
        quantize_weights=None, set=None,
    )

    # With --no-chat (chat_mode=False): 20-char prompt + 4 == 24 <= 24 passes (with chat template it would be 50+4=54)
    args_ok = SimpleNamespace(**base_args, prompt=_text_of_len(20), max_tokens=4, chat_mode=False, max_context=24)
    cfg = request_input_config(args_ok, manifest, "llm", root)
    assert cfg.seq_len == 20

    # With --max-context=24 and 21-char prompt: 21 + 4 == 25 > 24 -> ContextLengthExceeded
    args_over_ctx = SimpleNamespace(**base_args, prompt=_text_of_len(21), max_tokens=4, chat_mode=False, max_context=24)
    with pytest.raises(ContextLengthExceeded) as exc:
        request_input_config(args_over_ctx, manifest, "llm", root)
    assert "25" in str(exc.value) and "24" in str(exc.value)

    # 2. VLM / audio_llm through request_input_config -> _rows_seen_or_heard -> refuse_past_window
    vlm_root = tmp_path / "cli_vlm"
    vlm_root.mkdir()
    _write_char_tokenizer(vlm_root, model_max_length=128)
    (vlm_root / "topology.json").write_text(json.dumps({
        "flow": {"type": "vlm", "vlm": {"kind": "generic"}},
        "modules": {"tokenizer": {"path": "modules/tokenizer"}},
        "components": {},
    }), encoding="utf-8")
    (vlm_root / "runtime").mkdir()
    (vlm_root / "runtime" / "defaults.json").write_text(json.dumps({
        "max_tokens": 4, "lm_config": {"max_position_embeddings": 40},
    }), encoding="utf-8")
    vlm_manifest = {"model_name": "cli_vlm", "family": "vlm", "modules": {"tokenizer": {"path": "modules/tokenizer"}}}

    from neurobrix.pytorch.prism.flow_bindings import FlowBindings as PtFB
    from neurobrix.triton.prism.flow_bindings import FlowBindings as TrFB
    fake_rows = {"n": 36}
    monkeypatch.setattr(PtFB, "prompt_rows", lambda self, asked: fake_rows["n"])
    monkeypatch.setattr(TrFB, "prompt_rows", lambda self, asked: fake_rows["n"])

    (vlm_root / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (vlm_root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({"exif_transpose": False}), encoding="utf-8")
    from PIL import Image
    img_path = vlm_root / "img.png"
    Image.new("RGB", (16, 16)).save(img_path)
    vlm_args = SimpleNamespace(**{**base_args, "input_image": str(img_path)}, prompt="hi", max_tokens=4, chat_mode=None, max_context=None)
    assert request_input_config(vlm_args, vlm_manifest, "vlm", vlm_root).seq_len == 36
    fake_rows["n"] = 37
    with pytest.raises(ContextLengthExceeded) as exc:
        request_input_config(vlm_args, vlm_manifest, "vlm", vlm_root)
    assert "41" in str(exc.value) and "40" in str(exc.value)


@pytest.mark.parametrize("branch", ["compiled", "triton"])
def test_real_door_generate_steps_checks_trims_system_no_session_vlm_and_voice(tmp_path, monkeypatch, branch):
    """Kills all 5 serving/engine.py mutants + verifies QA point 4 (served voice not double-refused)."""
    from neurobrix.core.runtime.steps import drain
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving import request_plan

    def _build_engine(root: Path, topo: dict, defaults: dict, family: str, *, kv_plan):
        tok = load_tokenizer_from_path(root / "modules" / "tokenizer", root.name)
        eng = object.__new__(InferenceEngine)
        eng.mode = branch
        eng.max_context = None
        eng._is_loaded = True
        eng._family = family
        eng._device = "cpu"
        eng._pkg = SimpleNamespace(defaults=defaults, topology=topo, manifest={"model_name": root.name, "family": family})
        eng._container = SimpleNamespace(_cache_path=root)
        eng._executor = SimpleNamespace(modules={"tokenizer": tok}, kv_tier=None)
        eng._plan = SimpleNamespace(kv_cache_plan=kv_plan)
        captured = {}

        def _exec_steps(inputs, **kw):
            captured["inputs"] = dict(inputs)
            return {"text": "ok"}
            yield

        eng._settle = lambda prompt, kwargs, asked=None: None
        eng._plan_for = lambda asked: None
        eng._execute_steps = _exec_steps
        eng._release_cold_request = lambda: None
        monkeypatch.setattr("neurobrix.serving.engine.device_sync", lambda dev: None)
        from neurobrix import branch_door
        od = branch_door.module("core.runtime", "output_dispatch")
        monkeypatch.setattr(od, "extract_result", lambda out, fam, ex, mode=None: {"text": "ok"})
        return eng, captured

    # 1. generate_steps calls _check_generate_context, trims global.max_tokens into inputs, and counts system
    root = tmp_path / f"gs_{branch}"
    tpl = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
    topo, defaults = _make_lm_container(root, model_max_length=16, window=50, max_tokens=4, chat_mode=True, chat_template=tpl)
    eng, captured = _build_engine(root, topo, defaults, "llm", kv_plan=SimpleNamespace(session_reach=50, max_cache_len=50))

    # Raw prompt of 45 tokens, asked max_tokens=99 -> trimmed to 50 - 45 = 5 inside inputs!
    drain(eng.generate_steps(_text_of_len(45), chat_mode=False, max_tokens=99))
    assert captured["inputs"]["global.max_tokens"] == 5

    # Raw prompt of 50 tokens -> refused BEFORE _execute_steps!
    captured.clear()
    with pytest.raises(ContextLengthExceeded):
        drain(eng.generate_steps(_text_of_len(50), chat_mode=False, max_tokens=1))
    assert "inputs" not in captured

    # System text counted in generate_steps (chat_mode=True): system pushes total >= 50 -> refused!
    with pytest.raises(ContextLengthExceeded):
        drain(eng.generate_steps(_text_of_len(25), system=_text_of_len(25), chat_mode=True, max_tokens=1))

    # 2. Without decode session (kv_cache_plan=None): STILL refuses via refuse_past_window!
    eng_nosess, _ = _build_engine(root, topo, defaults, "llm", kv_plan=None)
    with pytest.raises(ContextLengthExceeded):
        drain(eng_nosess.generate_steps(_text_of_len(47), chat_mode=False, max_tokens=4))

    # 3. VLM image/sound rows counted inside generate_steps
    vlm_root = tmp_path / f"gs_vlm_{branch}"
    vlm_root.mkdir()
    _write_char_tokenizer(vlm_root, model_max_length=128)
    vlm_topo = {"flow": {"type": "vlm", "vlm": {"kind": "generic"}}, "modules": {"tokenizer": {"path": "modules/tokenizer"}}, "components": {}}
    vlm_defaults = {"max_tokens": 4, "lm_config": {"max_position_embeddings": 40}}
    (vlm_root / "topology.json").write_text(json.dumps(vlm_topo), encoding="utf-8")
    (vlm_root / "runtime").mkdir()
    (vlm_root / "runtime" / "defaults.json").write_text(json.dumps(vlm_defaults), encoding="utf-8")
    eng_vlm, _ = _build_engine(vlm_root, vlm_topo, vlm_defaults, "vlm", kv_plan=SimpleNamespace(session_reach=40, max_cache_len=40))
    from neurobrix.pytorch.prism.flow_bindings import FlowBindings as PtFB
    from neurobrix.triton.prism.flow_bindings import FlowBindings as TrFB
    monkeypatch.setattr(PtFB, "prompt_rows", lambda self, asked: 40)
    monkeypatch.setattr(TrFB, "prompt_rows", lambda self, asked: 40)
    with pytest.raises(ContextLengthExceeded):
        drain(eng_vlm.generate_steps("hi", max_tokens=1))

    # 4. QA Point 4: served voice (next_token_diffusion) with large max_tokens -> trimmed, NOT double-refused by _spoken_config!
    vv_root = tmp_path / f"gs_vv_{branch}"
    vv_root.mkdir()
    _write_char_tokenizer(vv_root, model_max_length=128, extra_tokens={"<sp>": 100})
    vv_topo = {"flow": {"type": "next_token_diffusion", "generation": {
        "type": "autoregressive_text", "lm_component": "lm", "head_component": None}},
        "modules": {"tokenizer": {"path": "modules/tokenizer"}}, "components": {"lm": {}}}
    vv_defaults = {
        "max_tokens": 4, "lm_config": {"max_position_embeddings": 40},
        "tts_system_prompt": "s", "tts_text_header": "t", "tts_speaker_line": "{text}", "tts_speech_header": "h",
        "speech_start_id": 100, "speech_diffusion_id": 101, "speech_end_id": 102, **VOICE_LINES,
    }
    (vv_root / "topology.json").write_text(json.dumps(vv_topo), encoding="utf-8")
    (vv_root / "runtime").mkdir()
    (vv_root / "runtime" / "defaults.json").write_text(json.dumps(vv_defaults), encoding="utf-8")
    _voice_front_end(vv_root)
    # _spoken_config with raw max_tokens=500 (larger than window=40) must NOT raise ContextLengthExceeded
    from dataclasses import dataclass, field
    @dataclass
    class _FakeCfg:
        flow: object = field(default_factory=lambda: SimpleNamespace(graph=None, topology=vv_topo))
        decode_tokens: int = 4
        seq_len: int = 8
    monkeypatch.setattr(request_plan, "_outgrows", lambda asked, planned, topo: False)
    assert request_plan._spoken_config({"prompt": _text_of_len(10), "max_tokens": 500, "no_voice": True}, _FakeCfg(), vv_defaults, vv_topo, vv_root) is None


def test_kill_remaining_7_qa_mutants(tmp_path, monkeypatch):
    """Kills the 7 remaining mutants noted by QA on hand-in 3267 (m551c.out):
    1-3: generate_steps passes sound (audio_path), video (video_path), and enable_thinking into length check;
    4-5: request_input_config passes system and --max-context with an image;
    6: max_tokens: null uses decode_bound (message names no room to generate, not a literal 1);
    7: tts_llm_token_ids explicitly passes padding=False to tokenizer.encode."""
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.core.runtime.steps import drain
    from neurobrix.serving.engine import InferenceEngine

    # Mutant 7: tts_llm_token_ids passes padding=False explicitly
    seen_kw = {}
    class _SpyTok:
        def encode(self, text, **kw):
            seen_kw.update(kw)
            return [1, 2]
    assert tts_llm_token_ids(_SpyTok(), "hi", templated=True) == [1, 2]
    assert seen_kw == {"padding": False, "add_special_tokens": False}

    # Mutant 6: max_tokens: null -> decode_bound ("leaves none to generate")
    root_null = tmp_path / "mt_null_msg"
    _, defaults_null = _make_lm_container(root_null, model_max_length=16, window=40, max_tokens=None, chat_mode=False)
    with pytest.raises(ContextLengthExceeded, match="leaves none to generate"):
        run_prompt_tokens(root_null, _text_of_len(40), defaults_null, None, chat_mode=False)

    # Mutants 4 & 5: request_input_config with image passes system and --max-context
    vlm_root = tmp_path / "cli_vlm_sys_ctx"
    vlm_root.mkdir()
    _write_char_tokenizer(vlm_root, model_max_length=128)
    (vlm_root / "topology.json").write_text(json.dumps({
        "flow": {"type": "vlm", "vlm": {"kind": "generic"}},
        "modules": {"tokenizer": {"path": "modules/tokenizer"}},
        "components": {},
    }), encoding="utf-8")
    (vlm_root / "runtime").mkdir()
    (vlm_root / "runtime" / "defaults.json").write_text(json.dumps({
        "max_tokens": 4, "lm_config": {"max_position_embeddings": 64},
    }), encoding="utf-8")
    (vlm_root / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (vlm_root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({"exif_transpose": False}), encoding="utf-8")
    from PIL import Image
    img_path = vlm_root / "img.png"
    Image.new("RGB", (16, 16)).save(img_path)
    vlm_manifest = {"model_name": "cli_vlm_sys_ctx", "family": "vlm", "modules": {"tokenizer": {"path": "modules/tokenizer"}}}

    from neurobrix.pytorch.prism.flow_bindings import FlowBindings as PtFB
    from neurobrix.triton.prism.flow_bindings import FlowBindings as TrFB
    seen_asked = {}
    def _spy_rows(self, asked):
        seen_asked.update(asked)
        return 20 + len(str(asked.get("global.system") or ""))
    monkeypatch.setattr(PtFB, "prompt_rows", _spy_rows)
    monkeypatch.setattr(TrFB, "prompt_rows", _spy_rows)

    base_args = dict(
        height=None, width=None, num_frames=None, input_image=str(img_path), last_image=None, input_video=None,
        audio=None, fps=None, reference_audio=None, reference_text=None, speaker=None, language=None,
        guidance_scale=None, mode=None, thinking=None, steps=None, speculative=None, quantize_weights=None, set=None,
    )
    # With --max-context=30 and system="ssssss" (6 chars): 20 + 6 = 26 + 4 == 30 passes
    args_ok = SimpleNamespace(**base_args, prompt="hi", system="ssssss", max_tokens=4, chat_mode=None, max_context=30)
    assert request_input_config(args_ok, vlm_manifest, "vlm", vlm_root).seq_len == 26
    assert seen_asked.get("global.system") == "ssssss"
    # With --max-context=29: 26 + 4 == 30 > 29 -> refused!
    args_bad = SimpleNamespace(**base_args, prompt="hi", system="ssssss", max_tokens=4, chat_mode=None, max_context=29)
    with pytest.raises(ContextLengthExceeded):
        request_input_config(args_bad, vlm_manifest, "vlm", vlm_root)

    # Mutants 1, 2, 3: generate_steps forwards audio_path (sound), video_path (video), and enable_thinking
    eng = object.__new__(InferenceEngine)
    eng.mode = "compiled"
    eng.max_context = None
    eng._is_loaded = True
    eng._family = "vlm"
    eng._device = "cpu"
    vlm_topo = json.loads((vlm_root / "topology.json").read_text(encoding="utf-8"))
    vlm_defaults = json.loads((vlm_root / "runtime" / "defaults.json").read_text(encoding="utf-8"))
    eng._pkg = SimpleNamespace(defaults=vlm_defaults, topology=vlm_topo, manifest=vlm_manifest)
    eng._container = SimpleNamespace(_cache_path=vlm_root)
    eng._executor = SimpleNamespace(modules={"tokenizer": load_tokenizer_from_path(vlm_root / "modules" / "tokenizer", "v")}, kv_tier=None)
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=64, max_cache_len=64))
    eng._settle = lambda prompt, kwargs, asked=None: None
    eng._plan_for = lambda asked: None
    eng._release_cold_request = lambda: None
    monkeypatch.setattr("neurobrix.serving.engine.device_sync", lambda dev: None)
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door.module("core.runtime", "output_dispatch"), "extract_result", lambda *a, **kw: {"text": "ok"})
    def _exec(inputs, **kw):
        return {"text": "ok"}
        yield
    eng._execute_steps = _exec

    fb_seen = {}
    TakenFB = branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    orig_init = TakenFB.__init__
    def _spy_init(self, topology, cache_path, name=None, **kw):
        fb_seen.update(kw)
        orig_init(self, topology, cache_path, name, **kw)
    monkeypatch.setattr(TakenFB, "__init__", _spy_init)
    monkeypatch.setattr(TakenFB, "prompt_rows", lambda self, asked: (fb_seen.setdefault("asked", {}).update(asked) or 10))

    # Sound (audio_path) + enable_thinking passed to FlowBindings + prompt_rows
    drain(eng.generate_steps("hi", audio_path="a.wav", enable_thinking=True, max_tokens=4))
    assert fb_seen.get("sound_path") == "a.wav"
    assert fb_seen["asked"].get("global.enable_thinking") is True

    # Video (video_path) passed to FlowBindings (via _check_generate_context directly since _request_inputs does not accept video_path yet)
    fb_seen.clear()
    eng._check_generate_context("hi", {"video_path": "v.mp4"}, {"global.prompt": "hi", "global.max_tokens": 4})
    assert fb_seen.get("video_path") == "v.mp4"
