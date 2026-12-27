"""Tests for card #4069 point 4 (both branches: pytorch & triton):
A text decoded from generated token IDs by the `vlm` flow (`postprocess_text_output(..., keep_tokens=True)`)
keeps its token IDs and `prompt_tokens` so served responses separate `reasoning_content`, parse `tool_calls`,
report `usage`, honor `stop` and `finish_reason="length"` at the bound (both non-streaming and streaming),
while true transcriptions (Whisper / encoder-decoder, RNNT, scoring JSON) carry no reply token IDs.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.output_dispatch import TEXT_FROM_TOKENS, extract_text, save_text, text_answer
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.openai_api import routes
from neurobrix.serving.openai_api.turn import TurnReader, marks_of_a_request


class _PieceTokenizer:
    def __init__(self, pieces: list[str], chat_template: str = "{{ messages }}", reply_markers=None):
        self._pieces = list(pieces)
        self.chat_template = chat_template
        from neurobrix.core.module.tokenizer.contract import TokenizerFacts
        self.facts = TokenizerFacts(tokenizer_class="TestTokenizer", model_max_length=4096, bos_token=None, bos_token_id=None, eos_token="</s>", eos_token_id=2, pad_token=None, pad_token_id=None, unk_token=None, unk_token_id=None, add_bos_token=False, add_eos_token=False, padding_side="right", truncation_side="right", legacy=None, do_lower_case=None, added_tokens_decoder={}, chat_template=chat_template, where="test tokenizer", config={"chat_template_kwargs": {}, "chat_template": chat_template, **({"reply_markers": reply_markers} if reply_markers else {})})

    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self._pieces[int(i)] if int(i) < len(self._pieces) else "<image>" for i in ids)

    def encode(self, text, padding=False, add_special_tokens=False):
        return [99] if text == "<image>" else [0]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        out = "".join(f"<{m['role']}>{m.get('content', '')}" for m in messages)
        if add_generation_prompt and "<|channel>thought\n" in self.chat_template:
            out += "<|channel>thought\n"
        return out


def _branch_postprocess(branch: str):
    if branch == "pytorch":
        pytest.importorskip("torch")
        mod = importlib.import_module("neurobrix.pytorch.core.flow.audio_utils")
        od = importlib.import_module("neurobrix.pytorch.core.runtime.output_dispatch")
        return mod.postprocess_text_output, od.extract_result
    mod = importlib.import_module("neurobrix.triton.core.flow.audio_utils")
    od = importlib.import_module("neurobrix.triton.core.runtime.output_dispatch")
    return mod.postprocess_text_output, od.extract_result


def _make_ctx(tokenizer, generated_ids, prompt_len: int = 12):
    resolved = {
        "global.generated_token_ids": list(generated_ids),
        "global.input_ids": np.zeros((1, prompt_len), dtype=np.int64),
    }
    return SimpleNamespace(
        variable_resolver=SimpleNamespace(resolved=resolved),
        modules={"tokenizer": tokenizer},
    )


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_postprocess_keep_tokens_vs_transcription_and_cli_file(branch, tmp_path):
    postprocess, extract_result = _branch_postprocess(branch)
    pieces = ["<think>", "step 1", "</think>", "<answer>", "42", "</answer>"]
    tok = _PieceTokenizer(pieces)
    ids = list(range(len(pieces)))

    # 1) VLM reply (keep_tokens=True): keeps token_ids, tokens, prompt_tokens; CLI save_text unchanged
    ctx_vlm = _make_ctx(tok, ids, prompt_len=19)
    ctx_vlm.variable_resolver.resolved[TEXT_FROM_TOKENS] = True
    postprocess(ctx_vlm)
    resolved = ctx_vlm.variable_resolver.resolved
    assert resolved[TEXT_FROM_TOKENS] is True
    assert resolved["output_tokens"] == ids
    assert resolved["global.transcription"] == "".join(pieces)

    ex = SimpleNamespace(modules={"tokenizer": tok}, pkg=SimpleNamespace(defaults={}), variable_resolver=None)
    ans = extract_result(resolved, "vlm", ex, mode="text")
    assert ans["token_ids"] == ids
    assert ans["tokens"] == len(ids)
    assert ans["prompt_tokens"] == 19
    assert ans["text"] == "".join(pieces)

    # CLI file writes the exact decoded transcription as before
    out_file = tmp_path / f"out_{branch}.txt"
    save_text(resolved, str(out_file), ex)
    assert out_file.read_text(encoding="utf-8") == "".join(pieces)

    # 2) RNNT / true transcription (keep_tokens=False default): NO token_ids, NO prompt_tokens
    ctx_rnnt = _make_ctx(tok, ids, prompt_len=19)
    postprocess(ctx_rnnt)
    res_rnnt = ctx_rnnt.variable_resolver.resolved
    assert TEXT_FROM_TOKENS not in res_rnnt
    ans_rnnt = text_answer(res_rnnt, ex)
    assert "token_ids" not in ans_rnnt
    assert "prompt_tokens" not in ans_rnnt
    assert ans_rnnt["text"] == "".join(pieces)

    # 3) Whisper / encoder-decoder transcription: unchanged, NO token_ids
    whisper_out = {
        "global.transcription": "Hello world.",
        "global.generated_token_ids": [1, 2],
        "global.segments": [{"start": 0.0, "end": 1.0, "text": "Hello world."}],
    }
    ans_whisper = extract_result(whisper_out, "stt", ex)
    assert ans_whisper["text"] == "Hello world."
    assert "token_ids" not in ans_whisper
    assert "prompt_tokens" not in ans_whisper
    assert ans_whisper["segments"] == whisper_out["global.segments"]

    # 4) Scoring JSON record (autoregressive.py): global.transcription without TEXT_FROM_TOKENS -> NO token_ids
    score_out = {"global.transcription": json.dumps({"logprob": -1.2}), "output_tokens": []}
    assert "token_ids" not in text_answer(score_out, ex)


def _run_served_vlm_reply(branch: str, family: str, pieces: list[str], ids: list[int], tmp_path: Path, *,
                          chat_template: str = "{{ messages }}", reply_markers=None,
                          max_tokens: int = 64, prompt_len: int = 25,
                          tools=None, stop=None, stream: bool = False):
    postprocess, extract_result = _branch_postprocess(branch)
    tok = _PieceTokenizer(pieces, chat_template=chat_template, reply_markers=reply_markers)
    ctx = _make_ctx(tok, ids, prompt_len=prompt_len)
    ctx.variable_resolver.resolved[TEXT_FROM_TOKENS] = True
    postprocess(ctx)
    outputs = ctx.variable_resolver.resolved

    defaults = {"max_tokens": max_tokens, "prompt_template": None, "lm_config": {"image_token_id": 99}}
    if reply_markers is not None:
        defaults["reply_markers"] = reply_markers
    (tmp_path / "runtime").mkdir(exist_ok=True)
    (tmp_path / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({"picture": {"placeholder": "<image>"}}), encoding="utf-8")
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    pkg = SimpleNamespace(
        manifest={"model_name": f"fake-{family}", "family": family},
        topology={"flow": {"type": "vlm", "vlm": {"image_variable": "global.image", "prompt_order": ["image", "text"]}}},
        defaults=defaults,
        cache_path=tmp_path,
    )
    ex = SimpleNamespace(modules={"tokenizer": tok}, pkg=pkg, variable_resolver=None)
    eng = object.__new__(InferenceEngine)
    eng._pkg = pkg
    eng._executor = ex
    eng._family = family

    result = extract_result(outputs, family, ex, mode="text")
    inputs = {"global.messages": [{"role": "user", "content": [{"type": "image", "path": "a.png"}, {"type": "text", "text": "hi"}]}],
              "global.max_tokens": max_tokens}
    if result.get("token_ids"):
        result.update(eng._reply_of(inputs, result["token_ids"]))

    from neurobrix.serving.tool_calls.parsers import select_parser
    parser = select_parser(chat_template, family) if tools else None
    marks, opens = marks_of_a_request(pkg, tok, inputs)
    reader = TurnReader(tok, parser, marks.reasoning if marks else None, opens,
                        answer=marks.answer if marks else None)

    if not stream:
        from neurobrix.serving.openai_api.stop_buffer import make_nonstream_stopper
        stopper, stop_deliver, _ = make_nonstream_stopper(stop or [], reader)
        if stop_deliver is not None:
            for step, tid in enumerate(result["token_ids"]):
                stop_deliver(step, step + 1, tid, step + 1 == len(result["token_ids"]))
        turn = routes._read_turn(reader, result, stop_deliver)
        op = SimpleNamespace(op_id="op1")
        return routes._finalize_nonstream_chat(op, result, turn, stopper, tools, 1700000000, f"fake-{family}"), result

    # Streaming path through routes._stream_chat
    sent_chunks = []

    class _SSE:
        started = True
        def send(self, obj):
            sent_chunks.append(obj)
        def guard(self, fn, *a):
            fn(*a)
        def done(self):
            pass

    class _Handler:
        op_id = "op_s1"
        def start_sse(self):
            return _SSE()

    def fake_run(door, handler, method, work, *, deliver=None, on_op=None, prefix_key=None):
        op = SimpleNamespace(op_id="op_s1")
        if on_op:
            on_op(op)
        if deliver is not None:
            for step, tid in enumerate(result["token_ids"]):
                deliver(step, step + 1, tid, step + 1 == len(result["token_ids"]))
        return op, result

    orig_run = routes._run
    routes._run = fake_run
    try:
        routes._stream_chat(None, _Handler(), "generate", f"fake-{family}", 1700000000,
                            reader, lambda **kw: result, tools, include_usage=True, stops=stop)
    finally:
        routes._run = orig_run
    return sent_chunks, result


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_vlm_served_reasoning_usage_bound_and_stop(branch, tmp_path):
    boxed = {"reasoning": ["<think>", "</think>"], "answer": ["<answer>", "</answer>"]}
    pieces = ["<think>", "Let me look.", "</think>", "<answer>", "A red apple STOP extra", "</answer>"]
    ids = list(range(len(pieces)))

    # 1) Non-streaming: reasoning_content separated, content clean, usage present
    resp, eng_res = _run_served_vlm_reply(branch, "vlm", pieces, ids, tmp_path, reply_markers=boxed, max_tokens=64, prompt_len=31)
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == "Let me look."
    assert msg["content"] == "A red apple STOP extra"
    assert resp["choices"][0]["finish_reason"] == "stop"
    assert resp["usage"] == {"prompt_tokens": 31, "completion_tokens": 6, "total_tokens": 37}
    # Engine _reply_of also populated content & reasoning_content for multi-turn callers
    assert eng_res["content"] == "A red apple STOP extra"
    assert eng_res["reasoning_content"] == "Let me look."

    # 2) Streaming: deltas separate reasoning_content and content, usage chunk populated
    chunks, _ = _run_served_vlm_reply(branch, "vlm", pieces, ids, tmp_path, reply_markers=boxed, max_tokens=64, prompt_len=31, stream=True)
    rc_stream = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
    ct_stream = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert rc_stream == "Let me look."
    assert ct_stream == "A red apple STOP extra"
    assert chunks[-1]["usage"] == {"prompt_tokens": 31, "completion_tokens": 6, "total_tokens": 37}

    # 3) Bound hit mid-reasoning -> finish_reason == "length"
    mid_pieces = ["<think>", "Still thinking", " more"]
    resp_len, _ = _run_served_vlm_reply(branch, "vlm", mid_pieces, [0, 1, 2], tmp_path, reply_markers=boxed, max_tokens=3, prompt_len=20)
    assert resp_len["choices"][0]["finish_reason"] == "length"
    assert resp_len["choices"][0]["message"]["reasoning_content"] == "Still thinking more"
    assert resp_len["usage"]["completion_tokens"] == 3

    # 4) Stop string truncates content
    resp_stop, _ = _run_served_vlm_reply(branch, "vlm", pieces, ids, tmp_path, reply_markers=boxed, max_tokens=64, stop=["STOP"])
    assert resp_stop["choices"][0]["message"]["content"] == "A red apple "
    assert resp_stop["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_multimodal_served_tool_call_with_image_and_reasoning(branch, tmp_path):
    """Gemma-4 / multimodal class: reasoning + braces tool call (`<|tool_call>call:fn{...}<tool_call|>`) with image, both branches."""
    tpl = "{% for t in tools %}{{ t }}{% endfor %}{% for m in messages %}{{ m.content }}{% endfor %}{{ '<|channel>thought\n<channel|>' }}<|tool_call>call:fn{}<tool_call|>"
    pieces = [
        "Thinking Process...",
        "<channel|>",
        "<|tool_call>call:get_landmark_weather{city:<|\"|>San Francisco<|\"|>}<tool_call|>",
    ]
    tools = [{"type": "function", "function": {"name": "get_landmark_weather",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]

    rm = {"reasoning": ["<|channel>thought\n", "<channel|>"], "answer": None}
    # Non-streaming
    resp, _ = _run_served_vlm_reply(branch, "multimodal", pieces, [0, 1, 2], tmp_path,
                                    chat_template=tpl, reply_markers=rm, max_tokens=64, prompt_len=45, tools=tools)
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == "Thinking Process..."
    assert msg["content"] is None
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["function"]["name"] == "get_landmark_weather"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"city": "San Francisco"}
    assert resp["choices"][0]["finish_reason"] == "tool_calls"
    assert resp["usage"] == {"prompt_tokens": 45, "completion_tokens": 3, "total_tokens": 48}

    # Streaming
    chunks, _ = _run_served_vlm_reply(branch, "multimodal", pieces, [0, 1, 2], tmp_path,
                                      chat_template=tpl, reply_markers=rm, max_tokens=64, prompt_len=45, tools=tools, stream=True)
    rc_stream = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
    tc_deltas = [tc for c in chunks if c["choices"] for tc in (c["choices"][0]["delta"].get("tool_calls") or [])]
    assert rc_stream == "Thinking Process..."
    assert tc_deltas and tc_deltas[0]["function"]["name"] == "get_landmark_weather"
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"] == {"prompt_tokens": 45, "completion_tokens": 3, "total_tokens": 48}
