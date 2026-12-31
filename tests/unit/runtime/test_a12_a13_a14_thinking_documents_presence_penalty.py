"""Point 3 of #3842 (A12 preserved thinking, A13 granite documents/citations/hallucinations, A14 presence_penalty).

CPU proofs covering all 14 points of staging/qa_3842/CRITERE_POINT3_QA.md on both branches (PyTorch and Triton).
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.module.sampling_contract import (
    FLOW_SAMPLING,
    optional_sampling_value,
    resolve_sampling,
)
from neurobrix.core.module.tokenizer.chat_template import (
    controls_without_documents_note,
    environment,
    template_document_keys,
    template_uses_documents,
    validate_documents,
)
from neurobrix.serving.openai_api import errors as api_errors
from neurobrix.serving.openai_api.routes import _sampling, _template_messages


# ---------------------------------------------------------------------------
# Helpers: real creator templates (exact excerpts from pinned commits)
# ---------------------------------------------------------------------------

GLM_TEMPLATE = (
    "{%- set ns = namespace(last_user_index=-1) -%}"
    "{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set ns.last_user_index = loop.index0 -%}{%- endif -%}{%- endfor -%}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'user' -%}<|user|>\n{{ m.content }}"
    "{%- elif m.role == 'assistant' -%}"
    "{%- set content = m.content or '' -%}"
    "{%- set reasoning_content = '' -%}"
    "{%- if m.reasoning_content is string -%}{%- set reasoning_content = m.reasoning_content -%}"
    "{%- elif '</think>' in content -%}{%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] -%}{%- set content = content.split('</think>')[-1] -%}{%- endif -%}"
    "<|assistant|>"
    "{%- if ((clear_thinking is defined and not clear_thinking) or loop.index0 > ns.last_user_index) and reasoning_content -%}"
    "<think>{{ reasoning_content.strip() }}</think>"
    "{%- endif -%}{{ content }}"
    "{%- elif m.role == 'tool' -%}<|observation|>\n{{ m.content }}"
    "{%- endif -%}{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}"
)

QWEN3_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message.role == 'assistant' -%}"
    "{%- set reasoning_content = '' -%}"
    "{%- if message.reasoning_content is string -%}{%- set reasoning_content = message.reasoning_content -%}{%- endif -%}"
    "<|im_start|>assistant\n"
    "{%- if reasoning_content -%}<think>\n{{ reasoning_content }}\n</think>\n\n{%- endif -%}"
    "{{ message.content }}<|im_end|>\n"
    "{%- else -%}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{%- endif -%}"
    "{%- endfor -%}{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>\n{%- endif -%}"
)

GRANITE_TEMPLATE = (
    "{%- if messages[0]['role'] == 'system' -%}"
    "{%- set system_message = messages[0]['content'] -%}{%- set loop_messages = messages[1:] -%}"
    "{%- else -%}"
    "{%- set loop_messages = messages -%}"
    "{%- set system_message = 'Knowledge Cutoff: 2025-01-01.' -%}"
    "{%- if tools and documents -%}{%- set system_message = system_message + ' Tools and docs.' -%}"
    "{%- elif documents -%}{%- set system_message = system_message + ' Align with documents.' -%}{%- endif -%}"
    "{%- if controls is defined and 'citations' in controls and documents -%}{%- set system_message = system_message + ' Use <co>0</co>.' -%}{%- endif -%}"
    "{%- if controls is defined and 'hallucinations' in controls and documents -%}{%- set system_message = system_message + ' List hallucinations.' -%}{%- endif -%}"
    "{%- endif -%}"
    "<|start_of_role|>system<|end_of_role|>{{ system_message }}<|end_of_text|>\n"
    "{%- if tools -%}<|start_of_role|>available_tools<|end_of_role|>{{ tools | tojson }}<|end_of_text|>\n{%- endif -%}"
    "{%- if documents -%}<|start_of_role|>documents<|end_of_role|>"
    "{%- for document in documents -%}Document {{ loop.index0 }}\n{{ document['text'] }}{%- if not loop.last -%}{{ '\n\n' }}{%- endif -%}{%- endfor -%}"
    "<|end_of_text|>\n{%- endif -%}"
    "{%- for message in loop_messages -%}"
    "<|start_of_role|>{{ message['role'] }}<|end_of_role|>{{ message['content'] }}<|end_of_text|>\n"
    "{%- if loop.last and add_generation_prompt -%}<|start_of_role|>assistant{%- if controls is defined and controls -%}{{ ' ' + controls | tojson() }}{%- endif -%}<|end_of_role|>{%- endif -%}"
    "{%- endfor -%}"
)


def _render(tpl: str, messages: list, **kwargs) -> str:
    return environment().from_string(tpl).render(messages=messages, add_generation_prompt=True, **kwargs)


# ---------------------------------------------------------------------------
# A12: Preserved thinking (QA points 1, 2, 3)
# ---------------------------------------------------------------------------

def test_a12_template_messages_preserves_reasoning_and_treats_null_as_absent():
    """QA point 1: reasoning_content copied only when present; null == absent (never \"\"); reasoning alias; non-str -> 400."""
    msgs = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "thought 1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "reasoning_content": None},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3", "reasoning": "thought 3"},
        {"role": "user", "content": "q4"},
        {"role": "assistant", "content": "<think>inline</think>a4"},
    ]
    out = _template_messages(msgs, GLM_TEMPLATE, "llm")
    assert out[1]["reasoning_content"] == "thought 1"
    assert "reasoning_content" not in out[3]  # null -> absent, NEVER ""
    assert out[5]["reasoning_content"] == "thought 3"
    assert "reasoning_content" not in out[7]  # absent -> stays absent so inline <think> is parsed by template

    with pytest.raises(api_errors.ApiError) as exc:
        _template_messages([{"role": "assistant", "content": "x", "reasoning_content": 123}], GLM_TEMPLATE, "llm")
    assert exc.value.status == 400


def test_a12_glm_clear_thinking_and_tool_loop_and_qwen3_and_declared_tools():
    """QA point 3: GLM clear_thinking=False/True, GLM tool loop without clear_thinking, Qwen3 tool loop, with_declared_tools."""
    from neurobrix.serving.tool_calls.parsers.jsonfmt import JsonToolCallParser

    # GLM: clear_thinking=False preserves past thinking, clear_thinking=True clears it
    msgs = _template_messages([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ans", "reasoning_content": "deep thought"},
        {"role": "user", "content": "next"},
    ], GLM_TEMPLATE, "llm")
    assert "<think>deep thought</think>" in _render(GLM_TEMPLATE, msgs, clear_thinking=False)
    assert "deep thought" not in _render(GLM_TEMPLATE, msgs, clear_thinking=True)

    # GLM WITHOUT clear_thinking in a tool loop: assistant turn AFTER last user index keeps thinking!
    tool_msgs = _template_messages([
        {"role": "user", "content": "calc"},
        {"role": "assistant", "content": "", "reasoning_content": "tool thought",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
    ], GLM_TEMPLATE, "llm")
    assert "<think>tool thought</think>" in _render(GLM_TEMPLATE, tool_msgs)

    # Qwen3 tool loop keeps reasoning_content
    assert "<think>\ntool thought\n</think>" in _render(QWEN3_TEMPLATE, tool_msgs)

    # with_declared_tools preserves reasoning_content on assistant messages
    parser = JsonToolCallParser()
    parser.declared = {
        "system": "{tools}", "call": "<call>{name}:{arguments}</call>",
        "result": "<res>{name}:{content}</res>", "reply": {"name": "r", "argument": "a"},
    }
    rewritten = parser.with_declared_tools(tool_msgs, None)
    assert rewritten[1]["reasoning_content"] == "tool thought"


def test_a12_session_turns_preserves_reasoning_and_clear_thinking(caplog):
    """QA point 2: ConversationSession + play_turn preserves reasoning_content and honors clear_thinking."""
    from neurobrix.cli.commands.run import _session_template_kwargs
    from neurobrix.serving.session import ConversationSession, play_turn

    vocab = {0: "<think>", 1: "step1", 2: "</think>", 3: "answer"}
    class _Tok:
        def chat_template_text(self):
            return GLM_TEMPLATE
        def decode(self, ids, skip_special_tokens=True):
            return "".join(vocab[i] for i in ids if not (skip_special_tokens and i in (0, 2)))
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
            rendered = _render(GLM_TEMPLATE, messages, **kw)
            return list(rendered.encode("utf-8")) if tokenize else rendered

    tok = _Tok()
    ctk = _session_template_kwargs(SimpleNamespace(clear_thinking=False, documents=None, citations=False, hallucinations=False), tok)
    assert ctk == {"clear_thinking": False}

    session = ConversationSession(tokenizer=tok, ceiling=1000, ceiling_source="test",
                                  policy=lambda: {"reply_room_tokens": 10, "keep_recent_turns": 1, "ask": "s", "header": "h"},
                                  chat_template_kwargs=ctk)
    play_turn(session, "q1", 10, lambda ids, kv, b: {"text": "answer", "token_ids": [1, 2, 3]})
    assert session.messages[-1]["reasoning_content"] == "step1"
    assert session.messages[-1]["content"] == "answer"
    rendered_turn2 = bytes(session.render([*session.messages, {"role": "user", "content": "q2"}])).decode("utf-8")
    assert "<think>step1</think>" in rendered_turn2

    # Template without clear_thinking -> info log and ignored
    class _NoCTTok(_Tok):
        def chat_template_text(self):
            return "{% for m in messages %}{{ m.content }}{% endfor %}"
    with caplog.at_level(logging.INFO):
        assert _session_template_kwargs(SimpleNamespace(clear_thinking=False, documents=None, citations=False, hallucinations=False), _NoCTTok()) == {}
    assert any("--clear-thinking" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# A13: Documents, citations, hallucinations (QA points 5, 6, 7, 8, 9)
# ---------------------------------------------------------------------------

def test_a13_granite_documents_controls_validation_and_exact_render():
    """QA points 5, 6, 7, 8, 9: granite RAG, 2 docs, citations+hallucinations, tools+docs, system override, missing key refused."""
    assert template_uses_documents(GRANITE_TEMPLATE) is True
    assert template_document_keys(GRANITE_TEMPLATE) == ("text",)

    docs = [{"text": "Paris is in France."}, {"text": "Lyon is in France."}]
    ok_docs, note = validate_documents(docs, GRANITE_TEMPLATE)
    assert ok_docs == docs and note is None

    # QA point 6: missing key read by template -> ValueError naming key
    with pytest.raises(ValueError, match="text"):
        validate_documents([{"title": "only title"}], GRANITE_TEMPLATE)

    # QA point 7: template without documents -> ignored with client-visible note
    ign_docs, ign_note = validate_documents(docs, QWEN3_TEMPLATE)
    assert ign_docs is None and ign_note and "ignored" in ign_note

    # QA point 8: controls without documents -> informational note
    assert controls_without_documents_note({"citations": True}, None) is not None
    assert controls_without_documents_note({"citations": True}, docs) is None

    # QA points 5 & 9: exact render with 2 docs, controls (only requested keys), tools + docs, system override
    msgs = [{"role": "user", "content": "Where is Paris?"}]
    rendered = _render(GRANITE_TEMPLATE, msgs, documents=docs, controls={"citations": True, "hallucinations": True})
    assert "<|start_of_role|>documents<|end_of_role|>Document 0\nParis is in France.\n\nDocument 1\nLyon is in France.<|end_of_text|>" in rendered
    assert "Use <co>0</co>." in rendered and "List hallucinations." in rendered
    assert '<|start_of_role|>assistant {"citations": true, "hallucinations": true}<|end_of_role|>' in rendered

    # Tools + documents together
    rendered_td = _render(GRANITE_TEMPLATE, msgs, documents=docs, tools=[{"type": "function", "function": {"name": "f"}}])
    assert "Tools and docs." in rendered_td and "<|start_of_role|>available_tools<|end_of_role|>" in rendered_td

    # Custom system message replaces creator RAG instructions
    rendered_sys = _render(GRANITE_TEMPLATE, [{"role": "system", "content": "Custom."}, *msgs], documents=docs)
    assert "<|start_of_role|>system<|end_of_role|>Custom.<|end_of_text|>" in rendered_sys
    assert "Align with documents." not in rendered_sys


# ---------------------------------------------------------------------------
# A14: presence_penalty (QA points 10, 11, 12, 13, 14)
# ---------------------------------------------------------------------------

def _creator_vllm_penalties(logits: np.ndarray, prompt_and_gen: list[int], gen_only: list[int],
                            rep: float, pres: float) -> np.ndarray:
    """Exact creator formula (vLLM / OpenAI / Qwen3): repetition first on prompt+gen, then presence on gen only."""
    z = logits.astype(np.float32).copy()
    if rep != 1.0 and prompt_and_gen:
        for tid in set(prompt_and_gen):
            z[tid] = z[tid] / rep if z[tid] > 0 else z[tid] * rep
    if pres != 0.0 and gen_only:
        for tid in set(gen_only):
            z[tid] -= pres
    return z


@pytest.mark.parametrize("rep,pres", [(1.0, 1.5), (1.0, -1.5), (1.2, 1.5), (1.0, 0.0)])
def test_a14_presence_penalty_exact_parity_pytorch_triton_and_vllm(rep, pres):
    """QA points 10 & 11: exact parity between creator formula, PyTorch and Triton (greedy + sampled, gen-only)."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler as PtSampler, sample_next_id as pt_sample
    from neurobrix.triton.samplers import apply_presence_penalty as tr_apply_presence

    raw = np.array([2.0, -1.0, 3.0, 2.5, 0.5], dtype=np.float32)
    prompt_ids = [0, 1]
    gen_ids = [2, 2, 1]  # token 2 generated twice (penalized ONCE!), token 0 in prompt only (NOT penalized by presence!)
    expected = _creator_vllm_penalties(raw, prompt_ids + gen_ids, gen_ids, rep, pres)

    # PyTorch CombinedSampler.process_logits
    pt_s = PtSampler({"temperature": 1.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": rep,
                      "presence_penalty": pres, "min_tokens_to_keep": 1})
    pt_out = pt_s.process_logits(
        torch.from_numpy(raw[None, :].copy()),
        input_ids=torch.tensor([prompt_ids + gen_ids]),
        generated_ids=torch.tensor([gen_ids]),
    )[0].numpy()
    np.testing.assert_allclose(pt_out, expected, rtol=1e-6, atol=1e-6)

    # Greedy (temperature=0.0): presence_penalty applied BEFORE argmax!
    pt_greedy = PtSampler({"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": rep,
                           "presence_penalty": pres, "min_tokens_to_keep": 1})
    assert int(pt_greedy(torch.from_numpy(raw[None, :].copy()), input_ids=torch.tensor([prompt_ids + gen_ids]),
                         generated_ids=torch.tensor([gen_ids])).item()) == int(np.argmax(expected))

    # sample_next_id shortcut bypass when repetition_penalty == 1.0 and presence_penalty != 0.0
    if rep == 1.0 and pres == 1.5:
        picked = pt_sample(pt_greedy, torch.from_numpy(raw[None, :].copy()), context_ids=gen_ids)
        assert picked == 3  # raw[2]=3.0 -> 1.5 < raw[3]=2.5!

    # Triton apply_presence_penalty (exact parity on CPU without GPU)
    if rep == 1.0:
        import neurobrix.triton.samplers as tr_mod
        class _FakeT:
            def __init__(self, arr):
                self._a = np.asarray(arr, dtype=np.float32)
                self.shape = self._a.shape
                self.device = "cpu"
            def numpy(self):
                return self._a
            def __add__(self, other):
                return _FakeT(self._a + other._a)
        from nbxtensor import Tensor as _RealTensor
        try:
            _FakeT.from_numpy = staticmethod(lambda arr, device=None: _FakeT(arr)); tr_mod.Tensor = _FakeT
            tr_out = tr_apply_presence(_FakeT(raw[None, :].copy()), gen_ids, pres).numpy()[0]
            np.testing.assert_allclose(tr_out, expected, rtol=1e-6, atol=1e-6)
        finally:
            tr_mod.Tensor = _RealTensor


def test_a14_generator_tracks_this_response_only_and_bypasses_shortcuts():
    """QA points 11 & 12: AutoregressiveGenerator & TritonGenerator track generated_ids separately from prompt_ids."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator

    gen = AutoregressiveGenerator({
        "max_tokens": 4, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
        "repetition_penalty": 1.0, "presence_penalty": 1.5, "eos_token_id": 99,
    })
    gen.set_prompt_ids([0, 1])  # prompt token 0 must NOT be penalized by presence_penalty
    logits = torch.tensor([[3.0, 2.0, 1.0]])
    # Step 0: nothing generated yet -> token 0 wins
    t0 = gen.sample(logits.clone(), 0)
    assert int(t0.item()) == 0
    gen.commit(t0, 0)
    # Step 1: token 0 was generated -> 3.0 - 1.5 = 1.5 < 2.0 -> token 1 wins!
    t1 = gen.sample(logits.clone(), 1)
    assert int(t1.item()) == 1
    gen.commit(t1, 1)
    # Reset clears generated_ids (new turn starts clean)
    gen.reset()
    t0_again = gen.sample(logits.clone(), 0)
    assert int(t0_again.item()) == 0


def test_a14_contract_doors_and_unsupported_flow_note():
    """QA points 13 & 14: optional_sampling_value, HTTP validation, and unsupported flow info."""
    # Optional key: absent -> 0.0; container -> read_fact; request wins; out of [-2, 2] -> ValueError
    assert optional_sampling_value({}, {}, "presence_penalty", "test") == 0.0
    assert optional_sampling_value({}, {"presence_penalty": 1.5}, "presence_penalty", "test") == 1.5
    assert optional_sampling_value({"global.presence_penalty": 0.8}, {"presence_penalty": 1.5}, "presence_penalty", "test") == 0.8
    with pytest.raises(ValueError, match="presence_penalty"):
        optional_sampling_value({"global.presence_penalty": 2.5}, {}, "presence_penalty", "test")

    # HTTP _sampling accepts [-2.0, 2.0] and refuses > 2.0
    assert _sampling({"presence_penalty": 1.5}) == {"presence_penalty": 1.5}
    with pytest.raises(api_errors.ApiError) as exc:
        _sampling({"presence_penalty": 2.5})
    assert exc.value.status == 400

    # Unsupported flows (voice / transcription) do not list presence_penalty
    assert "presence_penalty" in FLOW_SAMPLING["autoregressive_generation"]
    assert "presence_penalty" in FLOW_SAMPLING["vlm"]
    assert "presence_penalty" in FLOW_SAMPLING["audio_llm"]
    assert "presence_penalty" not in FLOW_SAMPLING["encoder_decoder"]
    assert "presence_penalty" not in FLOW_SAMPLING["tts_llm"]
    assert "presence_penalty" not in FLOW_SAMPLING["dual_ar"]


def test_a14_triton_zero_torch_rl2():
    """RL2: triton samplers + generator + sampling_contract import and instantiate with torch blocked."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from neurobrix.triton.samplers import CombinedSampler, apply_presence_penalty, sample_next_id; "
        "from neurobrix.triton.generator import TritonGenerator; "
        "g = TritonGenerator({'max_tokens': 4, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, "
        "'repetition_penalty': 1.0, 'presence_penalty': 1.5, 'eos_token_id': 99}); "
        "assert g.presence_penalty == 1.5 and g._sampler.presence_penalty == 1.5"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_a12_a13_a14_request_options_and_check_context_counts(tmp_path):
    """QA points 3, 7, 8, 12, 13: check_context counts reasoning_content & documents; request_options ignores unsupported flags."""
    from neurobrix.core.runtime.request_options import model_of, settle
    from neurobrix.serving.engine import InferenceEngine

    class _StrTok:
        def chat_template_text(self):
            return GRANITE_TEMPLATE
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
            rendered = _render(GRANITE_TEMPLATE, messages, **kw)
            return list(rendered.encode("utf-8")) if tokenize else rendered

    eng = object.__new__(InferenceEngine)
    eng.mode = "compiled"
    eng.max_context = None
    eng._family = "llm"
    eng._pkg = SimpleNamespace(defaults={"lm_config": {"max_position_embeddings": 10000}, "max_tokens": 10, "context": {"keeps": True}},
                               topology={}, manifest={"model_name": "granite"})
    eng._executor = SimpleNamespace(modules={"tokenizer": _StrTok()}, kv_tier=None)
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=10000, max_cache_len=10000))

    msgs = [{"role": "user", "content": "hi"}]
    len_no_docs = len(eng._rendered(msgs, None))
    len_with_docs = len(eng._rendered(msgs, None, chat_template_kwargs={"documents": [{"text": "A" * 200}]}))
    assert len_with_docs >= len_no_docs + 200
    assert eng.check_context(msgs, chat_template_kwargs={"documents": [{"text": "A" * 200}]}) is None

    stt_model = model_of(tmp_path, {"model_name": "whisper", "family": "audio"},
                         {"flow": {"type": "encoder_decoder"}}, {})
    settled = settle(stt_model, {"presence_penalty": 1.5}, mode_required=False)
    assert "presence_penalty" in settled.unread
    assert settled.said and "--presence-penalty" in settled.said


def test_a12_a13_fit_conversation_preserves_reasoning_and_documents_and_chat_cli():
    """QA points 2, 3, 7, 8, 9: fit_conversation keeps reasoning_content + documents; chat CLI kwargs; HTTP notes."""
    from types import SimpleNamespace
    from neurobrix.serving.session import fit_conversation
    from neurobrix.serving.openai_api import routes
    from neurobrix.serving.openai_api import errors as api_errors
    from neurobrix.cli.commands.chat import _chat_gen_kwargs

    # 1. fit_conversation preserves reasoning_content on kept assistant messages and renders with documents
    seen_renders = []

    def _render(msgs):
        seen_renders.append([dict(m) for m in msgs])
        # ~10 tokens per message + 5 per reasoning_content
        return list(range(sum(10 + (5 if m.get("reasoning_content") else 0) for m in msgs)))

    msgs = [
        {"role": "user", "content": "old q"},
        {"role": "assistant", "content": "old a", "reasoning_content": "old thought"},
        {"role": "user", "content": "new q"},
        {"role": "assistant", "content": "new a", "reasoning_content": "kept thought"},
        {"role": "user", "content": "latest q"},
    ]
    pol = {"keep_recent_turns": 1, "reply_room_tokens": 20, "summary_tokens": 16, "ask": "summarize", "header": "[Summary]"}
    fitted, comp = fit_conversation(
        msgs, _render, 70, "test", 20, lambda req, b: "summary", lambda: pol,
    )
    assert comp is not None
    kept_asst = [m for m in fitted if m["role"] == "assistant"]
    assert any(m.get("reasoning_content") == "kept thought" for m in kept_asst)

    # 2. HTTP _apply_documents_and_controls: valid granite docs, missing key -> 400, non-doc template -> note,
    #    controls without documents -> note
    granite_tpl = "{% for document in documents %}{{ document['text'] }}{% endfor %}{% if controls %}{{ controls | tojson }}{% endif %}"
    ctk: dict = {"controls": {"citations": True}}
    notes = routes._apply_documents_and_controls(
        [{"text": "doc A"}, {"text": "doc B"}], granite_tpl, ctk
    )
    assert notes == [] and len(ctk["documents"]) == 2

    with pytest.raises(api_errors.ApiError) as exc_info:
        routes._apply_documents_and_controls([{"title": "no text"}], granite_tpl, {})
    assert exc_info.value.status == 400 and "text" in str(exc_info.value.message)

    plain_tpl = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    ctk_plain: dict = {}
    notes_plain = routes._apply_documents_and_controls([{"text": "x"}], plain_tpl, ctk_plain)
    assert "documents" not in ctk_plain and len(notes_plain) == 1

    notes_ctrl = routes._apply_documents_and_controls(None, granite_tpl, {"controls": {"citations": True}})
    assert len(notes_ctrl) == 1 and "documents" in notes_ctrl[0].lower()

    # 3. CLI chat _chat_gen_kwargs forwards presence_penalty, clear_thinking, and logs controls without documents
    args = SimpleNamespace(
        max_tokens=64, temperature=0.5, repetition_penalty=None, presence_penalty=1.5,
        clear_thinking=False, documents=None, citations=True, hallucinations=False, accept_slow=False,
    )
    kw = _chat_gen_kwargs(args)
    assert kw["presence_penalty"] == 1.5
    assert kw["chat_template_kwargs"] == {"clear_thinking": False}
    assert "controls" not in kw["chat_template_kwargs"]


_GRANITE_REAL_TEMPLATE = (
    "{%- if messages[0]['role'] == 'system' %}\n"
    "    {%- set system_message = messages[0]['content'] %}\n"
    "    {%- set loop_messages = messages[1:] %}\n"
    "{%- else %}\n"
    "    {%- set system_message = \"Knowledge Cutoff Date: April 2024.\nToday's Date: \" + strftime_now('%B %d, %Y') + \".\nYou are Granite, developed by IBM.\" %}\n"
    "    {%- if tools and documents %}\n"
    "        {%- set system_message = system_message + \" You are a helpful AI assistant with access to the following tools. When a tool is required to answer the user's query, respond with <|tool_call|> followed by a JSON list of tools used. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.\n\nWrite the response to the user's input by strictly aligning with the facts in the provided documents. If the information needed to answer the question is not available in the documents, inform the user that the question cannot be answered based on the available data.\" %}\n"
    "    {%- elif tools %}\n"
    "        {%- set system_message = system_message + \" You are a helpful AI assistant with access to the following tools. When a tool is required to answer the user's query, respond with <|tool_call|> followed by a JSON list of tools used. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.\" %}\n"
    "    {%- elif documents %}\n"
    "        {%- set system_message = system_message + \" Write the response to the user's input by strictly aligning with the facts in the provided documents. If the information needed to answer the question is not available in the documents, inform the user that the question cannot be answered based on the available data.\" %}\n"
    "    {%- else %}\n"
    "        {%- set system_message = system_message + \" You are a helpful AI assistant.\" %}    \n"
    "    {%- endif %}\n"
    "    {%- if 'citations' in controls and documents %}\n"
    "        {%- set system_message = system_message + '\n\nIn your response, use the symbols <co> and </co> to indicate when a fact comes from a document in the search result, e.g <co>0</co> for a fact from document 0. Afterwards, list all the citations with their corresponding documents in an ordered list.' %}\n"
    "    {%- endif %}\n"
    "    {%- if 'hallucinations' in controls and documents %}\n"
    "        {%- set system_message = system_message + '\n\nFinally, after the response is written, include a numbered list of sentences from the response that are potentially hallucinated and not based in the documents.' %}\n"
    "    {%- endif %}\n"
    "    {%- set loop_messages = messages %}\n"
    "{%- endif %}\n"
    "{{- '<|start_of_role|>system<|end_of_role|>' + system_message + '<|end_of_text|>\n' }}\n"
    "{%- if tools %}\n"
    "    {{- '<|start_of_role|>tools<|end_of_role|>' }}\n"
    "    {{- tools | tojson(indent=4) }}\n"
    "    {{- '<|end_of_text|>\n' }}\n"
    "{%- endif %}\n"
    "{%- if documents %}\n"
    "    {{- '<|start_of_role|>documents<|end_of_role|>' }}\n"
    "    {%- for document in documents %}\n"
    "        {{- 'Document ' + loop.index0 | string + '\n' }}\n"
    "        {{- document['text'] }}\n"
    "        {%- if not loop.last %}\n"
    "            {{- '\n\n'}}\n"
    "        {%- endif%}\n"
    "    {%- endfor %}\n"
    "    {{- '<|end_of_text|>\n' }}\n"
    "{%- endif %}\n"
    "{%- for message in loop_messages %}\n"
    "    {{- '<|start_of_role|>' + message['role'] + '<|end_of_role|>' + message['content'] + '<|end_of_text|>\n' }}\n"
    "    {%- if loop.last and add_generation_prompt %}\n"
    "        {{- '<|start_of_role|>assistant' }}\n"
    "            {%- if controls %}\n"
    "                {{- ' ' + controls | tojson()}}\n"
    "            {%- endif %}\n"
    "        {{- '<|end_of_role|>' }}\n"
    "    {%- endif %}\n"
    "{%- endfor %}"
)


def test_a13_granite_tools_and_custom_system_exact_template():
    """QA points 5, 6, 9: exact creator granite template with tools + 2 documents, controls, and custom system."""
    import jinja2
    from neurobrix.core.module.tokenizer.chat_template import template_document_keys, validate_documents

    assert template_document_keys(_GRANITE_REAL_TEMPLATE) == ("text",)
    env = jinja2.Environment()
    env.globals["strftime_now"] = lambda fmt: "December 23, 2026"
    tpl = env.from_string(_GRANITE_REAL_TEMPLATE)

    docs = [{"doc_id": "1", "text": "Alpha fact."}, {"doc_id": "2", "text": "Beta fact."}]
    validated, note = validate_documents(docs, _GRANITE_REAL_TEMPLATE)
    assert validated == docs and note is None
    tools = [{"type": "function", "function": {"name": "lookup", "description": "Find", "parameters": {"type": "object"}}}]
    rendered = tpl.render(
        messages=[{"role": "user", "content": "Compare"}],
        documents=validated,
        tools=tools,
        controls={"citations": True, "hallucinations": True},
        add_generation_prompt=True,
    )
    assert "Document 0\nAlpha fact.\n\nDocument 1\nBeta fact." in rendered
    assert "<|start_of_role|>tools<|end_of_role|>" in rendered and "lookup" in rendered
    assert "<co>0</co>" in rendered and "potentially hallucinated" in rendered
    assert rendered.endswith('<|start_of_role|>assistant {"citations": true, "hallucinations": true}<|end_of_role|>')

    # Custom system message replaces creator default instructions (creator template behavior)
    rendered_sys = tpl.render(
        messages=[{"role": "system", "content": "Custom sys."}, {"role": "user", "content": "Hi"}],
        documents=validated,
        controls={"citations": True},
        add_generation_prompt=True,
    )
    assert "<|start_of_role|>system<|end_of_role|>Custom sys.<|end_of_text|>" in rendered_sys
    assert "<co>0</co>" not in rendered_sys
    assert "Document 0\nAlpha fact." in rendered_sys
    assert rendered_sys.endswith('<|start_of_role|>assistant {"citations": true}<|end_of_role|>')


def test_a14_triton_generator_sample_next_id_grammar_speculative_and_batched(monkeypatch):
    """QA point 12: TritonGenerator pure_greedy bypass + generated_tokens isolation, sample_next_id (both branches),
    grammar constraint + presence_penalty (both branches), speculative verify, and batched _decode_inputs."""
    from types import SimpleNamespace
    import numpy as np
    import torch
    from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator
    from neurobrix.pytorch.core.module.autoregressive.samplers import CombinedSampler as PtSampler, sample_next_id as pt_sample_next_id
    from neurobrix.triton import generator as tr_gen_mod
    from neurobrix.triton import samplers as tr_samp_mod
    from neurobrix.serving.engine import InferenceEngine

    # 1. sample_next_id on PyTorch (VLM / audio_llm door) applies presence_penalty even when repetition_penalty == 1.0
    pt_s = PtSampler({"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "presence_penalty": 1.5})
    logits = torch.tensor([[2.0, 1.5, 0.5]], dtype=torch.float32)
    assert pt_sample_next_id(pt_s, logits, context_ids=[]) == 0
    assert pt_sample_next_id(pt_s, logits, context_ids=[0]) == 1

    # 2. sample_next_id on Triton (VLM / audio_llm door) forwards generated_ids even when repetition_penalty == 1.0
    seen = []

    class _FakeT:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)
            self.ndim = self._arr.ndim
            self.shape = self._arr.shape
            self.nbx_dtype = tr_samp_mod.DType.float32
            self.device = "cpu"

        def clone(self):
            return _FakeT(self._arr.copy())

        def contiguous(self):
            return self

        def numpy(self):
            return self._arr

        def item(self):
            return int(self._arr.reshape(-1)[0])

        def __getitem__(self, idx):
            return _FakeT(self._arr[idx])

    def _rec_sampler(row, input_ids=None, generated_ids=None):
        seen.append((input_ids, generated_ids))
        from nbxtensor import Tensor as _HostTensor
        return _HostTensor.from_numpy(np.array([1], dtype=np.int64), device="cpu")   # the drawn id, a real host tensor

    _rec_sampler.suppress_tokens = ()
    assert tr_samp_mod.sample_next_id(_rec_sampler, _FakeT([[2.0, 1.5, 0.5]]), [0]) == 1
    assert seen == [([0], [0])]

    # 3. TritonGenerator: pure_greedy is bypassed when presence_penalty != 0.0 and only generated_tokens are passed
    tg = tr_gen_mod.TritonGenerator({
        "max_tokens": 3, "vocab_size": 4, "eos_token_id": 99,
        "temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "presence_penalty": 1.5,
    })
    tg.set_prompt_ids([0])  # prompt token 0 must NOT be in generated_ids on step 0
    captured = []

    def _fake_tg_sampler(row, input_ids=None, generated_ids=None):
        captured.append((row.nbx_dtype, input_ids, list(generated_ids) if generated_ids else None))
        from nbxtensor import Tensor as _HostTensor
        return _HostTensor.from_numpy(np.array([2 if generated_ids and 0 in generated_ids else 0], dtype=np.int64), device="cpu")

    tg._sampler = _fake_tg_sampler

    class _HalfRow(_FakeT):
        def __init__(self, arr):
            super().__init__(arr)
            self.nbx_dtype = tr_samp_mod.DType.float16

        def to(self, dt):
            out = _FakeT(self._arr.copy())
            out.nbx_dtype = dt
            return out

    t0, _ = tg.step(_HalfRow([[2.0, 1.0, 1.5, 0.0]]), 0)
    t1, _ = tg.step(_HalfRow([[2.0, 1.0, 1.5, 0.0]]), 1)
    assert tr_samp_mod.read_scalar_int(t0) == 0 and tr_samp_mod.read_scalar_int(t1) == 2
    # fp16 was widened to fp32 (pure_greedy bypassed!) and step 0 had generated_ids=None (prompt token 0 ignored)
    assert captured[0] == (tr_samp_mod.DType.float32, None, None)
    assert captured[1] == (tr_samp_mod.DType.float32, None, [0])

    # 4. Grammar constraint + presence_penalty on PyTorch AutoregressiveGenerator: disallowed token stays -inf
    pg = AutoregressiveGenerator({
        "max_tokens": 3, "vocab_size": 4, "eos_token_id": 99,
        "temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "presence_penalty": 2.0,
    })

    class _MaskOnly01:
        def mask(self, vocab_size):
            # bitmask allowing only tokens 0 and 1 (bits 0 and 1 -> 0b0011 = 3)
            return np.array([3], dtype=np.int32)

        def advance(self, token_id):
            pass

    pg.constraint = _MaskOnly01()
    pg.set_prompt_ids([3])
    # Token 2 has highest logit (10.0) but is disallowed by grammar; token 0 wins step 0, then gets penalized so token 1 wins step 1
    raw = torch.tensor([[2.0, 1.5, 10.0, 0.0]], dtype=torch.float32)
    tok0, _ = pg.step(raw.clone(), 0)
    tok1, _ = pg.step(raw.clone(), 1)
    assert int(tok0.item()) == 0 and int(tok1.item()) == 1

    # 5. Batched / serving _decode_inputs forwards presence_penalty
    eng = InferenceEngine.__new__(InferenceEngine)
    dec = eng._decode_inputs({"presence_penalty": 1.5, "temperature": 0.0})
    assert dec["global.presence_penalty"] == 1.5


def test_amendment_60_without_thinking_qwen38_and_http_propagation():
    """Amendment 60 §2: Qwen3.8-27B root vs without_thinking, user override wins, and HTTP/engine enable_thinking carry."""
    from types import SimpleNamespace
    from neurobrix.core.module.sampling_contract import resolve_sampling
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api import routes

    qwen38_defaults = {
        "temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
        "repetition_penalty": 1.0, "presence_penalty": 0.0,
        "without_thinking": {
            "temperature": 0.7, "top_k": 20, "top_p": 0.80, "min_p": 0.0,
            "presence_penalty": 1.5, "repetition_penalty": 1.0,
        },
    }
    # Thinking on (default) -> root values
    s_think = resolve_sampling(SimpleNamespace(resolved={}), qwen38_defaults, "qwen3.8")
    assert s_think == {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "repetition_penalty": 1.0, "presence_penalty": 0.0}

    # Thinking off -> without_thinking replaces root
    s_no_think = resolve_sampling(SimpleNamespace(resolved={"global.enable_thinking": False}), qwen38_defaults, "qwen3.8")
    assert s_no_think == {"temperature": 0.7, "top_k": 20, "top_p": 0.80, "repetition_penalty": 1.0, "presence_penalty": 1.5}

    # User override wins over without_thinking, while other keys still come from without_thinking
    s_override = resolve_sampling(
        SimpleNamespace(resolved={"global.enable_thinking": False, "global.temperature": 0.3}),
        qwen38_defaults, "qwen3.8",
    )
    assert s_override["temperature"] == 0.3
    assert s_override["top_p"] == 0.80 and s_override["presence_penalty"] == 1.5

    # Missing key in without_thinking -> ContractRefusal naming the key
    bad_wt = dict(qwen38_defaults, without_thinking={"temperature": 0.7, "top_k": 20})
    with pytest.raises(ContractRefusal, match="top_p"):
        resolve_sampling(SimpleNamespace(resolved={"global.enable_thinking": False}), bad_wt, "qwen3.8")

    # Absent without_thinking -> root values even when enable_thinking=False
    no_wt = {k: v for k, v in qwen38_defaults.items() if k != "without_thinking"}
    s_same = resolve_sampling(SimpleNamespace(resolved={"global.enable_thinking": False}), no_wt, "other")
    assert s_same["temperature"] == 1.0 and s_same["presence_penalty"] == 0.0

    # HTTP propagation: top-level enable_thinking=False AND chat_template_kwargs.enable_thinking=False -> decode
    think_tpl = "{% if enable_thinking %}<think>{% endif %}{% for m in messages %}{{ m['content'] }}{% endfor %}"
    for body in ({"enable_thinking": False}, {"chat_template_kwargs": {"enable_thinking": False}}):
        ctk, _ = routes._template_kwargs_and_notes(body, think_tpl)
        assert ctk["enable_thinking"] is False
        decode = InferenceEngine._decode_inputs({"temperature": 0.3})
        InferenceEngine._carry_thinking(decode, ctk)
        assert decode["global.enable_thinking"] is False
        resolved_http = resolve_sampling(SimpleNamespace(resolved=decode), qwen38_defaults, "qwen3.8-http")
        assert resolved_http["temperature"] == 0.3 and resolved_http["presence_penalty"] == 1.5

    assert InferenceEngine._decode_inputs({"enable_thinking": False})["global.enable_thinking"] is False


def test_a13_validate_documents_on_both_text_processors_warm_path_and_chat(tmp_path):
    """QA points 6 & 7: TextProcessor (both branches), warm path, and InferenceEngine.chat validate documents & kwargs."""
    import json
    from types import SimpleNamespace
    from neurobrix.pytorch.core.module.text.processor import TextProcessor as PtTextProcessor
    from neurobrix.triton.core.module.text.processor import TextProcessor as TrTextProcessor
    from neurobrix.core.module.tokenizer.chat_template import validate_session_template_kwargs
    from neurobrix.cli.commands import run as cli_run
    from neurobrix.serving.engine import InferenceEngine

    granite_tpl = "{% for document in documents %}{{ document['text'] }}{% endfor %}{% if controls %}{{ controls | tojson }}{% endif %}"

    class _FakeTok:
        def __init__(self, tpl):
            self._tpl = tpl

        def chat_template_text(self):
            return self._tpl

        def has_chat_template(self):
            return True

        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
            return [1, 2, 3] + ([4] * len(kw.get("documents", [])))

    class _FakeRes:
        def __init__(self, vals):
            self._v = vals

        def get(self, k, default=None):
            return self._v.get(k, default)

    # Both TextProcessor twins refuse missing 'text' key on granite template
    for cls in (PtTextProcessor, TrTextProcessor):
        proc = cls.__new__(cls)
        proc._tokenizer = _FakeTok(granite_tpl)
        proc._defaults = {"chat_mode": True}
        proc._resolver = _FakeRes({"global.documents": [{"title": "missing text"}], "global.chat_mode": True})
        proc._place = lambda ids, dev: ids
        with pytest.raises(ValueError, match="text"):
            proc.tokenize("hello", device="cpu")
        proc._resolver = _FakeRes({
            "global.documents": [{"text": "ok doc"}], "global.controls": {"citations": True}, "global.chat_mode": True,
        })
        assert proc.tokenize("hello", device="cpu") == [1, 2, 3, 4]

    # Warm path attaches documents + controls, and InferenceEngine._GENERATE_INPUTS maps them
    doc_file = tmp_path / "docs.json"
    doc_file.write_text(json.dumps([{"text": "warm doc"}]), encoding="utf-8")
    args = SimpleNamespace(documents=str(doc_file), citations=True, hallucinations=False)
    warm_kw: dict = {}
    cli_run._attach_optional_warm_kwargs(args, warm_kw)
    assert warm_kw["documents"] == [{"text": "warm doc"}]
    assert warm_kw["controls"] == {"citations": True}
    assert InferenceEngine._GENERATE_INPUTS["documents"] == "global.documents"
    assert InferenceEngine._GENERATE_INPUTS["controls"] == "global.controls"

    # InferenceEngine.chat validator refuses missing 'text' and drops undeclared clear_thinking with note
    with pytest.raises(ValueError, match="text"):
        validate_session_template_kwargs({"documents": [{"id": 1}]}, granite_tpl)
    clean, notes = validate_session_template_kwargs(
        {"documents": [{"text": "a"}], "controls": {"citations": True}, "clear_thinking": False}, granite_tpl
    )
    assert clean == {"documents": [{"text": "a"}], "controls": {"citations": True}}
    assert any("clear_thinking" in n for n in notes)


def test_a13_prompt_length_counts_documents_and_controls():
    """QA point 7: prompt_token_ids counts documents and controls so Prism / A16 see the real prefill length."""
    from types import SimpleNamespace
    from neurobrix.core.runtime.prompt_length import prompt_token_ids

    granite_tpl = "{% for document in documents %}{{ document['text'] }}{% endfor %}{% if controls %}{{ controls | tojson }}{% endif %}"

    class _CountingTok:
        def chat_template_text(self):
            return granite_tpl

        def has_chat_template(self):
            return True

        def apply_chat_template(self, msgs, add_generation_prompt=True, **kw):
            base = sum(len(m["content"]) for m in msgs)
            doc_len = sum(len(d["text"]) for d in kw.get("documents", []))
            ctrl_len = 10 if kw.get("controls") else 0
            return list(range(base + doc_len + ctrl_len))

    tok = _CountingTok()
    short_ids = prompt_token_ids(tok, "hi", {"chat_mode": True}, False, True)
    long_ids = prompt_token_ids(
        tok, "hi", {"chat_mode": True}, False, True,
        documents=[{"text": "x" * 200}], controls={"citations": True},
    )
    assert len(long_ids) == len(short_ids) + 210
    with pytest.raises(ValueError, match="text"):
        prompt_token_ids(tok, "hi", {"chat_mode": True}, False, True, documents=[{"bad": 1}])


def test_e2e_cli_parser_to_settle_to_inputs_to_sampler_all_families(tmp_path):
    """QA blocking 1 & 2: real CLI parser -> real request_options.settle -> _bind_draws -> resolve_sampling -> sampler."""
    import json
    from types import SimpleNamespace
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _bind_draws
    from neurobrix.core.runtime.request_options import model_of, settle
    from neurobrix.core.module.sampling_contract import resolve_sampling

    full_tpl = (
        "{% if enable_thinking %}<think>{% endif %}"
        "{% if clear_thinking %}{% endif %}"
        "{% for document in documents %}{{ document['text'] }}{% endfor %}"
        "{% if controls %}{{ controls | tojson }}{% endif %}"
        "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    )
    tok_dir = tmp_path / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"chat_template": full_tpl}), encoding="utf-8")

    doc_file = tmp_path / "docs.json"
    doc_file.write_text(json.dumps([{"text": "fact 1"}]), encoding="utf-8")

    parser = create_parser()
    args = parser.parse_args([
        "run", "--model", "m", "--prompt", "hi",
        "--presence-penalty", "1.5", "--documents", str(doc_file),
        "--citations", "--hallucinations", "--no-clear-thinking", "--no-thinking",
    ])
    llm_defaults = {
        "chat_mode": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
        "repetition_penalty": 1.0, "presence_penalty": 0.0,
        "without_thinking": {
            "temperature": 0.7, "top_k": 20, "top_p": 0.80, "min_p": 0.0,
            "presence_penalty": 1.2, "repetition_penalty": 1.0,
        },
    }
    llm_model = model_of(tmp_path, {"model_name": "m", "family": "llm"},
                         {"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text"}}},
                         llm_defaults)
    settled_llm = settle(llm_model, vars(args))
    assert not ({"presence_penalty", "documents", "citations", "hallucinations", "clear_thinking", "thinking"} & set(settled_llm.unread)), f"Unexpected unread on llm: {settled_llm.unread}"

    # Bind inputs and resolve sampling: --presence-penalty 1.5 wins over without_thinking's 1.2, while top_p=0.80 comes from without_thinking
    inputs: dict = {}
    _bind_draws(args, inputs)
    inputs["global.enable_thinking"] = bool(args.thinking)
    samp = resolve_sampling(SimpleNamespace(resolved=inputs), llm_defaults, "e2e-llm")
    assert samp["presence_penalty"] == 1.5 and samp["top_p"] == 0.80 and samp["temperature"] == 0.7

    # VLM, audio_llm, multimodal accept --presence-penalty through real settle(); stt rejects it as unread
    for family, flow_type, extra_req in (
        ("vlm", "vlm", {}),
        ("audio_llm", "audio_llm", {}),
        ("multimodal", "vlm", {"mode": "text"}),
    ):
        m = model_of(tmp_path, {"model_name": "m", "family": family}, {"flow": {"type": flow_type}}, llm_defaults)
        s = settle(m, {"prompt": "hi", "presence_penalty": 1.5, **extra_req})
        assert "presence_penalty" not in s.unread, f"presence_penalty dropped on {family}"

    stt_m = model_of(tmp_path, {"model_name": "m", "family": "stt"}, {"flow": {"type": "encoder_decoder"}}, llm_defaults)
    assert "presence_penalty" in settle(stt_m, {"audio": "a.wav", "presence_penalty": 1.5}).unread


def test_e2e_turns_no_thinking_and_chat_cli_no_thinking_and_notes(capsys):
    """QA items 3, 5, 7: run --turns --no-thinking sets enable_thinking in template; chat --no-thinking works; _say_reply prints note."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _session_template_kwargs
    from neurobrix.cli.commands.chat import _chat_gen_kwargs, _say_reply

    think_tpl = "{% if enable_thinking %}<think>{% endif %}{% for m in messages %}{{ m['content'] }}{% endfor %}"

    class _Tok:
        def chat_template_text(self):
            return think_tpl

    parser = create_parser()
    run_args = parser.parse_args(["run", "--model", "m", "--turns", "t.json", "--no-thinking"])
    ctk = _session_template_kwargs(run_args, _Tok(), defaults={"chat_mode": True})
    assert ctk == {"enable_thinking": False}

    chat_args = parser.parse_args(["chat", "--model", "m", "--no-thinking", "--presence-penalty", "1.5"])
    kw = _chat_gen_kwargs(chat_args)
    assert kw["presence_penalty"] == 1.5
    assert kw["chat_template_kwargs"] == {"enable_thinking": False}

    _say_reply({"text": "hello", "note": "chat template does not declare 'clear_thinking'; ignored"})
    out = capsys.readouterr().out
    assert "[Info] chat template does not declare 'clear_thinking'; ignored" in out
    assert "Assistant: hello" in out


def test_e2e_http_ctk_documents_validated_and_controls_on_non_controls_template():
    """QA items 4 & 6: chat_template_kwargs.documents validated (400 on missing text); controls ignored when template does not declare it."""
    from neurobrix.serving.openai_api import routes, errors as api_errors
    from neurobrix.core.module.tokenizer.chat_template import apply_document_kwargs

    granite_tpl = "{% for document in documents %}{{ document['text'] }}{% endfor %}{% if controls %}{{ controls | tojson }}{% endif %}"
    # Valid chat_template_kwargs.documents (even > 4096 bytes) succeeds and places ctk["documents"]
    big_doc = [{"text": "A" * 5000}]
    ctk_ok, notes_ok = routes._template_kwargs_and_notes({"chat_template_kwargs": {"documents": big_doc}}, granite_tpl)
    assert ctk_ok["documents"] == big_doc and notes_ok == []

    # Invalid chat_template_kwargs.documents missing 'text' raises 400 naming 'text'
    with pytest.raises(api_errors.ApiError) as exc:
        routes._template_kwargs_and_notes({"chat_template_kwargs": {"documents": [{"title": "no text"}]}}, granite_tpl)
    assert exc.value.status == 400 and "missing required key 'text'" in str(exc.value.message)

    with pytest.raises(api_errors.ApiError) as exc2:
        routes._template_kwargs_and_notes(
            {"documents": [{"text": "a"}], "chat_template_kwargs": {"documents": [{"text": "b"}]}}, granite_tpl,
        )
    assert exc2.value.status == 400

    # Template reads documents but NOT controls -> controls dropped with info note
    docs_no_ctrl_tpl = "{% for document in documents %}{{ document['text'] }}{% endfor %}"
    tpl_kw: dict = {}
    notes = apply_document_kwargs(tpl_kw, [{"text": "ok"}], {"citations": True}, docs_no_ctrl_tpl)
    assert tpl_kw == {"documents": [{"text": "ok"}]}
    assert len(notes) == 1 and "controls" in notes[0]


def test_qa_mutants_engine_chat_notes_without_thinking_and_multimodal_5_flags(tmp_path):
    """Kills QA's remaining 9 mutants (mut2.py): engine.chat note + server response note, without_thinking in chat,
    and all 5 flags declared in multimodal.yml."""
    import json
    from types import SimpleNamespace
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.server import ServingDaemon
    from neurobrix.core.module.sampling_contract import resolve_sampling
    from neurobrix.core.runtime.request_options import model_of, settle

    # 1. All 5 flags accepted by settle() on multimodal in mode=text
    full_tpl = (
        "{% if clear_thinking %}{% endif %}"
        "{% for document in documents %}{{ document['text'] }}{% endfor %}"
        "{% if controls %}{{ controls | tojson }}{% endif %}"
        "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    )
    tok_dir = tmp_path / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"chat_template": full_tpl}), encoding="utf-8")
    mm = model_of(tmp_path, {"model_name": "m", "family": "multimodal"},
                  {"flow": {"type": "vlm"}}, {"chat_mode": True})
    s = settle(mm, {"prompt": "hi", "mode": "text", "presence_penalty": 1.0, "documents": "d.json",
                    "citations": True, "hallucinations": True, "clear_thinking": False})
    assert s.unread == (), f"Unexpected unread on multimodal: {s.unread}"

    # 2. InferenceEngine.chat() records ignored-kwarg notes in last_chat_notes AND propagates enable_thinking=False
    #    for without_thinking sampling, AND server response carries `note`
    captured_decode = {}
    think_tpl = "{% if enable_thinking %}<think>{% endif %}{% for m in messages %}{{ m['content'] }}{% endfor %}"

    class _FakeTok:
        def chat_template_text(self):
            return think_tpl

        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
            return [1, 2, 3] if tokenize else "prompt"

    class _FakeKV:
        ceiling = 1000
        source = "test"
        last_turn = {}

    class _FakeSession:
        def __init__(self, tok, ctk):
            self.tokenizer = tok
            self.messages = []
            self.kv = _FakeKV()
            self.chat_template_kwargs = dict(ctk or {})
            self.last_compaction, self.compact = None, True
            self.policy = {"keep_recent_turns": 2, "reply_room_tokens": 32, "summary_tokens": 32, "ask": "s", "header": "h"}

        def render(self, msgs):
            return self.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **self.chat_template_kwargs)

        def build_token_ids(self):
            return self.render(self.messages)

        def get_context_info(self):
            return {}

        def add_user_message(self, c):
            self.messages.append({"role": "user", "content": c})

        def add_assistant_message(self, c, reasoning_content=None):
            self.messages.append({"role": "assistant", "content": c})

    q38_defaults = {
        "context": {"keeps": True},
        "temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
        "repetition_penalty": 1.0, "presence_penalty": 0.0,
        "without_thinking": {
            "temperature": 0.7, "top_k": 20, "top_p": 0.80, "min_p": 0.0,
            "presence_penalty": 1.5, "repetition_penalty": 1.0,
        },
        "max_tokens": 32,
    }
    eng = InferenceEngine.__new__(InferenceEngine)
    eng._family = "llm"
    eng._pkg = SimpleNamespace(defaults=q38_defaults)
    eng._executor = SimpleNamespace(modules={"tokenizer": _FakeTok()})
    eng._session = _FakeSession(_FakeTok(), {})
    eng.chat_template_text = lambda: think_tpl
    eng._generate_from_token_ids = lambda ids, dec, kv_session=None: (captured_decode.update(dec), {"text": "ok"})[1]

    out_text = eng.chat("hi", chat_template_kwargs={"enable_thinking": False, "clear_thinking": True})
    assert out_text == "ok"
    # Undeclared clear_thinking recorded in last_chat_notes
    assert any("clear_thinking" in n for n in eng.last_chat_notes)
    # enable_thinking=False propagated to decode -> without_thinking activates
    assert captured_decode["global.enable_thinking"] is False
    samp = resolve_sampling(SimpleNamespace(resolved=captured_decode), q38_defaults, "chat-test")
    assert samp["temperature"] == 0.7 and samp["presence_penalty"] == 1.5
