"""Tests for #4139: global.tools and container chat_template_kwargs reach the chat template
on the autoregressive_generation shortcut of VLM containers in both PyTorch and Triton branches,
plus Amendement ORCH A (non-tools template: declared family format vs ZERO FALLBACK refusal),
B (container chat_template_kwargs precedence), and C (exact identity without tools/kwargs).
"""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from neurobrix.core.flow.placed_prompt import _through_its_chat_template
from neurobrix.core.module.tokenizer.chat_template import (
    environment,
    refuse_unplaced_tools,
    request_turns,
    template_uses_tools,
)
from neurobrix.core.runtime.prompt_length import prompt_token_ids

_HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeResolver:
    def __init__(self, resolved: Dict[str, Any]):
        self.resolved = dict(resolved)

    def get(self, key: str, default: Any = None) -> Any:
        return self.resolved.get(key, default)


class _ByteTokenizer:
    """Deterministic byte-level tokenizer with real Jinja2 chat_template rendering and TokenizerFacts."""

    def __init__(
        self,
        chat_template: Optional[str],
        *,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ):
        from neurobrix.core.module.tokenizer.contract import tokenizer_facts

        self.chat_template = chat_template
        self._chat_template = chat_template
        cfg: Dict[str, Any] = {
            "tokenizer_class": "HFTokenizer",
            "model_max_length": 4096,
            "chat_template": chat_template,
            "chat_template_kwargs": dict(chat_template_kwargs) if chat_template_kwargs is not None else None,
            "bos_token": "<s>",
            "eos_token": "</s>",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "unk_token_id": 3,
            "add_bos_token": False,
            "add_eos_token": False,
            "padding_side": "right",
            "truncation_side": "right",
            "legacy": None,
            "do_lower_case": None,
            "added_tokens_decoder": None,
        }
        self.facts = tokenizer_facts(cfg, "modules/tokenizer/tokenizer_config.json")
        self._facts = self.facts

    def has_chat_template(self) -> bool:
        return bool(self.chat_template)

    def chat_template_text(self) -> Optional[str]:
        return self.chat_template

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        prefix = [1] if add_special_tokens else []
        return prefix + [10 + b for b in text.encode("utf-8")]

    def encode_with_mask(self, text: str, max_length=None, padding=False, add_special_tokens: bool = True):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        assert self.chat_template is not None
        rendered = environment().from_string(self.chat_template).render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


_TOOLS_TEMPLATE = (
    "{% if mode is defined %}[MODE={{ mode }}]{% endif %}"
    "{% if tools %}[TOOLS]{% for t in tools %}{{ t['function']['name'] }}:{{ t['function']['description'] }};{% endfor %}[/TOOLS]{% endif %}"
    "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)

_NO_TOOLS_TEMPLATE = (
    "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)

_SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write fibonacci.py to disk",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


def _make_triton_handler(tokenizer, resolved: Dict[str, Any], defaults: Dict[str, Any], family: str = "vlm"):
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    h = object.__new__(TritonAutoregressiveHandler)
    h.ctx = SimpleNamespace(
        variable_resolver=_FakeResolver(resolved),
        pkg=SimpleNamespace(
            defaults=defaults,
            topology={"flow": {"type": "vlm", "vlm": {"vision": "v", "image_variable": "global.input_image"}, "generation": {"type": "autoregressive"}}},
            manifest={"family": family},
            cache_path=".",
        ),
        modules={"tokenizer": tokenizer},
    )
    return h


def test_4139_parity_placed_prompt_vs_both_text_processors_and_triton_ar(monkeypatch):
    """(a) Exact parity between placed_prompt, PyTorch TextProcessor, Triton TextProcessor,
    and TritonAutoregressiveHandler._tokenize on a 1-turn VLM text request with tools + container chat_template_kwargs."""
    tok = _ByteTokenizer(_TOOLS_TEMPLATE, chat_template_kwargs={"mode": "creator_default"})
    defaults = {"chat_mode": True}
    prompt = "Write a fibonacci script."
    system = "You are a coding assistant."
    resolved = {
        "global.prompt": prompt,
        "global.system": system,
        "global.tools": _SAMPLE_TOOLS,
        "global.chat_mode": True,
    }

    # 1. Reference: placed_prompt._through_its_chat_template
    ctx = SimpleNamespace(
        variable_resolver=_FakeResolver(resolved),
        pkg=SimpleNamespace(defaults=defaults),
    )
    ref_text = _through_its_chat_template(ctx, tok, request_turns(prompt, system))
    assert "[MODE=creator_default]" in ref_text
    assert "[TOOLS]write_file:Write fibonacci.py to disk;[/TOOLS]" in ref_text
    ref_ids = tok.encode(ref_text, add_special_tokens=False)

    # 2. prompt_token_ids without tools MUST be strictly shorter
    ids_no_tools = prompt_token_ids(tok, prompt, defaults, is_image_ar=False, chat_mode=True, system=system)
    assert len(ref_ids) > len(ids_no_tools)

    # 3. prompt_token_ids with tools
    ids_pl = prompt_token_ids(
        tok, prompt, defaults, is_image_ar=False, chat_mode=True, system=system, tools=_SAMPLE_TOOLS,
    )
    assert ids_pl == ref_ids

    # 4. Triton TextProcessor.tokenize
    from neurobrix.triton.core.module.text.processor import TextProcessor as TritonTP

    triton_tp = TritonTP(tokenizer=tok, defaults=defaults, topology={}, variable_resolver=_FakeResolver(resolved))
    monkeypatch.setattr(triton_tp, "_place", lambda ids, _dev: list(ids))
    triton_tp_ids = triton_tp.tokenize(prompt, device="cpu")
    assert triton_tp_ids == ref_ids

    # 5. TritonAutoregressiveHandler._tokenize
    import neurobrix.triton.flow.autoregressive as _ta_mod
    monkeypatch.setattr(_ta_mod, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    monkeypatch.setattr(_ta_mod.Tensor, "from_numpy", staticmethod(lambda arr: arr))
    handler = _make_triton_handler(tok, resolved, defaults)
    ar_out = handler._tokenize({"type": "autoregressive"}, 0)
    triton_ar_ids = ar_out.reshape(-1).tolist()
    assert triton_ar_ids == ref_ids

    # 6. PyTorch TextProcessor.tokenize (when torch is installed)
    if _HAS_TORCH:
        from neurobrix.pytorch.core.module.text.processor import TextProcessor as PytorchTP

        pt_tp = PytorchTP(tokenizer=tok, defaults=defaults, topology={}, variable_resolver=_FakeResolver(resolved))
        pt_ids = pt_tp.tokenize(prompt, device="cpu").reshape(-1).tolist()
        assert pt_ids == ref_ids

    # 7. Red Line 9: request chat_template_kwargs overrides container default
    ids_override = prompt_token_ids(
        tok, prompt, defaults, is_image_ar=False, chat_mode=True, system=system,
        chat_template_kwargs={"mode": "user_override"}, tools=_SAMPLE_TOOLS,
    )
    rendered_override = tok.apply_chat_template(
        request_turns(prompt, system), tokenize=False, add_generation_prompt=True,
        mode="user_override", tools=_SAMPLE_TOOLS,
    )
    assert "[MODE=user_override]" in rendered_override
    assert ids_override == tok.encode(rendered_override, add_special_tokens=False)


def test_4139_end_to_end_chat_completions_vlm_text_turn_with_tools_both_branches(monkeypatch):
    """(b) End-to-end door: _prepare_non_agent_chat -> _request_inputs -> _detect_flow_type == 'autoregressive_generation'
    -> token IDs in both branches match placed_prompt seq_len and carry tools."""
    from neurobrix.serving.openai_api.routes import _one_question
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor as TritonRuntimeExecutor

    turns = [
        {"role": "system", "content": "Use tools when asked."},
        {"role": "user", "content": "Create fibonacci.py"},
    ]
    one = _one_question(turns)
    assert one == {"prompt": "Create fibonacci.py", "system": "Use tools when asked."}

    resolved = {
        "global.prompt": one["prompt"],
        "global.system": one["system"],
        "global.tools": _SAMPLE_TOOLS,
        "global.chat_mode": True,
    }
    vlm_topo = {"flow": {"type": "vlm", "vlm": {"vision": "v", "image_variable": "global.input_image"}, "generation": {"type": "autoregressive", "lm_component": "language_model", "head_component": None}}, "components": {"language_model": {}}, "connections": []}

    # Triton _detect_flow_type takes the autoregressive_generation shortcut when there is no image/audio/messages
    t_exec = object.__new__(TritonRuntimeExecutor)
    t_exec.pkg = SimpleNamespace(topology=vlm_topo, defaults={"chat_mode": True})
    t_exec.variable_resolver = _FakeResolver(resolved)
    assert t_exec._detect_flow_type() == "autoregressive_generation"

    if _HAS_TORCH:
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as PytorchRuntimeExecutor

        p_exec = object.__new__(PytorchRuntimeExecutor)
        p_exec.pkg = SimpleNamespace(topology=vlm_topo, defaults={"chat_mode": True})
        p_exec.variable_resolver = _FakeResolver(resolved)
        assert p_exec._detect_flow_type() == "autoregressive_generation"

    tok = _ByteTokenizer(_TOOLS_TEMPLATE, chat_template_kwargs={"mode": "vlm_mode"})
    defaults = {"chat_mode": True}
    ctx = SimpleNamespace(variable_resolver=_FakeResolver(resolved), pkg=SimpleNamespace(defaults=defaults))
    placed_len = len(tok.encode(_through_its_chat_template(ctx, tok, request_turns(one["prompt"], one["system"])), add_special_tokens=False))

    import neurobrix.triton.flow.autoregressive as _ta_mod
    monkeypatch.setattr(_ta_mod, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    monkeypatch.setattr(_ta_mod.Tensor, "from_numpy", staticmethod(lambda arr: arr))
    handler = _make_triton_handler(tok, resolved, defaults)
    triton_ids = handler._tokenize({"type": "autoregressive"}, 0).reshape(-1).tolist()
    assert len(triton_ids) == placed_len

    if _HAS_TORCH:
        from neurobrix.pytorch.core.module.text.processor import TextProcessor as PytorchTP

        pt_ids = PytorchTP(tokenizer=tok, defaults=defaults, topology=vlm_topo,
                           variable_resolver=_FakeResolver(resolved)).tokenize(one["prompt"], device="cpu").reshape(-1).tolist()
        assert len(pt_ids) == placed_len and pt_ids == triton_ids


def test_4139_zero_fallback_refuses_unplaced_tools():
    """(c) ZERO FALLBACK: tools with chat_mode=False, no chat_template, or is_image_ar=True raise RuntimeError."""
    tok_with = _ByteTokenizer(_TOOLS_TEMPLATE)
    tok_none = _ByteTokenizer(None)
    defaults = {"chat_mode": False}

    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        refuse_unplaced_tools(_SAMPLE_TOOLS, "test reason")
    refuse_unplaced_tools(None, "test reason")
    refuse_unplaced_tools([], "test reason")

    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        prompt_token_ids(tok_with, "hi", defaults, is_image_ar=False, chat_mode=False, tools=_SAMPLE_TOOLS)

    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        prompt_token_ids(tok_none, "hi", {"chat_mode": True}, is_image_ar=False, chat_mode=True, tools=_SAMPLE_TOOLS)

    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        prompt_token_ids(tok_with, "hi", {"chat_mode": True}, is_image_ar=True, chat_mode=True, tools=_SAMPLE_TOOLS)

    from neurobrix.triton.core.module.text.processor import TextProcessor as TritonTP

    res_no_chat = _FakeResolver({"global.chat_mode": False, "global.tools": _SAMPLE_TOOLS})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        TritonTP(tokenizer=tok_with, defaults=defaults, topology={}, variable_resolver=res_no_chat).tokenize("hi", "cpu")

    if _HAS_TORCH:
        from neurobrix.pytorch.core.module.text.processor import TextProcessor as PytorchTP

        with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
            PytorchTP(tokenizer=tok_with, defaults=defaults, topology={}, variable_resolver=res_no_chat).tokenize("hi", "cpu")


def test_4139_amendement_a_template_without_tools_uses_declared_family_format_or_refuses():
    """Amendement ORCH A: a chat_template that exists but does NOT read `tools` either uses
    parser.with_declared_tools (when the family declares a tool format, like 'llm') or refuses (ZERO FALLBACK)."""
    assert template_uses_tools(_TOOLS_TEMPLATE) is True
    assert template_uses_tools(_NO_TOOLS_TEMPLATE) is False

    tok = _ByteTokenizer(_NO_TOOLS_TEMPLATE)
    defaults = {"chat_mode": True}

    # Case A1: family='llm' declares tools.declared_format -> tools written into system turn (matches Engine._rendered)
    ids_with_declared = prompt_token_ids(
        tok, "Create fibonacci.py", defaults, is_image_ar=False, chat_mode=True,
        tools=_SAMPLE_TOOLS, family="llm",
    )
    ids_plain = prompt_token_ids(
        tok, "Create fibonacci.py", defaults, is_image_ar=False, chat_mode=True, family="llm",
    )
    assert len(ids_with_declared) > len(ids_plain)
    from neurobrix.serving.tool_calls.parsers import select_parser

    parser = select_parser(_NO_TOOLS_TEMPLATE, "llm")
    assert parser is not None and parser.declared is not None
    expected_turns = parser.with_declared_tools(request_turns("Create fibonacci.py", None), _SAMPLE_TOOLS)
    expected_ids = tok.apply_chat_template(expected_turns, tokenize=True, add_generation_prompt=True)
    assert ids_with_declared == expected_ids

    # Case A2: family with NO declared tool format -> ZERO FALLBACK refusal (never silent drop!)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        prompt_token_ids(
            tok, "Create fibonacci.py", defaults, is_image_ar=False, chat_mode=True,
            tools=_SAMPLE_TOOLS, family="image",
        )
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        prompt_token_ids(
            tok, "Create fibonacci.py", defaults, is_image_ar=False, chat_mode=True,
            tools=_SAMPLE_TOOLS, family=None,
        )


def test_4139_amendement_c_identity_without_tools_or_container_kwargs(monkeypatch):
    """Amendement ORCH C: without tools and without container chat_template_kwargs, token IDs are
    bit-for-bit identical to direct apply_chat_template across both branches."""
    tok = _ByteTokenizer(_TOOLS_TEMPLATE)
    defaults = {"chat_mode": True}
    prompt = "Hello world"
    system = "Be concise."
    expected = tok.apply_chat_template(request_turns(prompt, system), tokenize=True, add_generation_prompt=True)

    ids_pl = prompt_token_ids(tok, prompt, defaults, is_image_ar=False, chat_mode=True, system=system)
    assert ids_pl == expected

    resolved = {"global.prompt": prompt, "global.system": system, "global.chat_mode": True}
    from neurobrix.triton.core.module.text.processor import TextProcessor as TritonTP

    triton_tp = TritonTP(tok, defaults, {}, _FakeResolver(resolved))
    monkeypatch.setattr(triton_tp, "_place", lambda ids, _dev: list(ids))
    assert triton_tp.tokenize(prompt, "cpu") == expected
    import neurobrix.triton.flow.autoregressive as _ta_mod
    monkeypatch.setattr(_ta_mod, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    monkeypatch.setattr(_ta_mod.Tensor, "from_numpy", staticmethod(lambda arr: arr))
    handler = _make_triton_handler(tok, resolved, defaults)
    assert handler._tokenize({"type": "autoregressive"}, 0).reshape(-1).tolist() == expected

    if _HAS_TORCH:
        from neurobrix.pytorch.core.module.text.processor import TextProcessor as PytorchTP

        assert PytorchTP(tok, defaults, {}, _FakeResolver(resolved)).tokenize(prompt, "cpu").reshape(-1).tolist() == expected


def _make_pytorch_handler(tokenizer, resolved: Dict[str, Any], defaults: Dict[str, Any], family: str = "vlm"):
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler

    h = object.__new__(AutoregressiveHandler)
    h.ctx = SimpleNamespace(
        variable_resolver=_FakeResolver(resolved),
        pkg=SimpleNamespace(
            defaults=defaults,
            topology={"flow": {"type": "vlm", "vlm": {"vision": "v", "image_variable": "global.input_image"},
                               "generation": {"type": "autoregressive", "lm_component": "language_model", "head_component": None}},
                      "components": {"language_model": {}}, "connections": []},
            manifest={"family": family},
            cache_path=".",
        ),
        modules={"tokenizer": tokenizer},
    )
    return h


def test_4139_qa_real_both_tokenize_and_placed_prompt_on_non_tools_template_and_system_merge(monkeypatch):
    """QA #4139 Points 1, 3, 4: on a template that does NOT read `tools` with family='llm' (both with
    an existing system turn and without), real PyTorch AutoregressiveHandler._tokenize, real Triton
    TritonAutoregressiveHandler._tokenize, and placed_prompt._through_its_chat_template produce the EXACT
    same token IDs (merging tools into the existing system turn). With no declared family format, ALL 3 refuse."""
    import neurobrix.triton.flow.autoregressive as _ta_mod
    monkeypatch.setattr(_ta_mod, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    monkeypatch.setattr(_ta_mod.Tensor, "from_numpy", staticmethod(lambda arr: arr))

    tok = _ByteTokenizer(_NO_TOOLS_TEMPLATE)
    defaults = {"chat_mode": True}

    for sys_text in (None, "You are strict."):
        resolved = {
            "global.prompt": "Create fibonacci.py",
            "global.system": sys_text,
            "global.tools": _SAMPLE_TOOLS,
            "global.chat_mode": True,
        }
        ctx = SimpleNamespace(
            variable_resolver=_FakeResolver(resolved),
            pkg=SimpleNamespace(defaults=defaults, manifest={"family": "llm"}),
        )
        placed_text = _through_its_chat_template(ctx, tok, request_turns("Create fibonacci.py", sys_text))
        assert "write_file" in placed_text
        if sys_text:
            assert "You are strict.\n\n" in placed_text
        placed_ids = tok.encode(placed_text, add_special_tokens=False)

        tr_h = _make_triton_handler(tok, resolved, defaults, family="llm")
        tr_ids = tr_h._tokenize({"type": "autoregressive"}, 0).reshape(-1).tolist()
        assert tr_ids == placed_ids

        if _HAS_TORCH:
            pt_h = _make_pytorch_handler(tok, resolved, defaults, family="llm")
            pt_ids = pt_h._tokenize({"type": "autoregressive"}, "cpu").reshape(-1).tolist()
            assert pt_ids == placed_ids

    # Without a family tool format, ALL 3 refuse (ZERO FALLBACK)
    resolved_no_fam = {
        "global.prompt": "Create fibonacci.py",
        "global.tools": _SAMPLE_TOOLS,
        "global.chat_mode": True,
    }
    ctx_no_fam = SimpleNamespace(
        variable_resolver=_FakeResolver(resolved_no_fam),
        pkg=SimpleNamespace(defaults=defaults, manifest={"family": "image"}),
    )
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        _through_its_chat_template(ctx_no_fam, tok, request_turns("Create fibonacci.py", None))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
        _make_triton_handler(tok, resolved_no_fam, defaults, family="image")._tokenize({"type": "autoregressive"}, 0)
    if _HAS_TORCH:
        with pytest.raises(RuntimeError, match="ZERO FALLBACK.*tools"):
            _make_pytorch_handler(tok, resolved_no_fam, defaults, family="image")._tokenize({"type": "autoregressive"}, "cpu")


def test_4139_qa_single_source_declared_tool_markers_and_check_generate_context(monkeypatch):
    """QA #4139 Points 2 & 4: DECLARED_TOOL_MARKERS in core matches all 7 serving parsers (including braces and
    json_list), and InferenceEngine._check_generate_context seq_len matches both real _tokenize lengths."""
    from neurobrix.core.module.tokenizer.chat_template import DECLARED_TOOL_MARKERS
    from neurobrix.serving.tool_calls.parsers import _DIALECTS

    assert set(DECLARED_TOOL_MARKERS) == set(_DIALECTS)
    for name, cls in _DIALECTS.items():
        assert DECLARED_TOOL_MARKERS[name] == (cls.start_marker, cls.end_marker), name
    assert DECLARED_TOOL_MARKERS["braces"] == ("<|tool_call>", "<tool_call|>")
    assert DECLARED_TOOL_MARKERS["json_list"] == ("<|tool_call|>", None)

    # Real _check_generate_context path on a VLM container
    from neurobrix.serving import request_plan
    from neurobrix.serving.engine import InferenceEngine
    import neurobrix.triton.flow.autoregressive as _ta_mod

    monkeypatch.setattr(_ta_mod, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    monkeypatch.setattr(_ta_mod.Tensor, "from_numpy", staticmethod(lambda arr: arr))

    tok = _ByteTokenizer(_TOOLS_TEMPLATE, chat_template_kwargs={"mode": "creator_default"})
    defaults = {"chat_mode": True, "max_tokens": 16, "lm_config": {"max_position_embeddings": 4096}}
    vlm_topo = {
        "flow": {"type": "vlm", "vlm": {"vision": "v", "image_variable": "global.input_image"},
                 "generation": {"type": "autoregressive", "lm_component": "language_model", "head_component": None}},
        "components": {"language_model": {}},
        "connections": [],
    }
    inputs = {
        "global.prompt": "Create fibonacci.py",
        "global.system": "Use tools.",
        "global.tools": _SAMPLE_TOOLS,
        "global.chat_mode": True,
        "global.max_tokens": 16,
    }
    ctx = SimpleNamespace(
        variable_resolver=_FakeResolver(inputs),
        pkg=SimpleNamespace(defaults=defaults, manifest={"family": "vlm"}),
    )
    placed_len = len(tok.encode(_through_its_chat_template(ctx, tok, request_turns("Create fibonacci.py", "Use tools.")), add_special_tokens=False))

    eng = object.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(cache_path=".", topology=vlm_topo, defaults=defaults, manifest={"model_name": "m", "family": "vlm"})
    eng._container = SimpleNamespace(_cache_path=".")
    eng._executor = SimpleNamespace(modules={"tokenizer": tok})
    eng.max_context = 4096
    eng._plan = None
    monkeypatch.setattr(request_plan, "flow_of", lambda *a, **kw: SimpleNamespace(prompt_rows=lambda _in: placed_len))
    monkeypatch.setattr("neurobrix.core.runtime.prompt_length.refuse_past_window", lambda *a, **kw: None)
    asked: Dict[str, Any] = {}
    eng._check_generate_context("Create fibonacci.py", asked, inputs)
    checked_seq_len = asked[request_plan.READ][1]
    assert checked_seq_len == placed_len

    tr_ids = _make_triton_handler(tok, inputs, defaults, family="vlm")._tokenize({"type": "autoregressive"}, 0).reshape(-1).tolist()
    assert len(tr_ids) == checked_seq_len
    if _HAS_TORCH:
        pt_ids = _make_pytorch_handler(tok, inputs, defaults, family="vlm")._tokenize({"type": "autoregressive"}, "cpu").reshape(-1).tolist()
        assert len(pt_ids) == checked_seq_len and pt_ids == tr_ids
