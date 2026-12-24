"""Tests for #3871 Part A:
1. Dynamic chat template variables across CLI (--template-arg), warm client, HTTP, and audio_llm/vlm.
2. Surviving mutants & dues from #3857 (mut2.py) and #3842 (m551c.py).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import types

import pytest


# ---------------------------------------------------------------------------
# Part 1: Chat template variables across all 3 doors + 65 containers
# ---------------------------------------------------------------------------

def test_part1_parse_template_args_types_and_conflicts():
    from neurobrix.core.module.tokenizer.chat_template import (
        parse_template_args,
        resolve_template_kwargs,
        template_args_of,
    )

    parsed = parse_template_args(["preserve_thinking=true", "level=3", 'label="3"', "reasoning_effort=high"])
    assert parsed["preserve_thinking"] is True
    assert parsed["level"] == 3 and isinstance(parsed["level"], int)
    assert parsed["label"] == "3" and isinstance(parsed["label"], str)
    assert parsed["reasoning_effort"] == "high"

    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_template_args(["no_equals"])
    with pytest.raises(ValueError, match="more than once"):
        parse_template_args(["a=1", "a=2"])

    def asked(*given, **options):
        return template_args_of(types.SimpleNamespace(template_args=list(given), **options))
    for given, option, named in (("enable_thinking=false", {"thinking": False}, "--thinking.*enable_thinking"),
                                 ("clear_thinking=false", {"clear_thinking": True}, "--clear-thinking.*clear_thinking"),
                                 ("documents=[]", {"documents": "/tmp/d.json"}, "--documents.*documents"),
                                 ("controls={}", {"citations": True}, "--citations.*controls"),
                                 ("controls={}", {"hallucinations": True}, "--hallucinations.*controls"),
                                 ("reasoning_effort=low", {"reasoning_effort": "low"}, "--reasoning-effort.*reasoning_effort")):
        with pytest.raises(ValueError, match=named):
            asked(given, **option)
    assert asked("controls={}", citations=False, hallucinations=False, thinking=None) == {"controls": {}}
    assert asked("x=1", reasoning_effort="low", thinking=True) == {"x": 1, "reasoning_effort": "low"} and asked() == {}

    tpl = "{% if preserve_thinking %}<keep>{% endif %}{% if reasoning_effort %}[{{ reasoning_effort }}]{% endif %}{{ messages[0].content }}"
    cleaned, notes = resolve_template_kwargs(
        {"preserve_thinking": True, "reasoning_effort": "high", "unknown_var": 123},
        tpl,
    )
    assert cleaned == {"preserve_thinking": True, "reasoning_effort": "high"}
    assert len(notes) == 1 and "unknown_var" in notes[0] and "ignored" in notes[0]

    for reserved in ("messages", "tools", "bos_token", "add_generation_prompt"):
        with pytest.raises(ValueError, match="reserved"):
            resolve_template_kwargs({reserved: "x"}, tpl)


def test_part1_rendered_text_matches_creator_and_plan_counts_it(tmp_path):
    from neurobrix.core.module.tokenizer.chat_template import environment
    from neurobrix.core.runtime.prompt_length import prompt_token_ids, run_prompt_tokens

    # Exercise every real template variable family found across the 65 containers
    templates_and_vars = [
        ("{% if preserve_thinking %}PRESERVE{% endif %}{{ messages[0].content }}", {"preserve_thinking": True}, "PRESERVE"),
        ("{% if reasoning_effort %}EFFORT={{ reasoning_effort }}{% endif %}{{ messages[0].content }}", {"reasoning_effort": "high"}, "EFFORT=high"),
        ("{% if thinking %}THINK{% endif %}{{ messages[0].content }}", {"thinking": True}, "THINK"),
        ("{% if clear_thinking %}CLEAR{% endif %}{{ messages[0].content }}", {"clear_thinking": True}, "CLEAR"),
        ("{% if add_vision_id %}VISID{% endif %}{{ messages[0].content }}", {"add_vision_id": True}, "VISID"),
        ("{% if use_tts_template %}TTS{% endif %}{{ messages[0].content }}", {"use_tts_template": True}, "TTS"),
        ("{% for d in documents %}DOC:{{ d.text }}{% endfor %}{% if controls and controls.citations %}CITE{% endif %}{{ messages[0].content }}",
         {"documents": [{"text": "hello"}], "controls": {"citations": True}}, "DOC:helloCITE"),
    ]

    for tpl, kw, expected_substr in templates_and_vars:
        env = environment()
        creator_rendered = env.from_string(tpl).render(messages=[{"role": "user", "content": "Q"}], add_generation_prompt=True, **kw)
        assert expected_substr in creator_rendered

        class _FakeTok:
            def has_chat_template(self): return True
            def chat_template_text(self): return tpl
            def apply_chat_template(self, msgs, add_generation_prompt=True, **kwargs):
                rendered = env.from_string(tpl).render(messages=msgs, add_generation_prompt=add_generation_prompt, **kwargs)
                return [ord(c) for c in rendered]

        ids = prompt_token_ids(_FakeTok(), "Q", {"chat_mode": True}, False, True, chat_template_kwargs=kw)
        assert "".join(chr(i) for i in ids) == creator_rendered

    # Plan (run_prompt_tokens) counts the prompt WITH chat_template_kwargs
    cache = tmp_path / "c"
    cache.mkdir()
    (cache / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive", "generation": {"type": "autoregressive"}}}))
    tpl = "{% if preserve_thinking %}" + ("X" * 20) + "{% endif %}{{ messages[0].content }}"
    env = environment()
    class _LenTok:
        def has_chat_template(self): return True
        def chat_template_text(self): return tpl
        def apply_chat_template(self, msgs, add_generation_prompt=True, **kwargs):
            return [ord(c) for c in env.from_string(tpl).render(messages=msgs, add_generation_prompt=add_generation_prompt, **kwargs)]
    defaults = {"chat_mode": True, "max_tokens": 10, "lm_config": {"max_position_embeddings": 100}}
    n_without = run_prompt_tokens(cache, "hi", defaults, 10, tokenizer=_LenTok(), chat_template_kwargs={})
    n_with = run_prompt_tokens(cache, "hi", defaults, 10, tokenizer=_LenTok(), chat_template_kwargs={"preserve_thinking": True})
    assert n_with == n_without + 20


def test_part1_cli_audio_llm_documents_and_template_arg_wired():
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.chat import _chat_gen_kwargs
    from neurobrix.core.module.tokenizer.chat_template import template_args_of

    parser = create_parser()
    args = parser.parse_args(["run", "--model", "m.nbx", "--prompt", "hi", "--template-arg", "preserve_thinking=true", "--template-arg", 'tag="3"'])
    assert template_args_of(args) == {"preserve_thinking": True, "tag": "3"}

    for written in (["--template-arg", "reasoning_effort=high"], ["--reasoning-effort", "high"]):
        chat_args = parser.parse_args(["chat", "--model", "m.nbx", *written])
        assert _chat_gen_kwargs(chat_args)["chat_template_kwargs"] == {"reasoning_effort": "high"}

    # audio_llm.yml declares --documents, --citations, --hallucinations, --template-arg (granite-speech)
    audio_txt = Path("src/neurobrix/config/families/audio_llm.yml").read_text()
    for req in ("--documents", "--citations", "--hallucinations", "--template-arg"):
        assert f'flag: "{req}"' in audio_txt, f"{req} missing from audio_llm.yml"

    # HTTP _parse_chat_template_kwargs parity with defaults.chat_template_options and documents
    from neurobrix.serving.openai_api.routes import _template_kwargs_and_notes
    parsed, notes = _template_kwargs_and_notes(
        {"chat_template_kwargs": {"custom_opt": True, "documents": [{"text": "d"}], "bogus": 1}},
        "{% for d in documents %}{{ d.text }}{% endfor %}{{ messages[0].content }}",
        defaults={"chat_template_options": {"custom_opt": False}},
    )
    assert parsed == {"custom_opt": True, "documents": [{"text": "d"}]}
    assert any("bogus" in n for n in notes)



# ---------------------------------------------------------------------------
# Part 2: Surviving mutants & dues from #3857 (mut2.py) and #3842 (m551c.out)
# ---------------------------------------------------------------------------

def test_part2_3857_server_note_and_engine_note_cleared_between_turns():
    from neurobrix.serving.engine import InferenceEngine
    import neurobrix.serving.server as _srv
    InferenceDaemon = next(c for c in vars(_srv).values() if isinstance(c, type) and hasattr(c, '_call_engine'))

    # 1. InferenceEngine.chat clears _last_chat_notes on each turn (kills 'moteur notes gardees du tour d avant')
    eng = object.__new__(InferenceEngine)
    eng._family = "llm"
    eng._pkg = types.SimpleNamespace(defaults={"lm_config": {"max_position_embeddings": 1024}, "context": {"keeps": "all"}, "max_tokens": 32})
    eng._executor = types.SimpleNamespace(modules={"tokenizer": types.SimpleNamespace(
        chat_template_text=lambda: "{% for m in messages %}{{ m.content }}{% endfor %}",
        apply_chat_template=lambda msgs, **kw: [1, 2, 3],
    )})
    eng._session = None
    eng._last_chat_notes = ["stale note from turn 1"]
    eng._reach_for = lambda rf=None: (1024, "native")
    eng._ensure_yarn_for = lambda *a, **k: (None, None)
    eng._generate_from_token_ids = lambda ids, dec, kv_session=None: {"text": "ok", "tokens": [1]}
    eng._max_tokens = lambda dec: 32
    eng._decode_inputs = lambda kw: {}
    eng.chat_template_text = lambda: "{% for m in messages %}{{ m.content }}{% endfor %}"

    eng.chat("hello", chat_template_kwargs={"unknown_flag": True})
    assert any("unknown_flag" in n for n in eng._last_chat_notes)
    # Second turn without unknown kwargs must NOT keep turn 1's note
    eng.chat("hello again")
    assert eng._last_chat_notes == []

    # 2. InferenceDaemon server chat response includes "note" when _last_chat_notes is non-empty (kills 'serveur sans notes')
    dm = object.__new__(InferenceDaemon)
    dm._engine = types.SimpleNamespace(
        chat=lambda msg, **kw: "reply",
        last_chat_notes=["chat_template_kwargs 'foo' is not read by this model's chat template: ignored"],
        _session=types.SimpleNamespace(last_compaction=None, get_context_info=lambda: {}),
    )
    res = dm._call_engine("chat", {"message": "hi"})
    assert res["text"] == "reply" and "foo" in res.get("note", "")


def _make_real_wordlevel_tokenizer_dir(root: Path, chat_template: str) -> None:
    """Write a minimal real HuggingFace WordLevel tokenizer + chat_template on disk (zero monkeypatch)."""
    tdir = root / "modules" / "tokenizer"
    tdir.mkdir(parents=True, exist_ok=True)
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i, w in enumerate(["hello", "world", "sys", "think", "extra", "pad", "user", "assistant", "system",
                           "a", "b", "c", "d", "e", "f", "g", "h"], start=3):
        vocab[w] = i
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    (tdir / "tokenizer.json").write_text(json.dumps(tok_json))
    (tdir / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": None,
        "bos_token_id": 1, "eos_token_id": 2, "unk_token_id": 0, "pad_token_id": None,
        "tokenizer_class": "HFTokenizer", "padding_side": "right", "truncation_side": "right", "legacy": False, "do_lower_case": False, "added_tokens_decoder": None, "model_max_length": 128, "add_bos_token": False, "add_eos_token": False,
        "chat_template": chat_template,
    }))


def test_part2_3842_run_system_counted_and_served_thinking_counted(tmp_path):
    """Zero-monkeypatch proof via real tokenizer + real run_prompt_tokens raising ContextLengthExceeded."""
    from neurobrix.cli.commands.run import _text_prompt_tokens
    from neurobrix.core.module.tokenizer.chat_template import environment
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded
    from neurobrix.serving.engine import InferenceEngine

    tpl = "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}{% if enable_thinking %}think think think think think think think think think think think think {% endif %}"
    cache = tmp_path / "sys_c"
    cache.mkdir()
    _make_real_wordlevel_tokenizer_dir(cache, tpl)
    topo = {"flow": {"type": "autoregressive", "generation": {"type": "autoregressive"}}}
    topo_path = cache / "topology.json"
    topo_path.write_text(json.dumps(topo))
    defaults = {"chat_mode": True, "max_tokens": 2, "lm_config": {"max_position_embeddings": 12}}

    # 1. _text_prompt_tokens with real tokenizer: short prompt fits, adding long system exceeds window=12
    args_ok = types.SimpleNamespace(prompt="hello", system=None, max_tokens=2, chat_mode=True, max_context=None,
                                    thinking=False, documents=None, citations=False, hallucinations=False,
                                    rope_factor=None, template_args=None)
    n_ok = _text_prompt_tokens(args_ok, {"modules": {"tokenizer": {}}}, "llm", cache, topo_path, topo, defaults, {})
    assert n_ok <= 10
    args_long_sys = types.SimpleNamespace(**{**vars(args_ok), "system": " ".join(["sys"] * 12)})
    with pytest.raises(ContextLengthExceeded):
        _text_prompt_tokens(args_long_sys, {"modules": {"tokenizer": {}}}, "llm", cache, topo_path, topo, defaults, {})

    # 2. InferenceEngine._check_generate_context: enable_thinking=False fits, enable_thinking=True exceeds window=12
    env = environment()
    class _RealLikeTok:
        def has_chat_template(self): return True
        def chat_template_text(self): return tpl
        def apply_chat_template(self, msgs, add_generation_prompt=True, **kw):
            rendered = env.from_string(tpl).render(messages=msgs, add_generation_prompt=add_generation_prompt, **kw)
            return list(range(len(rendered.split())))

    eng = object.__new__(InferenceEngine)
    eng._family = "llm"
    eng._container = types.SimpleNamespace(_cache_path=cache)
    eng._pkg = types.SimpleNamespace(cache_path=cache, topology=topo, manifest={"modules": {"tokenizer": {}}}, defaults=defaults)
    eng._executor = types.SimpleNamespace(modules={"tokenizer": _RealLikeTok()})
    eng.session_reach = lambda rope_factor=None: (12, "native")
    eng.max_context = None
    eng._plan = None
    eng._rope_factor = None

    eng._check_generate_context("hello", {"prompt": "hello"}, {"global.prompt": "hello", "global.enable_thinking": False, "global.max_tokens": 2})
    with pytest.raises(ContextLengthExceeded):
        eng._check_generate_context("hello", {"prompt": "hello"}, {"global.prompt": "hello", "global.enable_thinking": True, "global.max_tokens": 2})


def test_part2_3842_remaining_five_mutants(tmp_path):
    """Kill all 5 remaining surviving mutants from staging/qa_3842/m551c.py with zero monkeypatch on mutated code."""
    from neurobrix.cli.commands.run import _rows_seen_or_heard
    from neurobrix.core.flow.audio_utils import tts_llm_token_ids
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded, refuse_past_window
    from neurobrix.serving.engine import InferenceEngine

    # Mutant 1: null bound read as 1 (open_bound=lambda: None vs lambda: 1)
    # At exact window (10 == 10) with asked_max_tokens=None and no default max_tokens, open_bound=None allows 10;
    # open_bound=1 would compute 10 + 1 > 10 and raise ContextLengthExceeded.
    with pytest.raises(ContextLengthExceeded) as exc_null:
        refuse_past_window(10, {"lm_config": {"max_position_embeddings": 10}, "max_tokens": None}, None)
    assert "leaves none to generate" in str(exc_null.value)
    assert "+ 1" not in str(exc_null.value)

    # Mutant 2: core audio padding dropped (tokenizer.encode(text, padding=False, ...))
    class _PadAwareTok:
        def encode(self, text, padding=True, add_special_tokens=True):
            return [1, 2, 3] if padding is False else [1, 2, 3, 0, 0]
    assert tts_llm_token_ids(_PadAwareTok(), "hello", templated=False) == [1, 2, 3]

    # Mutant 3: run: image --max-context not passed
    class _FakeFlow:
        flow = {"vlm": {"vision_component": "vision"}}
        topology = {"flow": flow}
        voice = {}
        messages = None
        sound_path = None
        def prompt_rows(self, asked):
            return 15
    args = types.SimpleNamespace(prompt="hi", system=None, language=None, thinking=None,
                                 max_tokens=2, max_context=10, rope_factor=None)
    defaults = {"lm_config": {"max_position_embeddings": 100}}
    with pytest.raises(ContextLengthExceeded):
        _rows_seen_or_heard(args, _FakeFlow(), defaults)

    # Mutant 4: served sound not given (InferenceEngine._check_generate_context forwards audio_path -> sound_path)
    cache_aud = tmp_path / "aud_c"
    cache_aud.mkdir()
    topo_aud = {"flow": {"type": "audio_llm"}}
    eng_aud = object.__new__(InferenceEngine)
    eng_aud._family = "audio_llm"
    eng_aud._container = types.SimpleNamespace(_cache_path=cache_aud)
    eng_aud._pkg = types.SimpleNamespace(cache_path=cache_aud, topology=topo_aud, manifest={"model_name": "m"},
                                         defaults={"lm_config": {"max_position_embeddings": 16}, "max_tokens": 2})
    eng_aud._executor = types.SimpleNamespace(modules={})
    eng_aud.session_reach = lambda rope_factor=None: (16, "native")
    eng_aud.max_context = None
    eng_aud._plan = None
    eng_aud._rope_factor = None
    # When sound_path is None (mutant), prompt_rows returns None and _check_generate_context silently returns None;
    # when sound_path is forwarded, _listened_rows runs and tries to read the audio/tokenizer.
    with pytest.raises(Exception):
        eng_aud._check_generate_context(
            "transcribe",
            {"prompt": "transcribe", "audio_path": str(tmp_path / "clip.wav")},
            {"global.prompt": "transcribe", "global.max_tokens": 2},
        )

    # Mutant 5: served video not given (InferenceEngine._check_generate_context forwards video_path + fps)
    cache_vid = tmp_path / "vid_c"
    cache_vid.mkdir()
    topo_vid = {"flow": {"vlm": {"vision_component": "vision"}}}
    eng_vid = object.__new__(InferenceEngine)
    eng_vid._family = "vlm"
    eng_vid._container = types.SimpleNamespace(_cache_path=cache_vid)
    eng_vid._pkg = types.SimpleNamespace(cache_path=cache_vid, topology=topo_vid, manifest={"model_name": "m"},
                                         defaults={"lm_config": {"max_position_embeddings": 16}, "max_tokens": 2})
    eng_vid._executor = types.SimpleNamespace(modules={})
    eng_vid.session_reach = lambda rope_factor=None: (16, "native")
    eng_vid.max_context = None
    eng_vid._plan = None
    eng_vid._rope_factor = None
    # Passing a nonexistent video_path raises when video_path is forwarded; if dropped (mutant), request_visual() is None
    # and does not fail on the video file.
    missing_vid = str(tmp_path / "missing_video.mp4")
    with pytest.raises(Exception) as exc_vid:
        eng_vid._check_generate_context(
            "describe",
            {"prompt": "describe", "video_path": missing_vid, "fps": 2.0},
            {"global.prompt": "describe", "global.max_tokens": 2},
        )
    assert any(k in str(exc_vid.value) for k in ("missing_video.mp4", "preprocessor_config.json"))



def test_part1_qa_block4_audio_llm_vlm_du8_du9_du15_and_both_processors(tmp_path, caplog):
    """Covers QA Blocker 4 (audio_llm + vlm), Du 8 (_check_generate_context), Du 9 (--template-arg enable_thinking),
    Du 15 (TemplateNotAnalysable), and kills the pytorch/triton TextProcessor rendering mutants."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _bind_draws
    from neurobrix.core.flow.placed_prompt import written_conversation
    from neurobrix.core.module.tokenizer.chat_template import TemplateNotAnalysable, environment, resolve_template_kwargs
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded
    from neurobrix.serving.engine import InferenceEngine

    env = environment()
    tpl = "{% for d in documents %}DOC:{{ d.text }}|{% endfor %}{% if controls and controls.citations %}CITE|{% endif %}{% if preserve_thinking %}PRESERVE|{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"

    class _CharTok:
        def has_chat_template(self): return True
        def chat_template_text(self): return tpl
        def encode(self, text, add_special_tokens=True): return [ord(c) for c in text]
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
            rendered = env.from_string(tpl).render(messages=msgs, add_generation_prompt=add_generation_prompt, **kw)
            return [ord(c) for c in rendered] if tokenize else rendered

    from tests.unit.tokenizer_facts import facts
    tok = _CharTok()
    tok.facts = facts(chat_template_kwargs=None)

    # 1. audio_llm & vlm (unified placed_prompt.written_conversation): documents, citations, --template-arg preserve_thinking=true
    class _VarRes0:
        def __init__(self, d):
            self._d = d
            self.resolved = d
        def get(self, k, default=None): return self._d.get(k, default)
    ctx_aud = types.SimpleNamespace(
        modules={"tokenizer": tok},
        variable_resolver=_VarRes0({"global.documents": [{"text": "D1"}],
                                    "global.controls": {"citations": True},
                                    "global.chat_template_kwargs": {"preserve_thinking": True}}),
        pkg=types.SimpleNamespace(defaults={"prompt_template": None}, cache_path=tmp_path),
    )
    rendered_audio, _ = written_conversation(ctx_aud, {}, [{"role": "user", "content": "transcribe"}])
    assert "DOC:D1|" in rendered_audio and "CITE|" in rendered_audio and "PRESERVE|" in rendered_audio

    # 2. vlm (placed_prompt.written_conversation): --template-arg preserve_thinking=true
    class _VarRes:
        def __init__(self, d):
            self._d = d
            self.resolved = d
        def get(self, k, default=None): return self._d.get(k, default)
    ctx = types.SimpleNamespace(
        modules={"tokenizer": tok},
        variable_resolver=_VarRes({"global.chat_template_kwargs": {"preserve_thinking": True}, "global.documents": [{"text": "V1"}]}),
        pkg=types.SimpleNamespace(defaults={"prompt_template": None}, cache_path=tmp_path),
    )
    rendered_vlm, _ = written_conversation(ctx, {}, [{"role": "user", "content": "describe"}])
    assert "PRESERVE|" in rendered_vlm and "DOC:V1|" in rendered_vlm

    # 3. Du 8: InferenceEngine._check_generate_context counts chat_template_kwargs + documents
    cache = tmp_path / "du8"
    cache.mkdir()
    topo = {"flow": {"type": "autoregressive", "generation": {"type": "autoregressive"}}}
    (cache / "topology.json").write_text(json.dumps(topo))
    eng = object.__new__(InferenceEngine)
    eng._family = "llm"
    eng._container = types.SimpleNamespace(_cache_path=cache)
    eng._pkg = types.SimpleNamespace(cache_path=cache, topology=topo, manifest={"modules": {"tokenizer": {}}},
                                     defaults={"chat_mode": True, "max_tokens": 2, "lm_config": {"max_position_embeddings": 15}})
    eng._executor = types.SimpleNamespace(modules={"tokenizer": tok})
    eng.session_reach = lambda rope_factor=None: (15, "native")
    eng.max_context = None
    eng._plan = None
    eng._rope_factor = None
    eng._check_generate_context("hi", {"prompt": "hi"}, {"global.prompt": "hi", "global.max_tokens": 2})
    with pytest.raises(ContextLengthExceeded):
        eng._check_generate_context(
            "hi", {"prompt": "hi"},
            {"global.prompt": "hi", "global.max_tokens": 2,
             "global.documents": [{"text": "0123456789"}], "global.chat_template_kwargs": {"preserve_thinking": True}},
        )

    # 4. Du 9: run --template-arg enable_thinking=false populates global.enable_thinking for sampling_contract
    parser = create_parser()
    args = parser.parse_args(["run", "--model", "m.nbx", "--prompt", "hi", "--template-arg", "enable_thinking=false"])
    inputs: dict = {}
    _bind_draws(args, inputs)
    assert inputs.get("global.enable_thinking") is False
    assert inputs["global.chat_template_kwargs"]["enable_thinking"] is False

    # 5. Du 15: resolve_template_kwargs raises TemplateNotAnalysable on broken jinja
    with pytest.raises(TemplateNotAnalysable):
        resolve_template_kwargs({"a": 1}, "{% if unclosed")

    # 6. Both TextProcessor twins (triton + pytorch) forward global.chat_template_kwargs to apply_chat_template
    from neurobrix.triton.core.module.text.processor import TextProcessor as TritonTP
    seen_tr = {}
    class _SpyTok(_CharTok):
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
            seen_tr.update(kw)
            return super().apply_chat_template(msgs, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kw)
    tp_tr = object.__new__(TritonTP)
    tp_tr._tokenizer = _SpyTok()
    tp_tr._defaults = {"chat_mode": True}
    tp_tr._resolver = _VarRes({"global.chat_template_kwargs": {"preserve_thinking": True}})
    tp_tr._place = lambda ids, dev: ids
    ids_tr = tp_tr.tokenize("hi", "cpu")
    assert seen_tr.get("preserve_thinking") is True
    assert "PRESERVE|" in "".join(chr(i) for i in ids_tr)

    # 7. Point 1 (gabarit.py case 5): sampling_contract._effective_defaults reads global.chat_template_kwargs.enable_thinking
    from neurobrix.core.module import sampling_contract as SC
    wt = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0}
    eff = SC._effective_defaults({"global.chat_template_kwargs": {"enable_thinking": False}},
                                 {"temperature": 0.6, "without_thinking": wt}, "test")
    assert eff["temperature"] == 0.7

    # 8. Point 3 (placed_prompt.written_conversation logs info note for unread template var)
    with caplog.at_level(logging.INFO, logger="neurobrix.core.flow.placed_prompt"):
        ctx_note = types.SimpleNamespace(
            modules={"tokenizer": tok},
            variable_resolver=_VarRes({"global.chat_template_kwargs": {"unread_var": 42}}),
            pkg=types.SimpleNamespace(defaults={"prompt_template": None}, cache_path=tmp_path),
        )
        written_conversation(ctx_note, {}, [{"role": "user", "content": "describe"}])
    assert any("unread_var" in rec.message for rec in caplog.records)

    # 9. Mutant 3 killer: _attach_optional_warm_kwargs forwards --template-arg
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs
    warm_args = parser.parse_args(["run", "--model", "m.nbx", "--prompt", "hi", "--template-arg", "preserve_thinking=true"])
    warm_kw: dict = {}
    _attach_optional_warm_kwargs(warm_args, warm_kw)
    assert warm_kw.get("chat_template_kwargs") == {"preserve_thinking": True}

    # 10. Mutant 1 killer: TritonAutoregressiveHandler._tokenize forwards global.chat_template_kwargs
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    seen_ta = {}
    class _SpyTokTa(_CharTok):
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
            seen_ta.update(kw)
            return super().apply_chat_template(msgs, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kw)
    h = object.__new__(TritonAutoregressiveHandler)
    h.ctx = types.SimpleNamespace(
        modules={"tokenizer": _SpyTokTa()},
        variable_resolver=_VarRes({"global.prompt": "hi", "global.chat_template_kwargs": {"preserve_thinking": True}}),
        pkg=types.SimpleNamespace(defaults={"chat_mode": True}),
    )
    try:
        h._tokenize({"type": "autoregressive"}, 0)
    except Exception:
        pass
    assert seen_ta.get("preserve_thinking") is True

    # 11. Mutant 2 killer: PyTorch TextProcessor.tokenize forwards global.chat_template_kwargs
    try:
        import torch  # noqa: F401
        from neurobrix.pytorch.core.module.text.processor import TextProcessor as PytorchTP
    except ImportError:
        PytorchTP = None
    if PytorchTP is not None:
        seen_pt = {}
        class _SpyTokPt(_CharTok):
            def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
                seen_pt.update(kw)
                return super().apply_chat_template(msgs, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kw)
        tp_pt = object.__new__(PytorchTP)
        tp_pt._tokenizer = _SpyTokPt()
        tp_pt._defaults = {"chat_mode": True}
        tp_pt._resolver = _VarRes({"global.chat_template_kwargs": {"preserve_thinking": True}})
        tp_pt._place = lambda ids, dev: ids
        ids_pt = tp_pt.tokenize("hi", "cpu")
        assert seen_pt.get("preserve_thinking") is True
        assert "PRESERVE|" in "".join(chr(i) for i in ids_pt)
