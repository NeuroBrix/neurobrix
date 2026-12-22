"""The pytorch vlm flow keeps its decode context in a pre-allocated buffer, as its triton twin does.

Port of the triton flow's `_ContextEmbedsBuffer` (tests/unit/triton/test_vlm_prealloc_context.py): the
context is written once into a `[B, init_len + max_tokens, D]` buffer and each new token embed lands in its
slice, so a decode step no longer copies the whole context with `torch.cat`. The bytes the LM reads are the
bytes the cat built, step by step.
"""
from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest
import torch

from neurobrix.pytorch.core.flow import vlm as vlm_mod
from tests.unit.tokenizer_facts import runner
from tests.unit.vlm_container import front_end


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_buffer_reads_the_bytes_a_cat_of_the_whole_context_builds(dtype) -> None:
    gen = torch.Generator().manual_seed(7)
    initial = torch.randn(1, 5, 8, generator=gen).to(dtype)
    tokens = [torch.randn(1, 1, 8, generator=gen).to(dtype) for _ in range(6)]

    buf = vlm_mod._ContextEmbedsBuffer(initial.clone(), max_tokens=6)
    ref = initial.clone()
    for tok in tokens:
        assert buf.seq_len == ref.shape[1]
        assert buf.view().dtype == dtype
        assert torch.equal(buf.view(), ref)
        assert torch.equal(buf.last(), ref[:, -1:, :])
        buf.append(tok.clone())
        ref = torch.cat([ref, tok], dim=1)

    assert buf.seq_len == 11
    assert torch.equal(buf.view(), ref)


def test_the_buffer_refuses_a_token_past_its_decode_bound_and_a_negative_bound() -> None:
    buf = vlm_mod._ContextEmbedsBuffer(torch.zeros(1, 3, 4), max_tokens=1)
    buf.append(torch.ones(1, 1, 4))
    with pytest.raises(ValueError, match="capacity 4 exceeded"):
        buf.append(torch.ones(1, 1, 4))
    with pytest.raises(ValueError, match="non-negative"):
        vlm_mod._ContextEmbedsBuffer(torch.zeros(1, 3, 4), max_tokens=-1)


def _decode_loops(tree: ast.AST):
    """Every `for ... in range(max_tokens)` loop of the module."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                and getattr(node.iter.func, "id", None) == "range"
                and any(getattr(a, "id", None) == "max_tokens" for a in node.iter.args)):
            yield node


def test_no_decode_loop_of_the_flow_cats_the_whole_context_per_token() -> None:
    tree = ast.parse(inspect.getsource(vlm_mod))
    loops = list(_decode_loops(tree))
    assert len(loops) == 4, "the four decode loops (vlm, staged splice, mrope masked splice, patch positions)"
    for loop in loops:
        rebuilt = [n for n in ast.walk(loop)
                   if isinstance(n, ast.Name) and n.id == "context_embeds" and isinstance(n.ctx, ast.Store)]
        assert not rebuilt, f"decode loop at line {loop.lineno} rebuilds context_embeds per token"
        cats = [n for n in ast.walk(loop)
                if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "cat"
                and any(isinstance(m, ast.Name) and m.id in ("context_embeds", "_ctx_buf")
                        for a in n.args for m in ast.walk(a))]
        assert not cats, f"decode loop at line {loop.lineno} cats the whole context per token"
        appends = [n for n in ast.walk(loop)
                   if isinstance(n, ast.Attribute) and n.attr == "append"
                   and getattr(n.value, "id", None) == "_ctx_buf"]
        assert len(appends) == 1, f"decode loop at line {loop.lineno} appends each token once"


# The decode loops themselves, run through stubs over torch tensors (copies of the triton twin's loop tests,
# tests/unit/triton/test_vlm_prealloc_context.py): each loop runs 4 steps with the KV cache both ways, the spy
# counts every torch.cat on the embeds (positions are long tensors and stay out of the count), and the embeds
# the LM is fed at each step are the bytes the cat of the prompt and the generated tokens builds. A cat is a decode
# loop's when it comes after the prefill forward (the vlm form assembles its prompt context with one cat before the
# loop, once per request).

_REAL_CAT = torch.cat
_HIDDEN = 4
_PROMPT_IDS = [1, 2, 3]
_STEP_TOKENS = [11, 12, 13, 2]          # 2 is eos_token_id: sampled, never appended


def _embed_rows(ids) -> torch.Tensor:
    """Row j of the stub embedding is `10 * ids[j] + arange(H)`: every token's embed is distinct."""
    return torch.stack([torch.arange(_HIDDEN, dtype=torch.float32) + 10.0 * float(i) for i in ids]).unsqueeze(0)


def _reference_contexts():
    """The whole context the cat form built before each step: the prompt, then one generated token more per step."""
    ctx = _embed_rows(_PROMPT_IDS)
    refs = [ctx]
    for tok in _STEP_TOKENS[:-1]:
        ctx = _REAL_CAT([ctx, _embed_rows([tok])], dim=1)
        refs.append(ctx)
    return refs


def _setup_vlm_decode_harness(monkeypatch, tmp_path, kv_cached: bool, lm_tensors: dict, vlm_cfg: dict, mode=None):
    """Shared card-less monkeypatches and stub VLMEngine for decode-loop tests."""
    from neurobrix.core.flow import decoder_cache as dc_mod
    from neurobrix.core.module import sampling_contract as sc_mod
    from neurobrix.pytorch.core.module.autoregressive import samplers as samplers_mod

    cat_calls = []
    fed = []

    def _spy_cat(parts, dim=0, **kw):
        parts = list(parts)
        cat_calls.append((tuple(p.dtype for p in parts), tuple(tuple(p.shape) for p in parts), dim, len(fed)))
        return _REAL_CAT(parts, dim=dim, **kw)

    monkeypatch.setattr(torch, "cat", _spy_cat)
    monkeypatch.setattr(vlm_mod, "release_flow_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr(vlm_mod, "decode_stop", SimpleNamespace(requested=lambda _n: False))
    monkeypatch.setattr(vlm_mod, "decode_progress", SimpleNamespace(emit=lambda *_a, **_kw: None))
    monkeypatch.setattr(vlm_mod, "_maybe_log_topk", lambda *_a, **_kw: None)
    # The tap rows a speech leg reads: long rows, so their join stays out of the embeds' cat count.
    monkeypatch.setattr(vlm_mod, "keep_hidden_tap",
                        lambda rows, _res, _lm, whole: rows.keep(torch.zeros(1, 1, 1, dtype=torch.long), whole))
    monkeypatch.setattr(samplers_mod, "CombinedSampler", lambda _cfg: SimpleNamespace())
    monkeypatch.setattr(sc_mod, "enforce_sampling_support", lambda *_a, **_kw: None)

    step_tokens = iter(_STEP_TOKENS)
    monkeypatch.setattr(samplers_mod, "sample_next_id", lambda *_a, **_kw: next(step_tokens))

    class _FakeCache:
        def reset_for_new_sequence(self):
            pass

        def set_decode_mode(self, *_a, **_kw):
            pass

        def update_position_offset(self, *_a, **_kw):
            pass

        def end_request(self):
            pass

    monkeypatch.setattr(dc_mod, "open_decoder_cache", lambda *_a, **_kw: _FakeCache() if kv_cached else None)

    front_end(tmp_path)
    eng = vlm_mod.VLMEngine.__new__(vlm_mod.VLMEngine)
    resolved = {
        "global.prompt": "hello",
        "global.max_tokens": 4,
    }
    if mode is not None:
        resolved["global.mode"] = mode
    flow = {"vlm": vlm_cfg}
    if mode == "audio":
        flow["speech"] = {"condition_type": "thinker_tap"}
    eng.ctx = SimpleNamespace(
        variable_resolver=SimpleNamespace(resolved=resolved, get=lambda k, d=None: resolved.get(k, d),
                                          resolve_all=lambda: resolved),
        pkg=SimpleNamespace(
            cache_path=tmp_path,
            manifest={},
            topology={"flow": flow},
            defaults={
                "max_tokens": 4,
                "lm_config": {},
                "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0,
            },
        ),
        executors={"lm": SimpleNamespace(_dag={"tensors": lm_tensors})},
        modules={"tokenizer": runner(eos_token_id=2, unk_token_id=0)},
        persistent_mode=True,
        primary_device="cpu",
        compute_dtype={"lm": torch.float32}.__getitem__,
    )

    eng._tokenize_with_placeholder_run = lambda *_a, **_kw: (list(_PROMPT_IDS), 0, 0)
    eng._tokenize_text_only = lambda *_a, **_kw: list(_PROMPT_IDS)
    eng._build_masked_splice_ids = lambda *_a, **_kw: (list(_PROMPT_IDS), (0, 0), (0, 0))
    eng._ensure_weights_loaded = lambda *_a, **_kw: None
    eng._get_embed_weight = lambda *_a, **_kw: None
    eng._embed_fn = lambda *_a, **_kw: _embed_rows
    eng._execute_component = lambda *_a, **_kw: fed.append(resolved["inputs_embeds"].clone())
    eng._get_component_output = lambda *_a, **_kw: torch.zeros(1, 1, _HIDDEN)
    eng._compute_logits = lambda *_a, **_kw: torch.zeros(1, 1, 32)
    return eng, resolved, cat_calls, fed


def _assert_the_loop_fed_the_cat_bytes_without_a_cat(resolved, cat_calls, fed, kv_cached: bool) -> None:
    assert resolved["global.generated_token_ids"] == _STEP_TOKENS
    embed_cats = [c for c in cat_calls if c[3] >= 1 and any(dt.is_floating_point for dt in c[0])]
    assert embed_cats == [], f"the decode loop cat the embeds: {embed_cats}"
    observed_feed_shapes = [tuple(t.shape) for t in fed]
    observed_first_values = [float(t[0, 0, 0]) for t in fed]
    assert observed_feed_shapes == ([(1, 3, 4), (1, 1, 4), (1, 1, 4), (1, 1, 4)] if kv_cached
                                    else [(1, 3, 4), (1, 4, 4), (1, 5, 4), (1, 6, 4)])
    assert observed_first_values == ([10.0, 110.0, 120.0, 130.0] if kv_cached else [10.0, 10.0, 10.0, 10.0])
    for step, (got, ref) in enumerate(zip(fed, _reference_contexts())):
        want = ref[:, -1:, :] if (kv_cached and step > 0) else ref
        assert torch.equal(got, want), f"step {step}: the fed embeds differ from the cat reference"


@pytest.mark.parametrize("kv_cached", [False, True])
def test_execute_staged_splice_decode_loop_makes_zero_cat_calls(monkeypatch, tmp_path, kv_cached) -> None:
    """Driving VLMEngine._execute_staged_splice over 4 decode steps makes 0 torch.cat calls on the embeds."""
    vlm_cfg = {"lm_component": "lm", "preprocessing": {"text": {}}, "logits_source": "lm_head"}
    eng, resolved, cat_calls, fed = _setup_vlm_decode_harness(
        monkeypatch, tmp_path, kv_cached, {"input::position_ids": {"shape": [1, 1]}}, vlm_cfg)
    out = eng._execute_staged_splice(vlm_cfg)

    assert isinstance(out, dict)
    _assert_the_loop_fed_the_cat_bytes_without_a_cat(resolved, cat_calls, fed, kv_cached)


@pytest.mark.parametrize("kv_cached", [False, True])
def test_execute_decode_loop_makes_zero_cat_calls(monkeypatch, tmp_path, kv_cached) -> None:
    """Driving VLMEngine.execute over 4 decode steps makes 0 torch.cat calls on the embeds, and the context it hands
    the speech leg is the cat of the prompt and the generated embeds (the last, eos, token excepted)."""
    from neurobrix.pytorch.core.flow import speech as speech_mod

    vlm_cfg = {
        "vision_component": "vision",
        "lm_component": "lm",
        "image_token_id": 99,
        "spatial_merge_size": 2,
        "logits_source": "lm_head",
    }
    handed = []

    class _SpeechLegSpy:
        def __init__(self, _engine):
            pass

        def run(self, payload):
            handed.append(payload)

    monkeypatch.setattr(speech_mod, "SpeechLeg", _SpeechLegSpy)
    eng, resolved, cat_calls, fed = _setup_vlm_decode_harness(
        monkeypatch, tmp_path, kv_cached, {"input::position_ids": {"shape": [1, 1]}}, vlm_cfg, mode="audio")
    out = eng.execute()

    assert isinstance(out, dict)
    _assert_the_loop_fed_the_cat_bytes_without_a_cat(resolved, cat_calls, fed, kv_cached)
    assert len(handed) == 1, "the speech leg runs once, after the decode"
    assert handed[0]["generated_ids"] == _STEP_TOKENS
    assert torch.equal(handed[0]["context_embeds"], _reference_contexts()[-1]), \
        "the speech leg reads the prompt and every appended token"


@pytest.mark.parametrize("kv_cached", [False, True])
def test_execute_mrope_masked_splice_decode_loop_makes_zero_cat_calls(monkeypatch, tmp_path, kv_cached) -> None:
    """Driving VLMEngine._execute_mrope_masked_splice over 4 decode steps makes 0 torch.cat calls on the embeds."""
    vlm_cfg = {
        "lm_component": "lm",
        "spatial_merge_size": 2,
        "logits_source": "lm_head",
    }
    lm_tensors = {
        "input::inputs_embeds": {"shape": [1, 1, 4]},
        "input::position_ids": {"shape": [3, 1, 1]},
        "input::image_pos_masks": {"shape": [1, 1, 4]},
        "input::image_embeds": {"shape": [1, 4]},
        "input::audio_pos_masks": {"shape": [1, 1, 4]},
        "input::audio_embeds": {"shape": [1, 4]},
    }
    eng, resolved, cat_calls, fed = _setup_vlm_decode_harness(monkeypatch, tmp_path, kv_cached, lm_tensors, vlm_cfg)
    out = eng._execute_mrope_masked_splice(vlm_cfg)

    assert isinstance(out, dict)
    _assert_the_loop_fed_the_cat_bytes_without_a_cat(resolved, cat_calls, fed, kv_cached)
