"""Regression tests for PR #286:
1. AutoregressiveHandler.execute (drain of execute_steps, which keeps @session_turn_steps) is a 0-arg call and calls kv_session.forget on failure.
2. AutoregressiveHandler._request_steps drops prefill hidden tensor before decode ends (weakref).
3. AudioLLMEngine._run_audio_ar_loop drops swapped embed_weight before loop ends (weakref).
4. DualAREngine._setup_dual_ar breaks on the first matching `inp` tensor for n_rows.
5. AudioLLMEngine.execute selects the last `autoregressive` stage.
"""
from __future__ import annotations

import gc
import importlib.util
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.unit.tokenizer_facts import runner

_HAS_TORCH = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed (torch-free lane)")

if _HAS_TORCH:
    import torch


def _make_ar_handler(monkeypatch, kv_sess=None):
    from neurobrix.pytorch.core.flow import autoregressive as ar_mod

    monkeypatch.setattr(ar_mod, "reset_recurrent_on_error", lambda _s: nullcontext())
    monkeypatch.setattr(ar_mod, "reusable_prefix", lambda matched, _rec: matched)
    monkeypatch.setattr("neurobrix.core.device_utils.sync_plan", lambda _p: None)
    monkeypatch.setattr("neurobrix.core.runtime.phase_trace.mark", lambda *_a, **_k: None)

    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"generation": {"type": "autoregressive_text"}}}, defaults={}, manifest={}),
        variable_resolver=SimpleNamespace(resolved={}),
        constraint=None,
        kv_session=kv_sess,
        kv_tier=None,
        plan=SimpleNamespace(kv_cache_plan=None),
        persistent_mode=True,
        executors={},
        modules={},
        scope=None,
        speculative="none",
    )
    noop = lambda *_a, **_k: None
    handler = ar_mod.AutoregressiveHandler(ctx, noop, noop, noop)
    handler._parse_device = lambda: "cpu"
    handler._tokenize = lambda _g, _d: torch.tensor([[10, 11]], dtype=torch.long)
    handler._unload_non_lm_weights = lambda _g: None
    handler._resolved_with_the_prefilled_ids = lambda ids: {"global.input_ids": ids}
    return handler


def test_autoregressive_execute_runs_through_session_turn_steps(monkeypatch):
    class _FakeKVSession:
        def __init__(self):
            self.forgotten = False
            self.recorded = False
            self.cache = SimpleNamespace()

        def match(self, _ids):
            return 0

        def forget(self):
            self.forgotten = True

        def record(self, *_a, **_k):
            self.recorded = True

    kv_sess = _FakeKVSession()
    handler = _make_ar_handler(monkeypatch, kv_sess=kv_sess)
    fake_session = SimpleNamespace(
        recurrent_state=None,
        kv_wrapper=None,
        prefilled_rows=2,
        padded_rows=2,
        prefill=lambda *_a, **_k: torch.zeros((1, 2, 4)),
        cleanup=lambda **_k: None,
    )
    fake_gen = SimpleNamespace(
        constraint=None,
        temperature=0.0,
        set_generation_params=lambda **_k: None,
        set_prompt_ids=lambda _ids: None,
        get_generated_tokens=lambda: [1],
    )
    fake_strat = SimpleNamespace(
        create_generator=lambda *_a: fake_gen,
        process_output=lambda *_a: None,
    )
    handler._create_session = lambda _g: fake_session
    handler._create_strategy = lambda _g, _s: fake_strat
    handler._request_steps = lambda *_a, **_kw: iter(())

    # Must be callable with 0 args because @session_turn_steps (on execute_steps) injects kv_session from self.ctx.
    out = handler.execute()
    assert "global.input_ids" in out
    assert kv_sess.recorded is True
    assert kv_sess.forgotten is False

    # And on decode failure, @session_turn_steps on execute_steps() must call kv_session.forget().
    def _boom(*_a, **_kw):
        raise RuntimeError("boom")
        yield    # a generator, as `_request_steps` is

    handler._request_steps = _boom
    with pytest.raises(RuntimeError, match="boom"):
        handler.execute()
    assert kv_sess.forgotten is True


def test_autoregressive_prefill_hidden_is_collected_before_decode_loop_ends(monkeypatch):
    handler = _make_ar_handler(monkeypatch, kv_sess=None)
    prefill_ref = None
    observed_collected_in_loop = []

    class _BoxedTensor:
        """Thin wrapper supporting weakref around a tensor-like hidden state."""
        def __init__(self, t):
            self.t = t
            self.shape = t.shape

        def __getitem__(self, item):
            return self.t[item]

    def _prefill(*_a, **_k):
        nonlocal prefill_ref
        obj = _BoxedTensor(torch.zeros((1, 4, 4)))
        prefill_ref = weakref.ref(obj)
        return obj
        yield    # a generator that returns the rows without yielding, as a one-pass prefill does

    fake_session = SimpleNamespace(
        recurrent_state=None,
        kv_wrapper=None,
        prefill_steps=_prefill,
        decode_step=lambda *_a, **_k: _BoxedTensor(torch.ones((1, 1, 4))),
        cleanup=lambda **_k: None,
    )
    class _FakeGen:
        constraint = None
        def set_generation_params(self, **_k): pass
        def set_prompt_ids(self, _ids): pass
        def get_generated_tokens(self): return [1, 2]
        def __iter__(self): return iter([0, 1])
        def sample(self, _logits, s): return torch.tensor([s + 1])
        def commit(self, _tok, s, token_id=None): return s == 1

    fake_gen = _FakeGen()

    def _get_logits(last_h, s):
        if s == 1:
            gc.collect()
            observed_collected_in_loop.append(prefill_ref() is None)
        return torch.zeros((1, 1, 8))

    fake_strat = SimpleNamespace(
        create_generator=lambda *_a: fake_gen,
        get_logits=_get_logits,
        embed_token=lambda tok, _s: tok,
        prepare_decode_input=lambda tok, _emb, _bs: (tok, None),
        process_output=lambda *_a: None,
    )
    handler._create_session = lambda _g: fake_session
    handler._create_strategy = lambda _g, _s: fake_strat

    handler.execute()
    assert observed_collected_in_loop == [True]


def test_audio_llm_old_embed_weight_is_collected_after_decoder_call_swap(monkeypatch):
    from neurobrix.pytorch.core.flow import audio_llm as al_mod

    class _Table:
        """Weakref-capable embedding table wrapper."""
        def __init__(self, val):
            self.t = torch.full((8, 4), val)

    orig_ref = None
    swapped_table = _Table(2.0)
    collected_inside_loop = []

    monkeypatch.setattr("neurobrix.pytorch.core.flow.audio_utils.preprocess_audio_input", lambda *_a: None)
    monkeypatch.setattr("neurobrix.pytorch.core.flow.audio_utils.postprocess_text_output", lambda *_a: None)
    monkeypatch.setattr("neurobrix.core.flow.decoder_cache.open_decoder_cache", lambda *_a: None)
    monkeypatch.setattr(al_mod, "log_topk", lambda *_a, **_k: None, raising=False)
    monkeypatch.setattr("neurobrix.pytorch.core.flow.decode_topk.log_topk", lambda *_a, **_k: None)
    monkeypatch.setattr("neurobrix.pytorch.core.module.autoregressive.samplers.sample_next_id", lambda *_a: 3)
    monkeypatch.setattr(al_mod, "gather_rows", lambda tbl, ids, **_k: torch.zeros((1, len(ids[0]), 4)))
    monkeypatch.setattr(al_mod.decode_stop, "requested", lambda _n: False)
    monkeypatch.setattr(al_mod.decode_progress, "record", lambda *_a: None)

    def _fake_decoder_call(_ctx, _exec_fn, _lm, current_tbl, _get_w):
        if current_tbl is not swapped_table:
            return swapped_table
        gc.collect()
        collected_inside_loop.append(orig_ref() is None)
        return current_tbl

    monkeypatch.setattr(al_mod, "decoder_call", _fake_decoder_call)

    stages = [{"component": "lm", "execution": "autoregressive"}]
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"audio": {"stages": stages}}}, defaults={}),
        variable_resolver=SimpleNamespace(resolved={}, resolve_all=lambda: {}),
        persistent_mode=True,
        primary_device="cpu",
    )
    noop = lambda *_a, **_k: None
    engine = al_mod.AudioLLMEngine(ctx, noop, noop, noop, noop)
    engine._run_audio_forward_windows = lambda *_a: None
    def _prep(*_a):
        nonlocal orig_ref
        tbl = _Table(1.0)
        orig_ref = weakref.ref(tbl)
        return "lm", "lm_head", torch.float32, "cpu", 2, None, 99, tbl, torch.zeros((1, 2, 4))

    engine._prepare_ar_decoder = _prep
    engine._get_component_output = lambda _lm: torch.zeros((1, 1, 4))
    engine._compute_logits = lambda *_a: torch.zeros((1, 1, 8))

    engine.execute()
    assert collected_inside_loop == [True]


@pytest.mark.parametrize(
    "tensors, expected_codebooks",
    [
        # the first `inp` declares no row count: refused by name (red line 23), never the old literal 11
        ({"a": {"input_name": "inp", "shape": [1, 2]}, "b": {"input_name": "inp", "shape": [1, 15, 10]}}, None),
        ({"a": {"input_name": "inp", "shape": [1, 9, 10]}, "b": {"input_name": "inp", "shape": [1, 15, 10]}}, 8),
    ],
)
def test_dual_ar_n_rows_uses_first_matching_inp_tensor(tmp_path, monkeypatch, tensors, expected_codebooks):
    from neurobrix.pytorch.core.flow.dual_ar import DualAREngine

    slow_exec = SimpleNamespace(_dag={"tensors": tensors})
    ctx = SimpleNamespace(
        nbx_path_str=str(tmp_path),
        pkg=SimpleNamespace(topology={"flow": {"type": "dual_ar",
                                               "dual_ar": {"semantic_begin_id": 1000, "modality_id": 999}}}),
        primary_device="cpu",
        variable_resolver=SimpleNamespace(resolved={"global.input_ids": torch.tensor([[1, 2]])}),
        executors={"model": slow_exec, "model.fast": SimpleNamespace()},
        modules={"tokenizer": runner()},
    )
    noop = lambda *_a, **_k: None
    engine = DualAREngine(ctx, noop, noop, noop, noop)
    engine._ensure_weights_loaded = lambda _c: None
    monkeypatch.setattr("neurobrix.core.flow.audio_utils.dual_ar_prompt_ids", lambda *_a, **_kw: [1, 2])

    defaults = {"max_tokens": 8, "temperature": 0.7, "top_p": 0.7, "repetition_penalty": 1.2,
                "repetition_window": 16, "codebook_size": 4096, "residual_codebook_size": 1024, "stop_token_ids": [2]}
    if expected_codebooks is None:
        with pytest.raises(RuntimeError, match="codebook-row"):
            engine._setup_dual_ar([{"component": "model"}], defaults)
        return
    res = engine._setup_dual_ar([{"component": "model"}], defaults)
    assert res[10] == expected_codebooks


def test_audio_llm_picks_last_autoregressive_stage(monkeypatch):
    from neurobrix.pytorch.core.flow.audio_llm import AudioLLMEngine

    stages = [
        {"component": "enc", "execution": "forward"},
        {"component": "lm_first", "execution": "autoregressive"},
        {"component": "lm_last", "execution": "autoregressive"},
    ]
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"audio": {"stages": stages}}}, defaults={}),
        variable_resolver=SimpleNamespace(resolved={}, resolve_all=lambda: {}),
        persistent_mode=True,
        primary_device="cpu",
    )
    noop = lambda *_a, **_k: None
    engine = AudioLLMEngine(ctx, noop, noop, noop, noop)
    picked = []
    monkeypatch.setattr("neurobrix.pytorch.core.flow.audio_utils.preprocess_audio_input", lambda *_a: None)
    monkeypatch.setattr("neurobrix.pytorch.core.flow.audio_utils.postprocess_text_output", lambda *_a: None)
    engine._run_audio_forward_windows = lambda *_a: None
    engine._run_audio_ar_loop = lambda ar_stage, *_a: (picked.append(ar_stage["component"]) or ar_stage["component"], [3])

    engine.execute()
    assert picked == ["lm_last"]
