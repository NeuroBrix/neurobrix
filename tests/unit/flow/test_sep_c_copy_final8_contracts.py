"""Regression tests for QA #2267 (PR #286):
1. AutoregressiveHandler.execute keeps @session_turn (0-arg call + kv_session.forget on failure).
2. DualAREngine._setup_dual_ar breaks on the first matching `inp` tensor for n_rows.
3. AudioLLMEngine.execute selects the last `autoregressive` stage.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_autoregressive_execute_runs_through_session_turn(monkeypatch):
    from neurobrix.pytorch.core.flow import autoregressive as ar_mod

    monkeypatch.setattr(ar_mod, "reset_recurrent_on_error", lambda _s: nullcontext())
    monkeypatch.setattr(ar_mod, "reusable_prefix", lambda matched, _rec: matched)
    monkeypatch.setattr("neurobrix.core.device_utils.sync_plan", lambda _p: None)
    monkeypatch.setattr("neurobrix.core.runtime.phase_trace.mark", lambda *_a, **_k: None)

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
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"generation": {"type": "autoregressive_text"}}}, defaults={}),
        variable_resolver=SimpleNamespace(resolved={}),
        constraint=None,
        kv_session=kv_sess,
        kv_tier=None,
        plan=SimpleNamespace(kv_cache_plan=None),
        persistent_mode=True,
        executors={},
    )
    noop = lambda *_a, **_k: None
    handler = ar_mod.AutoregressiveHandler(ctx, noop, noop, noop)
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
    handler._parse_device = lambda: "cpu"
    handler._tokenize = lambda _g, _d: torch.tensor([[10, 11]], dtype=torch.long)
    handler._unload_non_lm_weights = lambda _g: None
    handler._resolved_with_the_prefilled_ids = lambda ids: {"global.input_ids": ids}
    handler._run_decode_loop = lambda *_a: None

    # Must be callable with 0 args because @session_turn injects kv_session from self.ctx.
    out = handler.execute()
    assert "global.input_ids" in out
    assert kv_sess.recorded is True
    assert kv_sess.forgotten is False

    # And on decode failure, @session_turn on execute() must call kv_session.forget().
    def _boom(*_a):
        raise RuntimeError("boom")

    handler._run_decode_loop = _boom
    with pytest.raises(RuntimeError, match="boom"):
        handler.execute()
    assert kv_sess.forgotten is True


@pytest.mark.parametrize(
    "tensors, expected_codebooks",
    [
        ({"a": {"input_name": "inp", "shape": [1, 2]}, "b": {"input_name": "inp", "shape": [1, 15, 10]}}, 10),
        ({"a": {"input_name": "inp", "shape": [1, 9, 10]}, "b": {"input_name": "inp", "shape": [1, 15, 10]}}, 8),
    ],
)
def test_dual_ar_n_rows_uses_first_matching_inp_tensor(tmp_path, monkeypatch, tensors, expected_codebooks):
    from neurobrix.pytorch.core.flow.dual_ar import DualAREngine

    tok_dir = tmp_path / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "special_tokens.json").write_text(json.dumps({"<|semantic:0|>": 1000, "<|im_end|>": 2}))

    slow_exec = SimpleNamespace(_dag={"tensors": tensors})
    ctx = SimpleNamespace(
        nbx_path_str=str(tmp_path),
        primary_device="cpu",
        variable_resolver=SimpleNamespace(resolved={"global.input_ids": torch.tensor([[1, 2]])}),
        executors={"model": slow_exec, "model.fast": SimpleNamespace()},
        modules={"tokenizer": None},
    )
    noop = lambda *_a, **_k: None
    engine = DualAREngine(ctx, noop, noop, noop, noop)
    engine._ensure_weights_loaded = lambda _c: None
    monkeypatch.setattr("neurobrix.core.flow.audio_utils.dual_ar_prompt_ids", lambda *_a: [1, 2])

    res = engine._setup_dual_ar([{"component": "model"}], {"max_tokens": 8})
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
    engine._prepare_ar_decoder = lambda ar_stage, *_a: (
        picked.append(ar_stage["component"]) or ar_stage["component"],
        "lm_head", torch.float32, "cpu", 4, None, 2, None, None,
    )
    engine._run_audio_ar_loop = lambda *_a: [3]

    engine.execute()
    assert picked == ["lm_last"]
