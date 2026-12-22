"""Card-less unit tests for pre-allocated _ContextEmbedsBuffer and all 3 decode loops in flow/vlm.py."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.triton.flow import decoder_cache as dc_mod
from neurobrix.triton.flow import vlm as vlm_mod
from tests.unit.tokenizer_facts import runner
from tests.unit.vlm_container import front_end


class _StubTensor:
    """Minimal NumPy-backed tensor stub supporting narrow/slicing for _ContextEmbedsBuffer."""

    def __init__(self, arr: np.ndarray, device: str = "cuda:0") -> None:
        self._arr = arr
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    def to(self, dtype=None, device=None) -> _StubTensor:
        return self

    def narrow(self, dim: int, start: int, length: int) -> _StubTensor:
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = slice(start, start + length)
        return _StubTensor(self._arr[tuple(sl)], self.device)

    def __setitem__(self, item, value) -> None:
        rhs = value._arr if isinstance(value, _StubTensor) else value
        self._arr[item] = rhs

    def numpy(self) -> np.ndarray:
        return self._arr


def test_context_embeds_buffer_equivalence_and_zero_cat(monkeypatch) -> None:
    """_ContextEmbedsBuffer matches nbxtensor.cat step-by-step with 0 cat calls and raises on overflow."""
    cat_calls = []
    zeros_calls = []

    def _forbid_cat(parts, dim=0):
        cat_calls.append((parts, dim))
        raise AssertionError("nbxtensor.cat must not be called")

    def _fake_zeros(shape, dtype=None, device=None):
        zeros_calls.append(tuple(shape))
        return _StubTensor(np.zeros(list(shape), dtype=dtype), device or "cuda:0")

    monkeypatch.setattr(vlm_mod.nbxtensor, "cat", _forbid_cat)
    monkeypatch.setattr(vlm_mod.nbxtensor, "zeros", _fake_zeros)

    rng = np.random.default_rng(7)
    init_np = rng.standard_normal((1, 5, 8)).astype(np.float32)
    toks_np = [rng.standard_normal((1, 1, 8)).astype(np.float32) for _ in range(6)]

    buf = vlm_mod._ContextEmbedsBuffer(_StubTensor(init_np.copy()), max_tokens=6)
    ref = init_np.copy()

    for tok_np in toks_np:
        assert buf.seq_len == ref.shape[1]
        np.testing.assert_allclose(buf.view().numpy(), ref, rtol=0, atol=0)
        np.testing.assert_allclose(buf.last().numpy(), ref[:, -1:, :], rtol=0, atol=0)
        buf.append(_StubTensor(tok_np.copy()))
        ref = np.concatenate([ref, tok_np], axis=1)

    assert buf.seq_len == 11
    np.testing.assert_allclose(buf.view().numpy(), ref, rtol=0, atol=0)
    assert zeros_calls == [(1, 11, 8)]
    assert cat_calls == []

    with pytest.raises(ValueError, match="capacity 11 exceeded"):
        buf.append(_StubTensor(np.zeros((1, 1, 8), dtype=np.float32)))

    with pytest.raises(ValueError, match="non-negative"):
        vlm_mod._ContextEmbedsBuffer(_StubTensor(init_np.copy()), max_tokens=-1)


def _setup_vlm_decode_harness(monkeypatch, tmp_path, kv_cached: bool, lm_graph_json: str, vlm_cfg: dict):
    """Shared card-less monkeypatches and stub TritonVLMEngine for decode-loop tests."""
    cat_calls = []

    def _forbid_cat(parts, dim=0):
        cat_calls.append((len(parts), dim))
        return _StubTensor(np.concatenate([p._arr for p in parts], axis=dim))

    monkeypatch.setattr(vlm_mod.nbxtensor, "cat", _forbid_cat)
    monkeypatch.setattr(
        vlm_mod.nbxtensor,
        "zeros",
        lambda shape, dtype=None, device=None: _StubTensor(np.zeros(list(shape), dtype=dtype), device or "cuda:0"),
    )
    monkeypatch.setattr(vlm_mod.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _StubTensor(arr)))
    monkeypatch.setattr(vlm_mod, "release_flow_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr(vlm_mod, "decode_stop", SimpleNamespace(requested=lambda _n: False))
    monkeypatch.setattr(vlm_mod, "decode_progress", SimpleNamespace(emit=lambda *_a, **_kw: None))
    monkeypatch.setattr(vlm_mod, "_maybe_log_topk", lambda *_a, **_kw: None)
    monkeypatch.setattr(vlm_mod, "keep_hidden_tap", lambda *_a, **_kw: None)
    monkeypatch.setattr(vlm_mod, "CombinedSampler", lambda _cfg: SimpleNamespace())
    monkeypatch.setattr(vlm_mod, "enforce_sampling_support", lambda *_a, **_kw: None)

    step_tokens = iter([11, 12, 13, 2])  # 2 is eos_token_id
    monkeypatch.setattr(vlm_mod, "sample_next_id", lambda *_a, **_kw: next(step_tokens))

    class _FakeCache:
        def reset(self):
            pass

        def set_decode_mode(self):
            pass

        def update_position_offset(self):
            pass

        def end_request(self):
            pass

    monkeypatch.setattr(dc_mod, "open_decoder_cache", lambda *_a, **_kw: _FakeCache() if kv_cached else None)

    lm_dir = tmp_path / "components" / "lm"
    lm_dir.mkdir(parents=True)
    (lm_dir / "graph.json").write_text(lm_graph_json, encoding="utf-8")
    front_end(tmp_path)

    eng = vlm_mod.TritonVLMEngine.__new__(vlm_mod.TritonVLMEngine)
    resolved = {
        "global.prompt": "hello",
        "global.max_tokens": 4,
    }
    eng.ctx = SimpleNamespace(
        variable_resolver=SimpleNamespace(resolved=resolved, get=lambda k, d=None: resolved.get(k, d), resolve_all=lambda: resolved),
        pkg=SimpleNamespace(
            cache_path=tmp_path,
            manifest={},
            topology={"flow": {"vlm": vlm_cfg}},
            defaults={
                "max_tokens": 4,
                "lm_config": {},
                "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0,
            },
        ),
        executors={}, modules={"tokenizer": runner(eos_token_id=2, unk_token_id=0)},
        persistent_mode=True,
        primary_device="cuda:0",
        compute_dtype={"lm": np.float32}.__getitem__,
    )

    observed_feed_shapes = []
    observed_first_values = []
    eng._tokenize_with_placeholder_run = lambda *_a, **_kw: ([1, 2, 3], 0, 0)
    eng._tokenize_text_only = lambda *_a, **_kw: [1, 2, 3]
    eng._build_masked_splice_ids = lambda *_a, **_kw: ([1, 2, 3], (0, 0), (0, 0))
    eng._ensure_weights_loaded = lambda *_a, **_kw: None
    eng._get_embed_weight = lambda *_a, **_kw: _StubTensor(np.zeros((32, 4), dtype=np.float32))
    eng._embed_ids = lambda ids, _w, dt: _StubTensor(np.full((1, len(ids), 4), float(ids[0]), dtype=dt))
    eng._execute_component = lambda *_a, **_kw: (
        observed_feed_shapes.append(resolved["inputs_embeds"].shape),
        observed_first_values.append(float(resolved["inputs_embeds"]._arr[0, 0, 0])),
    )
    eng._get_component_output = lambda *_a, **_kw: _StubTensor(np.zeros((1, 1, 4), dtype=np.float32))
    eng._compute_logits = lambda *_a, **_kw: _StubTensor(np.zeros((1, 1, 32), dtype=np.float32))
    return eng, resolved, cat_calls, observed_feed_shapes, observed_first_values


@pytest.mark.parametrize("kv_cached", [False, True])
def test_execute_staged_splice_decode_loop_makes_zero_cat_calls(monkeypatch, tmp_path, kv_cached) -> None:
    """Driving TritonVLMEngine._execute_staged_splice over 4 decode steps makes 0 nbxtensor.cat calls."""
    vlm_cfg = {"lm_component": "lm", "preprocessing": {"text": {}}, "logits_source": "lm_head"}
    eng, resolved, cat_calls, observed_feed_shapes, observed_first_values = _setup_vlm_decode_harness(
        monkeypatch, tmp_path, kv_cached, json.dumps({"tensors": {"input::position_ids": {"shape": [1, 1]}}}), vlm_cfg
    )
    out = eng._execute_staged_splice(vlm_cfg)

    assert resolved["global.generated_token_ids"] == [11, 12, 13, 2]
    assert isinstance(out, dict)
    assert cat_calls == []
    assert observed_feed_shapes == ([(1, 3, 4), (1, 1, 4), (1, 1, 4), (1, 1, 4)] if kv_cached else [(1, 3, 4), (1, 4, 4), (1, 5, 4), (1, 6, 4)])
    assert observed_first_values == ([1.0, 11.0, 12.0, 13.0] if kv_cached else [1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("kv_cached", [False, True])
def test_execute_decode_loop_makes_zero_cat_calls(monkeypatch, tmp_path, kv_cached) -> None:
    """Driving TritonVLMEngine.execute over 4 decode steps makes 0 nbxtensor.cat calls."""
    vlm_cfg = {
        "vision_component": "vision",
        "lm_component": "lm",
        "image_token_id": 99,
        "spatial_merge_size": 2,
        "logits_source": "lm_head",
    }
    eng, resolved, cat_calls, observed_feed_shapes, observed_first_values = _setup_vlm_decode_harness(
        monkeypatch, tmp_path, kv_cached, json.dumps({"tensors": {"input::position_ids": {"shape": [1, 1]}}}), vlm_cfg
    )
    out = eng.execute()

    assert resolved["global.generated_token_ids"] == [11, 12, 13, 2]
    assert isinstance(out, dict)
    assert cat_calls == []
    assert observed_feed_shapes == ([(1, 3, 4), (1, 1, 4), (1, 1, 4), (1, 1, 4)] if kv_cached else [(1, 3, 4), (1, 4, 4), (1, 5, 4), (1, 6, 4)])
    assert observed_first_values == ([1.0, 11.0, 12.0, 13.0] if kv_cached else [1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("kv_cached", [False, True])
def test_execute_mrope_masked_splice_decode_loop_makes_zero_cat_calls(monkeypatch, tmp_path, kv_cached) -> None:
    """Driving TritonVLMEngine._execute_mrope_masked_splice over 4 decode steps makes 0 nbxtensor.cat calls."""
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
    eng, resolved, cat_calls, observed_feed_shapes, observed_first_values = _setup_vlm_decode_harness(
        monkeypatch, tmp_path, kv_cached, json.dumps({"tensors": lm_tensors}), vlm_cfg
    )
    out = eng._execute_mrope_masked_splice(vlm_cfg, lm_tensors)

    assert resolved["global.generated_token_ids"] == [11, 12, 13, 2]
    assert isinstance(out, dict)
    assert cat_calls == []
    assert observed_feed_shapes == ([(1, 3, 4), (1, 1, 4), (1, 1, 4), (1, 1, 4)] if kv_cached else [(1, 3, 4), (1, 4, 4), (1, 5, 4), (1, 6, 4)])
    assert observed_first_values == ([1.0, 11.0, 12.0, 13.0] if kv_cached else [1.0, 1.0, 1.0, 1.0])
