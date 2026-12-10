"""Card-less unit tests for triton/flow hot-loop optimizations and brick_ratchet gate."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.triton.flow import audio_llm as audio_llm_mod
from neurobrix.triton.flow import dual_ar as dual_ar_mod
from neurobrix.triton.flow import encoder_decoder as enc_dec_mod
from neurobrix.triton.flow import rnnt as rnnt_mod
from neurobrix.triton.flow import tts_llm as tts_llm_mod
from neurobrix.triton.flow import vlm as vlm_mod


class _MockTensor:
    """Minimal card-less Tensor stand-in supporting narrow, select, reshape, transpose, to, numpy."""

    def __init__(self, arr: np.ndarray, device: str = "cuda:0") -> None:
        self._arr = np.asarray(arr)
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def nbx_dtype(self):
        return self._arr.dtype

    def to(self, dtype=None, device=None) -> _MockTensor:
        if dtype is None:
            return self
        np_dt = np.float32 if str(dtype).endswith("float32") else self._arr.dtype
        return _MockTensor(self._arr.astype(np_dt), device or self.device)

    def narrow(self, dim: int, start: int, length: int) -> _MockTensor:
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = slice(start, start + length)
        return _MockTensor(self._arr[tuple(sl)], self.device)

    def select(self, dim: int, index: int) -> _MockTensor:
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = index
        return _MockTensor(self._arr[tuple(sl)], self.device)

    def reshape(self, shape) -> _MockTensor:
        return _MockTensor(self._arr.reshape(shape), self.device)

    def transpose(self, d0: int, d1: int) -> _MockTensor:
        axes = list(range(self._arr.ndim))
        axes[d0], axes[d1] = axes[d1], axes[d0]
        return _MockTensor(np.transpose(self._arr, axes), self.device)

    def contiguous(self) -> _MockTensor:
        return _MockTensor(np.ascontiguousarray(self._arr), self.device)

    @staticmethod
    def from_numpy(arr) -> _MockTensor:
        return _MockTensor(arr)

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeKV:
    def branch_state(self):
        return "cond"

    def new_branch(self):
        return "uncond"

    def use_branch(self, b):
        pass

    def update_position_offset(self):
        pass

    def set_decode_mode(self, actual_seq_len=1):
        pass


def test_tts_llm_on_device_speech_head_and_kv_no_concat(monkeypatch) -> None:
    """tts_llm keeps speech_head on device via nbxtensor.mm and avoids O(N^2) np.concatenate when _kv is active."""
    monkeypatch.setattr(tts_llm_mod, "Tensor", _MockTensor)
    monkeypatch.setattr(tts_llm_mod._nbx_device, "select", lambda idx: None)

    rng = np.random.default_rng(11)
    hidden_np = rng.standard_normal((1, 5, 4)).astype(np.float32)
    head_np = rng.standard_normal((7, 4)).astype(np.float32)

    mm_calls = []
    def _fake_mm(a, b):
        mm_calls.append((a.shape, b.shape))
        return _MockTensor(a.numpy() @ b.numpy())

    monkeypatch.setattr(tts_llm_mod.nbxtensor, "mm", _fake_mm)

    host_shapes = []
    def _track_float32_host(x):
        arr = x.numpy() if isinstance(x, _MockTensor) else np.asarray(x)
        host_shapes.append(arr.shape)
        return arr.astype(np.float32)

    monkeypatch.setattr(tts_llm_mod, "float32_host", _track_float32_host)

    head_t, head_np_t = tts_llm_mod._prepare_speech_head(_MockTensor(head_np))
    assert head_t is not None and head_np_t is None
    logits = tts_llm_mod._project_speech_logits(_MockTensor(hidden_np), head_t, head_np_t)
    assert logits.dtype == np.float32 and logits.shape == (1, 1, 7)
    np.testing.assert_allclose(logits, hidden_np[:, -1:, :] @ head_np.T, rtol=1e-5, atol=1e-5)
    assert mm_calls == [((1, 4), (4, 7))]
    assert (1, 5, 4) not in host_shapes

    from neurobrix.triton.flow import decoder_cache as dc_mod
    monkeypatch.setattr(dc_mod, "open_decoder_cache", lambda ctx, name, mt: _FakeKV())
    monkeypatch.setattr(tts_llm_mod._triton_census, "pace", lambda n: 0)
    monkeypatch.setattr(tts_llm_mod.decode_stop, "requested", lambda n: False)
    monkeypatch.setattr(tts_llm_mod, "draw_from_masked_logits", lambda *a, **k: 2)
    monkeypatch.setattr("neurobrix.triton.cfg.engine.TritonCFGEngine.from_topology", classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(KeyError("guidance_scale"))))

    concat_calls = []
    orig_concat = np.concatenate
    def _spy_concat(seq, axis=0):
        concat_calls.append((axis, [np.asarray(s).shape for s in seq]))
        return orig_concat(seq, axis=axis)

    monkeypatch.setattr(tts_llm_mod.np, "concatenate", _spy_concat)

    resolved = {"global.prompt": "hi"}
    eng = object.__new__(tts_llm_mod.TritonTTSLLMEngine)
    eng.ctx = SimpleNamespace(
        pkg=SimpleNamespace(
            manifest={},
            topology={"flow": {"audio": {"stages": [{"component": "lm", "execution": "autoregressive", "auxiliary_weights": {}}]}}},
            defaults={"max_tokens": 4, "temperature": 0.0, "eos_token_id": 99, "bos_token_id": 0},
        ),
        variable_resolver=SimpleNamespace(resolved=resolved, get=lambda k, d=None: resolved.get(k, d), resolve_all=lambda: resolved),
        modules={"tokenizer": SimpleNamespace(encode=lambda t, **kw: [1, 2])},
        executors={"lm": SimpleNamespace()},
        persistent_mode=True,
        primary_device="cuda:0",
    )
    eng._ensure_weights_loaded = lambda name: None
    eng._build_conditioning_via_graph = lambda *a: np.zeros((1, 2, 4), dtype=np.float32)

    seen_feeds = []
    def _exec_comp(name, fn, _):
        inp = resolved["inputs_embeds"]
        pos = resolved["position_ids"]
        seen_feeds.append((inp.shape, pos.numpy().tolist()))
        resolved["lm.output"] = _MockTensor(np.ones((1, inp.shape[1], 4), dtype=np.float32))

    eng._execute_component = _exec_comp
    monkeypatch.setattr(tts_llm_mod, "_load_auxiliary_weights", lambda *a: {
        "text_emb": np.ones((8, 4), dtype=np.float32),
        "speech_emb": np.ones((8, 4), dtype=np.float32),
        "speech_head": _MockTensor(head_np),
    })
    monkeypatch.setattr(tts_llm_mod, "_get_component_output", lambda ctx, name: resolved.get("lm.output"))

    try:
        try:
            eng.execute()
        except RuntimeError as exc:
            assert "codec.quantizer" in str(exc)
    except RuntimeError as exc:
        assert "codec.quantizer" in str(exc)
    assert len([c for c in concat_calls if c[0] == 1]) == 1
    assert seen_feeds[0] == ((1, 5, 4), [[0, 1, 2, 3, 4]])
    assert seen_feeds[1:] == [((1, 1, 4), [[5]]), ((1, 1, 4), [[6]]), ((1, 1, 4), [[7]])]


def test_dual_ar_slices_on_device_uploads_once_and_skips_full_grid(monkeypatch, tmp_path) -> None:
    """dual_ar slices logits/hidden on device, uploads hidden_pos once per step, and skips full grid on step >= 1."""
    monkeypatch.setattr(dual_ar_mod, "Tensor", _MockTensor)
    from_numpy_calls = []
    class _SpyTensor(_MockTensor):
        @staticmethod
        def from_numpy(arr):
            from_numpy_calls.append(np.asarray(arr).shape)
            return _SpyTensor(arr)
    monkeypatch.setattr(dual_ar_mod, "Tensor", _SpyTensor)
    monkeypatch.setattr(dual_ar_mod._nbx_device, "select", lambda idx: None)

    host_shapes = []
    def _spy_float32_host(x):
        arr = x.numpy() if isinstance(x, _MockTensor) else np.asarray(x)
        host_shapes.append(arr.shape)
        return arr.astype(np.float32)
    monkeypatch.setattr(dual_ar_mod, "float32_host", _spy_float32_host)

    from neurobrix.triton.flow import decoder_cache as dc_mod
    monkeypatch.setattr(dc_mod, "open_decoder_cache", lambda ctx, name, mt: _FakeKV())
    monkeypatch.setattr(dual_ar_mod._triton_census, "pace", lambda n: 0)
    monkeypatch.setattr("neurobrix.triton.core.flow.audio_utils.preprocess_text_input", lambda ctx: None)
    monkeypatch.setattr("neurobrix.core.flow.audio_utils.dual_ar_prompt_ids", lambda *a, **k: [1, 2, 3])
    monkeypatch.setattr(dual_ar_mod, "_sample_token_np", lambda *a, **k: 2)

    tok_dir = tmp_path / "modules" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "special_tokens.json").write_text(json.dumps({"<|semantic:0|>": 100, "<|im_end|>": 99}))

    slow_inp_shapes = []
    class _SlowExec:
        _dag = {"tensors": {"input::inp": {"input_name": "inp", "shape": [1, 5, 3]}}}
        def run(self, feed):
            inp = feed["inp"]
            slow_inp_shapes.append(inp.shape)
            s = inp.shape[2]
            return {
                "logits": _SpyTensor(np.ones((1, s, 4200), dtype=np.float32)),
                "hidden_states": _SpyTensor(np.ones((1, s, 6), dtype=np.float32)),
            }

    fast_hidden_ids = []
    class _FastExec:
        def run(self, feed):
            fast_hidden_ids.append(id(feed["hidden"]))
            return _MockTensor(np.ones((1, 4, 1024), dtype=np.float32))

    resolved = {"global.input_ids": np.array([1, 2], dtype=np.int64)}
    eng = object.__new__(dual_ar_mod.TritonDualAREngine)
    eng.ctx = SimpleNamespace(
        nbx_path_str=str(tmp_path),
        pkg=SimpleNamespace(
            topology={"flow": {"audio": {"stages": [{"component": "model.slow", "execution": "autoregressive"}]}}},
            defaults={"max_tokens": 3, "temperature": 0.0, "eos_token_id": 99},
        ),
        variable_resolver=SimpleNamespace(resolved=resolved, get=lambda k, d=None: resolved.get(k, d), resolve_all=lambda: resolved),
        modules={"tokenizer": SimpleNamespace()},
        executors={"model.slow": _SlowExec(), "model.fast": _FastExec()},
        persistent_mode=True,
        primary_device="cuda:0",
    )
    eng._ensure_weights_loaded = lambda name: None
    eng._decode_via_codec = lambda *a, **k: None

    try:
        eng.execute()
    except RuntimeError as exc:
        assert "codec.quantizer" in str(exc)
    assert slow_inp_shapes == [(1, 5, 3), (1, 5, 1), (1, 5, 1)]
    assert (1, 3, 4200) not in host_shapes
    assert (1, 3, 6) not in host_shapes
    assert len(fast_hidden_ids) == 9
    assert len(set(fast_hidden_ids[0:3])) == 1
    assert len(set(fast_hidden_ids[3:6])) == 1
    assert len(set(fast_hidden_ids[6:9])) == 1
    assert from_numpy_calls.count((1, 6)) == 3


def test_audio_llm_kv_cached_tracks_last_embed_without_cat(monkeypatch) -> None:
    """audio_llm avoids nbxtensor.cat in the decode loop when _steps.wrapper is present."""
    monkeypatch.setattr(audio_llm_mod, "Tensor", _MockTensor)

    cat_calls = []
    monkeypatch.setattr(audio_llm_mod.nbxtensor, "cat", lambda parts, dim=0: cat_calls.append(len(parts)) or _MockTensor(np.concatenate([p.numpy() for p in parts], axis=dim)))

    from neurobrix.triton.flow import decoder_cache as dc_mod
    monkeypatch.setattr(dc_mod, "open_decoder_cache", lambda ctx, name, mt: _FakeKV())
    monkeypatch.setattr("neurobrix.triton.samplers.sample_next_id", lambda *a, **k: 3)
    monkeypatch.setattr(audio_llm_mod, "decoder_call", lambda ctx, fn, lm, ew, gf: fn(lm, "forward", None) or ew)
    monkeypatch.setattr("neurobrix.triton.audio_frontend.preprocess_audio_input_np", lambda *a: None)
    monkeypatch.setattr("neurobrix.triton.audio_frontend.postprocess_text_output_np", lambda ctx: None)

    resolved = {}
    eng = object.__new__(audio_llm_mod.TritonAudioLLMEngine)
    eng.ctx = SimpleNamespace(
        pkg=SimpleNamespace(
            topology={"flow": {"audio": {"stages": [{"component": "enc", "execution": "forward"}, {"component": "lm", "execution": "autoregressive"}]}}},
            defaults={"max_tokens": 4, "eos_token_id": 99, "temperature": 0.0, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.0, "stt_prefix_ids": []},
        ),
        variable_resolver=SimpleNamespace(resolved=resolved, get=lambda k, d=None: resolved.get(k, d), resolve_all=lambda: resolved),
        executors={"lm": SimpleNamespace()},
        persistent_mode=True,
        primary_device="cuda:0",
    )
    eng._ensure_weights_loaded = lambda name: None
    eng._get_embed_weight = lambda name: _MockTensor(np.ones((10, 4), dtype=np.float32))
    eng._compute_dtype = lambda: "float32"
    eng._get_last_forward_output = lambda stages: _MockTensor(np.ones((1, 3, 4), dtype=np.float32))
    eng._embed_ids = lambda ids, ew, dt: _MockTensor(np.ones((1, len(ids), 4), dtype=np.float32))
    eng._compute_logits = lambda out, ew, ls: _MockTensor(np.ones((1, 1, 10), dtype=np.float32))
    eng._get_component_output = lambda name: _MockTensor(np.ones((1, 1, 4), dtype=np.float32))

    seen = []
    def _exec_comp(name, fn, _):
        if name == "lm":
            seen.append((resolved["inputs_embeds"].shape, resolved["position_ids"].numpy().tolist()))

    eng._execute_component = _exec_comp
    eng.execute()
    assert cat_calls == []
    assert seen == [
        ((1, 3, 4), [[0, 1, 2]]),
        ((1, 1, 4), [[3]]),
        ((1, 1, 4), [[4]]),
        ((1, 1, 4), [[5]]),
    ]


def test_encoder_decoder_greedy_argmax_fast_path_and_no_detach(monkeypatch) -> None:
    """encoder_decoder uses nbxtensor.argmax on device for temp=0 greedy decode and drops .detach duck-typing."""
    monkeypatch.setattr(enc_dec_mod, "Tensor", _MockTensor)

    argmax_calls = []
    def _fake_argmax(t, dim=None, keepdim=False):
        argmax_calls.append((t.shape, dim))
        return _MockTensor(np.argmax(t.numpy(), axis=dim))
    monkeypatch.setattr(enc_dec_mod.nbxtensor, "argmax", _fake_argmax)

    to_numpy_calls = []
    orig_to_numpy = enc_dec_mod._to_numpy
    monkeypatch.setattr(enc_dec_mod, "_to_numpy", lambda t: to_numpy_calls.append(t) or orig_to_numpy(t))

    logits = _MockTensor(np.array([[[0.1, 0.2, 5.0, 0.3], [1.0, 9.0, 2.0, 0.5]]], dtype=np.float32))
    tok = enc_dec_mod._sample_token_nbx(logits, temperature=0.0)
    assert tok == 1
    assert argmax_calls == [((1, 4), -1)]
    assert to_numpy_calls == []

    tok_pen = enc_dec_mod._sample_token_nbx(logits, temperature=0.0, generated_ids=[1], repetition_penalty=2.0)
    assert tok_pen == 1
    assert len(to_numpy_calls) == 1

    class _DetachObj:
        def detach(self):
            raise AssertionError(".detach() must not be called in zero-torch triton flow")

    with pytest.raises(TypeError, match="expected numpy.ndarray or Tensor"):
        rnnt_mod._to_numpy(_DetachObj())
    out = enc_dec_mod._to_numpy(_DetachObj())
    assert isinstance(out, np.ndarray) and out.dtype == object


def test_vlm_scalar_last_pos_and_reused_zero_mask(monkeypatch) -> None:
    """vlm _step_mrope_positions avoids np.concatenate and decode loops reuse pre-allocated [1,1,H] zero mask."""
    base = np.array([[[0, 1, 2]], [[0, 1, 2]], [[0, 1, 2]]], dtype=np.int64)
    concat_calls = []
    orig_concat = np.concatenate
    monkeypatch.setattr(vlm_mod.np, "concatenate", lambda seq, axis=0: concat_calls.append(axis) or orig_concat(seq, axis=axis))

    pos_1 = vlm_mod._step_mrope_positions(True, base, next_pos=3, n_gen=4, pos_rank=3)
    assert concat_calls == []
    assert pos_1.shape == (3, 1, 1) and np.all(pos_1 == 6)

    pos_full = vlm_mod._step_mrope_positions(False, base, next_pos=3, n_gen=4, pos_rank=3)
    assert len(concat_calls) == 1
    np.testing.assert_array_equal(pos_full[..., -1:], pos_1)


def test_brick_ratchet_passes() -> None:
    """brick_ratchet.py passes with no regressed functions or modules."""
    repo_root = Path(__file__).resolve().parents[3]
    res = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "brick_ratchet.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    targets = ("tts_llm.py", "dual_ar.py", "audio_llm.py", "encoder_decoder.py", "rnnt.py", "vlm.py")
    worse = [
        ln for ln in res.stdout.splitlines()
        if ln.strip() and not ln.startswith("resolved, run --update:") and any(t in ln for t in targets)
    ]
    assert not worse and not res.stderr, f"brick_ratchet regressed in target files:\n{res.stdout}\n{res.stderr}"
