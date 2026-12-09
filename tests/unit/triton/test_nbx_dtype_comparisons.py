"""Card-less, torch-free red-first unit tests for Tensor.nbx_dtype vs DType comparisons."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from nbxtensor import DType, Tensor


def test_complex_ops_as_fp32_skips_cast_for_float32_tensor(monkeypatch):
    from neurobrix.triton import complex_ops

    t = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float32), device="cpu")
    monkeypatch.setattr(
        Tensor,
        "to",
        lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("unexpected .to() on float32 tensor")),
    )
    assert complex_ops._as_fp32(t) is t


def test_sequential_fix_index_dtypes_casts_float_index_to_int64(monkeypatch):
    from neurobrix.triton.sequential import TritonSequentialDispatcher

    disp = TritonSequentialDispatcher.__new__(TritonSequentialDispatcher)
    weight = Tensor.from_numpy(np.ones((4, 2), dtype=np.float32), device="cpu")
    indices = Tensor.from_numpy(np.array([0.0, 2.0], dtype=np.float32), device="cpu")
    casted = Tensor.from_numpy(np.array([0, 2], dtype=np.int64), device="cpu")
    calls = []

    def _fake_to(self, dt):
        calls.append(dt)
        return casted

    monkeypatch.setattr(Tensor, "to", _fake_to)
    out = disp._fix_index_dtypes("embedding", [weight, indices])
    assert calls == [DType.int64]
    assert out[1] is casted


def test_dtype_engine_cast_inputs_skips_matching_dtype(monkeypatch):
    from neurobrix.triton.dtype import TritonDtypeEngine

    eng = TritonDtypeEngine.__new__(TritonDtypeEngine)
    eng._target_dtype_for_input = lambda tid, graph_tensors: DType.float16
    t = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float16), device="cpu")
    monkeypatch.setattr(
        Tensor,
        "to",
        lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("unexpected .to() when input matches target DType")),
    )
    out = eng.cast_runtime_inputs({"input::x": t}, {})
    assert out["input::x"] is t


def test_kv_cache_wrapper_prefill_and_arange_skip_redundant_casts(monkeypatch):
    import nbxtensor.nn.functional as nbx_F

    from neurobrix.triton import kv_cache

    q = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float16), device="cpu")
    k = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float16), device="cpu")
    v = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float16), device="cpu")
    pos = Tensor.from_numpy(np.array([5, 6], dtype=np.int64), device="cpu")

    monkeypatch.setattr(
        Tensor,
        "to",
        lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("unexpected .to() when dtype already matches")),
    )
    monkeypatch.setattr(nbx_F, "scaled_dot_product_attention", lambda q_, k_, v_, **kw: q_)

    wrapper = kv_cache.TritonAttentionInterceptor.__new__(kv_cache.TritonAttentionInterceptor)
    wrapper._whole_pages = False
    wrapper._is_prefill = True
    wrapper._chunk_start = 0
    wrapper._position_offset = 5
    wrapper._call_count = 0
    wrapper._num_kv_heads = 1
    wrapper._gqa_group_size = 1
    wrapper.cache = SimpleNamespace(dtype=DType.float16, prefill=lambda *a, **k: None)
    wrapper._expanded_heads = lambda q_, k_: False
    wrapper._expand_k_v = lambda k_, v_, q_: (k_, v_)

    assert wrapper.intercept(q, k, v, is_causal=True, layer_idx=0) is q

    wrapper._is_prefill = False
    wrapper._device_positions = lambda start, end: pos
    assert wrapper.intercept_arange(2, dtype=DType.int64) is pos


def test_cfg_engine_skips_redundant_batched_state_cast(monkeypatch):
    from neurobrix.triton.cfg import engine as cfg_mod

    state = Tensor.from_numpy(np.ones((1, 4), dtype=np.float16), device="cpu")
    pos_h = Tensor.from_numpy(np.ones((1, 2, 4), dtype=np.float16), device="cpu")
    neg_h = Tensor.from_numpy(np.ones((1, 2, 4), dtype=np.float16), device="cpu")
    timestep = Tensor.from_numpy(np.array([1.0], dtype=np.float32), device="cpu")

    monkeypatch.setattr(
        Tensor,
        "to",
        lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("unexpected .to() when batched_state matches encoder_dtype")),
    )
    monkeypatch.setattr(cfg_mod._torch_interop, "torch_to_nbx", lambda x: x)
    monkeypatch.setattr(cfg_mod.nt, "cat", lambda tensors, dim=0: tensors[0])

    class _StopAfterCast(Exception):
        pass

    class _Resolver:
        loop_state = {"step": timestep}

        def __init__(self):
            self.resolved = self

        def get(self, key, default=None):
            if key == cfg_mod._i2v.CONDITION_VAR:
                raise _StopAfterCast()
            if key == "enc.hidden":
                return pos_h
            if key == "enc.negative_hidden_state":
                return neg_h
            return default

    eng = cfg_mod.TritonCFGEngine.__new__(cfg_mod.TritonCFGEngine)
    eng._get_encoder_hidden_states_key = lambda: "enc.hidden"
    eng._ctx = SimpleNamespace(
        variable_resolver=_Resolver(),
        loop_id="step",
        pkg=SimpleNamespace(topology={"flow": {"loop": {"state_variable": "latents"}}}),
    )

    try:
        eng._execute_batched_cfg("transformer", state, timestep, 7.5, DType.float16)
    except _StopAfterCast:
        pass
