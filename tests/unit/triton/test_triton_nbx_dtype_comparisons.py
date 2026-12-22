"""Triton code must compare Tensor.nbx_dtype (never Tensor.dtype) against DType."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from nbxtensor import DType, Tensor


def test_iterative_process_latent_affine_uses_fp16_for_fp16_state(monkeypatch):
    import neurobrix.core.runtime.resolution.latent_statistics as ls
    from neurobrix.triton.flow import iterative_process as ip

    state = Tensor.from_numpy(np.ones((1, 2, 2, 2), dtype=np.float16), device="cpu")
    captured = {}
    monkeypatch.setattr(ls, "decoder_profile", lambda pkg, name: {})
    monkeypatch.setattr(ls, "latent_affine", lambda prof: ([2.0, 2.0], [1.0, 1.0]))
    real_from_numpy = Tensor.from_numpy
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(lambda arr, dtype=None, device=None: real_from_numpy(arr, dtype=dtype, device="cpu")))
    monkeypatch.setattr(ip.nbxtensor, "mul", lambda a, b: (captured.setdefault("mul_rhs_dtype", b.nbx_dtype), a)[1])
    monkeypatch.setattr(ip.nbxtensor, "add", lambda a, b: (captured.setdefault("add_rhs_dtype", b.nbx_dtype), a)[1])

    vars_store = {}
    flow = ip.TritonIterativeProcessHandler.__new__(ip.TritonIterativeProcessHandler)
    flow.ctx = SimpleNamespace(
        pkg={},
        variable_resolver=SimpleNamespace(set=lambda k, v: vars_store.__setitem__(k, v)),
    )
    flow._resolve_as_nbx = lambda k: state
    flow._apply_latent_affine("latents", "vae")

    assert captured["mul_rhs_dtype"] == DType.float16
    assert captured["add_rhs_dtype"] == DType.float16


def test_rnnt_to_numpy_f32_decodes_bf16_nbxtensor():
    from neurobrix.triton.flow import rnnt

    bf16_one = Tensor.from_numpy(np.array([0x3F80], dtype=np.uint16), dtype=DType.bfloat16, device="cpu")
    out = rnnt._to_numpy_f32(bf16_one)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, np.array([1.0], dtype=np.float32))


def test_graph_executor_fp32_constant_binding_uses_nbx_dtype(monkeypatch):
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    w = Tensor.from_numpy(np.ones((2, 2), dtype=np.float16), device="cpu")
    w._device = "cuda"                  # a card's constant; its cast is a stand-in: no kernel reads a host address
    asked = []
    monkeypatch.setattr(Tensor, "to", lambda self, dt: (asked.append((self, dt)), Tensor.from_numpy(
        np.ones((2, 2), dtype=np.float32), device="cpu"))[1])
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode = "triton"
    ex._fp32_constants_bound = False
    ex._fp32_bound_names = None
    ex._weights = {"const.fp16": w}
    ex._dag = {"ops": []}

    from neurobrix.triton import dtype as triton_dtype
    monkeypatch.setattr(triton_dtype, "fp32_constant_names", lambda *a, **k: {"const.fp16"})
    ex._bind_fp32_constants()                   # the first bind derives the names, and keeps them for a reload
    assert ex._fp32_bound_names == frozenset({"const.fp16"})
    assert ex._weights["const.fp16"].nbx_dtype == DType.float32
    assert len(asked) == 1 and asked[0][0] is w and asked[0][1] == DType.float32


def test_complex_ops_as_fp32_skips_float32_and_casts_float16(monkeypatch):
    from neurobrix.triton import complex_ops

    t_f32 = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float32), device="cpu")
    t_f16 = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float16), device="cpu")
    casted = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float32), device="cpu")
    calls = []

    def _fake_to(self, dt):
        calls.append((self, dt))
        return casted

    monkeypatch.setattr(Tensor, "to", _fake_to)
    assert complex_ops._as_fp32(t_f32) is t_f32
    assert calls == []
    assert complex_ops._as_fp32(t_f16) is casted
    assert calls == [(t_f16, DType.float32)]


def test_sequential_fix_index_dtypes_casts_float_and_skips_int64(monkeypatch):
    from neurobrix.triton.sequential import TritonSequentialDispatcher

    disp = TritonSequentialDispatcher.__new__(TritonSequentialDispatcher)
    weight = Tensor.from_numpy(np.ones((4, 2), dtype=np.float32), device="cpu")
    idx_f32 = Tensor.from_numpy(np.array([0.0, 2.0], dtype=np.float32), device="cpu")
    idx_i64 = Tensor.from_numpy(np.array([0, 2], dtype=np.int64), device="cpu")
    casted = Tensor.from_numpy(np.array([0, 2], dtype=np.int64), device="cpu")
    calls = []

    def _fake_to(self, dt):
        calls.append((self, dt))
        return casted

    monkeypatch.setattr(Tensor, "to", _fake_to)
    out_skip = disp._fix_index_dtypes("embedding", [weight, idx_i64])
    assert out_skip[1] is idx_i64
    assert calls == []

    out_cast = disp._fix_index_dtypes("embedding", [weight, idx_f32])
    assert out_cast[1] is casted
    assert calls == [(idx_f32, DType.int64)]


def test_dtype_engine_cast_runtime_inputs_skips_match_and_casts_mismatch(monkeypatch):
    from neurobrix.triton.dtype import TritonDtypeEngine

    eng = TritonDtypeEngine.__new__(TritonDtypeEngine)
    eng._target_dtype_for_input = lambda tid, graph_tensors: DType.float16
    t_f16 = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float16), device="cpu")
    t_f32 = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float32), device="cpu")
    casted = Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float16), device="cpu")
    calls = []

    def _fake_to(self, dt):
        calls.append((self, dt))
        return casted

    monkeypatch.setattr(Tensor, "to", _fake_to)
    out_skip = eng.cast_runtime_inputs({"input::x": t_f16}, {})
    assert out_skip["input::x"] is t_f16
    assert calls == []

    out_cast = eng.cast_runtime_inputs({"input::x": t_f32}, {})
    assert out_cast["input::x"] is casted
    assert calls == [(t_f32, DType.float16)]


def test_kv_cache_wrapper_prefill_and_arange_skip_match_and_cast_mismatch(monkeypatch):
    import nbxtensor.nn.functional as nbx_F

    from neurobrix.triton import kv_cache

    q_f16 = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float16), device="cpu")
    k_f16 = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float16), device="cpu")
    v_f16 = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float16), device="cpu")
    q_f32 = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float32), device="cpu")
    k_f32 = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float32), device="cpu")
    v_f32 = Tensor.from_numpy(np.ones((1, 1, 2, 4), dtype=np.float32), device="cpu")
    pos_i64 = Tensor.from_numpy(np.array([5, 6], dtype=np.int64), device="cpu")
    pos_i32 = Tensor.from_numpy(np.array([5, 6], dtype=np.int32), device="cpu")
    calls = []

    def _fake_to(self, dt):
        calls.append((self, dt))
        return pos_i32 if dt == DType.int32 else q_f16

    monkeypatch.setattr(Tensor, "to", _fake_to)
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

    assert wrapper.intercept(q_f16, k_f16, v_f16, is_causal=True, layer_idx=0) is q_f16
    assert calls == []

    wrapper.intercept(q_f32, k_f32, v_f32, is_causal=True, layer_idx=0)
    assert calls == [(q_f32, DType.float16), (k_f32, DType.float16), (v_f32, DType.float16)]

    calls.clear()
    wrapper._is_prefill = False
    wrapper._device_positions = lambda start, end: pos_i64
    assert wrapper.intercept_arange(2, dtype=DType.int64) is pos_i64
    assert calls == []

    assert wrapper.intercept_arange(2, dtype=DType.int32) is pos_i32
    assert calls == [(pos_i64, DType.int32)]


def test_cfg_engine_batched_state_skips_match_and_casts_mismatch(monkeypatch):
    from neurobrix.triton.cfg import engine as cfg_mod

    state_f16 = Tensor.from_numpy(np.ones((1, 4), dtype=np.float16), device="cpu")
    state_f32 = Tensor.from_numpy(np.ones((1, 4), dtype=np.float32), device="cpu")
    pos_h = Tensor.from_numpy(np.ones((1, 2, 4), dtype=np.float16), device="cpu")
    neg_h = Tensor.from_numpy(np.ones((1, 2, 4), dtype=np.float16), device="cpu")
    timestep = Tensor.from_numpy(np.array([1.0], dtype=np.float32), device="cpu")
    calls = []

    def _fake_to(self, dt):
        calls.append((self, dt))
        return state_f16

    monkeypatch.setattr(Tensor, "to", _fake_to)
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
        compute_dtype={"transformer": DType.float16}.__getitem__,
    )

    with pytest.raises(_StopAfterCast):
        eng._execute_batched_cfg("transformer", state_f16, timestep, 7.5)
    assert calls == []

    with pytest.raises(_StopAfterCast):
        eng._execute_batched_cfg("transformer", state_f32, timestep, 7.5)
    assert calls == [(state_f32, DType.float16)]
