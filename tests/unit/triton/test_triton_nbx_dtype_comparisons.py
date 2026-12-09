"""Triton code must compare Tensor.nbx_dtype (never Tensor.dtype) against DType."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from nbxtensor import DType, Tensor


def test_iterative_process_latent_affine_uses_fp16_for_fp16_state(monkeypatch):
    from neurobrix.triton.flow import iterative_process as ip
    import neurobrix.core.runtime.resolution.latent_statistics as ls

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


def test_graph_executor_fp32_constant_binding_uses_nbx_dtype():
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    w = Tensor.from_numpy(np.ones((2, 2), dtype=np.float16), device="cpu")
    w._device = "cuda"
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode = "triton"
    ex._fp32_constants_bound = False
    ex._fp32_bound_names = None
    ex._weights = {"const.fp16": w}
    ex._dag = {"ops": []}

    ex._bind_fp32_constants(names={"const.fp16"})
    assert ex._fp32_bound_names == frozenset({"const.fp16"})
    assert ex._weights["const.fp16"].nbx_dtype == DType.float32
