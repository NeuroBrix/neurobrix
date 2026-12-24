"""Unit proof for #3920 (brick 13 triton/flow/forward_pass.py:_like):
converts float32 stitched patch array to ref.nbx_dtype (float16, bfloat16, float32)
without from_numpy byte-width mismatch, matching PyTorch ForwardPassHandler._like."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from nbxtensor import DType, Tensor

from neurobrix.triton.flow.forward_pass import TritonForwardPassHandler

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


@pytest.mark.parametrize("nbx_dt,pt_dt_name", [
    (DType.float32, "float32"),
    (DType.float16, "float16"),
    (DType.bfloat16, "bfloat16"),
])
def test_triton_forward_pass_like_converts_float32_to_ref_dtype(nbx_dt, pt_dt_name):
    rng = np.random.default_rng(17)
    arr = rng.standard_normal((1, 3, 8, 8)).astype(np.float32)
    ref_tr = Tensor.from_numpy(np.zeros((1, 3, 4, 4), dtype=np.float32), device="cpu").to(nbx_dt)

    out_tr = TritonForwardPassHandler._like(arr, ref_tr)
    assert out_tr.nbx_dtype == nbx_dt
    assert tuple(out_tr.shape) == (1, 3, 8, 8)
    tr_f32 = np.asarray(out_tr.to(DType.float32).numpy(), dtype=np.float32)

    if _HAS_TORCH:
        from neurobrix.pytorch.core.flow.forward_pass import ForwardPassHandler as PtForwardPassHandler
        ref_pt = torch.zeros((1, 3, 4, 4), dtype=getattr(torch, pt_dt_name))
        out_pt = PtForwardPassHandler._like(arr, ref_pt)
        assert out_pt.dtype == ref_pt.dtype
        pt_f32 = out_pt.float().numpy()
        np.testing.assert_allclose(tr_f32, pt_f32, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("nbx_dt,pt_dt_name", [
    (DType.float16, "float16"),
    (DType.bfloat16, "bfloat16"),
])
def test_triton_run_over_patches_fp16_bf16_matches_pytorch(monkeypatch, nbx_dt, pt_dt_name):
    rng = np.random.default_rng(23)
    img_np = rng.uniform(0.0, 1.0, (1, 3, 16, 16)).astype(np.float32)

    monkeypatch.setattr("neurobrix.core.module.vision.input_processor.find_upscale_input_variable", lambda _t: "global.image")
    monkeypatch.setattr("neurobrix.core.runtime.output_dispatch.container_upscale_factor", lambda _p: 2)

    def _run_branch(handler_cls, mk_in, scale_op):
        h = handler_cls.__new__(handler_cls)
        resolved = {"global.image": mk_in(img_np)}
        h.ctx = SimpleNamespace(
            variable_resolver=SimpleNamespace(resolved=resolved),
            pkg=SimpleNamespace(topology={"components": {"model": {"inputs": {"x": "global.image"}}}}),
        )
        def _exec(comp_name, _phase, _extra):
            out = scale_op(resolved["global.image"])
            resolved[f"{comp_name}.output_0"] = out
            resolved[f"{comp_name}.output"] = out
        h._execute_component = _exec
        h._run_over_patches("model", {"mode": "crop_margin", "tile": 8, "tile_pad": 2})
        return resolved["model.output_0"]

    def _tr_scale(t):
        a = np.asarray(t.to(DType.float32).numpy(), dtype=np.float32)
        up = np.repeat(np.repeat(a * 0.5, 2, axis=2), 2, axis=3)
        return TritonForwardPassHandler._like(up, t)

    out_tr = _run_branch(
        TritonForwardPassHandler,
        lambda a: Tensor.from_numpy(a.copy(), device="cpu").to(nbx_dt),
        _tr_scale,
    )
    assert out_tr.nbx_dtype == nbx_dt
    assert tuple(out_tr.shape) == (1, 3, 32, 32)

    if _HAS_TORCH:
        from neurobrix.pytorch.core.flow.forward_pass import ForwardPassHandler as PtForwardPassHandler
        pt_dt = getattr(torch, pt_dt_name)
        def _pt_scale(t):
            a = t.float().numpy()
            up = np.repeat(np.repeat(a * 0.5, 2, axis=2), 2, axis=3)
            return PtForwardPassHandler._like(up, t)
        out_pt = _run_branch(
            PtForwardPassHandler,
            lambda a: torch.from_numpy(a.copy()).to(pt_dt),
            _pt_scale,
        )
        assert out_pt.dtype == pt_dt
        np.testing.assert_allclose(
            np.asarray(out_tr.to(DType.float32).numpy(), dtype=np.float32),
            out_pt.float().numpy(),
            atol=0.0, rtol=0.0,
        )
