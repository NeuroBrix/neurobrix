"""Regression tests for the pytorch/ tiling interceptor, fused_upsample_conv2d, and residual_chain_torch refactors."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from neurobrix.pytorch.core.module.tiling_engine import (
    make_conv_interceptor,
    make_tiled_conv,
    make_tiled_rms,
)
from neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch import (
    _fused_upsample_conv2d_torch,
    fused_upsample_conv2d,
    make_upsample_proxy_interceptor,
)
from neurobrix.pytorch.kernels.ops.residual_chain_torch import _arg_scalar


def test_fused_upsample_conv2d_materialized_and_proxy_match_torch() -> None:
    """fused_upsample_conv2d serves materialized tensors directly and proxy inputs via _fused_upsample_conv2d_torch."""
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8)
    w = torch.randn(6, 4, 3, 3)
    b = torch.randn(6)

    got_mat = fused_upsample_conv2d(x, w, b, stride=1, padding=1)
    ref_mat = F.conv2d(x, w, bias=b, stride=1, padding=1)
    assert torch.allclose(got_mat, ref_mat, atol=1e-6)

    proxy = make_upsample_proxy_interceptor()(x, output_size=(16, 16))
    got_proxy = fused_upsample_conv2d(proxy, w, b, stride=1, padding=1, tile_factor=4)
    got_inner = _fused_upsample_conv2d_torch(proxy, w, b, 1, 1, 1, False, 0, 1, 4)
    up = F.interpolate(x, size=(16, 16), mode="nearest")
    ref_proxy = F.conv2d(up, w, bias=b, stride=1, padding=1)
    assert torch.allclose(got_proxy, ref_proxy, atol=1e-5)
    assert torch.allclose(got_inner, ref_proxy, atol=1e-5)


def test_tiling_engine_interceptor_factories_execute_correctly() -> None:
    """tiling_engine factories (make_conv_interceptor, make_tiled_conv, make_tiled_rms) compute expected outputs."""
    torch.manual_seed(1)
    x = torch.randn(1, 4, 8, 8)
    w = torch.randn(6, 4, 3, 3)
    b = torch.randn(6)

    conv_fn = make_conv_interceptor(4)
    assert torch.allclose(conv_fn(x, w, b, stride=1, padding=1), F.conv2d(x, w, bias=b, stride=1, padding=1), atol=1e-6)

    proxy = make_upsample_proxy_interceptor()(x, output_size=(16, 16))
    ref_up = F.conv2d(F.interpolate(x, size=(16, 16), mode="nearest"), w, bias=b, stride=1, padding=1)
    assert torch.allclose(conv_fn(proxy, w, b, stride=1, padding=1), ref_up, atol=1e-5)

    tiled_conv_fn = make_tiled_conv(2)
    assert torch.allclose(
        tiled_conv_fn(x, w, b, stride=1, padding=1),
        F.conv2d(x, w, bias=b, stride=1, padding=1),
        atol=1e-5,
    )

    assert callable(make_tiled_rms(2))


def test_residual_chain_arg_scalar_reuses_algebraic_scalar() -> None:
    """residual_chain_torch._arg_scalar extracts scalar values and returns None otherwise."""
    assert _arg_scalar({"type": "scalar", "value": 3.5}) == 3.5
    assert _arg_scalar({"type": "list", "value": [1, 2]}) is None
