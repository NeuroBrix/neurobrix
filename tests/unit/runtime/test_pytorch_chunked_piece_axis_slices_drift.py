"""Drift tests comparing PyTorch-native ChunkedPiece slice/stitch/accumulate helpers
(`neurobrix.pytorch.strategies.utils.axis_slices`) against `nbxtensor.ops.axis_slices`.

Covers `bfloat16`, `float16`, and `float32`, multi-axis layouts (`P > 1`, `inner > 1`, `inner=None`),
partial tail chunks, cyclic halo wraps, non-contiguous inputs, and contraction accumulation.
"""
from __future__ import annotations

import pytest
import torch

from nbxtensor import tuning as _nbx_tuning; NBX = _nbx_tuning.axis_slices
from neurobrix.pytorch.strategies import chunked_piece as CP
from neurobrix.pytorch.strategies.utils import axis_slices as PT

DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def test_chunked_piece_exposes_pytorch_axis_slice_helpers():
    for name in ("take_slice", "take_slice_cyclic", "put_slice", "whole_shape", "own", "accumulate", "store"):
        assert getattr(CP, name) is getattr(PT, name), name


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape,axis,total,inner,slices",
    [
        ((7, 4), 0, 7, 1, [(0, 3), (3, 3), (6, 1)]),
        ((2, 14, 5), 1, 7, 2, [(0, 3), (3, 3), (6, 1)]),
        ((3, 5, 18), 2, 6, 1, [(0, 4), (4, 2)]),
        ((2, 7, 4), 1, 7, None, [(0, 3), (3, 3), (6, 1)]),
    ],
)
def test_take_slice_and_put_slice_match_nbxtensor(dtype, shape, axis, total, inner, slices):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float32).to(dtype)
    expected_full = torch.empty_like(x) if inner is not None else None
    actual_full = torch.empty_like(x) if inner is not None else None

    for start, length in slices:
        want = NBX.take_slice(x, axis, total, inner, start, length)
        got = PT.take_slice(x, axis, total, inner, start, length)
        assert got.dtype == want.dtype and got.shape == want.shape
        assert got.is_contiguous() == want.is_contiguous()
        assert torch.equal(got, want)
        if inner is not None:
            assert PT.whole_shape(got.shape, axis, total, length) == NBX.whole_shape(want.shape, axis, total, length)
            NBX.put_slice(expected_full, want, axis, total, inner, start, length)
            PT.put_slice(actual_full, got, axis, total, inner, start, length)

    if inner is not None:
        assert torch.equal(actual_full, expected_full)
        assert torch.equal(actual_full, x)


@pytest.mark.parametrize("dtype", DTYPES)
def test_take_slice_non_contiguous_and_invalid_extent(dtype):
    torch.manual_seed(1)
    x = torch.randn(2, 12, 4, dtype=dtype).transpose(1, 2)
    assert not x.is_contiguous()
    want = NBX.take_slice(x, axis=2, total=6, inner=2, start=1, length=3)
    got = PT.take_slice(x, axis=2, total=6, inner=2, start=1, length=3)
    assert got.is_contiguous() == want.is_contiguous() is True
    assert torch.equal(got, want)

    with pytest.raises(RuntimeError, match="take_slice: extent"):
        PT.take_slice(x, axis=2, total=5, inner=2, start=0, length=2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape,axis,total,inner,start,length",
    [
        ((2, 7, 3), 1, 7, 1, 0, 3),
        ((2, 7, 3), 1, 7, 1, -2, 5),
        ((2, 14, 3), 1, 7, 2, 5, 4),
        ((2, 7, 3), 1, 7, None, -1, 4),
    ],
)
def test_take_slice_cyclic_matches_nbxtensor(dtype, shape, axis, total, inner, start, length):
    torch.manual_seed(2)
    x = torch.randn(*shape, dtype=dtype)
    want = NBX.take_slice_cyclic(x, axis, total, inner, start, length)
    got = PT.take_slice_cyclic(x, axis, total, inner, start, length)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert torch.equal(got, want)


@pytest.mark.parametrize("src_dtype", DTYPES)
@pytest.mark.parametrize("dst_dtype", (None, torch.float32, torch.bfloat16, torch.float16))
def test_own_matches_nbxtensor_and_is_independent(src_dtype, dst_dtype):
    torch.manual_seed(3)
    src = torch.randn(3, 4, dtype=src_dtype).transpose(0, 1)
    want = NBX.own(src, dst_dtype)
    got = PT.own(src, dst_dtype)
    assert got.dtype == want.dtype and got.shape == want.shape and got.is_contiguous()
    assert torch.equal(got, want)
    src.zero_()
    assert torch.equal(got, want)


@pytest.mark.parametrize("partial_dtype", DTYPES)
@pytest.mark.parametrize("store_dtype", DTYPES)
def test_accumulate_and_store_match_nbxtensor(partial_dtype, store_dtype):
    torch.manual_seed(4)
    partials = [
        torch.randn(2, 5, 4, dtype=partial_dtype),
        torch.randn(2, 5, 4, dtype=partial_dtype),
        torch.randn(2, 5, 4, dtype=partial_dtype) * 0.25,
    ]
    nbx_acc = None
    pt_acc = None
    for part in partials:
        nbx_acc = NBX.accumulate(nbx_acc, part, torch.float32)
        pt_acc = PT.accumulate(pt_acc, part, torch.float32)
        assert pt_acc.dtype == nbx_acc.dtype == torch.float32
        assert torch.equal(pt_acc, nbx_acc)

    nbx_out = NBX.store(nbx_acc, store_dtype)
    pt_out = PT.store(pt_acc, store_dtype)
    assert pt_out.dtype == nbx_out.dtype == store_dtype
    assert torch.equal(pt_out, nbx_out)
