"""Card-less equivalence and O(1) launch-count tests for vectorized Triton vendor_tiling."""
from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pytest

from neurobrix.core.module.vendor_tiling import at, ramp
from neurobrix.triton.core.module import vendor_tiling as vt


class _OpCounter:
    def __init__(self) -> None:
        self.getitem = 0
        self.setitem = 0
        self.mul = 0
        self.add = 0
        self.contiguous = 0
        self.clone = 0
        self.from_numpy = 0
        self.zeros = 0

    @property
    def blend_ops(self) -> int:
        return self.getitem + self.setitem + self.mul + self.add


class _CountingTensor:
    """Minimal NumPy-backed NBXTensor stub tracking slice/arithmetic/copy op counts."""

    def __init__(self, arr: np.ndarray, counter: _OpCounter, device: str = "cuda:0") -> None:
        self._arr = arr
        self._counter = counter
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

    def is_contiguous(self) -> bool:
        return bool(self._arr.flags["C_CONTIGUOUS"])

    def contiguous(self) -> "_CountingTensor":
        self._counter.contiguous += 1
        return _CountingTensor(np.ascontiguousarray(self._arr), self._counter, self.device)

    def clone(self) -> "_CountingTensor":
        self._counter.clone += 1
        return _CountingTensor(self._arr.copy(), self._counter, self.device)

    def to(self, dtype) -> "_CountingTensor":
        return _CountingTensor(self._arr.astype(dtype), self._counter, self.device)

    def __getitem__(self, item):
        self._counter.getitem += 1
        return _CountingTensor(self._arr[item], self._counter, self.device)

    def __setitem__(self, item, value):
        self._counter.setitem += 1
        rhs = value._arr if isinstance(value, _CountingTensor) else value
        self._arr[item] = rhs

    def __mul__(self, other):
        self._counter.mul += 1
        rhs = other._arr if isinstance(other, _CountingTensor) else other
        return _CountingTensor(self._arr * rhs, self._counter, self.device)

    def __add__(self, other):
        self._counter.add += 1
        rhs = other._arr if isinstance(other, _CountingTensor) else other
        return _CountingTensor(self._arr + rhs, self._counter, self.device)

    def __sub__(self, other):
        rhs = other._arr if isinstance(other, _CountingTensor) else other
        return _CountingTensor(self._arr - rhs, self._counter, self.device)

    def numpy(self) -> np.ndarray:
        return self._arr.copy()


def _ref_ramp_crop(z: np.ndarray, decl: Dict[str, Any], run_tile) -> np.ndarray:
    """Original per-pixel Python loop reference for ramp_crop."""
    th, tw = decl["tile"]
    sh, sw = decl["stride"]
    bh, bw = decl["blend"]
    ch, cw = decl["crop"]
    iy, ix = decl["in_axes"]
    oy, ox = decl["out_axes"]
    H, W = int(z.shape[iy]), int(z.shape[ix])
    rank_in = len(z.shape)
    rows: List[List[np.ndarray]] = []
    for i in range(0, H, sh):
        row = []
        for j in range(0, W, sw):
            sl = [slice(None)] * rank_in
            sl[iy], sl[ix] = slice(i, i + th), slice(j, j + tw)
            row.append(run_tile(np.ascontiguousarray(z[tuple(sl)])).copy())
        rows.append(row)
    result_rows = []
    for i, row in enumerate(rows):
        result_row = []
        for j, tile in enumerate(row):
            r = len(tile.shape)
            if i > 0:
                a = rows[i - 1][j]
                e = min(int(a.shape[oy]), int(tile.shape[oy]), bh)
                for y in range(e):
                    wa, wb = np.float32(1 - y / e), np.float32(y / e)
                    lhs = (a[at(r, oy, y - e)].astype(np.float32) * wa).astype(tile.dtype)
                    rhs = (tile[at(r, oy, y)].astype(np.float32) * wb).astype(tile.dtype)
                    tile[at(r, oy, y)] = lhs + rhs
            if j > 0:
                a = row[j - 1]
                e = min(int(a.shape[ox]), int(tile.shape[ox]), bw)
                for x in range(e):
                    wa, wb = np.float32(1 - x / e), np.float32(x / e)
                    lhs = (a[at(r, ox, x - e)].astype(np.float32) * wa).astype(tile.dtype)
                    rhs = (tile[at(r, ox, x)].astype(np.float32) * wb).astype(tile.dtype)
                    tile[at(r, ox, x)] = lhs + rhs
            sl = [slice(None)] * r
            sl[oy], sl[ox] = slice(0, ch), slice(0, cw)
            result_row.append(np.ascontiguousarray(tile[tuple(sl)]))
        result_rows.append(np.concatenate(result_row, axis=ox))
    return np.concatenate(result_rows, axis=oy)


def _ref_mask_sum(x: np.ndarray, decl: Dict[str, Any], run_tile) -> np.ndarray:
    """Original per-pixel Python loop reference for mask_sum."""
    ki, si, ko, so = decl["tile_in"], decl["stride_in"], decl["tile_out"], decl["stride_out"]
    in_axes, out_axes = decl["in_axes"], decl["out_axes"]
    counts = [(int(x.shape[a]) - k) // s + 1 for a, k, s in zip(in_axes, ki, si)]
    overlap = [k - s for k, s in zip(ko, so)]
    out = None
    rank_in = len(x.shape)
    for n in range(counts[0]):
        for h in range(counts[1]):
            for w in range(counts[2]):
                idx = (n, h, w)
                sl = [slice(None)] * rank_in
                for a, k, s, p in zip(in_axes, ki, si, idx):
                    sl[a] = slice(p * s, p * s + k)
                y = run_tile(np.ascontiguousarray(x[tuple(sl)])).copy()
                r = len(y.shape)
                if out is None:
                    shape = list(y.shape)
                    for a, (num, den) in zip(out_axes, decl["out_scale"]):
                        shape[a] = int(x.shape[in_axes[out_axes.index(a)]]) * num // den
                    out = np.zeros(shape, dtype=y.dtype)
                for ax, p, cnt, ov in zip(out_axes, idx, counts, overlap):
                    if ov <= 0:
                        continue
                    if p > 0:
                        for t, wgt in enumerate(ramp(ov, True)):
                            y[at(r, ax, t)] = (y[at(r, ax, t)].astype(np.float32) * np.float32(wgt)).astype(y.dtype)
                    if p < cnt - 1:
                        for t, wgt in enumerate(ramp(ov, False)):
                            y[at(r, ax, t - ov)] = (y[at(r, ax, t - ov)].astype(np.float32) * np.float32(wgt)).astype(y.dtype)
                osl = [slice(None)] * r
                for a, k, s, p in zip(out_axes, ko, so, idx):
                    osl[a] = slice(p * s, p * s + k)
                out[tuple(osl)] = out[tuple(osl)] + y
    return out


@pytest.fixture
def patched_nbx(monkeypatch):
    counter = _OpCounter()

    class _FakeTensorCls:
        @staticmethod
        def from_numpy(arr, device=None):
            counter.from_numpy += 1
            return _CountingTensor(arr, counter, device or "cuda:0")

    def _fake_zeros(shape, dtype=None, device=None):
        counter.zeros += 1
        return _CountingTensor(np.zeros(list(shape), dtype=dtype), counter, device or "cuda:0")

    monkeypatch.setattr(vt, "_is_nbx", lambda t: isinstance(t, _CountingTensor))
    monkeypatch.setattr(vt.nbxtensor, "zeros", _fake_zeros)
    monkeypatch.setattr(vt.nbxtensor, "Tensor", _FakeTensorCls)
    return counter


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize(
    "shape,decl",
    [
        ((1, 3, 2, 40, 56), {"tile": [16, 16], "stride": [12, 12], "blend": [4, 4], "crop": [12, 12], "in_axes": [3, 4], "out_axes": [3, 4]}),
        ((1, 2, 1, 37, 45), {"tile": [16, 16], "stride": [12, 12], "blend": [5, 7], "crop": [12, 12], "in_axes": [3, 4], "out_axes": [3, 4]}),
        ((1, 2, 1, 23, 21), {"tile": [10, 10], "stride": [7, 7], "blend": [3, 5], "crop": [7, 7], "in_axes": [3, 4], "out_axes": [3, 4]}),
        ((1, 3, 25, 29), {"tile": [12, 14], "stride": [12, 14], "blend": [0, 0], "crop": [12, 14], "in_axes": [2, 3], "out_axes": [2, 3]}),
        ((1, 2, 70, 70), {"tile": [40, 40], "stride": [32, 32], "blend": [32, 32], "crop": [32, 32], "in_axes": [2, 3], "out_axes": [2, 3]}),
    ],
)
def test_ramp_crop_matches_pixel_loop_reference(patched_nbx, shape, decl, dtype) -> None:
    z = np.random.default_rng(42).standard_normal(shape).astype(dtype)
    ref = _ref_ramp_crop(z, decl, lambda t: (t.astype(np.float32) * 1.25 + 0.5).astype(dtype))
    got = vt.ramp_crop(_CountingTensor(z, patched_nbx), decl, lambda t: (t.to(np.float32) * 1.25 + 0.5).to(dtype)).numpy()
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize(
    "shape,decl",
    [
        ((1, 4, 12, 40, 40), {"tile_in": [8, 16, 16], "stride_in": [4, 12, 12], "tile_out": [8, 16, 16], "stride_out": [4, 12, 12], "in_axes": [2, 3, 4], "out_axes": [2, 3, 4], "out_scale": [[1, 1], [1, 1], [1, 1]]}),
        ((1, 2, 11, 27, 31), {"tile_in": [5, 11, 13], "stride_in": [3, 8, 9], "tile_out": [5, 11, 13], "stride_out": [3, 8, 9], "in_axes": [2, 3, 4], "out_axes": [2, 3, 4], "out_scale": [[1, 1], [1, 1], [1, 1]]}),
        ((1, 2, 8, 16, 16), {"tile_in": [4, 8, 8], "stride_in": [4, 8, 8], "tile_out": [4, 8, 8], "stride_out": [4, 8, 8], "in_axes": [2, 3, 4], "out_axes": [2, 3, 4], "out_scale": [[1, 1], [1, 1], [1, 1]]}),
    ],
)
def test_mask_sum_matches_pixel_loop_reference(patched_nbx, shape, decl, dtype) -> None:
    x = np.random.default_rng(7).standard_normal(shape).astype(dtype)
    ref = _ref_mask_sum(x, decl, lambda t: (t.astype(np.float32) * 0.75 - 0.25).astype(dtype))
    got = vt.mask_sum(_CountingTensor(x, patched_nbx), decl, lambda t: (t.to(np.float32) * 0.75 - 0.25).to(dtype)).numpy()
    np.testing.assert_array_equal(got, ref)


def test_ramp_crop_launch_count_is_o1_independent_of_blend(patched_nbx) -> None:
    z = np.zeros((1, 2, 1, 128, 128), dtype=np.float32)
    decl_small = {"tile": [64, 64], "stride": [32, 32], "blend": [2, 2], "crop": [32, 32], "in_axes": [3, 4], "out_axes": [3, 4]}
    decl_large = {"tile": [64, 64], "stride": [32, 32], "blend": [64, 64], "crop": [32, 32], "in_axes": [3, 4], "out_axes": [3, 4]}

    vt.ramp_crop(_CountingTensor(z, patched_nbx), decl_small, lambda t: t)
    ops_small = patched_nbx.blend_ops

    patched_nbx.getitem = patched_nbx.setitem = patched_nbx.mul = patched_nbx.add = 0
    vt.ramp_crop(_CountingTensor(z, patched_nbx), decl_large, lambda t: t)
    ops_large = patched_nbx.blend_ops

    assert ops_small == ops_large


def test_mask_sum_launch_count_is_o1_independent_of_overlap(patched_nbx) -> None:
    x = np.zeros((1, 2, 4, 128, 128), dtype=np.float32)
    # Both grids yield 2x2x2 = 8 tiles; overlap differs (2 vs 32)
    decl_small = {"tile_in": [2, 64, 64], "stride_in": [2, 62, 62], "tile_out": [2, 64, 64], "stride_out": [2, 62, 62], "in_axes": [2, 3, 4], "out_axes": [2, 3, 4], "out_scale": [[1, 1], [1, 1], [1, 1]]}
    decl_large = {"tile_in": [2, 96, 96], "stride_in": [2, 32, 32], "tile_out": [2, 96, 96], "stride_out": [2, 32, 32], "in_axes": [2, 3, 4], "out_axes": [2, 3, 4], "out_scale": [[1, 1], [1, 1], [1, 1]]}

    vt.mask_sum(_CountingTensor(x, patched_nbx), decl_small, lambda t: t)
    ops_small = patched_nbx.blend_ops

    patched_nbx.getitem = patched_nbx.setitem = patched_nbx.mul = patched_nbx.add = 0
    vt.mask_sum(_CountingTensor(x, patched_nbx), decl_large, lambda t: t)
    ops_large = patched_nbx.blend_ops

    assert ops_small == ops_large
