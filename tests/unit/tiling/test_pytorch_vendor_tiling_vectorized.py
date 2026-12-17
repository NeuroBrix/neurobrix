"""Unit tests for vectorized PyTorch vendor_tiling (bit-exact parity vs pixel-loop, O(1) op count, executor seam)."""
from __future__ import annotations

from itertools import product
import pytest
import torch

from neurobrix.core.module.vendor_tiling import at, ramp
from neurobrix.pytorch.core.module import vendor_tiling as pt_vt
from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor


def _pixel_loop_ramp_crop(z: torch.Tensor, decl: dict, run_tile) -> torch.Tensor:
    th, tw = decl["tile"]
    sh, sw = decl["stride"]
    bh, bw = decl["blend"]
    ch, cw = decl["crop"]
    iy, ix = decl["in_axes"]
    oy, ox = decl["out_axes"]
    H, W = int(z.shape[iy]), int(z.shape[ix])
    rank_in = len(z.shape)
    rows = []
    for i in range(0, H, sh):
        row = []
        for j in range(0, W, sw):
            sl = [slice(None)] * rank_in
            sl[iy], sl[ix] = slice(i, i + th), slice(j, j + tw)
            row.append(run_tile(z[tuple(sl)].contiguous()).clone())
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
                    tile[at(r, oy, y)] = a[at(r, oy, y - e)] * (1 - y / e) + tile[at(r, oy, y)] * (y / e)
            if j > 0:
                a = row[j - 1]
                e = min(int(a.shape[ox]), int(tile.shape[ox]), bw)
                for x in range(e):
                    tile[at(r, ox, x)] = a[at(r, ox, x - e)] * (1 - x / e) + tile[at(r, ox, x)] * (x / e)
            sl = [slice(None)] * r
            sl[oy], sl[ox] = slice(0, ch), slice(0, cw)
            result_row.append(tile[tuple(sl)].contiguous())
        result_rows.append(torch.cat(result_row, dim=ox))
    return torch.cat(result_rows, dim=oy)


def _pixel_loop_mask_sum(x: torch.Tensor, decl: dict, run_tile) -> torch.Tensor:
    ki, si, ko, so = decl["tile_in"], decl["stride_in"], decl["tile_out"], decl["stride_out"]
    in_axes, out_axes = decl["in_axes"], decl["out_axes"]
    counts = [(int(x.shape[a]) - k) // s + 1 for a, k, s in zip(in_axes, ki, si)]
    overlap = [k - s for k, s in zip(ko, so)]
    out, rank_in = None, len(x.shape)
    for idx in product(range(counts[0]), range(counts[1]), range(counts[2])):
        sl = [slice(None)] * rank_in
        for a, k, s, p in zip(in_axes, ki, si, idx):
            sl[a] = slice(p * s, p * s + k)
        y = run_tile(x[tuple(sl)].contiguous()).clone()
        r = len(y.shape)
        if out is None:
            shape = list(y.shape)
            for a, (num, den) in zip(out_axes, decl["out_scale"]):
                shape[a] = int(x.shape[in_axes[out_axes.index(a)]]) * num // den
            out = torch.zeros(shape, dtype=y.dtype, device=y.device)
        for ax, p, cnt, ov in zip(out_axes, idx, counts, overlap):
            if ov <= 0:
                continue
            if p > 0:
                for t, wgt in enumerate(ramp(ov, True)):
                    y[at(r, ax, t)] = y[at(r, ax, t)] * wgt
            if p < cnt - 1:
                for t, wgt in enumerate(ramp(ov, False)):
                    y[at(r, ax, t - ov)] = y[at(r, ax, t - ov)] * wgt
        osl = [slice(None)] * r
        for a, k, s, p in zip(out_axes, ko, so, idx):
            osl[a] = slice(p * s, p * s + k)
        out[tuple(osl)] = out[tuple(osl)] + y
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("shape,blend", [((1, 3, 12, 14), [4, 4]), ((2, 4, 15, 13), [5, 13])])
def test_pytorch_ramp_crop_bit_exact_vs_pixel_loop(dtype, shape, blend):
    torch.manual_seed(0)
    z = torch.randn(shape, dtype=dtype)
    decl = {
        "tile": [8, 8],
        "stride": [5, 6],
        "blend": blend,
        "crop": [10, 12],
        "in_axes": [2, 3],
        "out_axes": [2, 3],
    }

    def run_tile(tile):
        return torch.nn.functional.interpolate(tile.float(), scale_factor=2, mode="nearest").to(dtype)

    got = pt_vt.ramp_crop(z, decl, run_tile)
    ref = _pixel_loop_ramp_crop(z, decl, run_tile)
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
def test_pytorch_mask_sum_bit_exact_vs_pixel_loop(dtype):
    torch.manual_seed(1)
    x = torch.randn((1, 2, 6, 10, 10), dtype=dtype)
    decl = {
        "tile_in": [4, 6, 6],
        "stride_in": [2, 4, 4],
        "tile_out": [8, 12, 12],
        "stride_out": [4, 8, 8],
        "in_axes": [2, 3, 4],
        "out_axes": [2, 3, 4],
        "out_scale": [[2, 1], [2, 1], [2, 1]],
    }

    def run_tile(tile):
        return tile.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3).repeat_interleave(2, dim=4)

    got = pt_vt.mask_sum(x, decl, run_tile)
    ref = _pixel_loop_mask_sum(x, decl, run_tile)
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(got, ref)


def test_pytorch_vendor_tiling_op_count_is_o1_in_overlap(monkeypatch):
    calls_small, calls_large = [], []
    orig_arange = torch.arange

    def _run(blend_val, record):
        record.clear()
        monkeypatch.setattr(pt_vt.torch, "arange", lambda *a, **k: (record.append(1), orig_arange(*a, **k))[1])
        z = torch.randn((1, 2, 10, 10), dtype=torch.float32)
        decl = {
            "tile": [6, 6],
            "stride": [4, 4],
            "blend": [blend_val, blend_val],
            "crop": [8, 8],
            "in_axes": [2, 3],
            "out_axes": [2, 3],
        }
        pt_vt.ramp_crop(z, decl, lambda t: t.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3))

    _run(2, calls_small)
    _run(8, calls_large)
    assert len(calls_small) == len(calls_large) > 0


def test_executor_run_vendor_tiling_imports_and_dispatches(monkeypatch):
    from types import SimpleNamespace
    import neurobrix.pytorch.core.runtime.executor as rt_exec

    assert set(pt_vt.METHODS) == {"ramp_crop", "mask_sum"}
    decl = {
        "method": "ramp_crop",
        "tile": [6, 6],
        "stride": [4, 4],
        "blend": [2, 2],
        "crop": [8, 8],
        "in_axes": [2, 3],
        "out_axes": [2, 3],
    }
    monkeypatch.setattr(rt_exec, "ensure_extracted", lambda p: p)
    monkeypatch.setattr(
        rt_exec._branch_door,
        "names",
        lambda *a, **k: (SimpleNamespace(load_vendor_tiling=lambda c, n: decl),),
    )
    rt = RuntimeExecutor.__new__(RuntimeExecutor)
    rt._nbx_path_str = "/tmp/fake.nbx"
    comp_exec = SimpleNamespace(
        _dag={
            "input_tensor_ids": ["vae::z"],
            "output_tensor_ids": ["vae::out"],
            "tensors": {"vae::z": {"input_name": "z"}, "vae::out": {"output_name": "out"}},
        },
        run=lambda inputs: {"out": inputs["z"].repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)},
    )
    z = torch.randn((1, 2, 10, 10), dtype=torch.float32)
    res = rt._run_vendor_tiling("vae", comp_exec, {"z": z}, {})
    assert res.shape == (1, 2, 20, 20)


def test_blend_edge_never_allocates_device_float64(monkeypatch):
    """_blend_edge must compute its 1D float64 ramp on CPU and move the op-dtype weights to tile.device,
    so non-fp64 backends (such as Apple MPS) never fail with float64 device allocation errors."""
    import torch
    from neurobrix.pytorch.core.module import vendor_tiling as vt

    real_arange = torch.arange
    seen_f64_devices = []

    def guarded_arange(*args, **kwargs):
        if kwargs.get("dtype") == torch.float64:
            seen_f64_devices.append(str(kwargs.get("device")))
            if kwargs.get("device") not in (None, torch.device("cpu"), "cpu"):
                raise TypeError("Simulated non-fp64 device rejecting float64")
        return real_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", guarded_arange)

    prev_meta = torch.ones((1, 2, 8, 8), dtype=torch.float16, device="meta")
    tile_meta = torch.zeros((1, 2, 8, 8), dtype=torch.float16, device="meta")
    vt._blend_edge(prev_meta, tile_meta, rank=4, axis=2, extent=4)
    assert seen_f64_devices == ["cpu"]

    prev_tile = torch.ones((1, 2, 8, 8), dtype=torch.float16)
    tile = torch.zeros((1, 2, 8, 8), dtype=torch.float16)
    vt._blend_edge(prev_tile, tile, rank=4, axis=2, extent=4)
    assert seen_f64_devices == ["cpu", "cpu"]
    expected = torch.tensor([1.0, 0.75, 0.5, 0.25], dtype=torch.float16).reshape(1, 1, 4, 1)
    assert torch.allclose(tile[:, :, :4, :], expected.expand(1, 2, 4, 8))
