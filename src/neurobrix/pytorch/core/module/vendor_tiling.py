"""A component's VENDOR tiling: the cut its vendor's own reference makes, declared with its source - the one exception
to "Prism tiles only where a tile is the untiled component" (decision of 2026-10-16 18:40 / 21:30).

Two vendor tilings exist in the catalogue, each reproduced here as its vendor computes it, from the numbers the
declaration carries (`components/<c>/vendor_tiling.json`, written by the container builder from the registry with the vendor file and
line) - never from a model name:

* `ramp_crop` (diffusers' AutoencoderKL family: CogVideoX's `tiled_decode`, DC-AE's): latent tiles of `tile` at
  `stride`, each decoded whole; each tile's top rows blended IN PLACE with the bottom rows of the tile above
  (`blend_v`), then its left columns with the right columns of the tile on its left as that one stands
  (`blend_h`), over `blend` output pixels with the weights (1 - y / blend, y / blend); every tile cropped to `crop`
  output pixels and the crops concatenated. The output is exactly the vendor's: the crop of the last row and column
  keeps what remains.
* `mask_sum` (Allegro's `tiled_decode` / `tiled_encode`): tiles of `tile_in` at `stride_in` over the input, only as
  many as fit whole (floor((N - tile) / stride) + 1 per axis); each tile's output weighted on its overlaps by linear
  ramps - rising over its head unless it is the first on that axis, falling over its tail unless it is the last,
  time then height then width - and summed into an output of zeros at `stride_out`. Where no tile reaches, the output
  is zero, as the vendor's.

The PyTorch branch's copy, on torch tensors (the Triton branch has its own). The weights are computed as the
vendor computes them: a ramp entry is float32(i) / float32(n) (`torch.arange(n).float() / n`), a blend weight the
Python float (1 - y / blend).
"""
from __future__ import annotations

from itertools import product
from typing import Any, Callable, Dict, List
import torch

from neurobrix.core.module.vendor_tiling import at


def _ramp_tensor(
    n: int,
    rising: bool,
    rank: int,
    axis: int,
    device: torch.device,
    calc_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a broadcastable 1D linear ramp along `axis` in `calc_dtype` (opmath precision)."""
    w = torch.arange(0, n, device=device, dtype=calc_dtype) / float(n)
    if not rising:
        w = 1.0 - w
    shape = [1] * rank
    shape[axis] = n
    return w.reshape(shape)


def _blend_edge(prev_tile: torch.Tensor, tile: torch.Tensor, rank: int, axis: int, extent: int) -> None:
    """Blend the leading `extent` slices of `tile` along `axis` with the trailing `extent` slices of `prev_tile`."""
    if extent <= 0:
        return
    op = torch.float64 if tile.dtype == torch.float64 else torch.float32
    # Compute the tiny 1D float64 ramp on CPU (matching Python float 1 - y / blend), then cast and move to
    # tile.device so non-fp64 devices (e.g. Apple MPS) never allocate a device float64 tensor.
    w64 = _ramp_tensor(extent, True, rank, axis, torch.device("cpu"), calc_dtype=torch.float64)
    wa = (1.0 - w64).to(device=tile.device, dtype=op)
    wb = w64.to(device=tile.device, dtype=op)
    dst = at(rank, axis, slice(0, extent))
    src_start = int(prev_tile.shape[axis]) - extent
    src = at(rank, axis, slice(src_start, int(prev_tile.shape[axis])))
    tile[dst] = (prev_tile[src].to(op) * wa).to(tile.dtype) + (tile[dst].to(op) * wb).to(tile.dtype)


def ramp_crop(z: Any, decl: Dict[str, Any], run_tile: Callable[[Any], Any]) -> Any:
    """The vendor's `tiled_decode` of the AutoencoderKL family. `decl`: tile, stride (latent rows / columns), blend,
    crop (output pixels), in_axes (the latent's height and width axes), out_axes (the output's)."""
    th, tw = decl["tile"]
    sh, sw = decl["stride"]
    bh, bw = decl["blend"]
    ch, cw = decl["crop"]
    iy, ix = decl["in_axes"]
    oy, ox = decl["out_axes"]
    H, W = int(z.shape[iy]), int(z.shape[ix])
    rank_in = len(z.shape)
    rows: List[List[Any]] = []
    for i in range(0, H, sh):
        row = []
        for j in range(0, W, sw):
            sl = [slice(None)] * rank_in
            sl[iy], sl[ix] = slice(i, i + th), slice(j, j + tw)
            # copied out of the run that made it: an engine's arena may reuse that memory at the next tile
            row.append(run_tile(z[tuple(sl)].contiguous()).clone())
        rows.append(row)
    result_rows = []
    for i, row in enumerate(rows):
        result_row = []
        for j, tile in enumerate(row):
            r = len(tile.shape)
            if i > 0:
                a = rows[i - 1][j]
                _blend_edge(a, tile, r, oy, min(int(a.shape[oy]), int(tile.shape[oy]), bh))
            if j > 0:
                a = row[j - 1]
                _blend_edge(a, tile, r, ox, min(int(a.shape[ox]), int(tile.shape[ox]), bw))
            sl = [slice(None)] * r
            sl[oy], sl[ox] = slice(0, ch), slice(0, cw)
            result_row.append(tile[tuple(sl)])
        result_rows.append(torch.cat(result_row, dim=ox))
    return torch.cat(result_rows, dim=oy)


def _apply_overlap_ramps(y: Any, r: int, out_axes: Any, idx: tuple, counts: list[int], overlap: list[int]) -> None:
    """Apply linear overlap ramps along each tiled output axis (float32 opmath, cast per product)."""
    for ax, p, cnt, ov in zip(out_axes, idx, counts, overlap):
        if ov <= 0:
            continue
        if p > 0:
            sl = at(r, ax, slice(0, ov))
            y[sl] = (y[sl] * _ramp_tensor(ov, True, r, ax, y.device, calc_dtype=torch.float32)).to(y.dtype)
        if p < cnt - 1:
            extent = int(y.shape[ax])
            sl = at(r, ax, slice(extent - ov, extent))
            y[sl] = (y[sl] * _ramp_tensor(ov, False, r, ax, y.device, calc_dtype=torch.float32)).to(y.dtype)


def mask_sum(x: Any, decl: Dict[str, Any], run_tile: Callable[[Any], Any]) -> Any:
    """Allegro's `tiled_decode` / `tiled_encode`. `decl`: tile_in, stride_in (the input's frames, rows, columns),
    tile_out, stride_out (the output's), in_axes, out_axes (time, height, width), out_scale (the output extent per
    input unit on each axis, as a fraction [num, den])."""
    ki, si, ko, so = decl["tile_in"], decl["stride_in"], decl["tile_out"], decl["stride_out"]
    in_axes, out_axes = decl["in_axes"], decl["out_axes"]
    counts = [(int(x.shape[a]) - k) // s + 1 for a, k, s in zip(in_axes, ki, si)]
    if min(counts) < 1:
        raise ValueError(f"vendor tiling: an input of {[int(x.shape[a]) for a in in_axes]} on its tiled axes is "
                         f"smaller than one tile of {list(ki)}")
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
        _apply_overlap_ramps(y, r, out_axes, idx, counts, overlap)
        osl = [slice(None)] * r
        for a, k, s, p in zip(out_axes, ko, so, idx):
            osl[a] = slice(p * s, p * s + k)
        out[tuple(osl)] = out[tuple(osl)] + y
    return out


METHODS = {"ramp_crop": ramp_crop, "mask_sum": mask_sum}


def run_vendor_tiling(x: Any, decl: Dict[str, Any], run_tile: Callable[[Any], Any]) -> Any:
    method = decl.get("method")
    if method not in METHODS:
        raise ValueError(f"vendor tiling: method {method!r} is not one this engine reproduces ({sorted(METHODS)})")
    return METHODS[method](x, decl, run_tile)
