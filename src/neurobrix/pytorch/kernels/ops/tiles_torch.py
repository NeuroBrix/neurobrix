"""A large tensor computed tile by tile, the PyTorch branch's blend (the Triton branch has its own): each tile's result
crossfaded into the whole over the overlap it shares with its neighbours, the whole divided by the summed weights once
at the end.

Where the tiles sit, their size and stride, and which axes are tiled are the caller's decisions (the TilingEngine of
`neurobrix.pytorch.core.module.tiling_engine`); this module is the mechanism, on torch tensors.

Feathered, not boxed: a tile weighs 1 in its interior and ramps down linearly across each overlap it shares with a
neighbour, (i + 0.5) / overlap, so two tiles' weights sum to exactly 1 at every overlapped element (a crossfade). A box
weight (every tile 1, then divide) switched the average abruptly wherever the number of covering tiles changed: a
line at every tile stride (CogVideoX-2b's 64-px grid and Wan2.1-T2V's 96-px grid, 2026-09-27). It is not the diffusers
formula (blend_h / blend_v ramp the previous tile's tail into the next tile's head and crop each tile to the stride),
so a tile-level comparison with a vendor's tiled decode keeps a residual by construction.

The weights are float32, computed on the host element by element ((i + 0.5) / overlap, a minimum, a product across
the tiled axes), then cast once to the result's dtype on its device.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

__all__ = ["crossfade_ramp", "TileBlend"]


def crossfade_ramp(n: int, before: int, after: int) -> torch.Tensor:
    """The float32 weights of `n` elements along one axis: 1 inside, a linear ramp (i + 0.5) / overlap across the
    `before` elements shared with the previous tile and the `after` elements shared with the next."""
    r = torch.ones(n, dtype=torch.float32)
    if before > 0:
        k = min(before, n)
        r[:k] = torch.minimum(r[:k], (torch.arange(k, dtype=torch.float32) + 0.5) / before)
    if after > 0:
        k = min(after, n)
        r[n - k:] = torch.minimum(r[n - k:], (torch.arange(k, 0, -1, dtype=torch.float32) - 0.5) / after)
    return r


class TileBlend:
    """The whole a set of overlapping tiles' results is crossfaded into.

    `like`: a tile's result (the accumulators take its dtype and device). `out_shape`: the whole. `weight_shape`: the
    summed weights, of the whole's rank (size 1 on an axis every tile covers whole, so the final divide broadcasts).
    `axes`: one `(axis, starts, length)` per tiled axis of the result — the output start of every tile along it, in
    order, and a tile's output length. `add(result, index)` places a tile given its position index along each of
    `axes`; `result()` is the whole."""

    def __init__(self, like: torch.Tensor, out_shape: Sequence[int], weight_shape: Sequence[int],
                 axes: Sequence[Tuple[int, Sequence[int], int]]):
        self._ndim = len(out_shape)
        self._axes: List[Tuple[int, List[int], int, int]] = [
            (axis, [int(s) for s in starts], int(length), int(out_shape[axis])) for axis, starts, length in axes]
        self._like = like
        self.output = like.new_zeros(list(out_shape), device=like.device)
        self.weight = like.new_zeros(list(weight_shape), device=like.device)

    def add(self, result: torch.Tensor, index: Sequence[int]) -> None:
        osl, rsl = [slice(None)] * self._ndim, [slice(None)] * self._ndim
        shape, ramps = [1] * self._ndim, []
        for (axis, starts, length, extent), i in zip(self._axes, index):
            o = starts[i]
            n = min(length, extent - o)
            osl[axis], rsl[axis], shape[axis] = slice(o, o + n), slice(0, n), n
            before = max(0, starts[i - 1] + length - o) if i > 0 else 0
            after = max(0, o + length - starts[i + 1]) if i + 1 < len(starts) else 0
            ramps.append((axis, crossfade_ramp(n, before, after)))
        window = torch.ones(shape, dtype=torch.float32)
        for axis, r in ramps:
            along = [1] * self._ndim
            along[axis] = shape[axis]
            window = window * r.reshape(along)
        w = window.to(device=self._like.device, dtype=self._like.dtype)
        osl, rsl = tuple(osl), tuple(rsl)
        self.output[osl] = self.output[osl] + result[rsl] * w
        self.weight[osl] = self.weight[osl] + w

    def result(self) -> torch.Tensor:
        """The whole: the weighted sum divided by the summed weights."""
        return self.output / self.weight
