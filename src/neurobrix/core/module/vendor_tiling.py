"""A component's VENDOR tiling: the cut its vendor's own reference makes, declared with its source - the one exception
to "Prism tiles only where a tile is the untiled component" (decision of 2026-10-16 18:40 / 21:30).

This shared module holds only the pure-Python `at()` and `ramp()` helpers; `ramp_crop` and `mask_sum` live in the branch copies (`neurobrix.{pytorch,triton}.core.module.vendor_tiling`).

Two vendor tilings exist in the catalogue, each reproduced in the branch copies as its vendor computes it, from the numbers the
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

Two facts say what stands around the cut. `tiles_when`: the vendor tiles every request ("always"), or only one whose
latent height or width is above a tile's ("latent_extent_above_tile"), and decodes any other as it does without tiles.
`tail_component`: the component the vendor runs once on the joined tiles, or on the whole output of a request it does
not tile; None when it runs nothing after them.

Mode-polymorphic (torch or NBXTensor, the run's own kind); R33: no torch at import. The weights are computed as the
vendor computes them: a ramp entry is float32(i) / float32(n) (`torch.arange(n).float() / n`), a blend weight the
Python float (1 - y / blend).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.runtime import symexpr

ALWAYS = "always"
LATENT_ABOVE_TILE = "latent_extent_above_tile"


def read_facts_around_the_cut(decl: Mapping[str, Any], where: str) -> None:
    """Refuse by name a declaration that does not say when its vendor tiles and what it runs after the tiles."""
    read_fact(decl, "tiles_when", where=where, kind=str, allowed=(ALWAYS, LATENT_ABOVE_TILE))
    read_fact(decl, "tail_component", where=where, kind=str, nullable=True)


def tiles(decl: Mapping[str, Any], extents: Sequence[int]) -> bool:
    """Whether the vendor tiles an input of `extents` on its tiled axes (`in_axes`, height and width the last two): the
    latent of a decoder, the picture of an encoder."""
    if decl["tiles_when"] == ALWAYS:
        return True
    tile = decl["tile"] if decl["method"] == "ramp_crop" else decl["tile_in"]
    return any(int(have) > int(n) for have, n in zip(list(extents)[-2:], tile[-2:]))


def summed_shape(decl: Mapping[str, Any], out: Sequence[int], extents: Sequence[int]) -> list[int]:
    """The shape `mask_sum` sums its tiles into for an input of `extents` on its tiled axes, `out` being the shape of any
    output of the component: the declaration states each tiled axis's extent per input unit."""
    shape = [int(n) for n in out]
    for axis, n, (num, den) in zip(decl["out_axes"], extents, decl["out_scale"]):
        shape[axis] = int(n) * num // den
    return shape


def _fed(clip: Mapping[str, Any], component: str) -> list:
    """The dimensions of the one tensor `component` is fed."""
    fed = [t for t in clip["input_tensor_ids"] if not clip["tensors"][t].get("is_parameter")]
    if len(fed) != 1:
        raise RuntimeError(f"ZERO FALLBACK: a vendor's tiling feeds {component!r} one tensor and its graph reads {fed}.")
    return clip["tensors"][fed[0]]["symbolic_shape"]["dims"]


def _symbol(dim: Any) -> str | None:
    return dim["id"] if isinstance(dim, dict) and dim.get("type") == "symbol" else None


def tiled_symbols(clip: Mapping[str, Any], component: str, decl: Mapping[str, Any]) -> list[str]:
    """The symbols of the input axes the vendor cuts, in `in_axes`'s order. An axis its graph holds at one extent cannot
    be fed a tile: refused by name."""
    dims = _fed(clip, component)
    sids = [_symbol(dims[axis]) for axis in decl["in_axes"]]
    if None in sids:
        axis = decl["in_axes"][sids.index(None)]
        raise RuntimeError(f"ZERO FALLBACK: the vendor of {component!r} cuts axis {axis} of its input, and its graph holds "
                           f"that axis at {dims[axis]!r}.")
    return sids


def fed_symbols(clip: Mapping[str, Any], component: str, shape: Sequence[int]) -> Dict[str, int]:
    """{symbol name: extent} of `component`'s one input fed a tensor of `shape`; a shape its graph does not read is
    refused by name."""
    dims, table, bound = _fed(clip, component), clip["symbolic_context"]["symbols"], {}
    if len(dims) != len(shape) or any(_symbol(d) is None and d != n for d, n in zip(dims, shape)):
        raise RuntimeError(f"ZERO FALLBACK: {component!r} reads {dims} and its vendor's tiling feeds it {list(shape)}.")
    for dim, n in zip(dims, shape):
        if (sid := _symbol(dim)) is not None:
            bound[table[sid]["name"]] = int(n)
    return bound


def ends_of(clip: Mapping[str, Any], symbols: Mapping[str, int], width: int) -> tuple:
    """(the shape of the output of the graph `clip` at the extents `symbols`, its bytes, the bytes of its inputs), an
    element taking `width` bytes."""
    def shape_of(tid):
        return [int(symexpr.evaluate(d, lambda sid, _name: symbols[sid], symexpr.SHAPE))
                for d in clip["tensors"][tid]["symbolic_shape"]["dims"]]
    out = shape_of(clip["output_tensor_ids"][0])
    fed = [t for t in clip["input_tensor_ids"] if not clip["tensors"][t].get("is_parameter")]
    return out, math.prod(out) * width, sum(math.prod(shape_of(t)) * width for t in fed)


def at(rank: int, axis: int, index) -> tuple:
    sl = [slice(None)] * rank
    sl[axis] = index
    return tuple(sl)


def ramp(n: int, rising: bool) -> list[float]:
    w = np.arange(0, n, dtype=np.float32) / np.float32(n)
    return [float(v) for v in (w if rising else np.float32(1) - w)]
