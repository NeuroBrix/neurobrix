"""A component's VENDOR tiling: the cut its vendor's own reference makes, declared with its source — the one exception
to "Prism tiles only where a tile is the untiled component" (decision of 2026-10-16 18:40 / 21:30).

Two vendor tilings exist in the catalogue, each reproduced here as its vendor computes it, from the numbers the
declaration carries (`components/<c>/vendor_tiling.json`, written by the container builder from the registry with the vendor file and
line) — never from a model name:

* `ramp_crop` (diffusers' AutoencoderKL family: CogVideoX's `tiled_decode`, DC-AE's): latent tiles of `tile` at
  `stride`, each decoded whole; each tile's top rows blended IN PLACE with the bottom rows of the tile above
  (`blend_v`), then its left columns with the right columns of the tile on its left as that one stands
  (`blend_h`), over `blend` output pixels with the weights (1 - y / blend, y / blend); every tile cropped to `crop`
  output pixels and the crops concatenated. The output is exactly the vendor's: the crop of the last row and column
  keeps what remains.
* `mask_sum` (Allegro's `tiled_decode` / `tiled_encode`): tiles of `tile_in` at `stride_in` over the input, only as
  many as fit whole (floor((N - tile) / stride) + 1 per axis); each tile's output weighted on its overlaps by linear
  ramps — rising over its head unless it is the first on that axis, falling over its tail unless it is the last,
  time then height then width — and summed into an output of zeros at `stride_out`. Where no tile reaches, the output
  is zero, as the vendor's.

Mode-polymorphic (torch or NBXTensor, the run's own kind); R33: no torch at import. The weights are computed as the
vendor computes them: a ramp entry is float32(i) / float32(n) (`torch.arange(n).float() / n`), a blend weight the
Python float (1 - y / blend).
"""
from __future__ import annotations

from typing import List

import numpy as np




def at(rank: int, axis: int, index) -> tuple:
    sl = [slice(None)] * rank
    sl[axis] = index
    return tuple(sl)


def ramp(n: int, rising: bool) -> List[float]:
    w = np.arange(0, n, dtype=np.float32) / np.float32(n)
    return [float(v) for v in (w if rising else np.float32(1) - w)]


# SEP-b scaffold: the names of this file bound to a library live in its branch copies (neurobrix.pytorch.core.module.vendor_tiling, neurobrix.triton.core.module.vendor_tiling),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__)
