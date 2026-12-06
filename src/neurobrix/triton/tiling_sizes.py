"""The Triton branch's tiling sizes: the library's own (`nbxtensor.ops.tiling_sizes`, the one place for them on this
branch), named for the files both branches share (core/module/tiling_engine.py asks the branch door for
`tiling_sizes`; the PyTorch branch's twin is `neurobrix/pytorch/tiling_sizes.py`)."""
from __future__ import annotations

from nbxtensor.ops.tiling_sizes import (chunk_frames, conv3d_need, inplace_min_bytes,  # noqa: F401 (the door's names)
                                        residual_chain_min_base_bytes_fp32, spatial_overlap)
