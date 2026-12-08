"""The Triton branch's tiling sizes: the library's own (`nbxtensor.tuning.tiling_sizes()`, the one place for them on this
branch), named for the files both branches share (core/module/tiling_engine.py asks the branch door for
`tiling_sizes`; the PyTorch branch's twin is `neurobrix/pytorch/tiling_sizes.py`)."""
from __future__ import annotations

from nbxtensor import tuning as _tuning

_ts = _tuning.tiling_sizes()
chunk_frames = _ts.chunk_frames
conv3d_need = _ts.conv3d_need
inplace_min_bytes = _ts.inplace_min_bytes
residual_chain_min_base_bytes_fp32 = _ts.residual_chain_min_base_bytes_fp32
spatial_overlap = _ts.spatial_overlap
