"""Operation-split sizing rules for the Triton branch (zero Torch).

Re-exports the library's operation-split rules (`nbxtensor.tuning.tiling_sizes()`) so
`OperationSplitter`, `conv3d_chunks`, and the `operation_split` section of Prism read from their
own sizing door without altering `triton/tiling_sizes.py`.
"""
from __future__ import annotations

from nbxtensor import tuning as _tuning

_ts = _tuning.tiling_sizes()

chunk_frames = _ts.chunk_frames
conv2d_band_bytes = _ts.conv2d_band_bytes
conv3d_chunk_bytes = _ts.conv3d_chunk_bytes
conv3d_need = _ts.conv3d_need
conv3d_one_shot_peak = _ts.conv3d_one_shot_peak
conv_band_factor = _ts.conv_band_factor
inplace_min_bytes = _ts.inplace_min_bytes
op_budget_bytes = _ts.op_budget_bytes
op_budget_fraction = _ts.op_budget_fraction
residual_chain_band_factor = _ts.residual_chain_band_factor
residual_chain_min_base_bytes_fp32 = _ts.residual_chain_min_base_bytes_fp32
rms_norm_band_factor = _ts.rms_norm_band_factor
rms_norm_overflows = _ts.rms_norm_overflows
tiled_conv2d_band_bytes = _ts.tiled_conv2d_band_bytes
tiled_conv2d_bands = _ts.tiled_conv2d_bands
upsample_overflows = _ts.upsample_overflows

__all__ = [
    "chunk_frames",
    "conv2d_band_bytes",
    "conv3d_chunk_bytes",
    "conv3d_need",
    "conv3d_one_shot_peak",
    "conv_band_factor",
    "inplace_min_bytes",
    "op_budget_bytes",
    "op_budget_fraction",
    "residual_chain_band_factor",
    "residual_chain_min_base_bytes_fp32",
    "rms_norm_band_factor",
    "rms_norm_overflows",
    "tiled_conv2d_band_bytes",
    "tiled_conv2d_bands",
    "upsample_overflows",
]
