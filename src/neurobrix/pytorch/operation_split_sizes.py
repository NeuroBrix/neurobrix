"""Operation-split sizing rules for the PyTorch branch.

Re-exports the operation-split rules from `neurobrix.pytorch.tiling_sizes` so `OperationSplitter`
and the `operation_split` section of Prism read from their own sizing door without altering any
key of `pytorch/tiling.yml` or `pytorch/tiling_sizes.py`.
"""
from __future__ import annotations

from neurobrix.pytorch.tiling_sizes import (
    chunk_frames,
    conv2d_band_bytes,
    conv3d_chunk_bytes,
    conv3d_need,
    conv3d_one_shot_peak,
    conv_band_factor,
    inplace_min_bytes,
    op_budget_bytes,
    op_budget_fraction,
    residual_chain_band_factor,
    residual_chain_min_base_bytes_fp32,
    rms_norm_band_factor,
    rms_norm_overflows,
    tiled_conv2d_band_bytes,
    tiled_conv2d_bands,
    upsample_overflows,
)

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
