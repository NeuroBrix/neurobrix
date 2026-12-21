"""Fused upsample_nearest2d + convolution, the spatially tiled convolution and the tiled RMS norm - the Triton branch's
dispatchers, which hand the library's tensors to the library (nbxtensor.nn.functional) and refuse any other kind by
name. The torch versions are the PyTorch branch's copy of this file.

Mode-agnostic: used by the op-level tiling engine (core/module/tiling_engine.py), which wires these as op_uid
interceptors on aten.convolution::N when the preceding aten.upsample_nearest2d::M was tagged for fusion by Prism.
Split from kernels/ops/fused_upsample_conv.py when that file entered nbxtensor (M1, 2026-10-29), unchanged.
"""
from typing import Any, Optional
from nbxtensor.nn.functional import pair, tiled_conv2d, tiled_upsample_conv2d
from nbxtensor.tuning import FusionUpsampleProxy
import nbxtensor



def fused_upsample_conv2d(
    proxy_or_tensor: Any,
    weight: Any,
    bias: Optional[Any] = None,
    stride: Any = 1,
    padding: Any = 1,
    dilation: Any = 1,
    transposed: bool = False,
    output_padding: Any = 0,
    groups: int = 1,
    tile_factor: int = 4,
    contract_half: bool = False,
):
    """Conv that absorbs a preceding nearest upsample when the input is a
    FusionUpsampleProxy. Falls back to a standard conv if the input is a
    materialized tensor (no upsample to fuse with - interceptor was a no-op
    fusion target).

    Streams the (upsample, conv) pair band-by-band along output H, never
    materializing the full upsampled tensor. The conv output IS materialized
    in full because downstream consumers in the DAG read it as a whole.
    `contract_half`: the convolution's store width, the DtypeEngine's decision for this op (bound at compile).
    """
    ref = proxy_or_tensor.pre_input if isinstance(proxy_or_tensor, FusionUpsampleProxy) else proxy_or_tensor
    _require_library_tensor(ref)
    return tiled_upsample_conv2d(
        proxy_or_tensor, weight, bias, stride, padding, dilation,
        transposed, output_padding, groups, tile_factor, contract_half=contract_half,
    )


def _require_library_tensor(x: Any) -> None:
    if not isinstance(x, nbxtensor.Tensor):
        raise TypeError(f"ZERO FALLBACK: the Triton branch's banded ops take the library's tensors, not {type(x).__name__}")


# ---------------------------------------------------------------------------
# Standalone tiled conv (no upsample to fuse) - for conv ops whose input is
# already materialized but whose cuDNN workspace would OOM. Tiles output H
# into bands; each band materializes only its input slice + cuDNN workspace
# at band size, while the full output stays allocated for downstream use.
# ---------------------------------------------------------------------------


def tiled_conv2d_spatial(
    input_tensor,
    weight,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    transposed: bool = False,
    output_padding=0,
    groups: int = 1,
    tile_factor: int = 4,
    *args,
    contract_half: bool = False,
    **kwargs,
):
    """Conv2d that tiles the output along H to bound cuDNN workspace.

    Input is a real tensor (no FusionUpsampleProxy here - that's
    fused_upsample_conv2d's job). Each band's transient memory:
        input_band  = (band_h × stride + halo) × W × C × dtype_bytes / tile_factor
        cudnn_ws    ~ workspace_full / tile_factor   (linear in band_h)
        conv_band   = output_bytes / tile_factor

    The library's tensors only (nbxtensor.nn.functional.tiled_conv2d). `contract_half`: the convolution's store
    width, the DtypeEngine's decision for this op (bound at compile).
    """
    sh_st, sw_st = pair(stride)
    pad_h, pad_w = pair(padding)
    dh, dw = pair(dilation)

    _require_library_tensor(input_tensor)
    return tiled_conv2d(
        input_tensor, weight, bias, sh_st, sw_st, pad_h, pad_w,
        dh, dw, groups, tile_factor, contract_half=contract_half,
    )


def tiled_rms_norm_spatial(
    input_tensor,
    weight=None,
    eps: float = 1e-6,
    tile_factor: int = 4,
    *args,
    weight_dtype=None,   # the weight's declared dtype (Triton branch: `with_declared_weight_dtype`), to the library
    **kwargs,
):
    """RMS norm, the tiling engine's interceptor: on this branch the library's rms_norm, untiled.

    RMS norm computes y = x / sqrt(mean(x^2, dim=last) + eps) * weight.
    Normalization axis is the LAST dim (channels), so each spatial row is
    independent - perfectly tilable along H without any halo or
    cross-band stats. Cuts the transient memory by tile_factor.

    Used by Sana 4Kpx VAE where 4 successive rms_norm ops produce
    [1, H, W, C] fp32 8 GB tensors that accumulate live until the next
    block consumes them.
    """

    # The library's rms_norm, untiled: on the Triton branch the kernels stream, so a single rms_norm does not
    # overflow alone (the PyTorch branch's copy tiles torch's along H).
    _require_library_tensor(input_tensor)
    from nbxtensor.nn.functional import rms_norm as nbx_rms_norm
    return nbx_rms_norm(input_tensor, input_tensor.shape[-1:], weight, eps, weight_dtype=weight_dtype)


# Self-managed dtype (the DtypeEngine does not wrap these): fused_upsample_conv2d may receive a FusionUpsampleProxy as
# arg[0], and the public dispatchers (the tiling engine's op_uid interceptors) delegate to the library's banded convs,
# which manage their own dtype (marked in nbxtensor).
fused_upsample_conv2d.self_manages_dtype = True
tiled_conv2d_spatial.self_manages_dtype = True
tiled_rms_norm_spatial.self_manages_dtype = True
