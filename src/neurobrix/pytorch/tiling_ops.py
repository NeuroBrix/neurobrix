"""The PyTorch branch's tiled operations (red line R34: a PyTorch run never imports nbxtensor).

What a tiled compiled or sequential run computes band by band, with torch, and the library's torch-free pieces it reads,
copied here because the PyTorch branch never reaches the library:
  * the tile blend (`TileBlend`, `crossfade_ramp`): the twin of `nbxtensor.ops.tiles`, the same crossfade;
  * the upsample proxy (`FusionUpsampleProxy`, `make_upsample_proxy_interceptor`, `pair`): the twin of
    `nbxtensor.ops.fused_upsample_conv`'s, the sentinel an intercepted upsample returns for its conv to stream;
  * the band-streamed convolutions and RMS norm (`fused_upsample_conv2d`, `tiled_conv2d_spatial`,
    `tiled_rms_norm_spatial`): torch's own, moved from the kernels package (whose import loads the library).
The twins are held equal to the library's by tests/unit/runtime/test_the_pytorch_tiling_twins_match_the_library.py.
The Triton branch takes the library's own (`core/module/tiling_engine._branch_tiled_ops`).
"""
from __future__ import annotations

from typing import Any, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F



def crossfade_ramp(n: int, before: int, after: int) -> np.ndarray:
    """The float32 weights of `n` elements along one axis: 1 inside, a linear ramp (i + 0.5) / overlap across the
    `before` elements shared with the previous tile and the `after` elements shared with the next."""
    r = np.ones(n, dtype=np.float32)
    if before > 0:
        k = min(before, n)
        r[:k] = np.minimum(r[:k], (np.arange(k, dtype=np.float32) + 0.5) / before)
    if after > 0:
        k = min(after, n)
        r[n - k:] = np.minimum(r[n - k:], (np.arange(k, 0, -1, dtype=np.float32) - 0.5) / after)
    return r


class TileBlend:
    """The whole a set of overlapping tiles' results is crossfaded into.

    `like`: a tile's result (the accumulators take its dtype and device). `out_shape`: the whole. `weight_shape`: the
    summed weights, of the whole's rank (size 1 on an axis every tile covers whole, so the final divide broadcasts).
    `axes`: one `(axis, starts, length)` per tiled axis of the result — the output start of every tile along it, in
    order, and a tile's output length. `add(result, index)` places a tile given its position index along each of
    `axes`; `result()` is the whole."""

    def __init__(self, like: Any, out_shape: Sequence[int], weight_shape: Sequence[int],
                 axes: Sequence[Tuple[int, Sequence[int], int]]):
        self._ndim = len(out_shape)
        self._axes: List[Tuple[int, List[int], int, int]] = [
            (axis, [int(s) for s in starts], int(length), int(out_shape[axis])) for axis, starts, length in axes]
        self._like = like
        self.output = like.new_zeros(list(out_shape), device=like.device)
        self.weight = like.new_zeros(list(weight_shape), device=like.device)

    def add(self, result: Any, index: Sequence[int]) -> None:
        osl, rsl = [slice(None)] * self._ndim, [slice(None)] * self._ndim
        shape, ramps = [1] * self._ndim, []
        for (axis, starts, length, extent), i in zip(self._axes, index):
            o = starts[i]
            n = min(length, extent - o)
            osl[axis], rsl[axis], shape[axis] = slice(o, o + n), slice(0, n), n
            before = max(0, starts[i - 1] + length - o) if i > 0 else 0
            after = max(0, o + length - starts[i + 1]) if i + 1 < len(starts) else 0
            ramps.append((axis, crossfade_ramp(n, before, after)))
        window = np.ones(shape, dtype=np.float32)
        for axis, r in ramps:
            along = [1] * self._ndim
            along[axis] = shape[axis]
            window = window * r.reshape(along)
        w = self._like.new_tensor(np.ascontiguousarray(window))
        osl, rsl = tuple(osl), tuple(rsl)
        self.output[osl] = self.output[osl] + result[rsl] * w
        self.weight[osl] = self.weight[osl] + w

    def result(self) -> Any:
        """The whole: the weighted sum divided by the summed weights."""
        return self.output / self.weight


class FusionUpsampleProxy:
    """Sentinel returned by an intercepted upsample op so the next conv
    can find the pre-upsample input + scales without the upsample tensor
    ever being materialized.

    Holds: pre_upsample input tensor, scales_h, scales_w, intended output
    shape. Stored in the CompiledSequence arena slot that would normally
    hold the upsample output tensor. Only the paired conv interceptor reads
    this slot — verified at Prism planning time (single consumer).
    """

    __slots__ = ("pre_input", "scales_h", "scales_w", "output_shape", "dtype", "device")

    # ── observability ──────────────────────────────────────────────────────
    # THE RULE: a brick that replaces a call site preserves the observability
    # of that site. This proxy stands in for an upsample op, and the per-op
    # recorder drops anything that is not a tensor — so two of the three
    # spatial upsamples of the Wan VAE produced no record at all, and every
    # cross-engine walk was blind exactly there. The proxy therefore produces
    # the record itself.
    #
    # It costs nothing and it is EXACT, because a nearest upsample only
    # replicates: every input value appears scales_h x scales_w times, so
    #     l2(up(x)) == sqrt(sh*sw) * l2(x)
    # and the first row of the result is the first row of the input with each
    # element repeated sw times. No tensor is materialized — which is the
    # whole reason this proxy exists.

    def nbx_observable_summary(self) -> dict:
        """What the replaced upsample would have reported, without materializing it."""
        import math
        x = self.pre_input
        sh = max(1, int(round(float(self.scales_h))))
        sw = max(1, int(round(float(self.scales_w))))
        # `self.dtype` is a __slots__ field the interceptor does not always set,
        # and `getattr(x, "dtype", self.dtype)` would evaluate it EAGERLY as the
        # default — raising AttributeError before the getattr ever runs.
        dt = getattr(x, "dtype", None)
        if dt is None:
            dt = getattr(self, "dtype", None)
        out = {"shape": list(self.output_shape), "dtype": str(dt),
               "synthetic": True, "replaced_by": "fused_upsample_conv2d"}
        try:
            flat = x.reshape(-1)
            head_src = flat[:10]
            head_src = (head_src.tolist() if hasattr(head_src, "tolist")
                        else list(head_src))
            head = [float(v) for v in head_src for _ in range(sw)][:10]
            out["head10"] = head
            if hasattr(x, "detach"):               # a torch tensor (the compiled engine): its own fp32 norm, torch never imported
                l2 = float(x.detach().reshape(-1).float().norm().item())
            else:                                  # NBXTensor -> numpy
                import numpy as _np
                l2 = float(_np.linalg.norm(
                    _np.asarray(x.numpy(), dtype=_np.float64).ravel()))
            out["l2_norm"] = l2 * math.sqrt(sh * sw)
        except Exception as exc:                   # a summary must never break a run
            out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    def __init__(self, pre_input, scales_h, scales_w, output_shape):
        self.pre_input = pre_input
        self.scales_h = float(scales_h)
        self.scales_w = float(scales_w)
        self.output_shape = tuple(output_shape)
        self.dtype = getattr(pre_input, "dtype", None)
        self.device = getattr(pre_input, "device", None)

    @property
    def shape(self):
        return self.output_shape

    @property
    def ndim(self):
        return len(self.output_shape)

    # Sentinel: FusionUpsampleProxy holds no GPU allocation of its own
    # (it just references the pre-upsample tensor + scales). The triton
    # sequence's deferred-free accounting (sequence.py:_run_single_device)
    # reads `_nbytes` to size the drain budget; expose 0 here so the
    # proxy is a no-op in that accounting path. The actual pre-upsample
    # tensor lives in its own arena slot and is freed when that slot is
    # killed independently.
    @property
    def _nbytes(self):
        return 0

    def nbytes(self) -> int:
        """The bytes held, as `NBXTensor.nbytes()`: a slot's value answers one call, whatever it is."""
        return self._nbytes

    def __repr__(self):
        return (
            f"FusionUpsampleProxy(pre={tuple(self.pre_input.shape)}, "
            f"scales=({self.scales_h},{self.scales_w}), "
            f"out_shape={self.output_shape})"
        )


def make_upsample_proxy_interceptor():
    """Return an interceptor that turns an upsample into a FusionUpsampleProxy
    (no compute, no allocation of the full upsampled tensor)."""

    def _proxy(input_tensor, output_size=None, scales_h=None, scales_w=None,
               *args, **kwargs):
        # Resolve scales: prefer explicit scales args (Sana 4Kpx graph stores
        # both output_size and scales). Fall back to ratio if scales missing.
        ih = input_tensor.shape[2]
        iw = input_tensor.shape[3]
        if scales_h is None or scales_w is None:
            if isinstance(output_size, (list, tuple)):
                oh, ow = int(output_size[0]), int(output_size[1])
            else:
                oh = ow = int(output_size)
            sh = oh / ih
            sw = ow / iw
        else:
            sh = float(scales_h)
            sw = float(scales_w)
            oh = int(ih * sh)
            ow = int(iw * sw)
        n, c = input_tensor.shape[0], input_tensor.shape[1]
        return FusionUpsampleProxy(input_tensor, sh, sw, (n, c, oh, ow))

    return _proxy


def pair(v):
    """(h, w) of a convolution argument given as one int or a pair."""
    if isinstance(v, (list, tuple)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


def fused_upsample_conv2d(
    proxy_or_tensor, weight, bias, stride, padding, dilation,
    transposed, output_padding, groups, tile_factor,
):
    """Band-streaming fused upsample+conv with REAL halo (no zero-pad seams).

    Per band, we build the upsample-output slice that covers
    [up_start - halo, up_end + halo) where halo = (kh-1)*dh // 2. The conv
    runs with padding=(0, pad_w) — the halo provides the rows the kernel
    needs internally, so no zero-pad is inserted at internal band frontiers.
    Image borders (band 0 top, last band bottom) get F.pad with the original
    pad_h. Bit-identical to a non-tiled conv when the halo is correct.
    """

    sh_st, sw_st = pair(stride)
    pad_h, pad_w = pair(padding)
    dh, dw = pair(dilation)

    if not isinstance(proxy_or_tensor, FusionUpsampleProxy):
        return F.conv2d(
            proxy_or_tensor, weight, bias=bias,
            stride=(sh_st, sw_st), padding=(pad_h, pad_w),
            dilation=(dh, dw), groups=groups,
        )

    proxy = proxy_or_tensor
    pre_input = proxy.pre_input
    up_sh, up_sw = proxy.scales_h, proxy.scales_w
    N, _, OH, OW = proxy.output_shape

    out_c, _, kh, kw = weight.shape
    conv_out_h = (OH + 2 * pad_h - dh * (kh - 1) - 1) // sh_st + 1
    conv_out_w = (OW + 2 * pad_w - dw * (kw - 1) - 1) // sw_st + 1

    out_dtype = weight.dtype
    output = torch.empty(
        (N, out_c, conv_out_h, conv_out_w),
        dtype=out_dtype, device=pre_input.device,
    )

    tile_factor = max(1, int(tile_factor))
    band_oh = (conv_out_h + tile_factor - 1) // tile_factor
    pre_h = pre_input.shape[2]

    # Halo on the upsample-output side: kernel needs (kh-1)*dh // 2 rows
    # of REAL pixels above and below each band. Pre-upsample halo derived
    # by dividing through the nearest-upsample ratio (one pre row covers
    # `up_sh` upsample rows, so halo_post / up_sh pre rows is enough).
    # Rounded up to whole strides; the rows skipped are halo // stride (2026-09-29, the stride-2
    # misalignment — the NBX twin reads the same cut from launch_keys.tiled_conv2d_bands).
    halo_post = -(-((kh - 1) * dh // 2) // sh_st) * sh_st

    for oh_start in range(0, conv_out_h, band_oh):
        oh_end = min(oh_start + band_oh, conv_out_h)

        # Upsample-output rows the conv band reads: stride / dilation aware.
        # First row read = oh_start*sh - pad_h - halo_post (clamp 0)
        # Last row read  = (oh_end-1)*sh + halo_post - pad_h (clamp OH-1)
        # We over-read by halo_post on each side so the conv internal padding
        # is zero (no synthetic zero rows at band frontiers).
        # NOTE: when oh_start == 0 we INCLUDE the natural pad_h at top via
        # F.pad below; idem for oh_end == conv_out_h at bottom.
        up_inner_start = oh_start * sh_st - pad_h
        up_inner_end = (oh_end - 1) * sh_st + dh * (kh - 1) + 1 - pad_h

        # Add halo for the conv kernel internal frontier.
        is_top_band = (oh_start == 0)
        is_bot_band = (oh_end == conv_out_h)
        halo_top = 0 if is_top_band else halo_post
        halo_bot = 0 if is_bot_band else halo_post

        up_read_start = up_inner_start - halo_top
        up_read_end = up_inner_end + halo_bot

        # Clamp to valid upsample-output range; track how much each side was
        # cut so we can apply F.pad to recover the boundary halo with zeros.
        up_clamped_start = max(0, up_read_start)
        up_clamped_end = min(OH, up_read_end)
        # P-NBX-TILED-CONV2D-SMALL-SCALE 2026-05-14: previous formula
        # `+ (pad_h if is_top_band else 0)` double-counted edge padding.
        # `up_inner_start = oh_start*sh_st - pad_h`, so for is_top_band
        # (oh_start=0) we have up_inner_start = -pad_h and up_read_start
        # = -pad_h (halo_top=0). Then max(0, -up_read_start) = pad_h
        # already provides the image-top zero padding. Adding pad_h
        # again over-padded by one row, shifting band-1 output up by
        # pad_h rows. Symmetric on bot_band via in_read_end formula.
        # Validated by microtest scripts/microtest_tiled_conv2d_small_scale.py
        # which sweeps (kh, pad_h) at 1024^2 — pad_h=0 already PASS
        # pre-fix, pad_h>0 FAIL pre-fix, all PASS post-fix.
        pad_top_real = max(0, -up_read_start)
        pad_bot_real = max(0, up_read_end - OH)

        if up_clamped_end <= up_clamped_start:
            continue

        # Pre-upsample rows that produce [up_clamped_start, up_clamped_end).
        # nearest mapping: pre_row = floor(up_row / up_sh).
        pre_start = max(0, int(up_clamped_start // up_sh))
        pre_end = min(pre_h, int((up_clamped_end - 1) // up_sh) + 1)

        pre_band = pre_input[:, :, pre_start:pre_end, :]
        if pre_band.dtype != out_dtype:
            pre_band = pre_band.to(out_dtype)
        pre_band = pre_band.contiguous()

        # Upsample only the needed strip (small transient allocation).
        up_band = F.interpolate(
            pre_band, scale_factor=(up_sh, up_sw), mode="nearest"
        )

        # Slice the upsample-band to exactly the rows we wanted to read.
        up_offset_local = up_clamped_start - int(pre_start * up_sh)
        up_local_h = up_clamped_end - up_clamped_start
        up_band = up_band[:, :, up_offset_local:up_offset_local + up_local_h, :]
        up_band = up_band.contiguous()

        # Apply boundary padding (image-edge halo + clipped over-read).
        if pad_top_real > 0 or pad_bot_real > 0 or pad_w > 0:
            up_band = F.pad(
                up_band,
                (pad_w, pad_w, pad_top_real, pad_bot_real),
                mode="constant", value=0.0,
            )

        # Conv with padding=(0,0) on H (halo already provided in up_band).
        conv_band = F.conv2d(
            up_band, weight, bias=None,
            stride=(sh_st, sw_st),
            padding=(0, 0),
            dilation=(dh, dw),
            groups=groups,
        )

        # conv_band has exactly (oh_end - oh_start) rows by construction
        # (halo accounts for kernel borrow; F.pad accounts for image edges).
        actual_band_h = oh_end - oh_start
        # P-NBX-TILED-CONV2D-SMALL-SCALE 2026-05-14: when halo_top>0
        # (internal band frontier), conv_band starts at the halo row
        # before the band's first useful output row. The previous slice
        # `conv_band[:actual_band_h]` skipped the halo offset, shifting
        # all internal-frontier output rows by halo_top toward the top.
        # Cap actual_band_h by available conv_band height after the
        # halo offset, not by raw conv_band.shape[2].
        avail_after_halo = conv_band.shape[2] - halo_top // sh_st
        if avail_after_halo < actual_band_h:
            actual_band_h = avail_after_halo
        output[:, :, oh_start:oh_start + actual_band_h, :] = conv_band[:, :, halo_top // sh_st:halo_top // sh_st + actual_band_h, :]
        del pre_band, up_band, conv_band   # released before the next band allocates its own (as the NBX twin)

    if bias is not None:
        output += bias.view(1, -1, 1, 1)

    return output


def tiled_conv2d_spatial(input_tensor, weight, bias, stride, padding, dilation, groups, tile_factor):
    """Conv2d that tiles the output along H to bound cuDNN workspace (`_tiled_conv2d_spatial`).

    Input is a real tensor (no FusionUpsampleProxy here — that's
    fused_upsample_conv2d's job). Each band's transient memory:
        input_band  = (band_h × stride + halo) × W × C × dtype_bytes / tile_factor
        cudnn_ws    ~ workspace_full / tile_factor   (linear in band_h)
        conv_band   = output_bytes / tile_factor
    """
    sh_st, sw_st = pair(stride)
    pad_h, pad_w = pair(padding)
    dh, dw = pair(dilation)
    return _tiled_conv2d_spatial(
        input_tensor, weight, bias, sh_st, sw_st, pad_h, pad_w,
        dh, dw, groups, tile_factor,
    )


def _tiled_conv2d_spatial(
    input_tensor, weight, bias, sh_st, sw_st, pad_h, pad_w,
    dh, dw, groups, tile_factor,
):
    """Band-streaming standalone conv with REAL halo (no zero-pad seams).

    Same algorithm as the fused variant minus the upsample. For each output
    band we slice the input with halo = (kh-1)*dh//2 rows above and below;
    the conv runs with padding=(0,0) on H. Image-edge halos are filled by
    F.pad with the original pad_h. Bit-identical to non-tiled conv2d.
    """

    N, in_c, IH, IW = input_tensor.shape
    out_c, _, kh, kw = weight.shape
    out_h = (IH + 2 * pad_h - dh * (kh - 1) - 1) // sh_st + 1
    out_w = (IW + 2 * pad_w - dw * (kw - 1) - 1) // sw_st + 1

    out_dtype = weight.dtype
    output = torch.empty(
        (N, out_c, out_h, out_w), dtype=out_dtype, device=input_tensor.device
    )

    tile_factor = max(1, int(tile_factor))
    band_oh = (out_h + tile_factor - 1) // tile_factor
    # The halo rounded up to whole strides, the leading rows skipped = halo // stride: at stride 2
    # a 1-row halo misaligned every internal band by half an output row (2026-09-29; the NBX twin
    # reads the same cut from launch_keys.tiled_conv2d_bands).
    halo_h = -(-((kh - 1) * dh // 2) // sh_st) * sh_st

    for oh_start in range(0, out_h, band_oh):
        oh_end = min(oh_start + band_oh, out_h)
        is_top_band = (oh_start == 0)
        is_bot_band = (oh_end == out_h)

        # Input rows the kernel needs to produce [oh_start, oh_end):
        # core range minus pad_h, then extend by halo_h for internal frontiers.
        in_inner_start = oh_start * sh_st - pad_h
        in_inner_end = (oh_end - 1) * sh_st + dh * (kh - 1) + 1 - pad_h
        halo_top = 0 if is_top_band else halo_h
        halo_bot = 0 if is_bot_band else halo_h
        in_read_start = in_inner_start - halo_top
        in_read_end = in_inner_end + halo_bot

        in_clamped_start = max(0, in_read_start)
        in_clamped_end = min(IH, in_read_end)
        # P-NBX-TILED-CONV2D-SMALL-SCALE 2026-05-14: removed redundant
        # `+ (pad_h if is_top_band/is_bot_band else 0)`. `in_inner_start
        # = oh_start*sh_st - pad_h` already shifts by -pad_h, so the
        # max(0, -in_read_start) term ALREADY provides image-edge
        # padding for the top/bot band. Adding it twice shifted band-1
        # output up by pad_h rows on top and similarly for bot — caused
        # cos near 0 vs F.conv2d at any (kh>=3, pad_h>=1) signature
        # (microtest scripts/microtest_tiled_conv2d_small_scale.py).
        pad_top_real = max(0, -in_read_start)
        pad_bot_real = max(0, in_read_end - IH)

        if in_clamped_end <= in_clamped_start:
            continue

        view = input_tensor[:, :, in_clamped_start:in_clamped_end, :]
        if pad_top_real > 0 or pad_bot_real > 0 or pad_w > 0:
            # ONE band buffer, padded: the slice copied (and cast) straight into its interior. A contiguous copy then
            # F.pad held two input bands where the band's price holds one (HAT-L at 2048 px on 16 GB, 2026-10-22).
            hb, wb = int(view.shape[2]), int(view.shape[3])
            in_band = view.new_zeros((view.shape[0], view.shape[1], hb + pad_top_real + pad_bot_real, wb + 2 * pad_w),
                                     dtype=out_dtype)
            in_band[:, :, pad_top_real:pad_top_real + hb, pad_w:pad_w + wb].copy_(view)
        else:
            in_band = view.to(out_dtype).contiguous()
        del view

        conv_band = F.conv2d(
            in_band, weight, bias=None,
            stride=(sh_st, sw_st),
            padding=(0, 0),
            dilation=(dh, dw),
            groups=groups,
        )

        actual_band_h = oh_end - oh_start
        # P-NBX-TILED-CONV2D-SMALL-SCALE 2026-05-14: when halo_top>0
        # (internal band frontier), conv_band starts at the halo row
        # before the band's first useful output row. The previous slice
        # `conv_band[:actual_band_h]` skipped the halo offset, shifting
        # all internal-frontier output rows by halo_top toward the top.
        # Cap actual_band_h by available conv_band height after the
        # halo offset, not by raw conv_band.shape[2].
        avail_after_halo = conv_band.shape[2] - halo_top // sh_st
        if avail_after_halo < actual_band_h:
            actual_band_h = avail_after_halo
        output[:, :, oh_start:oh_start + actual_band_h, :] = conv_band[:, :, halo_top // sh_st:halo_top // sh_st + actual_band_h, :]
        del in_band, conv_band       # released before the next band allocates its own (as the NBX twin)

    if bias is not None:
        output += bias.view(1, -1, 1, 1)
    return output


def tiled_rms_norm_spatial(input_tensor, weight, eps, tile_factor):
    """Tile RMS norm along H bands.

    RMS norm computes y = x / sqrt(mean(x^2, dim=last) + eps) * weight.
    Normalization axis is the LAST dim (channels), so each spatial row is
    independent — perfectly tilable along H without any halo or
    cross-band stats. Cuts the transient memory by tile_factor.

    Used by Sana 4Kpx VAE where 4 successive rms_norm ops produce
    [1, H, W, C] fp32 8 GB tensors that accumulate live until the next
    block consumes them.
    """
    x = input_tensor
    # Channels is the LAST dim
    H = x.shape[-3] if x.ndim >= 3 else 1
    if H < 2 or tile_factor <= 1:
        # Fall back to direct compute (no tiling worth it)
        return _rms_norm_direct(x, weight, eps)

    tile_factor = min(int(tile_factor), H)
    band_h = (H + tile_factor - 1) // tile_factor

    # PyTorch `empty_like(x, memory_format=contiguous_format)` has known
    # edge cases on non-contig sources (pytorch/pytorch issues #62027,
    # #79813, #158022) where the output stride pattern silently inherits
    # the source's permuted layout instead of true C-contiguous. The
    # symptom on Sana 4Kpx 16g VAE was a fully-black PNG: rms_norm::27
    # receives a non-contig NHWC view of NCHW storage; band slicing at
    # `band_h=256` (tile_factor=16) and `band_h=512` (tile_factor=8) both
    # fired the same compute, but the indexed assignment
    # `output[s] = out_band` wrote to a stride pattern that didn't match
    # the dispatcher's downstream reader.
    # Fix: allocate `output` via explicit `torch.empty(shape, dtype=,
    # device=)` (default C-contig, unambiguous) + force `.contiguous()`
    # on `x_band` before the math so the slice math is on packed
    # storage. Mirrors the repo's "Contiguous-guard pattern" doctrine
    # for tiled wrappers (project guidelines).
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    for h_start in range(0, H, band_h):
        h_end = min(h_start + band_h, H)
        slicer = [slice(None)] * x.ndim
        slicer[-3] = slice(h_start, h_end)
        s = tuple(slicer)
        x_band = x[s].contiguous()
        out_band = _rms_norm_direct(x_band, weight, eps)
        output[s] = out_band
    return output


def _rms_norm_direct(x, weight, eps):
    """Reference rms_norm — used by each band."""
    # mean of squares along last dim
    var = (x.float() ** 2).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(var + eps).to(x.dtype)
    if weight is not None:
        y = y * weight
    return y
