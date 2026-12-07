"""The PyTorch branch's tiling sizes: every size a compiled or sequential run's memory split is cut by.

One module for the PyTorch branch's planner and its runtime alike — `pytorch/prism` prices with it, the compiled
TilingEngine (core/module/tiling_engine.py, through the branch door), the compiled attention's chunks
(pytorch/prism/attention_scratch.chunk_plan, run by pytorch/core/runtime/graph/device_attention.py) and the compiled
paged KV cache's page size (core/module/cache/factory.py) cut with it: the plan and the run read one rule.

The PyTorch branch never reaches the library (red line R34), so it keeps its own sizes: its values are read from
`pytorch/tiling.yml` beside this module (a missing key is refused by name), equal to the library's own table, and its
rules are the library's `nbxtensor.ops.tiling_sizes` ones. The Triton branch reads the library's.
`tests/unit/tiling/test_the_pytorch_tiling_sizes_equal_the_librarys.py` holds every value and every result equal.
Pure arithmetic: no torch, no device.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

_FILE = Path(__file__).resolve().parent / "tiling.yml"

#: The attention's math route writes fp32 scores: four bytes a score (the width of the dtype, not a size choice).
_SCORES_BYTES = 4


@functools.lru_cache(maxsize=1)
def tiling_table() -> Dict[str, Any]:
    """The PyTorch branch's tiling table (`pytorch/tiling.yml`), read once; a missing file is refused by name."""
    import yaml
    if not _FILE.is_file():
        raise FileNotFoundError(f"ZERO FALLBACK: the PyTorch branch's tiling table is not found: {_FILE}")
    return yaml.safe_load(_FILE.read_text(encoding="utf-8")) or {}


def _stated(*path: str) -> Any:
    """One value of pytorch/tiling.yml, refused by name when absent."""
    node: Any = tiling_table()
    for i, key in enumerate(path):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"ZERO FALLBACK: neurobrix/pytorch/tiling.yml states no {'.'.join(path[:i + 1])}")
        node = node[key]
    return node


def _pow2_at_most(factor: int, cap: int) -> int:
    """The smallest power of two >= `factor`, at most `cap` (a band factor aligned for halos)."""
    p = 1
    while p < factor and p < cap:
        p *= 2
    return p


def _triple(v) -> Tuple[int, int, int]:
    if isinstance(v, (list, tuple)):
        v = list(v) + [v[-1]] * (3 - len(v))
        return int(v[0]), int(v[1]), int(v[2])
    return int(v), int(v), int(v)


def _pair(v) -> Tuple[int, int]:
    if isinstance(v, (list, tuple)):
        return (int(v[0]), int(v[-1]))
    return (int(v), int(v))


# --- the paged KV cache's page tiles ----------------------------------------------------------------

def page_tile_candidates() -> Tuple[int, ...]:
    """The position tiles a compiled paged KV cache's page is sized from (`paged_kv.page_tile_candidates`)."""
    return tuple(int(t) for t in _stated("paged_kv", "page_tile_candidates"))


# --- conv3d: the one-shot peak and the temporal chunk ---------------------------------------------

def conv3d_chunk_bytes() -> int:
    """The per-transient bound of the chunked conv3d path (`conv3d.chunk_bytes`)."""
    return int(_stated("conv3d", "chunk_bytes"))


def conv2d_band_bytes() -> int:
    """The conv2d band-streaming threshold (`conv2d.band_bytes`)."""
    return int(_stated("conv2d", "band_bytes"))


def conv3d_need(x_shape: Sequence[int], w_shape: Sequence[int], stride, padding, dilation,
                in_bytes: int, out_bytes: int) -> Tuple[int, int]:
    """(bytes the ONE-SHOT path holds at its peak, folded bytes per output frame). `need` is 0 when no fold exceeds
    `conv3d_chunk_bytes()`. Whether a conv3d chunks is Prism's decision, made from this `need` against the op budget;
    the compiled chunked path cuts its chunks with `chunk_frames` of the frame."""
    B, Cin, T, H, W = (int(d) for d in x_shape)
    Cout, _Cg, kt, kh, kw = (int(d) for d in w_shape)
    st, sh, sw = _triple(stride)
    pt, ph, pw = _triple(padding)
    dt, dh, dw = _triple(dilation)
    t_out = (T + 2 * pt - dt * (kt - 1) - 1) // st + 1
    if t_out <= 0:
        return 0, 0
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    fold_in = B * t_out * Cin * H * W * in_bytes
    fold_out = B * t_out * Cout * oh * ow * out_bytes
    frame = max(fold_in, fold_out) // max(1, t_out)
    if max(fold_in, fold_out) <= conv3d_chunk_bytes():
        return 0, frame
    return conv3d_one_shot_peak(x_shape, w_shape, stride, padding, dilation, in_bytes, out_bytes), frame


def conv3d_one_shot_peak(x_shape: Sequence[int], w_shape: Sequence[int], stride, padding, dilation,
                         in_bytes: int, out_bytes: int) -> int:
    """The bytes the one-shot conv3d path holds at its peak BESIDE its input: the temporal pad copy, then the larger
    of (input fold + output fold [+ a band] [+ the kt accumulator]) and (two output folds [+ the accumulator]), and
    the slack (`conv3d.slack_bytes`)."""
    B, Cin, T, H, W = (int(d) for d in x_shape)
    Cout, _Cg, kt, kh, kw = (int(d) for d in w_shape)
    st, sh, sw = _triple(stride)
    pt, ph, pw = _triple(padding)
    dt, dh, dw = _triple(dilation)
    t_out = (T + 2 * pt - dt * (kt - 1) - 1) // st + 1
    if t_out <= 0:
        return 0
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    fold_in = B * t_out * Cin * H * W * in_bytes
    fold_out = B * t_out * Cout * oh * ow * out_bytes
    band = conv2d_band_bytes()
    pad_bytes = B * Cin * (T + 2 * pt) * H * W * in_bytes if pt > 0 else 0
    band_extra = band if fold_out > band else 0
    acc_extra = fold_out if kt >= 2 else 0
    return (pad_bytes + max(fold_out + fold_in + band_extra + acc_extra, 2 * fold_out + acc_extra)
            + int(_stated("conv3d", "slack_bytes")))


def chunk_frames(frame_bytes: int) -> int:
    """Output frames per chunk: each chunk's folded transient under `conv3d_chunk_bytes()`."""
    return max(1, int(conv3d_chunk_bytes() // max(1, frame_bytes)))


# --- conv2d: Prism's op-level band --------------------------------------------------------------------

def tiled_conv2d_bands(IH: int, out_h: int, kh: int, sh: int, dh: int, pad_h: int, tile_factor: int):
    """The bands of Prism's op-level tiled conv (real halo): per band (oh_start, oh_end, in_start, in_end, pad_top,
    pad_bot, skip) — the output rows, the input rows read (clamped), the image-edge padding added, the band's leading
    conv rows to skip. The halo is rounded up to a whole number of strides (the band's first conv row is an output
    row)."""
    tf = max(1, int(tile_factor))
    band_oh = (out_h + tf - 1) // tf
    halo_h = -(-((kh - 1) * dh // 2) // sh) * sh
    bands = []
    for oh_start in range(0, out_h, band_oh):
        oh_end = min(oh_start + band_oh, out_h)
        halo_top = 0 if oh_start == 0 else halo_h
        halo_bot = 0 if oh_end == out_h else halo_h
        read_start = oh_start * sh - pad_h - halo_top
        read_end = (oh_end - 1) * sh + dh * (kh - 1) + 1 - pad_h + halo_bot
        start, end = max(0, read_start), min(IH, read_end)
        if end <= start:
            continue
        bands.append((oh_start, oh_end, start, end, max(0, -read_start), max(0, read_end - IH),
                      halo_top // sh))
    return bands


def tiled_conv2d_band_bytes(x_shape: Sequence[int], w_shape: Sequence[int], stride, padding, dilation,
                            tile_factor: int, in_bytes: int, out_bytes: int) -> int:
    """What a tiled 2-D conv holds BESIDE its input and its whole output while its largest band runs: the band's input
    rows copied into one buffer at the conv's compute width `in_bytes` (padded by the image-edge rows, and by pad_w on
    both sides whenever any padding applies) and the band's output at `out_bytes`. Unpriced, HAT-L x4 at 2048 px on a
    16 GB card ran out of memory asking a band's 482 MiB beside the 1 446 MiB band input (2026-10-22)."""
    N, C, IH, IW = (int(v) for v in x_shape)
    O, _cg, kh, kw = (int(v) for v in w_shape)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    out_h = (IH + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    out_w = (IW + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    worst = 0
    for o0, o1, start, end, pt, pb, _skip in tiled_conv2d_bands(IH, out_h, kh, sh, dh, ph, tile_factor):
        padded = pt > 0 or pb > 0 or pw > 0
        rows_in = end - start + pt + pb
        width_in = IW + 2 * pw if padded else IW
        worst = max(worst, N * C * rows_in * width_in * int(in_bytes) + N * O * (o1 - o0) * out_w * int(out_bytes))
    return worst


# --- attention: the scores and the chunk rows --------------------------------------------------------

def sdpa_scores_bytes(batch: int, nheads: int, Tq: int, Tk: int) -> int:
    """The bytes of an attention's fp32 scores."""
    return batch * nheads * Tq * Tk * _SCORES_BYTES


def sdpa_chunk_plan(bound: int, batch: int, nheads: int, Tq: int, Tk: int,
                    min_chunk_rows: int) -> Tuple[int, int]:
    """(slices per chunk, query rows per chunk) that keep each chunk's fp32 scores within `bound`: the rows as many as
    fit with one (batch, head) slice, a multiple of the arch's row block (`memory.sdpa_math_min_chunk_rows`) or the
    whole query; then as many slices as fit beside them. Every slice and every query row is its own softmax, so any
    such cut is exact. (batch x nheads, Tq) when the whole scores fit; (0, 0) when one slice of one row block exceeds
    `bound`."""
    slices = batch * nheads
    if sdpa_scores_bytes(batch, nheads, Tq, Tk) <= bound:
        return slices, Tq
    per_row = Tk * _SCORES_BYTES
    rows = min(Tq, (bound // per_row) // min_chunk_rows * min_chunk_rows) if min_chunk_rows else 0
    if rows <= 0:
        return 0, 0
    return max(1, min(slices, bound // (rows * per_row))), rows


# --- Prism: the op budget and the op-level band factors -------------------------------------------

def op_budget_fraction() -> float:
    """The fraction of a card an op's transient is measured against (`op_level.op_budget_card_fraction`)."""
    return float(_stated("op_level", "op_budget_card_fraction"))


def op_budget_bytes(card_bytes: int, resident_bytes: int) -> int:
    """An op's budget on its card: the op budget fraction of the card minus the component's resident weights."""
    return int(card_bytes * op_budget_fraction()) - resident_bytes


def conv_band_factor(total_bytes: int, kept_bytes: int, card_bytes: int) -> int:
    """Bands an overflowing convolution (or upsample->conv pair) runs in: its tiled bytes over one band's budget
    (`conv_band_card_fraction` of the card minus the output kept whole, at least `band_budget_floor_bytes`), at least
    `min_band_factor`, rounded up to a power of two at most `max_band_factor`."""
    budget = int(float(_stated("op_level", "conv_band_card_fraction")) * card_bytes) - kept_bytes
    budget = max(budget, int(_stated("op_level", "band_budget_floor_bytes")))
    factor = max(int(_stated("op_level", "min_band_factor")), math.ceil(total_bytes / budget))
    return _pow2_at_most(factor, int(_stated("op_level", "max_band_factor")))


def upsample_overflows(out_bytes: int, card_bytes: int) -> bool:
    """An upsample output worth fusing into its conv even when the conv does not overflow."""
    return out_bytes > float(_stated("op_level", "upsample_overflow_card_fraction")) * card_bytes


def rms_norm_overflows(out_bytes: int, card_bytes: int) -> bool:
    """An rms_norm whose output runs in H bands."""
    return out_bytes > float(_stated("op_level", "rms_norm", "overflow_card_fraction")) * card_bytes


def rms_norm_band_factor(out_bytes: int, card_bytes: int) -> int:
    """Bands an overflowing rms_norm runs in: its output over `rms_norm.band_card_fraction` of the card, at least
    `rms_norm.min_band_factor`, a power of two, at most `rms_norm.max_band_factor`."""
    budget = int(float(_stated("op_level", "rms_norm", "band_card_fraction")) * card_bytes)
    factor = max(int(_stated("op_level", "rms_norm", "min_band_factor")), math.ceil(out_bytes / budget))
    factor = _pow2_at_most(factor, int(_stated("op_level", "max_band_factor")))
    return min(factor, int(_stated("op_level", "rms_norm", "max_band_factor")))


def residual_chain_band_factor(bytes_fp32: int) -> int:
    """Bands a residual chain streams in: its half-width bytes (the fp32 estimate halved) over
    `residual_chain.band_target_bytes`, at least `residual_chain.min_band_factor`, a power of two at most
    `residual_chain.max_band_factor`."""
    half_bytes = bytes_fp32 // 2
    factor = max(int(_stated("op_level", "residual_chain", "min_band_factor")),
                 math.ceil(half_bytes / int(_stated("op_level", "residual_chain", "band_target_bytes"))))
    return _pow2_at_most(factor, int(_stated("op_level", "residual_chain", "max_band_factor")))


def residual_chain_min_base_bytes_fp32() -> int:
    """The base-tensor size (fp32) from which a residual chain is detected."""
    return int(_stated("op_level", "residual_chain", "min_base_bytes_fp32"))


# --- overlaps -------------------------------------------------------------------------------------

def spatial_halo(extent: int) -> int:
    """The proportional spatial overlap of a tile of `extent`: extent // `overlap.spatial_divisor`."""
    return extent // int(_stated("overlap", "spatial_divisor"))


def spatial_overlap(extent: int) -> int:
    """A spatial tile's overlap: its proportional halo, at least `overlap.spatial_min`."""
    return max(int(_stated("overlap", "spatial_min")), spatial_halo(extent))


def temporal_halo(t_tile: int) -> int:
    """The proportional temporal overlap of a tile of `t_tile` frames: t_tile // `overlap.temporal_divisor`."""
    return t_tile // int(_stated("overlap", "temporal_divisor"))


# --- in place -------------------------------------------------------------------------------------

def inplace_min_bytes() -> int:
    """The output size from which an add or an element-wise unary writes into its dead input."""
    return int(_stated("inplace", "min_bytes"))
