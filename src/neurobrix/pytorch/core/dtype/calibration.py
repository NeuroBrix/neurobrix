"""The PyTorch branch's measurements for the precision calibration census (`core/dtype/calibration.RangeCensus`): an
op output's largest finite magnitude and non-finite flag as device scalars, and their accumulation in place - a few
device kernels per floating output. The Triton branch measures through nbxtensor (`triton/range_census`,
`RangeCensus.observe_host`)."""
from __future__ import annotations

import math
from typing import Any, Iterator, Optional, Tuple

import torch

# Bounded scratch for the rare non-finite masked fallback (~16 MiB fp32 + 4 MiB bool per chunk).
_MASKED_CHUNK_ELEMS = 4 * 1024 * 1024


def _collapse_broadcast(x: torch.Tensor) -> torch.Tensor:
    """Collapse zero-stride broadcast axes to extent 1 (a zero-copy view): an expanded mask
    [B, H, N, N] over [B, 1, 1, N] has the exact same set of values, so max|x| and non-finiteness
    are unchanged without ever reading or materialising B*H*N*N elements."""
    if x.dim() == 0:
        return x
    shape = x.shape
    strides = x.stride()
    if not any(st == 0 and sz > 1 for sz, st in zip(shape, strides)):
        return x
    idx = tuple(slice(0, 1) if st == 0 and sz > 1 else slice(None)
                for sz, st in zip(shape, strides))
    return x[idx]


def _iter_bounded_views(x: torch.Tensor, limit: int) -> Iterator[torch.Tensor]:
    """Yield zero-copy views of `x` each containing at most `limit` elements (or a single
    smallest-axis slice if indivisible), avoiding any full-tensor copy on non-contiguous layouts."""
    n = x.numel()
    if n <= limit:
        yield x
        return
    if x.is_contiguous():
        flat = x.view(-1)
        for start in range(0, n, limit):
            yield flat[start:start + limit]
        return
    for dim, sz in enumerate(x.shape):
        if sz > 1:
            stride_elems = n // sz
            step = max(1, limit // stride_elems) if stride_elems <= limit else 1
            for start in range(0, sz, step):
                sl = x.narrow(dim, start, min(step, sz - start))
                if sl.numel() <= limit or (step == 1 and dim == x.dim() - 1):
                    yield sl
                else:
                    yield from _iter_bounded_views(sl, limit)
            return
    yield x


def magnitude(result: Any) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(largest finite |x|, any non-finite) as device scalars, or None for an integer, empty or non-tensor result.

    Zero-stride broadcast dims are collapsed first so an expanded mask is never read or materialised at full
    extent. The inf-norm reads the tensor once with no copy; only when it comes back non-finite (an inf or NaN
    somewhere) is the finite maximum recomputed in bounded chunks - never eagerly on every op. A tuple or list
    output is the maximum over its parts."""
    if isinstance(result, torch.Tensor):
        if result.numel() == 0 or not (result.is_floating_point() or result.is_complex()):
            return None
        x = _collapse_broadcast(result.detach())
        m = torch.linalg.vector_norm(x, ord=math.inf).float()
        nonfinite = ~torch.isfinite(m)
        if bool(nonfinite.item()):
            return _finite_max_masked(x), nonfinite
        return m, nonfinite
    if isinstance(result, (tuple, list)):
        parts = [m for m in (magnitude(r) for r in result) if m is not None]
        if not parts:
            return None
        mx, nf = parts[0]
        for m, f in parts[1:]:
            mx = torch.maximum(mx, m.to(mx.device))
            nf = nf | f.to(nf.device)
        return mx, nf
    return None


def _finite_max_masked(x: torch.Tensor) -> torch.Tensor:
    """max|x| over the finite elements - taken only when the inf-norm is non-finite, in bounded
    zero-copy chunks so even a multi-GiB tensor with NaN/Inf never spikes device memory."""
    best = torch.zeros((), dtype=torch.float32, device=x.device)
    for view in _iter_bounded_views(x, _MASKED_CHUNK_ELEMS):
        a = view.abs()
        if a.dtype != torch.float32:
            a = a.float()
        a.masked_fill_(~torch.isfinite(a), 0.0)
        best = torch.maximum(best, a.amax())
    return best


def accumulate(acc: torch.Tensor, flag: torch.Tensor, mx: torch.Tensor, nf: torch.Tensor) -> None:
    """Fold one observation (`mx`, `nf`) into an op's accumulators in place: its largest magnitude and its
    non-finite flag."""
    torch.maximum(acc, mx.to(acc.device), out=acc)
    torch.logical_or(flag, nf.to(flag.device), out=flag)
