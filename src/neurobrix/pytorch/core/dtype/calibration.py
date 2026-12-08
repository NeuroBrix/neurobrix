"""The PyTorch branch's measurements for the precision calibration census (`core/dtype/calibration.RangeCensus`): an
op output's largest finite magnitude and non-finite flag as device scalars, and their accumulation in place — a few
device kernels per floating output, no host synchronisation. The Triton branch measures on the host
(`triton/range_census`, `RangeCensus.observe_host`)."""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch


def magnitude(result: Any) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(largest finite |x|, any non-finite) as device scalars, or None for an integer, empty or non-tensor result.

    The inf-norm reads the tensor once with no copy; only when it comes back non-finite (an inf or NaN somewhere) is
    the finite maximum recomputed through a masked copy — a 4K render's 8 GiB activations cannot afford a copy per op
    (Sana 4K OOM under the census, 2026-09-05). A tuple or list output is the maximum over its parts."""
    if isinstance(result, torch.Tensor):
        if result.numel() == 0 or not (result.is_floating_point() or result.is_complex()):
            return None
        x = result.detach()
        m = torch.linalg.vector_norm(x, ord=math.inf).float()
        nonfinite = ~torch.isfinite(m)
        finite_max = torch.where(nonfinite, _finite_max_masked(x), m)
        return finite_max, nonfinite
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
    """max|x| over the finite elements — the copy path, taken lazily."""
    a = x.abs()
    if a.dtype != torch.float32:
        a = a.float()
    a.masked_fill_(~torch.isfinite(a), 0.0)
    return a.amax()


def accumulate(acc: torch.Tensor, flag: torch.Tensor, mx: torch.Tensor, nf: torch.Tensor) -> None:
    """Fold one observation (`mx`, `nf`) into an op's accumulators in place: its largest magnitude and its
    non-finite flag."""
    torch.maximum(acc, mx.to(acc.device), out=acc)
    torch.logical_or(flag, nf.to(flag.device), out=flag)
