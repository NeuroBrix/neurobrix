"""The two passes of an exact tiled group norm (the maintainer's decision 2026-10-27 11:15): the statistics of a group
norm over a sliced axis are taken ONCE over its whole input (`norm_statistics`, fp32, a fixed summation order: frame by
frame, group by group; slice by slice when the input is parked on the host, `norm_statistics_of_slices`), then each
slice is normalised with them (`group_norm_apply`). The result is the whole op's
up to the summation order of the statistics. No model, no family is named; the chunked piece calls it for every
`NORM` its stretch starts at (`pytorch/prism/chunked_region.py`). The PyTorch branch's, in torch."""
from __future__ import annotations

from typing import Any, Iterable, Tuple


def norm_statistics(x: Any, group: int, eps: float) -> Tuple[Any, Any]:
    """(mean, rstd), each [N, G] fp32, of `x` [N, C, ...] over each group's channels and every other position - what
    `aten::native_group_norm` computes - taken one sample at a time so no fp32 copy of the whole input is held."""
    import torch
    n, c = int(x.shape[0]), int(x.shape[1])
    if c % group:
        raise ValueError(f"tiled group norm: {c} channels in {group} groups")
    mean = torch.empty(n, group, dtype=torch.float32, device=x.device)
    rstd = torch.empty(n, group, dtype=torch.float32, device=x.device)
    for i in range(n):
        xi = x[i].reshape(group, -1).to(torch.float32)
        m = xi.mean(dim=1)
        v = (xi - m[:, None]).pow_(2).mean(dim=1)
        mean[i], rstd[i] = m, torch.rsqrt(v + eps)
        del xi
    return mean, rstd


def norm_statistics_of_slices(slices: Iterable[Any], group: int, eps: float) -> Tuple[Any, Any]:
    """`norm_statistics` of an input given as its `slices` along an axis after the channels, each on the device: the
    mean and variance of each, put together by their element counts - the variance of the whole is the mean of the
    slices' variances plus that of their means' squared distance to the whole's. One slice is held at a time."""
    import torch
    means, variances, counts = [], [], []
    for x in slices:
        n, c = int(x.shape[0]), int(x.shape[1])
        if c % group:
            raise ValueError(f"tiled group norm: {c} channels in {group} groups")
        # one sample at a time, as `norm_statistics`: no fp32 copy of the whole slice is held
        parts = [torch.var_mean(x[i].reshape(group, -1).to(torch.float32), dim=1, correction=0) for i in range(n)]
        variances.append(torch.stack([v for v, _ in parts]))
        means.append(torch.stack([m for _, m in parts]))
        counts.append(x.numel() // (n * group))
        del x                    # it leaves the card before the next one is brought
    m, v = torch.stack(means), torch.stack(variances)                               # [slices, N, G]
    share = torch.tensor([k / sum(counts) for k in counts], dtype=torch.float32, device=m.device)[:, None, None]
    mean = (share * m).sum(dim=0)
    var = (share * (v + (m - mean).pow(2))).sum(dim=0)
    return mean, torch.rsqrt(var + eps)


def group_norm_apply(x: Any, weight: Any, bias: Any, group: int, mean: Any, rstd: Any) -> Tuple[Any, Any, Any]:
    """`aten::native_group_norm`'s three outputs for a slice `x` [N, C, ...] given the whole input's statistics: the
    normalised slice in fp32 (the engine's fp32-class norm), mean and rstd [N, G]."""
    import torch
    n, c = int(x.shape[0]), int(x.shape[1])
    from neurobrix.pytorch.core.runtime.card_handoff import to_card
    m, r = to_card(mean, x.device), to_card(rstd, x.device)
    y = x.to(torch.float32).reshape(n, group, -1)
    y = (y - m[:, :, None]) * r[:, :, None]
    y = y.reshape(x.shape)
    shape = [1, c] + [1] * (x.dim() - 2)
    if weight is not None:
        y = y * weight.to(torch.float32).reshape(shape)
    if bias is not None:
        y = y + bias.to(torch.float32).reshape(shape)
    return y, m, r
