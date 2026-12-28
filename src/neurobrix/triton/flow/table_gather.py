"""A Triton flow's row lookup in a table it reads outside the graph: one gather, and the declared table it reads.

The compiled engine's twin is `pytorch/core/flow/table_gather.py`. Under multi-card plans a table may live on a card
other than the caller's (or on the host), so `gather_rows` places an index tensor on the table's device before the
lookup (no copy when it is already there)."""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

import nbxtensor
from nbxtensor import DType, Tensor

from neurobrix.core.runtime.lm_facts import TokenTable


def align_to_device(tensor: Tensor, target: Any) -> Tensor:
    """Place `tensor` on `target` (`Device`, tensor with `.device`, or ordinal): no copy when already there."""
    if not isinstance(tensor, Tensor):
        return tensor
    dev = getattr(target, "device", target)
    if getattr(dev, "kind", None) == "cpu":
        return tensor if tensor.device.kind == "cpu" else tensor.to_host()
    idx = dev.index if hasattr(dev, "index") else int(dev)
    return tensor.to_device(idx)


def gather_rows(table: Any, ids: Union[Tensor, Sequence[Any]], *, dtype: Optional[DType] = None) -> Tensor:
    """`table[ids]`: the shape of `ids` (a tensor of integers, or a nested list of them) plus the table's row.

    table   the held weight, or the handle of a table the plan streams from disk (`DiskStreamEmbedRef`): only the rows
            asked are read
    dtype   the dtype the rows are delivered in; None keeps the table's"""
    if hasattr(table, "stream_ids"):
        index = ids.numpy() if isinstance(ids, Tensor) else np.asarray(ids, dtype=np.int64)
        flat = table.stream_ids(index.reshape(-1).tolist())
        rows = flat.reshape(*index.shape, int(flat.shape[-1]))
    else:
        if isinstance(ids, Tensor):
            index = align_to_device(ids, table)
        else:
            index = Tensor.from_numpy(
                np.asarray(ids, dtype=np.int64), device="cpu" if table.device.kind == "cpu" else table.device.index)
        rows = nbxtensor.nn.functional.embedding(index, table)
    return rows if dtype is None else rows.to(dtype)


class TokenRows:
    """The rows of one table the container declares (`lm_facts.token_table`), multiplied by its declared scale.

    The table is found by its declared name at every lookup, never held: a plan made again in the middle of a request
    frees every table and loads it again, and a table kept from before would be the old load's."""

    def __init__(self, ctx, ensure_loaded: Callable[[str], None], table: TokenTable):
        self._ctx, self._ensure_loaded, self._table = ctx, ensure_loaded, table

    def __call__(self, ids: Union[Tensor, Sequence[Any]], *, dtype: Optional[DType] = None) -> Tensor:
        rows = gather_rows(self.table(), ids, dtype=dtype)
        return rows if self._table.scale == 1.0 else rows * self._table.scale

    def table(self) -> Any:
        """The weight as its component holds it now, loaded when it is not, or the handle of its rows on disk."""
        found = self._held()
        if found is None:
            self._ensure_loaded(self._table.component)
            found = self._held()
        if found is None:
            raise RuntimeError(f"ZERO FALLBACK: the token table '{self._table.weight}' that topology.json declares in "
                               f"component '{self._table.component}' is not among the weights it loaded.")
        return found

    def _held(self) -> Any:
        executor = self._ctx.executors[self._table.component]
        spec = (getattr(executor, "disk_stream_specs", None) or {}).get(self._table.weight)
        if spec is not None:
            return executor.disk_stream_strategy.make_disk_stream_embed_ref(
                {self._table.weight: spec}, device=executor.device, compute_dtype=executor.dtype)
        return executor.held_weight(self._table.weight)
