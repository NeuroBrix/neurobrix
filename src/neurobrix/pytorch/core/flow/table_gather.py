"""
A flow's row lookup in a table it reads by name - ONE function for every compiled flow.

A flow handler reads some weights BY NAME, outside the graph: the token embedding of a
language model whose graph takes `inputs_embeds`, a positional table, an RNNT decoder's
embedding. Where that table lives is the plan's decision, not the flow's:

  * a component held whole on a card has its table on the card;
  * a component Prism maps to the host (`zero3:<card>`: every shard on "cpu") has, on the
    compiled engine, ALL its weights pinned on the host for the whole run - the non-block
    ones included (`pytorch/prism/host_footprint.py` prices exactly that; the graph's own
    non-block ops receive the weight as a per-op scratch copy,
    `CompiledSequence.mark_cpu_weighted_ops_for_transfer`). The card was budgeted for the
    activations only.

So the rule, written once here:

    the gather runs WHERE THE TABLE LIVES; its rows join the context WHERE THE CONTEXT LIVES.

The index is built on (or moved to) the table's device, the lookup runs there, and only the
gathered rows travel - a few rows, never the table. Moving the table to the index instead
(`table.to(device)`) would put bytes on a card that the plan never priced; building the
index on the context's device is the cross-device `index_select` torch refuses
(granite-speech-3.3-8b compiled on a 16 GB card, 2026-09-05 at the prompt and 2026-10-04 at
the decode step - the same line written at three call sites and fixed at two). And rows
left on the table's device meet the context at the next `torch.cat`, which refuses mixed
devices too (Voxtral-Mini-3B on mps, "Passed CPU tensor to MPS op", 2026-09-21): hence the
delivery on the caller's device, in the same function.

When table and context share a device every transfer below is a no-op and the result is the
plain `F.embedding(ids, table)`, byte for byte.

ATen only (the compiled engine). The Triton twin (`triton/flow/table_gather.py`) gathers through the library,
and its loader keeps non-block weights on the card under the same plan
(`triton/weight_loader.py`), so it has no such boundary to cross.
"""
from typing import Any, Callable, Optional, Sequence, Union

import torch

from neurobrix.core.runtime.lm_facts import TokenTable


def gather_rows(
    table: torch.Tensor,
    ids: Union[torch.Tensor, Sequence[Any]],
    *,
    device: Union[str, torch.device],
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """`table[ids]`, gathered on the table's device and delivered on `device`.

    table   the weight the flow read by name, wherever its plan placed it, or the handle of a table the plan
            streams from disk (`DiskStreamEmbedRef`, as `TokenRows` makes it)
    ids     the row indices: an integer tensor on any device, or a (nested) list of ints -
            the result has the shape of `ids` plus the table's trailing dims
    device  where the caller's context lives (required: the caller names it, the table's
            placement is never assumed)
    dtype   the dtype the rows are delivered in; None keeps the table's
    """
    if hasattr(table, "stream_ids"):
        # a table streamed from disk (`pytorch/strategies/disk_tensor_stream.DiskStreamEmbedRef`): only the rows
        # asked are read, on the device the plan streams to
        if isinstance(ids, torch.Tensor):
            index = ids
            if index.is_floating_point() or index.is_complex() or index.dtype == torch.bool:
                raise TypeError(f"gather_rows requires integer ids, got {index.dtype}")
            index = index.to(dtype=torch.long)
        else:
            probe = torch.tensor(ids)
            if probe.numel() == 0:
                index = torch.tensor(ids, dtype=torch.long)
            elif probe.is_floating_point() or probe.is_complex() or probe.dtype == torch.bool:
                raise TypeError(f"gather_rows requires integer ids, got {probe.dtype}")
            else:
                index = probe.to(dtype=torch.long)
        flat = table.stream_ids(index.reshape(-1).tolist())
        rows = flat.reshape(*index.shape, int(flat.shape[-1]))
    else:
        if isinstance(ids, torch.Tensor):
            index = ids.to(device=table.device)
        else:
            index = torch.tensor(ids, dtype=torch.long, device=table.device)
        with torch.no_grad():
            rows = torch.nn.functional.embedding(index, table)
    if dtype is None:
        return rows.to(device=device)
    return rows.to(device=device, dtype=dtype)


class TokenRows:
    """The rows of one table the container declares (`lm_facts.token_table`), multiplied by its declared scale.

    The table is found by its declared name at every lookup, never held: a plan made again in the middle of a request
    frees every table and loads it again, and a table kept from before would be the old load's."""

    def __init__(self, ctx, ensure_loaded: Callable[[str], None], table: TokenTable):
        self._ctx, self._ensure_loaded, self._table = ctx, ensure_loaded, table

    def __call__(self, ids: Union[torch.Tensor, Sequence[Any]], *, device: Union[str, torch.device],
                 dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        rows = gather_rows(self.table(), ids, device=device, dtype=dtype)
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
        return (executor._weights or {}).get(self._table.weight)
