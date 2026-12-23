"""A Triton flow's text logits: the head component the container names, run as its own graph.

The compiled engine's twin is `pytorch/core/flow/logits_head.py`. A creator that shares its token table with its head
has that head as a component too (its weight bound to the table by the package's `tied_weights`), or in the decoder's
graph: no flow projects with a table itself."""
from __future__ import annotations

from typing import Callable, Optional

from nbxtensor import Tensor
from nbxtensor.memory import parse_device_idx, transfer_tensor

from neurobrix.core.flow.shared_steps import run_head_executor, streams_its_weight


def beside(executor, tensor: Tensor) -> Tensor:
    """`tensor` on the card `executor` runs on: a component may stand on another card than the one that feeds it."""
    place = parse_device_idx(executor.device)
    if tensor.device.kind == "cpu" or tensor.device.index != place:
        tensor = transfer_tensor(tensor, place)
    return tensor


class LogitsHead:
    """`head(hidden)`: the logits of every position of `hidden` [B, T, H], by the component `lm_facts.head_component`
    names; with no component the decoder's graph gave the logits, and they are returned as they came."""

    def __init__(self, ctx, ensure_loaded: Callable[[str], None], component: Optional[str]):
        self._ctx, self._ensure_loaded, self._component = ctx, ensure_loaded, component

    def __call__(self, hidden: Tensor) -> Tensor:
        if self._component is None:
            return hidden
        self._ensure_loaded(self._component)
        executor = self._ctx.executors[self._component]
        # the last row of several is a view
        hidden = beside(executor, hidden.to(self._ctx.compute_dtype(self._component)).contiguous())
        if streams_its_weight(executor):
            batch, rows, width = hidden.shape
            out = executor.disk_stream_strategy.run_disk_stream_tensors(
                self._component, {"input": hidden.reshape(batch * rows, width)}, device=executor.device,
                compute_dtype=executor.dtype)
            return next(iter(out.values())).reshape(batch, rows, -1)
        return run_head_executor(executor, hidden)
