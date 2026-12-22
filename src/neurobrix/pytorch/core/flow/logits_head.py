"""A compiled flow's text logits: the head component the container names, run as its own graph.

The Triton engine's twin is `triton/flow/logits_head.py`. A creator that shares its token table with its head has that
head as a component too (its weight bound to the table by the package's `tied_weights`), or in the decoder's graph: no
flow projects with a table itself."""
from __future__ import annotations

from typing import Callable, Optional

import torch

from neurobrix.core.flow.shared_steps import run_head_executor, streams_its_weight


class LogitsHead:
    """`head(hidden)`: the logits of every position of `hidden` [B, T, H], by the component `lm_facts.head_component`
    names; with no component the decoder's graph gave the logits, and they are returned as they came."""

    def __init__(self, ctx, ensure_loaded: Callable[[str], None], component: Optional[str]):
        self._ctx, self._ensure_loaded, self._component = ctx, ensure_loaded, component

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._component is None:
            return hidden
        self._ensure_loaded(self._component)
        executor = self._ctx.executors[self._component]
        hidden = hidden.to(self._ctx.compute_dtype(self._component))
        if streams_its_weight(executor):
            batch, rows, width = hidden.shape
            out = executor.disk_stream_strategy.run_disk_stream_tensors(
                self._component, {"input": hidden.reshape(batch * rows, width)}, device=str(hidden.device),
                compute_dtype=executor.dtype)
            return next(iter(out.values())).reshape(batch, rows, -1)
        if self._ctx.persistent_mode:
            executor._persistent = True          # the head survives the cleanup between two requests, as its decoder does
        # Logits are scores, not activations: autocast would copy the whole weight, vocabulary x hidden, to fp32
        # (800 MB and more) at every token. Prism prices the head by this line (`FlowBindings.head_runs_without_amp`):
        # change both or neither.
        executor._dtype_engine.amp_enabled = False
        return run_head_executor(executor, hidden)
