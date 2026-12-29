"""Which weights a streaming strategy uploads again at each pass, said by the strategy to what executes the graph.

Such a weight sits at another address at each pass, so an op that keeps its weights' addresses (a fused MoE op's pointer
tables) reads them again at every call; a weight resident on the card keeps the tables it filled once. The Triton
branch's zero3 says them (`triton/strategies/zero3.py`); its compiled sequence and its sequential executor ask.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional


class StreamedWeights:
    """What a graph's executant knows of its streamed weights: none until a strategy says them."""

    streamed_weight_ids: frozenset = frozenset()

    def streams_weights(self, *weight_ids: Iterable[str]) -> bool:
        """Whether a strategy uploads any of these weights again at each pass."""
        streamed = self.streamed_weight_ids
        return bool(streamed) and any(not streamed.isdisjoint(ids) for ids in weight_ids)


def say_streamed(state: dict, blocks: Optional[dict]) -> dict:
    """The weights of the blocks `state` (a zero3 ratchet) streams, said to its sequence and its executor; `blocks`
    None: the ratchet ends and streams nothing more. Returns `state`."""
    ids = frozenset(tid for b in state["streamed"] for tid in blocks[b].get("weight_tensor_ids", ())) if blocks else frozenset()
    for holder in (state.get("seq"), state.get("executor")):
        if holder is not None:
            holder.streamed_weight_ids = ids
    return state
