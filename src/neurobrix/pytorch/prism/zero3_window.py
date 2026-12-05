"""What a zero3 pass moves onto the card at once beyond its resident part — the streaming window Prism prices beside a
zero3 component's activations (pytorch/strategies/zero3.py is the pass it prices).

The ratchet holds the block it computes and the next one, prefetched: two of the largest blocks. A weight outside every
block (an embedding, a final norm, a head) is moved op by op while it is not resident — the embedding before the first
block, the head beside the last — so it sits beside one block. The grant keeps those weights first
(`_resident_blocks`): once it holds them, the window is the two blocks alone. Unpriced, a V100-16GB another process
held all but 294 MB of took zero3 for Sana's text encoder on its 166 MB of activations alone; its first op moved its
1 125 MB embedding table onto the card and the run ran out of memory (2026-12-05)."""
from __future__ import annotations

from typing import Optional


def zero3_window_mb(blocks: dict, mult: float, resident_mb: Optional[float] = 0.0) -> float:
    """The window of a component whose weights `blocks` describes (`PrismSolver._parse_blocks`: its blocks' MB, its
    non-block keys and every key's bytes as stored), at the device's cost `mult` for its dtype. `resident_mb`: what its
    grant keeps on the card — at or over its non-block weights, or None (the grant's own room, which keeps them first),
    prices the two blocks alone."""
    sizes = blocks.get("key_sizes") or {}
    nonblock = [sizes[k] / (1024 * 1024) for k in blocks.get("non_block_keys") or () if k in sizes]
    block = max((blocks.get("block_sizes") or {}).values(), default=0.0)
    held = resident_mb is None or resident_mb >= sum(nonblock) * mult
    return (block + max(block, 0.0 if held else max(nonblock, default=0.0))) * mult
