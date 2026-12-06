"""What a zero3 pass moves onto the card at once beyond its resident part — the streaming window Prism prices beside a
zero3 component's activations (pytorch/strategies/zero3.py is the pass it prices) — and the grant that keeps the rest of
the card's room resident: ONE window, the one its grant reserves and the one the plan's held figure charges.

The ratchet holds the block it computes and the next one, prefetched — a block already on the card is never copied
again: the two largest blocks, each once (one block when the component has one). A weight outside every
block (an embedding, a final norm, a head) is moved op by op while it is not resident — the embedding before the first
block, the head beside the last — so it sits beside one block. The grant keeps those weights first
(`_resident_blocks`): once it holds them, the window is the two blocks alone. Unpriced, a V100-16GB another process
held all but 294 MB of took zero3 for Sana's text encoder on its 166 MB of activations alone; its first op moved its
1 125 MB embedding table onto the card and the run ran out of memory (2026-12-05).

Every size is the weight AS THE LOADER HOLDS IT (`held_blocks`): a float32 table run in float16 crosses at half its
stored bytes."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

_MIB = 1024 * 1024


def held_blocks(blocks: dict, held_ratio: Callable[[str], float]) -> dict:
    """`blocks` (`PrismSolver._parse_blocks`: its blocks' keys and MB, its non-block keys, every key's stored bytes and
    stored dtype) with every size at the dtype the loader HOLDS the key in: `held_ratio(stored dtype)`, the held
    dtype's width over the stored one's (`PrismSolver._zero3_blocks`, the engine's one rule). A key whose stored dtype
    is not stated is refused: its held bytes cannot be read."""
    sizes = blocks.get("key_sizes") or {}
    if not sizes:
        return blocks
    dtypes = blocks.get("key_dtypes") or {}
    missing = sorted(k for k in sizes if k not in dtypes)
    if missing:
        raise RuntimeError(f"ZERO FALLBACK: weight {missing[0]!r} states no stored dtype; the bytes its loader holds it "
                           f"in cannot be read")
    held = {k: sizes[k] * held_ratio(dtypes[k]) for k in sizes}
    return dict(blocks, key_sizes=held,
                block_sizes={n: sum(held[k] for k in keys) / _MIB for n, keys in (blocks.get("blocks") or {}).items()})


def zero3_window_mb(blocks: dict, resident_mb: Optional[float] = 0.0) -> float:
    """The window of a component whose weights `blocks` describes AS HELD (`held_blocks`). `resident_mb`: what its
    grant keeps on the card — at or over its non-block weights, or None (a grant that keeps them), prices the two
    largest blocks alone, each once; under them, also one block beside the largest non-block weight."""
    sizes = blocks.get("key_sizes") or {}
    nonblock = [sizes[k] / _MIB for k in blocks.get("non_block_keys") or () if k in sizes]
    largest = sorted((blocks.get("block_sizes") or {}).values(), reverse=True)
    block = largest[0] if largest else 0.0
    held = resident_mb is None or resident_mb >= sum(nonblock)
    return max(sum(largest[:2]), 0.0 if held else block + max(nonblock, default=0.0))


def expert_store_takes(store_floor: Optional[Tuple[float, float, float]], room_mb: float, weight_mb: float) -> bool:
    """Whether the grant serves a routed component as an expert store in `room_mb` (`store_floor`: its dense part, the
    widest `top_k` experts, every routed expert, else None — it cannot be one): that floor fits the room and its whole
    weight `weight_mb` does not (where every weight fits, zero3 keeps them all resident). The one condition the grant
    (`_expert_store_budget`) and zero3 admission (`zero3_admission_mb`) both read."""
    return store_floor is not None and store_floor[0] + store_floor[1] <= room_mb < weight_mb


def zero3_admission_mb(window_mb: float, store_floor: Optional[Tuple[float, float, float]], room_mb: float,
                       weight_mb: float) -> float:
    """What zero3 admission charges beside a component's activations in `room_mb` (the usable part less them): its
    window — or, for a routed component the grant serves as an expert store in that room (`expert_store_takes`: no block
    streamed), that store's floor. Before, a routed component was charged the lesser of the two whatever the room: one
    whose floor overflowed the room, or whose whole weight fit it, was admitted at the floor, the grant kept it zero3,
    and `zero3_grant_mb` streamed a window wider than the room with nothing resident — out of memory at run."""
    return store_floor[0] + store_floor[1] if expert_store_takes(store_floor, room_mb, weight_mb) else window_mb


class Zero3GrantRefused(RuntimeError):
    """A zero3 grant whose window its room does not hold (`zero3_grant_mb`): nothing of the component would stay
    resident and its window would exceed the room — a plan over the card by its own figures. The candidate loop
    (`PrismSolver._solve_at_rung`) turns its candidate down as it does a KV cache that does not fit, and tries the next;
    none left, the solver's refusal names it."""


def zero3_grant_mb(blocks: dict, room_mb: float, weight_mb: float, who: str) -> Tuple[float, float]:
    """(resident MB, window MB): what a zero3 component keeps resident out of `room_mb` (the usable part less what is
    held beside it) and its window AT THAT RESIDENCY (`zero3_window_mb`), drawn from the same room. The two-block window
    first; when the residency it leaves does not hold the non-block weights, the window those weights cross in, and the
    residency it leaves. Before, the grant kept the two-block room while the held figure charged the wider window: a
    plan over its usable part by its own arithmetic. A window wider than the room is refused (`Zero3GrantRefused`,
    naming `who`): admission saw the usable part less the component's activations, the grant sees what the KV cache as
    planned and the components held beside it leave, and it granted nothing resident with that window over the room."""
    window = zero3_window_mb(blocks, None)
    resident = float(int(max(0.0, min(room_mb - window, weight_mb))))
    if zero3_window_mb(blocks, resident) > window:
        window = zero3_window_mb(blocks, resident)
        resident = float(int(max(0.0, min(room_mb - window, weight_mb))))
    if window > room_mb:
        raise Zero3GrantRefused(f"zero3 grant refused: {who} streams its weights through a {window:.0f} MB window and its "
                                f"room there is {max(room_mb, 0.0):.0f} MB: nothing of it stays resident and the window "
                                f"does not fit")
    return resident, window
