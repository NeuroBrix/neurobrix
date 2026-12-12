"""Dynamic Radix prefix cache for KV-cache prefix reuse across multi-turn chats and agent requests.

Pure Python (`pure Python` safe): supports O(1) child lookup by leading token, edge splitting on partial
matches, reference-counted pinning for active requests, and deterministic LRU leaf eviction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class RadixNode:
    """One node in the KV prefix Radix tree."""

    key: Tuple[int, ...] = ()
    slot_ids: Tuple[int, ...] = ()
    parent: Optional[RadixNode] = None
    children: Dict[int, RadixNode] = field(default_factory=dict)
    refcount: int = 0
    last_accessed: int = 0


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and int(a[idx]) == int(b[idx]):
        idx += 1
    return idx


class RadixPrefixCache:
    """LRU-evicting Radix tree mapping token prefixes to KV cache slot/page IDs."""

    def __init__(self, max_tokens: int) -> None:
        if int(max_tokens) <= 0:
            raise ValueError(f"ZERO FALLBACK: max_tokens must be > 0, got {max_tokens}")
        self.max_tokens = int(max_tokens)
        self._root = RadixNode()
        self._total_tokens = 0
        self._clock = 0

    def total_tokens(self) -> int:
        return self._total_tokens

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _touch(self, node: RadixNode, stamp: int) -> None:
        cur: Optional[RadixNode] = node
        while cur is not None:
            cur.last_accessed = stamp
            cur = cur.parent

    def _split_node(self, node: RadixNode, prefix_len: int) -> RadixNode:
        """Split `node` at `prefix_len`, returning the new intermediate parent node."""
        parent = node.parent
        assert parent is not None
        head_key = node.key[:prefix_len]
        tail_key = node.key[prefix_len:]
        head_slots = node.slot_ids[:prefix_len]
        tail_slots = node.slot_ids[prefix_len:]

        mid = RadixNode(
            key=head_key,
            slot_ids=head_slots,
            parent=parent,
            refcount=node.refcount,
            last_accessed=node.last_accessed,
        )
        parent.children[head_key[0]] = mid

        node.key = tail_key
        node.slot_ids = tail_slots
        node.parent = mid
        mid.children[tail_key[0]] = node
        return mid

    def match_prefix(self, tokens: Sequence[int]) -> Tuple[List[int], int]:
        """Return the longest cached prefix of `tokens` and its KV slot IDs."""
        toks = [int(t) for t in tokens]
        stamp = self._tick()
        node = self._root
        node.last_accessed = stamp
        matched_slots: List[int] = []
        pos = 0

        while pos < len(toks):
            child = node.children.get(toks[pos])
            if child is None:
                break
            common = _common_prefix_len(toks[pos:], child.key)
            if common == 0:
                break
            child.last_accessed = stamp
            matched_slots.extend(child.slot_ids[:common])
            pos += common
            node = child
            if common < len(child.key):
                break

        return matched_slots, pos

    def insert(self, tokens: Sequence[int], slot_ids: Sequence[int]) -> RadixNode:
        """Insert `(tokens, slot_ids)` into the tree, splitting edges if needed and enforcing `max_tokens`."""
        if len(tokens) != len(slot_ids):
            raise ValueError(
                f"ZERO FALLBACK: tokens ({len(tokens)}) and slot_ids ({len(slot_ids)}) length mismatch"
            )
        toks = tuple(int(t) for t in tokens)
        slots = tuple(int(s) for s in slot_ids)
        stamp = self._tick()
        if not toks:
            self._root.last_accessed = stamp
            return self._root

        node = self._root
        node.last_accessed = stamp
        pos = 0
        while pos < len(toks):
            child = node.children.get(toks[pos])
            if child is None:
                leaf = RadixNode(
                    key=toks[pos:],
                    slot_ids=slots[pos:],
                    parent=node,
                    last_accessed=stamp,
                )
                node.children[toks[pos]] = leaf
                self._total_tokens += len(leaf.key)
                node = leaf
                break

            common = _common_prefix_len(toks[pos:], child.key)
            if common < len(child.key):
                mid = self._split_node(child, common)
                mid.last_accessed = stamp
                node = mid
                pos += common
                if pos < len(toks):
                    leaf = RadixNode(
                        key=toks[pos:],
                        slot_ids=slots[pos:],
                        parent=node,
                        last_accessed=stamp,
                    )
                    node.children[toks[pos]] = leaf
                    self._total_tokens += len(leaf.key)
                    node = leaf
                break

            child.last_accessed = stamp
            node = child
            pos += common

        if self._total_tokens > self.max_tokens:
            self.evict(self._total_tokens - self.max_tokens)
        return node

    def pin(self, node: RadixNode) -> None:
        """Increment reference counts along `node` and its ancestors so they cannot be evicted."""
        cur: Optional[RadixNode] = node
        while cur is not None:
            cur.refcount += 1
            cur = cur.parent

    def unpin(self, node: RadixNode) -> None:
        """Decrement reference counts along `node` and its ancestors."""
        cur: Optional[RadixNode] = node
        while cur is not None:
            if cur.refcount <= 0:
                raise ValueError("ZERO FALLBACK: cannot unpin RadixNode with refcount == 0")
            cur.refcount -= 1
            cur = cur.parent

    def _collect_evictable_leaves(self) -> List[RadixNode]:
        leaves: List[RadixNode] = []
        stack = list(self._root.children.values())
        while stack:
            cur = stack.pop()
            if cur.children:
                stack.extend(cur.children.values())
            elif cur.refcount == 0:
                leaves.append(cur)
        leaves.sort(key=lambda n: (n.last_accessed, id(n)))
        return leaves

    def evict(self, num_tokens: int) -> int:
        """Evict up to `num_tokens` (or more to complete whole leaf edges) in strict LRU order, returning evicted token count."""
        if num_tokens <= 0:
            return 0
        freed_tokens = 0
        while freed_tokens < num_tokens:
            leaves = self._collect_evictable_leaves()
            if not leaves:
                break
            victim = leaves[0]
            parent = victim.parent
            assert parent is not None
            del parent.children[victim.key[0]]
            victim.parent = None
            self._total_tokens -= len(victim.key)
            freed_tokens += len(victim.key)
        return freed_tokens
