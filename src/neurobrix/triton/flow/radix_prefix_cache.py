"""Triton RadixPrefixCache for O(prefix) KV prefix lookup, edge splitting, refcount pinning, and LRU eviction."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class RadixNode:
    """Node in a radix prefix tree over integer token sequences."""

    tokens: Tuple[int, ...] = ()
    parent: Optional["RadixNode"] = None
    children: Dict[int, "RadixNode"] = field(default_factory=dict)
    slot_ids: Tuple[int, ...] = ()
    has_value: bool = False
    refcount: int = 0
    last_access: int = 0


class RadixPrefixCache:
    """Radix prefix tree with edge splitting, refcount pinning, and LRU leaf eviction."""

    def __init__(self, max_entries: int = 1024):
        if max_entries <= 0:
            raise ValueError(f"max_entries must be > 0, got {max_entries}")
        self.max_entries = int(max_entries)
        self.root = RadixNode()
        self._tick = 0
        self._entries = 0

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def __len__(self) -> int:
        return self._entries

    def match_prefix(self, tokens: Sequence[int]) -> Tuple[List[int], int]:
        """Return `(slot_ids, matched_len)` for the longest stored prefix of `tokens`."""
        node = self.root
        matched = 0
        best_len = 0
        best_slots: List[int] = []
        n = len(tokens)
        while matched < n:
            child = node.children.get(int(tokens[matched]))
            if child is None:
                break
            edge = child.tokens
            k = 0
            max_k = min(len(edge), n - matched)
            while k < max_k and edge[k] == int(tokens[matched + k]):
                k += 1
            if k < len(edge):
                break
            matched += k
            node = child
            node.last_access = self._next_tick()
            if node.has_value:
                best_len = matched
                best_slots = list(node.slot_ids)
        return best_slots, best_len

    def insert(self, tokens: Sequence[int], slot_ids: Sequence[int]) -> RadixNode:
        """Insert `tokens` mapped to `slot_ids`, splitting edges when a partial prefix diverges."""
        toks = tuple(int(t) for t in tokens)
        slots = tuple(int(s) for s in slot_ids)
        if not toks:
            self.root.slot_ids = slots
            self.root.has_value = True
            self.root.last_access = self._next_tick()
            return self.root

        node = self.root
        pos = 0
        while pos < len(toks):
            first = toks[pos]
            child = node.children.get(first)
            if child is None:
                leaf = RadixNode(tokens=toks[pos:], parent=node, slot_ids=slots, has_value=True, last_access=self._next_tick())
                node.children[first] = leaf
                self._entries += 1
                self._maybe_evict()
                return leaf

            edge = child.tokens
            k = 0
            max_k = min(len(edge), len(toks) - pos)
            while k < max_k and edge[k] == toks[pos + k]:
                k += 1

            if k == len(edge):
                pos += k
                node = child
                node.last_access = self._next_tick()
                if pos == len(toks):
                    if not node.has_value:
                        self._entries += 1
                    node.slot_ids = slots
                    node.has_value = True
                    self._maybe_evict()
                    return node
                continue

            mid = RadixNode(tokens=edge[:k], parent=node, last_access=self._next_tick())
            node.children[first] = mid
            child.tokens = edge[k:]
            child.parent = mid
            mid.children[child.tokens[0]] = child
            pos += k
            if pos == len(toks):
                mid.slot_ids = slots
                mid.has_value = True
                self._entries += 1
                self._maybe_evict()
                return mid

            leaf = RadixNode(tokens=toks[pos:], parent=mid, slot_ids=slots, has_value=True, last_access=self._next_tick())
            mid.children[leaf.tokens[0]] = leaf
            self._entries += 1
            self._maybe_evict()
            return leaf
        return node

    def pin(self, node: Optional[RadixNode]) -> None:
        cur = node
        while cur is not None:
            cur.refcount += 1
            cur = cur.parent

    def unpin(self, node: Optional[RadixNode]) -> None:
        cur = node
        while cur is not None:
            if cur.refcount > 0:
                cur.refcount -= 1
            cur = cur.parent

    def _collect_evictable_leaves(self, node: RadixNode, out: List[RadixNode]) -> None:
        if not node.children:
            if node is not self.root and node.refcount == 0:
                out.append(node)
            return
        for ch in list(node.children.values()):
            self._collect_evictable_leaves(ch, out)

    def evict(self, num_tokens: int) -> int:
        """Evict unpinned leaf nodes in LRU order until at least `num_tokens` are freed; return tokens evicted."""
        freed = 0
        target = max(0, int(num_tokens))
        while freed < target:
            leaves: List[RadixNode] = []
            self._collect_evictable_leaves(self.root, leaves)
            if not leaves:
                break
            victim = min(leaves, key=lambda nd: nd.last_access)
            parent = victim.parent
            if parent is not None and victim.tokens:
                parent.children.pop(victim.tokens[0], None)
            freed += len(victim.tokens)
            if victim.has_value:
                self._entries = max(0, self._entries - 1)
                victim.has_value = False
                victim.slot_ids = ()
        return freed

    def total_tokens(self) -> int:
        """Return total cached tokens stored across radix nodes."""
        total = 0
        stack = list(self.root.children.values())
        while stack:
            nd = stack.pop()
            total += len(nd.tokens)
            stack.extend(nd.children.values())
        return total

    def _maybe_evict(self) -> None:
        while self._entries > self.max_entries:
            leaves: List[RadixNode] = []
            self._collect_evictable_leaves(self.root, leaves)
            if not leaves:
                break
            self.evict(max(1, len(leaves[0].tokens)))
