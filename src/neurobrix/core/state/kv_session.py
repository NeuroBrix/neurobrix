"""Serving session KV cache state and turn decorator — pure Python, engine-neutral.

Tracks which token IDs a serving session's KV cache holds across turns, which engine cache holds them, and the
per-turn prefill/match ledger. Standard library only: zero torch and zero nbxtensor imports so both engine
branches share it without cross-branch coupling.
"""
from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional, Sequence, Tuple


class KVSession:
    """The positions one session's KV cache holds between turns.

    `ceiling`: the positions the session may hold — the plan's (serving/session.session_ceiling), with `source` naming
    the plan fact it came from. The flows never enlarge it; the serving layer refuses a turn past it by name.
    """

    def __init__(self, ceiling: int, source: str):
        if int(ceiling) <= 0:
            raise ValueError(f"KVSession: ceiling {ceiling} ({source})")
        self.ceiling = int(ceiling)
        self.source = str(source)
        self.token_ids: List[int] = []
        self.turns: List[Dict[str, int]] = []
        self._owner: Any = None
        self._handle: Any = None
        self._cache: Any = None

    def held(self, owner) -> Any:
        """The engine handle this session's positions live in on `owner`, or None when nothing is held there."""
        if self._owner is not owner or self._cache is None or getattr(self._cache, "holder", None) is not self:
            return None
        return self._handle

    def bind(self, owner, handle, cache) -> None:
        """`handle` (its cache `cache`) now holds this session's positions."""
        if self.held(owner) is not handle:
            self.token_ids = []
        self._owner, self._handle, self._cache = owner, handle, cache
        cache.holder = self

    @property
    def cache(self) -> Any:
        """The cache object this session last bound (carrying its `holder` mark), or None."""
        return self._cache

    def match(self, ids: Sequence[int]) -> int:
        """Positions of `ids` the cache already holds: the longest common prefix with the held ids. Never the whole
        request: its last position is always prefilled, so the turn has the logits it samples from."""
        n, lim = 0, min(len(self.token_ids), len(ids) - 1)
        held = self.token_ids
        while n < lim and held[n] == int(ids[n]):
            n += 1
        return n

    def record(self, ids_held: Sequence[int], matched: int, prompt: int, prefilled: int, padded: int) -> None:
        """The request ended with the cache holding `ids_held`; record matched/prefilled/padded counts."""
        self.token_ids = [int(t) for t in ids_held]
        self.turns.append({
            "prompt": int(prompt),
            "matched": int(matched),
            "prefilled": int(prefilled),
            "padded": int(padded),
            "held": len(self.token_ids),
        })

    def forget(self) -> None:
        """The cache's contents are no longer the session's: nothing is held, next turn prefills in full."""
        self.token_ids = []
        if self._cache is not None and getattr(self._cache, "holder", None) is self:
            self._cache.holder = None

    @property
    def last_turn(self) -> Optional[Dict[str, int]]:
        return self.turns[-1] if self.turns else None


def forgetting_on_failure(kv_session: Optional[KVSession], run):
    """Run `run()`; when it fails, clear `kv_session` so stale cache state is never reused, and re-raise."""
    try:
        return run()
    except BaseException:
        if kv_session is not None:
            kv_session.forget()
        raise


def held_ids(prompt_ids: Sequence[int], generated: Sequence[int], cache_len: int) -> List[int]:
    """The ids a cache of `cache_len` positions holds after a request: prompt then fed generated tokens."""
    fed = [int(t) for t in prompt_ids] + [int(t) for t in generated]
    if cache_len > len(fed):
        raise RuntimeError(
            f"ZERO FALLBACK: the KV cache holds {cache_len} positions after the request, and only "
            f"{len(fed)} ids were fed ({len(prompt_ids)} prompt, {len(generated)} generated)"
        )
    return fed[:cache_len]


def chunk_rows(ids: Sequence[int], start: int, rows: int, absolute: bool) -> List[Tuple[int, int, List[int], List[int]]]:
    """Split prefill positions [start, len(ids)) into `rows`-sized chunks: [(first_pos, real_rows, ids, pos)]."""
    total, rows, out, s = len(ids), int(rows), [], int(start)
    if rows <= 0 or not 0 <= s < total:
        raise ValueError(f"chunk_rows: {rows} rows a chunk from position {s} of {total}")
    while s < total:
        real = min(rows, total - s)
        pad = rows - real
        chunk = [int(t) for t in ids[s:s + real]] + [int(ids[s + real - 1])] * pad
        pos = (list(range(s, s + real)) + [s + real - 1] * pad) if absolute else list(range(rows))
        out.append((s, real, chunk, pos))
        s += real
    return out


def session_turn(execute):
    """Decorates a flow handler's `execute(self, kv_session)`: the request's session (`self.ctx.kv_session`, None for
    every other request) is handed in, and a failed turn leaves the session holding nothing."""
    @functools.wraps(execute)
    def run(self):
        kv_session = getattr(self.ctx, "kv_session", None)
        return forgetting_on_failure(kv_session, lambda: execute(self, kv_session))
    return run
