"""Serving session KV cache state dispatcher and turn decorator.

Imports neither `nbxtensor` nor `torch` at module load; dispatches lazily by `branch_door.side()` between
`neurobrix.pytorch.kv_session` (PyTorch branch) and `nbxtensor.memory.kv_session` (Triton branch).
"""
from __future__ import annotations

import functools
from typing import Any, List, Optional, Sequence, Tuple

from neurobrix import branch_door as _branch_door


def _session_backend():
    """Return the branch-appropriate kv_session implementation without importing the other branch."""
    if _branch_door.side() == "pytorch":
        from neurobrix.pytorch import kv_session
        return kv_session
    from nbxtensor.memory import kv_session
    return kv_session


def KVSession(ceiling: int, source: str):
    """Construct a branch-appropriate `KVSession` instance."""
    return _session_backend().KVSession(ceiling, source)


def forgetting_on_failure(kv_session: Optional[Any], run):
    """Run `run()`; when it fails, clear `kv_session` so stale cache state is never reused, and re-raise."""
    return _session_backend().forgetting_on_failure(kv_session, run)


def held_ids(prompt_ids: Sequence[int], generated: Sequence[int], cache_len: int) -> List[int]:
    """The ids a cache of `cache_len` positions holds after a request: prompt then fed generated tokens."""
    return _session_backend().held_ids(prompt_ids, generated, cache_len)


def chunk_rows(ids: Sequence[int], start: int, rows: int, absolute: bool) -> List[Tuple[int, int, List[int], List[int]]]:
    """Split prefill positions [start, len(ids)) into `rows`-sized chunks: [(first_pos, real_rows, ids, pos)]."""
    return _session_backend().chunk_rows(ids, start, rows, absolute)


def session_turn(execute):
    """Decorates a flow handler's `execute(self, kv_session)`: the request's session (`self.ctx.kv_session`, None for
    every other request) is handed in, and a failed turn leaves the session holding nothing."""
    @functools.wraps(execute)
    def run(self):
        kv_session = getattr(self.ctx, "kv_session", None)
        return forgetting_on_failure(kv_session, lambda: execute(self, kv_session))
    return run
