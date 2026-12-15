"""Pure-Python lossless N-gram / prompt-lookup speculative draft lookup.

Zero torch / nbxtensor / numpy imports.
"""
from __future__ import annotations

from typing import List, Sequence


def lookup_ngram_draft(
    context_tokens: Sequence[int],
    *,
    max_draft_tokens: int = 4,
) -> List[int]:
    """Find the most recent prior match of the trailing suffix and draft following tokens."""
    min_ngram, max_ngram = 2, 5      # the shortest and longest trailing suffix searched for
    if max_draft_tokens < 1:
        raise ValueError("ZERO FALLBACK: invalid n-gram lookup bounds")
    n_ctx = len(context_tokens)
    if n_ctx <= min_ngram:
        return []

    ctx = [int(t) for t in context_tokens]
    upper = min(max_ngram, n_ctx - 1)
    for n in range(upper, min_ngram - 1, -1):
        suffix = ctx[n_ctx - n :]
        for start in range(n_ctx - n - 1, -1, -1):
            if ctx[start : start + n] == suffix:
                match_end = start + n
                return ctx[match_end : min(n_ctx, match_end + max_draft_tokens)]
    return []
