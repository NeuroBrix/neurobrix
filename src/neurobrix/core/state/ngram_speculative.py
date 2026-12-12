"""Pure-Python lossless N-gram / prompt-lookup speculative decoding helpers.

Zero torch / nbxtensor / numpy imports. Used by both branches for deterministic
greedy (`temperature == 0`) draft lookup and prefix verification.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple


def lookup_ngram_draft(
    context_tokens: Sequence[int],
    *,
    min_ngram: int = 2,
    max_ngram: int = 5,
    max_draft_tokens: int = 4,
) -> List[int]:
    """Find the most recent prior match of the trailing suffix and draft following tokens."""
    if min_ngram < 1 or max_ngram < min_ngram or max_draft_tokens < 1:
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


def verify_greedy_draft(
    draft_tokens: Sequence[int],
    greedy_next_tokens: Sequence[int],
) -> Tuple[List[int], int]:
    """Verify `draft_tokens` (len K) against `greedy_next_tokens` (len K + 1).

    Returns `(emitted_tokens, num_accepted)`. Always emits >= 1 token and <= K + 1,
    100% lossless vs sequential greedy decoding.
    """
    k = len(draft_tokens)
    if len(greedy_next_tokens) != k + 1:
        raise ValueError(
            f"ZERO FALLBACK: verify_greedy_draft expected {k + 1} next tokens for {k} draft tokens, "
            f"got {len(greedy_next_tokens)}"
        )
    emitted: List[int] = []
    accepted = 0
    for idx, draft_tok in enumerate(draft_tokens):
        target = int(greedy_next_tokens[idx])
        emitted.append(target)
        if target == int(draft_tok):
            accepted += 1
        else:
            return emitted, accepted
    emitted.append(int(greedy_next_tokens[k]))
    return emitted, accepted
