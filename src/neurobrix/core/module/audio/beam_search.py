"""Autoregressive beam search for audio_llm (Canary `num_beams`, NeMo `salm.py` L317) - pure Python and numpy,
shared by both branches. Each branch provides prefill, per-beam single-token step, and KV branch reorder/clone."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix import decode_progress, decode_stop


def _log_softmax(row: np.ndarray) -> np.ndarray:
    wide = np.asarray(row, dtype=np.float64)
    shifted = wide - np.max(wide)
    return shifted - np.log(np.sum(np.exp(shifted)))


def beam_decode_ar(
    *,
    max_tokens: int,
    eos_token_id: Optional[int],
    beam_size: int,
    length_penalty: float,
    prefill_logits: Callable[[], np.ndarray],
    step_logits: Callable[[int, int, int], np.ndarray],
    rearrange_kv: Callable[[Sequence[int]], None],
    repetition_penalty: float = 1.0,
) -> List[int]:
    """Run beam search of width `beam_size` for up to `max_tokens` steps.

    - `prefill_logits()`: runs prefill once on beam 0, returns float32 logits `[V]`.
    - `step_logits(beam_idx, last_token, seq_offset)`: runs one decode step for `beam_idx`, returns logits `[V]`.
    - `rearrange_kv(source_indices)`: reorders/clones KV cache branches for the next step.
    Scores finished hypotheses with HuggingFace / Canary length penalty `score / (len ** length_penalty)`."""
    if beam_size < 1:
        raise ValueError(f"beam_size must be >= 1, got {beam_size}")
    first_logits = np.asarray(prefill_logits(), dtype=np.float32)
    if beam_size > 1:
        rearrange_kv([0] * beam_size)

    beam_seqs: List[List[int]] = [[] for _ in range(beam_size)]
    beam_scores: List[float] = [0.0] + [-1e9] * (beam_size - 1)
    finished: List[Tuple[float, List[int]]] = []

    for step in range(max_tokens):
        if step == 0:
            rows = [first_logits] + [first_logits] * (beam_size - 1)
        else:
            rows = [
                np.asarray(step_logits(b, beam_seqs[b][-1], step), dtype=np.float32)
                for b in range(beam_size)
            ]

        candidates: List[Tuple[float, int, List[int]]] = []
        active_beams = 1 if step == 0 else beam_size
        k = min(2 * beam_size, len(rows[0]))
        for b in range(active_beams):
            row = rows[b].copy()
            if repetition_penalty != 1.0 and beam_seqs[b]:
                seen = np.unique(np.asarray(beam_seqs[b], dtype=np.int64))
                row[seen] = np.where(row[seen] > 0, row[seen] / repetition_penalty, row[seen] * repetition_penalty)
            logp = _log_softmax(row)
            top_idx = np.argpartition(logp, -k)[-k:]
            top_idx = top_idx[np.argsort(logp[top_idx])[::-1]]
            for tok in top_idx:
                tok_i = int(tok)
                candidates.append((beam_scores[b] + float(logp[tok_i]), b, beam_seqs[b] + [tok_i]))

        candidates.sort(key=lambda item: item[0], reverse=True)
        next_seqs: List[List[int]] = []
        next_scores: List[float] = []
        source_indices: List[int] = []

        for score, src_b, seq in candidates:
            if eos_token_id is not None and seq[-1] == eos_token_id:
                norm_score = score / (max(1, len(seq)) ** length_penalty)
                finished.append((norm_score, seq))
            else:
                next_seqs.append(seq)
                next_scores.append(score)
                source_indices.append(src_b)
                if len(next_seqs) == beam_size:
                    break

        if next_seqs:
            beam_seqs = next_seqs
            beam_scores = next_scores
            rearrange_kv(source_indices)

        best_tok = beam_seqs[0][-1] if beam_seqs and beam_seqs[0] else (eos_token_id or 0)
        done = len(finished) >= beam_size or not next_seqs or step + 1 >= max_tokens
        stop = not done and decode_stop.requested(step + 1)
        decode_progress.record(step, step + 1, best_tok, done or stop)
        if done or stop:
            break

    if finished:
        finished.sort(key=lambda item: item[0], reverse=True)
        return finished[0][1]
    best_b = int(np.argmax([s / (max(1, len(seq)) ** length_penalty) for s, seq in zip(beam_scores, beam_seqs)]))
    return beam_seqs[best_b]
