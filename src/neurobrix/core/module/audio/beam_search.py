"""Autoregressive beam search for audio_llm (Canary `num_beams`, HuggingFace `transformers` `_beam_search`) - pure
Python and numpy, shared by both branches."""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix import decode_progress, decode_stop
from neurobrix.core.module.audio.stt_timing import log_softmax


def _apply_repetition_penalty(scores: np.ndarray, seq: Sequence[int], penalty: float) -> np.ndarray:
    if penalty == 1.0 or not seq:
        return scores
    out = scores.copy()
    seen = np.unique(np.asarray(seq, dtype=np.int64))
    out[seen] = np.where(out[seen] < 0, out[seen] * penalty, out[seen] / penalty)
    return out


def _topk_continuations(
    rows: Sequence[np.ndarray],
    running_seqs: Sequence[List[int]],
    running_scores: Sequence[float],
    *,
    active_beams: int,
    k: int,
    repetition_penalty: float,
    never: Sequence[int],
) -> List[Tuple[float, int, int, List[int]]]:
    """Return top-k `(score, src_beam, token, seq)` across `(beam, vocab)` pairs, matching HF `torch.topk`."""
    vocab = len(rows[0])
    flat = np.full(active_beams * vocab, -1e9, dtype=np.float32)
    for b in range(active_beams):
        lp = _apply_repetition_penalty(log_softmax(rows[b]), running_seqs[b], repetition_penalty)
        lp[list(never)] = -np.inf
        flat[b * vocab : (b + 1) * vocab] = np.float32(running_scores[b]) + lp
    k_eff = min(k, flat.size)
    top_idx = np.argpartition(flat, -k_eff)[-k_eff:]
    top_idx = top_idx[np.argsort(-flat[top_idx], kind="stable")]
    out: List[Tuple[float, int, int, List[int]]] = []
    for idx in top_idx:
        idx_i = int(idx)
        src_b, tok = divmod(idx_i, vocab)
        out.append((float(flat[idx_i]), src_b, tok, running_seqs[src_b] + [tok]))
    return out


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
    never: Sequence[int] = (),
) -> List[int]:
    """Run beam search of width `beam_size` for up to `max_tokens` steps (HF `transformers` 4.56.2 `_beam_search`); no beam
    goes on with an id of `never` (its `SuppressTokensLogitsProcessor`)."""
    if beam_size < 1:
        raise ValueError(f"beam_size must be >= 1, got {beam_size}")
    first_logits = np.asarray(prefill_logits(), dtype=np.float32)
    if beam_size > 1:
        rearrange_kv([0] * beam_size)
    running_seqs: List[List[int]] = [[] for _ in range(beam_size)]
    running_scores: List[float] = [0.0] + [-1e9] * (beam_size - 1)
    fin_seqs: List[List[int]] = [[] for _ in range(beam_size)]
    fin_scores: List[float] = [-1e9] * beam_size
    fin_done: List[bool] = [False] * beam_size
    early_stop_unsatisfied = True
    beams_to_keep = 2 * beam_size

    for step in range(max_tokens):
        rows = ([first_logits] if step == 0 else
                [np.asarray(step_logits(b, running_seqs[b][-1], step), dtype=np.float32) for b in range(beam_size)])
        cands = _topk_continuations(
            rows, running_seqs, running_scores,
            active_beams=(1 if step == 0 else beam_size),
            k=beams_to_keep, repetition_penalty=repetition_penalty, never=never,
        )
        cur_len = step + 1
        hits_stop = [((eos_token_id is not None and tok == eos_token_id) or cur_len >= max_tokens) for _, _, tok, _ in cands]

        # Next running beams: mask finished continuations with -1e9 and keep top beam_size.
        run_order = sorted(range(len(cands)), key=lambda i: (-1e9 if hits_stop[i] else cands[i][0]), reverse=True)[:beam_size]
        running_seqs = [cands[i][3] for i in run_order]
        running_scores = [-1e9 if hits_stop[i] else cands[i][0] for i in run_order]
        source_indices = [cands[i][1] for i in run_order]

        # Update finished beams: only top beam_size continuations that hit a stopping criterion compete.
        denom = float(cur_len ** length_penalty)
        merged: List[Tuple[float, bool, List[int]]] = list(zip(fin_scores, fin_done, fin_seqs))
        for i, (sc, _, _, seq) in enumerate(cands):
            did_finish = hits_stop[i] and i < beam_size
            norm = (sc / denom) if (did_finish and early_stop_unsatisfied) else -1e9
            merged.append((norm, did_finish, seq))
        merged.sort(key=lambda item: item[0], reverse=True)
        fin_scores = [m[0] for m in merged[:beam_size]]
        fin_done = [m[1] for m in merged[:beam_size]]
        fin_seqs = [m[2] for m in merged[:beam_size]]

        if beam_size > 1:
            rearrange_kv(source_indices)

        # HF _check_early_stop_heuristic (early_stopping=False).
        best_possible = running_scores[0] / denom
        worst_fin = min(fin_scores) if all(fin_done) else -1e9
        early_stop_unsatisfied = early_stop_unsatisfied and (best_possible > worst_fin)

        best_tok = running_seqs[0][-1] if running_seqs and running_seqs[0] else (eos_token_id or 0)
        done = (not early_stop_unsatisfied) or all(hits_stop) or cur_len >= max_tokens
        stop = not done and decode_stop.requested(cur_len)
        decode_progress.record(step, cur_len, best_tok, done or stop)
        if done or stop:
            break

    return fin_seqs[0] if any(fin_done) else running_seqs[0]
