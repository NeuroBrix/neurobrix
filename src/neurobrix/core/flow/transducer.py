"""A transducer's answer to a sound (flow type `rnnt`): the facts its container states, greedy search, TDT beam search
(`beam`/`default`, `maes`) and NeMo 2.2.0 token/word/segment timestamps. Pure Python + numpy, shared by both branches;
each branch runs the graphs on its own tensors (`pytorch/core/flow/rnnt.py`, `triton/flow/rnnt.py`).

Reference: NVIDIA/NeMo@7192a2c94 (2.2.0):
- Greedy TDT: `rnnt_greedy_decoding.py` L2529-2606
- Beam & MAES TDT: `tdt_beam_decoding.py` (`BeamTDTInfer`: `default_beam_search`, `modified_adaptive_expansion_search`,
  `prefix_search`, `merge_duplicate_hypotheses`, `sort_nbest`)
- Timestamps: `rnnt_decoding.py` L963-1239 (`_compute_offsets_tdt`, `_refine_timestamps_tdt`,
  `_get_word_offsets_subwords`, `_get_segment_offsets`)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.shared_steps import valid_audio_length
from neurobrix.core.runtime.input_extents import declared_dims
from neurobrix.core.runtime.transducer_facts import Transducer, transducer_of

_log = logging.getLogger(__name__)
_UNSUPPORTED_TDT_STRATEGIES = ("tsd", "alsd", "nsc")


class Search(NamedTuple):
    """The transducer search's facts (runtime/defaults.json, contract 2.7.5)."""
    blank: int
    durations: Tuple[int, ...]            # the frames each duration score skips
    most: int                             # the tokens one frame gives at most


DEFAULT_TOKEN_OFFSET = 100


class BeamConfig(NamedTuple):
    """Decoding strategy configuration for TDT transducer search (NeMo 2.2.0 `BeamTDTInfer`)."""
    strategy: str = "greedy"
    beam_size: int = 1
    score_norm: bool = True
    softmax_temperature: float = 1.0
    maes_num_steps: int = 2
    maes_prefix_alpha: int = 1
    maes_expansion_gamma: float = 2.3
    maes_expansion_beta: int = 2
    ngram_lm_model: Optional[str] = None
    ngram_lm_alpha: float = 0.3


def search_of(defaults: Mapping[str, Any]) -> Search:
    """The search's facts, refused by name when absent or at odds with each other."""
    where = "runtime/defaults.json"
    durations = read_fact(defaults, "tdt_durations", where=where, kind=list)
    count, most = (read_fact(defaults, key, where=where, kind=int) for key in ("num_tdt_durations", "max_symbols_per_step"))
    if not durations or len(durations) != count or any(
            isinstance(one, bool) or not isinstance(one, int) or one < 0 for one in durations):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'tdt_durations' = {durations!r} is not "
                              f"'num_tdt_durations' = {count} numbers of frames; the engine searches a transducer that "
                              f"scores durations, and no other.")
    if most < 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'max_symbols_per_step' = {most} gives no token.")
    return Search(read_fact(defaults, "blank_id", where=where, kind=int), tuple(durations), most)


def beam_config_of(defaults: Mapping[str, Any], asked: Mapping[str, Any]) -> BeamConfig:
    """Resolve TDT decoding strategy and beam/MAES options from request overrides and `generation.search` (Amendment 50)."""
    where = "runtime/defaults.json generation.search"
    gen = defaults.get("generation") if isinstance(defaults.get("generation"), Mapping) else None
    search_cfg = gen.get("search") if isinstance(gen, Mapping) and isinstance(gen.get("search"), Mapping) else None

    raw_strategy = asked.get("global.decoding_strategy")
    beam_size_raw = asked.get("global.beam_size")
    wants_non_greedy = (
        (raw_strategy is not None and str(raw_strategy).strip().lower() != "greedy")
        or (beam_size_raw is not None and int(beam_size_raw) > 1)
    )
    if search_cfg is None:
        if raw_strategy is not None and str(raw_strategy).strip().lower() in _UNSUPPORTED_TDT_STRATEGIES:
            raise NotImplementedError(
                f"TDT decoding strategy {raw_strategy!r} is not implemented by the creator (NeMo 2.2.0 supports greedy, beam, maes)."
            )
        if wants_non_greedy:
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): runtime/defaults.json declares no `generation.search` block "
                f"(required for non-greedy TDT decoding)."
            )
        return BeamConfig(strategy="greedy", beam_size=1)

    default_strategy = read_fact(search_cfg, "strategy", where=where, kind=str)
    default_beam = read_fact(search_cfg, "beam_size", where=where, kind=int)
    beam_size = int(beam_size_raw) if beam_size_raw is not None else default_beam
    if raw_strategy is None:
        strategy = "beam" if (beam_size_raw is not None and beam_size > 1 and default_strategy == "greedy") else default_strategy
    else:
        strategy = str(raw_strategy).strip().lower()
    if strategy in _UNSUPPORTED_TDT_STRATEGIES:
        raise NotImplementedError(
            f"TDT decoding strategy {strategy!r} is not implemented by the creator (NeMo 2.2.0 supports greedy, beam, maes)."
        )
    if strategy not in ("greedy", "beam", "default", "maes"):
        raise ValueError(f"Unsupported TDT decoding_strategy {strategy!r} (expected 'greedy', 'beam', or 'maes').")
    if beam_size < 1:
        raise ValueError(f"beam_size cannot be less than 1, got {beam_size}")
    score_norm = bool(asked["global.score_norm"]) if asked.get("global.score_norm") is not None else read_fact(search_cfg, "score_norm", where=where, kind=bool)
    softmax_temp = float(asked["global.softmax_temperature"]) if asked.get("global.softmax_temperature") is not None else read_fact(search_cfg, "softmax_temperature", where=where, kind=float)
    if softmax_temp <= 0:
        raise ValueError(f"softmax_temperature must be > 0, got {softmax_temp}")
    maes_num_steps = int(asked["global.maes_num_steps"]) if asked.get("global.maes_num_steps") is not None else read_fact(search_cfg, "maes_num_steps", where=where, kind=int)
    maes_prefix_alpha = int(asked["global.maes_prefix_alpha"]) if asked.get("global.maes_prefix_alpha") is not None else read_fact(search_cfg, "maes_prefix_alpha", where=where, kind=int)
    maes_expansion_gamma = float(asked["global.maes_expansion_gamma"]) if asked.get("global.maes_expansion_gamma") is not None else read_fact(search_cfg, "maes_expansion_gamma", where=where, kind=float)
    maes_expansion_beta = int(asked["global.maes_expansion_beta"]) if asked.get("global.maes_expansion_beta") is not None else read_fact(search_cfg, "maes_expansion_beta", where=where, kind=int)
    ngram_lm_model = asked.get("global.ngram_lm_model")
    if ngram_lm_model is not None:
        ngram_lm_model = str(ngram_lm_model)
    ngram_lm_alpha = float(asked["global.ngram_lm_alpha"]) if asked.get("global.ngram_lm_alpha") is not None else read_fact(search_cfg, "ngram_lm_alpha", where=where, kind=float)
    if strategy == "default":
        strategy = "beam"
    return BeamConfig(
        strategy=strategy,
        beam_size=beam_size,
        score_norm=score_norm,
        softmax_temperature=softmax_temp,
        maes_num_steps=maes_num_steps,
        maes_prefix_alpha=maes_prefix_alpha,
        maes_expansion_gamma=maes_expansion_gamma,
        maes_expansion_beta=maes_expansion_beta,
        ngram_lm_model=ngram_lm_model,
        ngram_lm_alpha=ngram_lm_alpha,
    )


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    wide = np.asarray(x, dtype=np.float64)
    shifted = wide - np.max(wide)
    return shifted - np.log(np.sum(np.exp(shifted)))


def _topk_np(arr: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    k = min(k, len(arr))
    if k <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    idx = np.argsort(-arr, kind="stable")[:k]
    return arr[idx], idx


def _validate_scores_row(row: np.ndarray, search: Search) -> None:
    expected = search.blank + 1 + len(search.durations)
    if len(row) != expected:
        raise RuntimeError(
            f"ZERO FALLBACK: the joint network gives {len(row)} scores; the container declares "
            f"{search.blank + 1} tokens, the blank last, and {len(search.durations)} durations."
        )


def greedy_search_timed(
    frames: int,
    search: Search,
    start: Any,
    step: Callable[[int, Any], Tuple[Any, Any]],
    scores: Callable[[int, Any], Any],
) -> Tuple[List[int], List[int], List[int]]:
    """Greedy TDT search returning `(tokens, start_frames, durations)` (NeMo 2.2.0 `rnnt_greedy_decoding.py`)."""
    tokens: List[int] = []
    start_frames: List[int] = []
    durations: List[int] = []
    token, states, made = search.blank, start, None
    frame = 0
    while frame < frames:
        given = 0
        while given < search.most:
            if made is None:
                made = step(token, states)
            row = scores(frame, made[0])
            _validate_scores_row(row, search)
            best = int(row[:search.blank + 1].argmax())
            skip = search.durations[int(row[search.blank + 1:].argmax())]
            if best != search.blank:
                tokens.append(best)
                start_frames.append(frame)
                durations.append(skip)
                token, states, made = best, made[1], None
            given += 1
            frame += skip
            if skip:
                break
        if given == search.most:
            frame += 1
    return tokens, start_frames, durations


def greedy_search(frames: int, search: Search, start: Any, step: Callable[[int, Any], Tuple[Any, Any]],
                  scores: Callable[[int, Any], Any]) -> List[int]:
    """The tokens of `frames` encoder vectors via greedy TDT search."""
    tokens, _, _ = greedy_search_timed(frames, search, start, step, scores)
    return tokens


@dataclass
class _TDTHypothesis:
    score: float
    y_sequence: List[int]
    dec_state: Any
    start_frames: List[int] = field(default_factory=list)
    token_durations: List[int] = field(default_factory=list)
    dec_out: List[Any] = field(default_factory=list)
    last_frame: int = 0
    ngram_lm_state: Any = None


def _merge_duplicate_hypotheses(hypotheses: List[_TDTHypothesis]) -> List[_TDTHypothesis]:
    """Merge hypotheses sharing `(y_sequence, last_frame)` by logaddexp (NeMo `tdt_beam_decoding.py` L669-691)."""
    sorted_hyps = sorted(hypotheses, key=lambda h: h.score, reverse=True)
    kept: Dict[Tuple[Tuple[int, ...], int], _TDTHypothesis] = {}
    for hyp in sorted_hyps:
        key = (tuple(hyp.y_sequence), int(hyp.last_frame))
        if key in kept:
            kept[key].score = float(np.logaddexp(kept[key].score, hyp.score))
        else:
            kept[key] = hyp
    return list(kept.values())


def _sort_nbest(hyps: List[_TDTHypothesis], score_norm: bool) -> List[_TDTHypothesis]:
    if score_norm:
        return sorted(hyps, key=lambda h: h.score / max(1, len(h.y_sequence)), reverse=True)
    return sorted(hyps, key=lambda h: h.score, reverse=True)


def _duration_indices(durations: Sequence[int]) -> Tuple[Optional[int], int]:
    zero_idx = durations.index(0) if 0 in durations else None
    non_zero = [(d, i) for i, d in enumerate(durations) if d > 0]
    if not non_zero:
        raise ValueError(f"TDT durations must contain at least one positive value, got {durations!r}")
    min_non_zero_idx = min(non_zero, key=lambda pair: pair[0])[1]
    return zero_idx, min_non_zero_idx


def beam_search_tdt(
    frames: int,
    search: Search,
    start: Any,
    step: Callable[[int, Any], Tuple[Any, Any]],
    scores: Callable[[int, Any], Any],
    cfg: BeamConfig,
) -> Tuple[List[int], List[int], List[int]]:
    """Default TDT beam search matching NVIDIA/NeMo@7192a2c94 `BeamTDTInfer.default_beam_search` (L290-452)."""
    vocab_size = search.blank + 1
    beam = min(cfg.beam_size, vocab_size)
    beam_k = min(beam, vocab_size - 1)
    durations_beam_k = min(beam, len(search.durations))
    zero_dur_idx, min_nz_dur_idx = _duration_indices(search.durations)

    cache: Dict[Tuple[int, ...], Tuple[Any, Any]] = {}

    def score_hyp(hyp: _TDTHypothesis) -> Tuple[Any, Any]:
        key = tuple(hyp.y_sequence)
        if key not in cache:
            cache[key] = step(hyp.y_sequence[-1], hyp.dec_state)
        return cache[key]

    kept_hyps: List[_TDTHypothesis] = [
        _TDTHypothesis(score=0.0, y_sequence=[search.blank], dec_state=start, last_frame=0)
    ]

    for time_idx in range(frames):
        hyps = [h for h in kept_hyps if h.last_frame == time_idx]
        kept_hyps = [h for h in kept_hyps if h.last_frame > time_idx]
        while hyps:
            max_hyp = max(hyps, key=lambda h: h.score)
            hyps.remove(max_hyp)
            dec_out, next_state = score_hyp(max_hyp)
            raw = np.asarray(scores(time_idx, dec_out), dtype=np.float64)
            _validate_scores_row(raw, search)
            logits = raw / cfg.softmax_temperature
            logp = _log_softmax_np(logits[:search.blank + 1])
            dur_logp = _log_softmax_np(logits[search.blank + 1:])

            logp_topks, logp_topk_idxs = _topk_np(logp[:-1], beam_k)
            dur_topks, dur_topk_idxs = _topk_np(dur_logp, durations_beam_k)
            # Cartesian sum in exact NeMo order: dur_idx * beam_k + tok_pos
            combined = (dur_topks[:, None] + logp_topks[None, :]).reshape(-1)
            total_topks, total_topk_idxs = _topk_np(combined, beam_k)

            for total_lp, flat_idx in zip(total_topks, total_topk_idxs):
                flat_i = int(flat_idx)
                tok_idx = int(logp_topk_idxs[flat_i % beam_k])
                dur_idx = int(dur_topk_idxs[flat_i // beam_k])
                dur = search.durations[dur_idx]
                new_hyp = _TDTHypothesis(
                    score=float(max_hyp.score + total_lp),
                    y_sequence=max_hyp.y_sequence + [tok_idx],
                    dec_state=next_state,
                    start_frames=max_hyp.start_frames + [time_idx],
                    token_durations=max_hyp.token_durations + [dur],
                    last_frame=max_hyp.last_frame + dur,
                )
                if dur == 0:
                    hyps.append(new_hyp)
                else:
                    kept_hyps.append(new_hyp)

            for dur_idx_raw in dur_topk_idxs:
                dur_idx = int(dur_idx_raw)
                if dur_idx == zero_dur_idx:
                    if len(dur_topk_idxs) == 1:
                        dur_idx = min_nz_dur_idx
                    else:
                        continue
                dur = search.durations[dur_idx]
                new_hyp = _TDTHypothesis(
                    score=float(max_hyp.score + logp[search.blank] + dur_logp[dur_idx]),
                    y_sequence=max_hyp.y_sequence[:],
                    dec_state=max_hyp.dec_state,
                    start_frames=max_hyp.start_frames[:],
                    token_durations=max_hyp.token_durations[:],
                    last_frame=max_hyp.last_frame + dur,
                )
                kept_hyps.append(new_hyp)

            kept_hyps = _merge_duplicate_hypotheses(kept_hyps)
            if hyps:
                hyps_max = max(h.score for h in hyps)
                kept_most_prob = sorted([h for h in kept_hyps if h.score > hyps_max], key=lambda h: h.score)
                if len(kept_most_prob) >= beam:
                    kept_hyps = kept_most_prob
                    break
            else:
                kept_hyps = sorted(kept_hyps, key=lambda h: h.score, reverse=True)[:beam]

    best = _sort_nbest(kept_hyps, cfg.score_norm)[0]
    return best.y_sequence[1:], best.start_frames, best.token_durations


def _is_prefix(longer: Sequence[int], shorter: Sequence[int]) -> bool:
    return len(shorter) < len(longer) and list(longer[:len(shorter)]) == list(shorter)


def maes_search_tdt(
    frames: int,
    search: Search,
    start: Any,
    step: Callable[[int, Any], Tuple[Any, Any]],
    scores: Callable[[int, Any], Any],
    cfg: BeamConfig,
) -> Tuple[List[int], List[int], List[int]]:
    """Modified Adaptive Expansion Search for TDT matching NVIDIA/NeMo@7192a2c94 `BeamTDTInfer.modified_adaptive_expansion_search` (L453-668)."""
    vocab_size = search.blank + 1
    beam = min(cfg.beam_size, vocab_size)
    max_candidates = min(beam + cfg.maes_expansion_beta, vocab_size)
    zero_dur_idx, min_nz_dur_idx = _duration_indices(search.durations)

    cache: Dict[Tuple[int, ...], Tuple[Any, Any]] = {}

    def score_hyp(hyp: _TDTHypothesis) -> Tuple[Any, Any]:
        key = tuple(hyp.y_sequence)
        if key not in cache:
            cache[key] = step(hyp.y_sequence[-1], hyp.dec_state)
        return cache[key]

    ngram_lm = None
    kenlm_mod = None
    token_offset = DEFAULT_TOKEN_OFFSET
    if cfg.ngram_lm_model:
        try:
            import kenlm as kenlm_mod
        except ImportError as exc:
            raise RuntimeError(
                "ZERO FALLBACK: --ngram-lm-model requires the `kenlm` package (LGPL-2.1), which is not installed."
            ) from exc
        ngram_lm = kenlm_mod.Model(cfg.ngram_lm_model)

    def _compute_ngram_score(current_state: Any, label: int) -> Tuple[float, Any]:
        sym = chr(label + token_offset) if token_offset else str(label)
        next_state = kenlm_mod.State()
        lm_score = float(ngram_lm.BaseScore(current_state, sym, next_state)) * (1.0 / np.log10(np.e))
        return lm_score, next_state

    init_out, init_state = step(search.blank, start)
    cache[(search.blank,)] = (init_out, init_state)
    init_lm_state = None
    if ngram_lm is not None:
        init_lm_state = kenlm_mod.State()
        ngram_lm.BeginSentenceWrite(init_lm_state)
    kept_hyps: List[_TDTHypothesis] = [
        _TDTHypothesis(
            score=0.0,
            y_sequence=[search.blank],
            dec_state=init_state,
            dec_out=[init_out],
            last_frame=0,
            ngram_lm_state=init_lm_state,
        )
    ]

    for time_idx in range(frames):
        hyps = [h for h in kept_hyps if h.last_frame == time_idx]
        kept_hyps = [h for h in kept_hyps if h.last_frame > time_idx]
        if not hyps:
            continue

        # Prefix search (NeMo L705-764)
        if zero_dur_idx is not None:
            hyps = sorted(hyps, key=lambda h: len(h.y_sequence), reverse=True)
            for curr_idx, curr_hyp in enumerate(hyps[:-1]):
                for pref_hyp in hyps[curr_idx + 1:]:
                    curr_len = len(curr_hyp.y_sequence)
                    pref_len = len(pref_hyp.y_sequence)
                    if _is_prefix(curr_hyp.y_sequence, pref_hyp.y_sequence) and (curr_len - pref_len) <= cfg.maes_prefix_alpha:
                        raw = np.asarray(scores(time_idx, pref_hyp.dec_out[-1]), dtype=np.float64) / cfg.softmax_temperature
                        logp = _log_softmax_np(raw[:search.blank + 1])
                        dur_logp = _log_softmax_np(raw[search.blank + 1:])
                        curr_score = pref_hyp.score + float(logp[curr_hyp.y_sequence[pref_len]] + dur_logp[zero_dur_idx])
                        next_lm_state = pref_hyp.ngram_lm_state
                        if ngram_lm is not None:
                            lm_s, next_lm_state = _compute_ngram_score(next_lm_state, int(curr_hyp.y_sequence[pref_len]))
                            curr_score += cfg.ngram_lm_alpha * lm_s
                        for k in range(pref_len, curr_len - 1):
                            raw_k = np.asarray(scores(time_idx, curr_hyp.dec_out[k]), dtype=np.float64) / cfg.softmax_temperature
                            logp_k = _log_softmax_np(raw_k[:search.blank + 1])
                            dur_logp_k = _log_softmax_np(raw_k[search.blank + 1:])
                            curr_score += float(logp_k[curr_hyp.y_sequence[k + 1]] + dur_logp_k[zero_dur_idx])
                            if ngram_lm is not None:
                                lm_s, next_lm_state = _compute_ngram_score(next_lm_state, int(curr_hyp.y_sequence[k + 1]))
                                curr_score += cfg.ngram_lm_alpha * lm_s
                        curr_hyp.score = float(np.logaddexp(curr_hyp.score, curr_score))

        list_b: List[_TDTHypothesis] = []
        list_nb: List[_TDTHypothesis] = []

        for step_n in range(cfg.maes_num_steps):
            list_exp: List[_TDTHypothesis] = []
            list_nb_exp: List[_TDTHypothesis] = []

            for hyp in hyps:
                raw = np.asarray(scores(time_idx, hyp.dec_out[-1]), dtype=np.float64)
                _validate_scores_row(raw, search)
                logits = raw / cfg.softmax_temperature
                logp = _log_softmax_np(logits[:search.blank + 1])
                dur_logp = _log_softmax_np(logits[search.blank + 1:])

                logp_topks, idx_topks = _topk_np(logp, max_candidates)
                total_logp = (dur_logp[:, None] + logp_topks[None, :]).reshape(-1)
                total_topks, total_topk_idxs = _topk_np(total_logp, max_candidates)
                best_exp_score = float(total_topks[0])
                kept_mask = total_topks >= (best_exp_score - cfg.maes_expansion_gamma)

                for flat_idx in total_topk_idxs[kept_mask]:
                    flat_i = int(flat_idx)
                    tok = int(idx_topks[flat_i % max_candidates])
                    dur = search.durations[flat_i // max_candidates]
                    lp = float(total_logp[flat_i])
                    if tok == search.blank and dur == 0:
                        dur = search.durations[min_nz_dur_idx]
                    new_hyp = _TDTHypothesis(
                        score=hyp.score + lp,
                        y_sequence=hyp.y_sequence[:],
                        dec_out=hyp.dec_out[:],
                        dec_state=hyp.dec_state,
                        start_frames=hyp.start_frames[:],
                        token_durations=hyp.token_durations[:],
                        last_frame=hyp.last_frame + dur,
                        ngram_lm_state=hyp.ngram_lm_state,
                    )
                    if tok == search.blank:
                        list_b.append(new_hyp)
                    else:
                        new_hyp.y_sequence.append(tok)
                        new_hyp.start_frames.append(time_idx)
                        new_hyp.token_durations.append(dur)
                        if ngram_lm is not None:
                            lm_s, new_hyp.ngram_lm_state = _compute_ngram_score(hyp.ngram_lm_state, int(tok))
                            new_hyp.score += cfg.ngram_lm_alpha * lm_s
                        dec_out_new, dec_state_new = score_hyp(new_hyp)
                        new_hyp.dec_out.append(dec_out_new)
                        new_hyp.dec_state = dec_state_new
                        if dur == 0:
                            list_exp.append(new_hyp)
                        else:
                            list_nb_exp.append(new_hyp)

            list_nb.extend(list_nb_exp)
            if not list_exp:
                kept_hyps = _merge_duplicate_hypotheses(kept_hyps + list_b + list_nb)
                kept_hyps = sorted(kept_hyps, key=lambda h: h.score, reverse=True)[:beam]
                break
            if step_n < cfg.maes_num_steps - 1:
                hyps = _merge_duplicate_hypotheses(list_exp)
            else:
                for hyp in list_exp:
                    raw = np.asarray(scores(time_idx, hyp.dec_out[-1]), dtype=np.float64) / cfg.softmax_temperature
                    logp = _log_softmax_np(raw[:search.blank + 1])
                    dur_logp = _log_softmax_np(raw[search.blank + 1:])
                    dur_idx = int(np.argmax(dur_logp))
                    if dur_idx == zero_dur_idx:
                        dur_idx = min_nz_dur_idx
                    hyp.score += float(logp[search.blank] + dur_logp[dur_idx])
                    hyp.last_frame += search.durations[dur_idx]
                kept_hyps = _merge_duplicate_hypotheses(kept_hyps + list_b + list_exp + list_nb)
                kept_hyps = sorted(kept_hyps, key=lambda h: h.score, reverse=True)[:beam]

    best = _sort_nbest(kept_hyps, cfg.score_norm)[0]
    return best.y_sequence[1:], best.start_frames, best.token_durations


def _transducer_seconds_per_frame(ctx: Any) -> Optional[float]:
    """Compute encoder frame duration in seconds from container facts (`generation.word_timestamps.subsampling_factor`
    and `preprocessing.window_stride`). Returns None if `generation.word_timestamps` is absent."""
    defaults = ctx.pkg.defaults or {}
    gen = defaults.get("generation")
    wt = gen.get("word_timestamps") if isinstance(gen, Mapping) else defaults.get("word_timestamps")
    if not isinstance(wt, Mapping):
        return None
    subsampling = read_fact(wt, "subsampling_factor", where="runtime/defaults.json generation.word_timestamps", kind=int)
    from neurobrix.core.flow.audio_utils import model_config_path
    from neurobrix.core.module.audio import mel_dsp
    front = mel_dsp.audio_front_end(model_config_path(ctx.nbx_path_str))
    stride = front.get("window_stride")
    if stride is None:
        hop = front.get("hop_length")
        sr = front.get("sample_rate")
        if hop is None or sr is None:
            raise ContractRefusal("ZERO FALLBACK: transducer audio front end declares neither window_stride nor hop_length/sample_rate.")
        stride = float(hop) / float(sr)
    return float(subsampling) * float(stride)


class TransducerSteps:
    """The flow both branches run: sound -> encoder -> TDT search (greedy/beam/maes) -> text + timestamps. A branch gives
    the sound's front end (`_read_sound`), its tensors on the card and in the dtype of the component that reads them
    (`_tokens`, `_zeros`, `_fed`), the scores read back as one numpy row (`_scores`), what gives the memory back
    (`_release`) and the text's back end (`_write_text`)."""

    def execute(self) -> Dict[str, Any]:
        resolved = self.ctx.variable_resolver.resolved
        flow = self.ctx.pkg.topology["flow"]
        parts, search = transducer_of(flow), search_of(self.ctx.pkg.defaults)
        beam_cfg = beam_config_of(self.ctx.pkg.defaults, resolved)
        self._read_sound(flow["audio"], [parts.encoder])

        encoder = parts.encoder["component"]
        began = time.perf_counter()
        self._ensure_weights_loaded(encoder)
        self._execute_component(encoder, "forward", None)
        vectors = self._get_component_output(encoder)
        if vectors is None:
            raise RuntimeError(f"ZERO FALLBACK: {encoder!r} gave no vectors for the sound.")
        frames = valid_audio_length(parts.encoder, resolved, int(vectors.shape[2]))
        _log.debug("   [%s] %d frames in %.0fms", encoder, frames, (time.perf_counter() - began) * 1000)

        began = time.perf_counter()
        for name in (parts.decoder, parts.joint):
            self._ensure_weights_loaded(name)

        step_fn = lambda token, states: self._step(parts, token, states)
        score_fn = lambda frame, row: self._scored(parts, vectors, frame, row)
        if beam_cfg.strategy == "greedy":
            tokens, start_frames, durations = greedy_search_timed(frames, search, self._start(parts), step_fn, score_fn)
        elif beam_cfg.strategy == "beam":
            tokens, start_frames, durations = beam_search_tdt(frames, search, self._start(parts), step_fn, score_fn, beam_cfg)
        else:
            tokens, start_frames, durations = maes_search_tdt(frames, search, self._start(parts), step_fn, score_fn, beam_cfg)

        _log.debug("   [%s] %d tokens (%s) in %.0fms", parts.decoder, len(tokens), beam_cfg.strategy, (time.perf_counter() - began) * 1000)
        if not self.ctx.persistent_mode:
            for name in (encoder, parts.decoder, parts.joint):
                self._unload_component_weights(name)
            self._release()
        resolved["global.generated_token_ids"] = tokens
        self._write_text()
        self._attach_timestamps(tokens, start_frames, durations, frames)
        return self.ctx.variable_resolver.resolve_all()

    def _attach_timestamps(self, tokens: List[int], start_frames: List[int], durations: List[int], frames: int) -> None:
        resolved = self.ctx.variable_resolver.resolved
        want_words = bool(resolved.get("global.word_timestamps", False))
        sec_per_frame = _transducer_seconds_per_frame(self.ctx)
        if sec_per_frame is None:
            if want_words:
                raise ContractRefusal(
                    "ZERO FALLBACK (red line 23): runtime/defaults.json declares no `generation.word_timestamps` "
                    "(needed for transducer timestamps: subsampling_factor)."
                )
            return
        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is None:
            return
        from neurobrix.core.module.audio.stt_timing import build_transducer_timestamps

        def ids_to_tokens(ids: List[int]) -> List[str]:
            fn = getattr(tokenizer, "convert_ids_to_tokens", None) or getattr(tokenizer, "id_to_token", None)
            if callable(fn):
                if getattr(tokenizer, "convert_ids_to_tokens", None) is not None:
                    return list(tokenizer.convert_ids_to_tokens(ids))
                return [str(tokenizer.id_to_token(i)) for i in ids]
            return [tokenizer.decode([i], skip_special_tokens=False) for i in ids]

        def ids_to_str(ids: List[int]) -> str:
            return tokenizer.decode(ids, skip_special_tokens=True)

        import unicodedata
        defaults = self.ctx.pkg.defaults or {}
        gen = defaults.get("generation") if isinstance(defaults.get("generation"), Mapping) else {}
        wt_cfg = gen.get("word_timestamps") if isinstance(gen.get("word_timestamps"), Mapping) else defaults.get("word_timestamps")
        where_wt = "runtime/defaults.json generation.word_timestamps"
        seg_seps = read_fact(wt_cfg, "segment_separators", where=where_wt, kind=list)
        default_gap = read_fact(wt_cfg, "segment_gap_threshold", where=where_wt, kind=int, nullable=True)
        gap_raw = resolved.get("global.segment_gap_threshold")
        gap_thresh = int(gap_raw) if gap_raw is not None else default_gap
        # Detect punctuation tokens in vocabulary via Unicode category P (Amendment 50, RL23)
        supported_punct = {
            tok_str for tid in set(tokens)
            for tok_str in (ids_to_str([tid]),)
            if tok_str and all(unicodedata.category(ch).startswith("P") for ch in tok_str)
        }
        segments, words = build_transducer_timestamps(
            tokens,
            start_frames,
            durations,
            decode_ids_to_tokens=ids_to_tokens,
            decode_tokens_to_str=ids_to_str,
            seconds_per_frame=sec_per_frame,
            supported_punctuation=supported_punct,
            segment_delimiter_tokens=tuple(str(x) for x in seg_seps),
            segment_gap_threshold=gap_thresh,
        )
        resolved["global.segments"] = segments
        resolved["global.words"] = words
        resolved["global.duration"] = round(frames * sec_per_frame, 4)

    def _start(self, parts: Transducer) -> Dict[str, Any]:
        """The decoder's first states: zeros of the shape its graph gives each input, for one sound."""
        dag = self.ctx.executors[parts.decoder].dag
        return {name: self._zeros(parts.decoder, one_sound(dag, name)) for name in parts.states}

    def _step(self, parts: Transducer, token: int, states: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """One run of the decoder's graph: its row, and what each state is at the next step."""
        made = ranked_outputs(self.ctx.executors[parts.decoder], {
            parts.token_input: self._tokens(parts.decoder, token), **states})
        beyond = {name: rank for name, rank in parts.states.items() if not 0 < rank < len(made)}
        if beyond:
            raise RuntimeError(f"ZERO FALLBACK: {parts.decoder!r} gives {len(made)} outputs, the container feeds its "
                               f"states from {beyond}.")
        return made[0], {name: made[rank] for name, rank in parts.states.items()}

    def _scored(self, parts: Transducer, vectors: Any, frame: int, row: Any) -> Any:
        """The joint network's scores of one frame beside one row."""
        made = ranked_outputs(self.ctx.executors[parts.joint], {
            parts.frame_input: self._fed(parts.joint, vectors[:, :, frame:frame + 1]),
            parts.row_input: self._fed(parts.joint, row)})
        return self._scores(made[0])


def one_sound(dag: Mapping[str, Any], name: str) -> Tuple[int, ...]:
    """The shape of the graph input `name` for one sound and one step: every axis the graph leaves open is one."""
    spec = dag["tensors"].get(f"input::{name}")
    if spec is None:
        raise RuntimeError(f"ZERO FALLBACK: the decoder's graph takes no input {name!r}, the container feeds it one "
                           f"(it takes {list(dag['input_tensor_ids'])}).")
    return tuple(1 if dim is None else dim for dim in declared_dims(spec))


def ranked_outputs(executor: Any, inputs: Mapping[str, Any]) -> Sequence[Any]:
    """The outputs of one run, in the order the graph gives them."""
    from neurobrix.core.runtime.graph_executor import output_key
    dag = executor.dag
    made = executor.run(dict(inputs))
    return [made[output_key(dag["tensors"][tid], tid)] for tid in dag["output_tensor_ids"]]
