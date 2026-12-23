"""A transducer's answer to a sound (flow type `rnnt`): the facts its container states, greedy search, TDT beam search
(`beam`/`default`, `maes` with optional KenLM shallow fusion) and NeMo 2.2.0 token/word/segment timestamps. Pure Python
+ numpy, shared by both branches; each branch runs the graphs on its own tensors (`pytorch/core/flow/rnnt.py`,
`triton/flow/rnnt.py`)."""
from __future__ import annotations

import logging
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.shared_steps import valid_audio_length
from neurobrix.core.module.audio.stt_timing import log_softmax
from neurobrix.core.runtime.input_extents import declared_dims
from neurobrix.core.runtime.transducer_facts import Transducer, transducer_of

_log = logging.getLogger(__name__)
_UNSUPPORTED_TDT_STRATEGIES = ("tsd", "alsd", "nsc")
DEFAULT_TOKEN_OFFSET = 100


class Search(NamedTuple):
    """The transducer search's facts (runtime/defaults.json, contract 2.7.5)."""
    blank: int
    durations: Tuple[int, ...]
    most: int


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
                              f"'num_tdt_durations' = {count} numbers of frames.")
    if most < 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'max_symbols_per_step' = {most} gives no token.")
    return Search(read_fact(defaults, "blank_id", where=where, kind=int), tuple(durations), most)


def beam_config_of(defaults: Mapping[str, Any], asked: Mapping[str, Any]) -> BeamConfig:
    """Resolve TDT decoding strategy and beam/MAES options from request overrides and `generation.search`."""
    where = "runtime/defaults.json generation.search"
    gen = defaults.get("generation") if isinstance(defaults.get("generation"), Mapping) else None
    scfg = gen.get("search") if isinstance(gen, Mapping) and isinstance(gen.get("search"), Mapping) else None
    raw_strategy, beam_raw = asked.get("global.decoding_strategy"), asked.get("global.beam_size")
    norm_raw = str(raw_strategy).strip().lower() if raw_strategy is not None else None
    wants_non_greedy = (norm_raw is not None and norm_raw not in ("greedy", "greedy_batch")) or (beam_raw is not None and int(beam_raw) > 1)
    if scfg is None:
        if norm_raw in _UNSUPPORTED_TDT_STRATEGIES:
            raise NotImplementedError(f"TDT decoding strategy {raw_strategy!r} is not implemented by the creator.")
        if wants_non_greedy:
            raise ContractRefusal("ZERO FALLBACK (red line 23): runtime/defaults.json declares no `generation.search` block.")
        if asked.get("global.ngram_lm_model") is not None:
            raise ValueError("ngram_lm_model is only supported with decoding_strategy='maes', got 'greedy'.")
        return BeamConfig(strategy="greedy", beam_size=1)
    def_strat, def_beam = read_fact(scfg, "strategy", where=where, kind=str), read_fact(scfg, "beam_size", where=where, kind=int)
    beam_size = int(beam_raw) if beam_raw is not None else def_beam
    strategy = ("beam" if (beam_raw is not None and beam_size > 1 and def_strat in ("greedy", "greedy_batch")) else def_strat) if norm_raw is None else norm_raw
    if strategy in _UNSUPPORTED_TDT_STRATEGIES:
        raise NotImplementedError(f"TDT decoding strategy {strategy!r} is not implemented by the creator.")
    if strategy not in ("greedy", "greedy_batch", "beam", "default", "maes"):
        raise ValueError(f"Unsupported TDT decoding_strategy {strategy!r}.")
    norm_strategy = "greedy" if strategy == "greedy_batch" else ("beam" if strategy == "default" else strategy)
    if beam_size < 1:
        raise ValueError(f"beam_size cannot be less than 1, got {beam_size}")
    temp = float(asked["global.softmax_temperature"]) if asked.get("global.softmax_temperature") is not None else read_fact(scfg, "softmax_temperature", where=where, kind=float)
    if temp <= 0:
        raise ValueError(f"softmax_temperature must be > 0, got {temp}")
    maes_steps = int(asked["global.maes_num_steps"]) if asked.get("global.maes_num_steps") is not None else read_fact(scfg, "maes_num_steps", where=where, kind=int)
    if maes_steps < 1:
        raise ValueError(f"maes_num_steps must be >= 1, got {maes_steps}")
    beta_val = asked["global.maes_expansion_beta"] if asked.get("global.maes_expansion_beta") is not None else read_fact(scfg, "maes_expansion_beta", where=where, kind=float)
    lm_model = str(asked["global.ngram_lm_model"]) if asked.get("global.ngram_lm_model") is not None else None
    if lm_model is not None and norm_strategy != "maes":
        raise ValueError(f"ngram_lm_model is only supported with decoding_strategy='maes', got {norm_strategy!r}.")
    return BeamConfig(
        strategy=norm_strategy, beam_size=beam_size,
        score_norm=bool(asked["global.score_norm"]) if asked.get("global.score_norm") is not None else read_fact(scfg, "score_norm", where=where, kind=bool),
        softmax_temperature=temp,
        maes_num_steps=maes_steps,
        maes_prefix_alpha=int(asked["global.maes_prefix_alpha"]) if asked.get("global.maes_prefix_alpha") is not None else read_fact(scfg, "maes_prefix_alpha", where=where, kind=int),
        maes_expansion_gamma=float(asked["global.maes_expansion_gamma"]) if asked.get("global.maes_expansion_gamma") is not None else read_fact(scfg, "maes_expansion_gamma", where=where, kind=float),
        maes_expansion_beta=int(round(float(beta_val))),
        ngram_lm_model=lm_model,
        ngram_lm_alpha=float(asked["global.ngram_lm_alpha"]) if asked.get("global.ngram_lm_alpha") is not None else read_fact(scfg, "ngram_lm_alpha", where=where, kind=float),
    )


def _topk_np(arr: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    k = min(k, len(arr))
    if k <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    idx = np.argsort(-arr, kind="stable")[:k]
    return arr[idx], idx


def _validate_scores_row(row: np.ndarray, search: Search) -> None:
    expected = search.blank + 1 + len(search.durations)
    if len(row) != expected:
        raise RuntimeError(f"ZERO FALLBACK: the joint network gives {len(row)} scores; the container declares {search.blank + 1} tokens, the blank last, and {len(search.durations)} durations.")


def greedy_search_timed(
    frames: int, search: Search, start: Any,
    step: Callable[[int, Any], Tuple[Any, Any]], scores: Callable[[int, Any], Any],
) -> Tuple[List[int], List[int], List[int]]:
    """Greedy TDT search returning `(tokens, start_frames, durations)` (NeMo 2.2.0 `rnnt_greedy_decoding.py`)."""
    tokens, start_frames, durations = [], [], []
    token, states, made, frame = search.blank, start, None, 0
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


def greedy_search(
    frames: int, search: Search, start: Any,
    step: Callable[[int, Any], Tuple[Any, Any]], scores: Callable[[int, Any], Any],
    *, return_timings: bool = False,
) -> Any:
    """Greedy TDT search; returns `tokens` or `(tokens, start_frames, durations)` when `return_timings=True`."""
    res = greedy_search_timed(frames, search, start, step, scores)
    return res if return_timings else res[0]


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


def _score_hyp(hyp: _TDTHypothesis, step: Callable[[int, Any], Tuple[Any, Any]], cache: Dict[Tuple[int, ...], Tuple[Any, Any]]) -> Tuple[Any, Any]:
    key = tuple(hyp.y_sequence)
    if key not in cache:
        cache[key] = step(hyp.y_sequence[-1], hyp.dec_state)
    return cache[key]


def _merge_duplicate_hypotheses(hypotheses: List[_TDTHypothesis]) -> List[_TDTHypothesis]:
    """Merge hypotheses sharing `(y_sequence, last_frame)` by logaddexp (NeMo `tdt_beam_decoding.py` L669-691)."""
    kept: Dict[Tuple[Tuple[int, ...], int], _TDTHypothesis] = {}
    for hyp in sorted(hypotheses, key=lambda h: h.score, reverse=True):
        key = (tuple(hyp.y_sequence), int(hyp.last_frame))
        if key in kept:
            kept[key].score = float(np.logaddexp(kept[key].score, hyp.score))
        else:
            kept[key] = hyp
    return list(kept.values())


def _sort_nbest(hyps: List[_TDTHypothesis], score_norm: bool) -> List[_TDTHypothesis]:
    key_fn = (lambda h: h.score / max(1, len(h.y_sequence))) if score_norm else (lambda h: h.score)
    return sorted(hyps, key=key_fn, reverse=True)


def _duration_indices(durations: Sequence[int]) -> Tuple[Optional[int], int]:
    zero_idx = durations.index(0) if 0 in durations else None
    non_zero = [(d, i) for i, d in enumerate(durations) if d > 0]
    if not non_zero:
        raise ValueError(f"TDT durations must contain at least one positive value, got {durations!r}")
    return zero_idx, min(non_zero, key=lambda pair: pair[0])[1]


def _expand_beam_hyp(
    max_hyp: _TDTHypothesis, time_idx: int, search: Search, cfg: BeamConfig,
    step: Callable, scores: Callable, cache: Dict, beam_k: int, dur_beam_k: int,
    zero_dur_idx: Optional[int], min_nz_idx: int,
) -> Tuple[List[_TDTHypothesis], List[_TDTHypothesis]]:
    dec_out, next_state = _score_hyp(max_hyp, step, cache)
    raw = np.asarray(scores(time_idx, dec_out), dtype=np.float64)
    _validate_scores_row(raw, search)
    logits = raw / cfg.softmax_temperature
    logp, dur_logp = log_softmax(logits[:search.blank + 1]), log_softmax(logits[search.blank + 1:])
    lp_top, lp_idx = _topk_np(logp[:-1], beam_k)
    d_top, d_idx = _topk_np(dur_logp, dur_beam_k)
    tot_top, tot_idx = _topk_np((d_top[:, None] + lp_top[None, :]).reshape(-1), beam_k)
    cur_add, fut_add = [], []
    for total_lp, flat_i in zip(tot_top, tot_idx):
        fi = int(flat_i)
        tok, dur = int(lp_idx[fi % beam_k]), search.durations[int(d_idx[fi // beam_k])]
        nh = _TDTHypothesis(
            score=float(max_hyp.score + total_lp), y_sequence=max_hyp.y_sequence + [tok],
            dec_state=next_state, start_frames=max_hyp.start_frames + [time_idx],
            token_durations=max_hyp.token_durations + [dur], last_frame=max_hyp.last_frame + dur,
        )
        (cur_add if dur == 0 else fut_add).append(nh)
    for di_raw in d_idx:
        di = int(di_raw)
        if di == zero_dur_idx:
            if len(d_idx) == 1:
                di = min_nz_idx
            else:
                continue
        dur = search.durations[di]
        fut_add.append(_TDTHypothesis(
            score=float(max_hyp.score + logp[search.blank] + dur_logp[di]),
            y_sequence=max_hyp.y_sequence[:], dec_state=max_hyp.dec_state,
            start_frames=max_hyp.start_frames[:], token_durations=max_hyp.token_durations[:],
            last_frame=max_hyp.last_frame + dur,
        ))
    return cur_add, fut_add


def beam_search_tdt(
    frames: int, search: Search, start: Any,
    step: Callable[[int, Any], Tuple[Any, Any]], scores: Callable[[int, Any], Any], cfg: BeamConfig,
) -> Tuple[List[int], List[int], List[int]]:
    """Default TDT beam search matching NVIDIA/NeMo@7192a2c94 `BeamTDTInfer.default_beam_search`."""
    vocab_size = search.blank + 1
    beam = min(cfg.beam_size, vocab_size)
    beam_k, dur_beam_k = min(beam, vocab_size - 1), min(beam, len(search.durations))
    zero_dur_idx, min_nz_idx = _duration_indices(search.durations)
    cache: Dict[Tuple[int, ...], Tuple[Any, Any]] = {}
    kept_hyps = [_TDTHypothesis(score=0.0, y_sequence=[search.blank], dec_state=start, last_frame=0)]

    for time_idx in range(frames):
        hyps = [h for h in kept_hyps if h.last_frame == time_idx]
        kept_hyps = [h for h in kept_hyps if h.last_frame > time_idx]
        while hyps:
            max_hyp = max(hyps, key=lambda h: h.score)
            hyps.remove(max_hyp)
            cur_add, fut_add = _expand_beam_hyp(
                max_hyp, time_idx, search, cfg, step, scores, cache, beam_k, dur_beam_k, zero_dur_idx, min_nz_idx
            )
            hyps.extend(cur_add)
            kept_hyps = _merge_duplicate_hypotheses(kept_hyps + fut_add)
            if hyps:
                h_max = max(h.score for h in hyps)
                better = sorted([h for h in kept_hyps if h.score > h_max], key=lambda h: h.score)
                if len(better) >= beam:
                    kept_hyps = better
                    break
            else:
                kept_hyps = sorted(kept_hyps, key=lambda h: h.score, reverse=True)[:beam]
    best = _sort_nbest(kept_hyps, cfg.score_norm)[0]
    return best.y_sequence[1:], best.start_frames, best.token_durations


def _load_kenlm(cfg: BeamConfig) -> Tuple[Any, Any]:
    if not cfg.ngram_lm_model:
        return None, None
    try:
        import kenlm as kenlm_mod
    except ImportError as exc:
        raise RuntimeError("ZERO FALLBACK: --ngram-lm-model requires the `kenlm` package (LGPL-2.1), which is not installed.") from exc
    return kenlm_mod, kenlm_mod.Model(cfg.ngram_lm_model)


def _kenlm_score(kenlm_mod: Any, ngram_lm: Any, state: Any, label: int) -> Tuple[float, Any]:
    sym = chr(label + DEFAULT_TOKEN_OFFSET)
    next_state = kenlm_mod.State()
    return float(ngram_lm.BaseScore(state, sym, next_state)) * (1.0 / np.log10(np.e)), next_state


def _maes_prefix_search(
    hyps: List[_TDTHypothesis], time_idx: int, search: Search, cfg: BeamConfig,
    scores: Callable, zero_dur_idx: int, kenlm_mod: Any, ngram_lm: Any,
) -> List[_TDTHypothesis]:
    hyps = sorted(hyps, key=lambda h: len(h.y_sequence), reverse=True)
    for ci, curr in enumerate(hyps[:-1]):
        for pref in hyps[ci + 1:]:
            cl, pl = len(curr.y_sequence), len(pref.y_sequence)
            if pl >= cl or curr.y_sequence[:pl] != pref.y_sequence or (cl - pl) > cfg.maes_prefix_alpha:
                continue
            raw = np.asarray(scores(time_idx, pref.dec_out[-1]), dtype=np.float64) / cfg.softmax_temperature
            cs = pref.score + float(log_softmax(raw[:search.blank + 1])[curr.y_sequence[pl]] + log_softmax(raw[search.blank + 1:])[zero_dur_idx])
            lm_st = pref.ngram_lm_state
            if ngram_lm is not None:
                ls, lm_st = _kenlm_score(kenlm_mod, ngram_lm, lm_st, int(curr.y_sequence[pl]))
                cs += cfg.ngram_lm_alpha * ls
            for k in range(pl, cl - 1):
                rk = np.asarray(scores(time_idx, curr.dec_out[k]), dtype=np.float64) / cfg.softmax_temperature
                cs += float(log_softmax(rk[:search.blank + 1])[curr.y_sequence[k + 1]] + log_softmax(rk[search.blank + 1:])[zero_dur_idx])
                if ngram_lm is not None:
                    ls, lm_st = _kenlm_score(kenlm_mod, ngram_lm, lm_st, int(curr.y_sequence[k + 1]))
                    cs += cfg.ngram_lm_alpha * ls
            curr.score = float(np.logaddexp(curr.score, cs))
    return hyps


def _maes_expand_hyps(
    hyps: List[_TDTHypothesis], time_idx: int, search: Search, cfg: BeamConfig,
    step: Callable, scores: Callable, cache: Dict, max_cand: int,
    min_nz_idx: int, kenlm_mod: Any, ngram_lm: Any,
) -> Tuple[List[_TDTHypothesis], List[_TDTHypothesis], List[_TDTHypothesis]]:
    list_b, list_exp, list_nb = [], [], []
    for hyp in hyps:
        raw = np.asarray(scores(time_idx, hyp.dec_out[-1]), dtype=np.float64)
        _validate_scores_row(raw, search)
        logits = raw / cfg.softmax_temperature
        logp, dur_logp = log_softmax(logits[:search.blank + 1]), log_softmax(logits[search.blank + 1:])
        lp_top, idx_top = _topk_np(logp, max_cand)
        tot = (dur_logp[:, None] + lp_top[None, :]).reshape(-1)
        tot_top, tot_idx = _topk_np(tot, max_cand)
        kept_idx = tot_idx[tot_top >= (float(tot_top[0]) - cfg.maes_expansion_gamma)]
        for fi_raw in kept_idx:
            fi = int(fi_raw)
            tok, dur = int(idx_top[fi % max_cand]), search.durations[fi // max_cand]
            if tok == search.blank and dur == 0:
                dur = search.durations[min_nz_idx]
            nh = _TDTHypothesis(
                score=hyp.score + float(tot[fi]), y_sequence=hyp.y_sequence[:], dec_out=hyp.dec_out[:],
                dec_state=hyp.dec_state, start_frames=hyp.start_frames[:], token_durations=hyp.token_durations[:],
                last_frame=hyp.last_frame + dur, ngram_lm_state=hyp.ngram_lm_state,
            )
            if tok == search.blank:
                list_b.append(nh)
                continue
            nh.y_sequence.append(tok)
            nh.start_frames.append(time_idx)
            nh.token_durations.append(dur)
            if ngram_lm is not None:
                ls, nh.ngram_lm_state = _kenlm_score(kenlm_mod, ngram_lm, hyp.ngram_lm_state, tok)
                nh.score += cfg.ngram_lm_alpha * ls
            d_out, d_st = _score_hyp(nh, step, cache)
            nh.dec_out.append(d_out)
            nh.dec_state = d_st
            (list_exp if dur == 0 else list_nb).append(nh)
    return list_b, list_exp, list_nb


def maes_search_tdt(
    frames: int, search: Search, start: Any,
    step: Callable[[int, Any], Tuple[Any, Any]], scores: Callable[[int, Any], Any], cfg: BeamConfig,
) -> Tuple[List[int], List[int], List[int]]:
    """Modified Adaptive Expansion Search for TDT matching NVIDIA/NeMo@7192a2c94 `BeamTDTInfer`."""
    vocab_size = search.blank + 1
    beam = min(cfg.beam_size, vocab_size)
    max_cand = min(beam + cfg.maes_expansion_beta, vocab_size)
    zero_dur_idx, min_nz_idx = _duration_indices(search.durations)
    kenlm_mod, ngram_lm = _load_kenlm(cfg)
    cache: Dict[Tuple[int, ...], Tuple[Any, Any]] = {}
    init_out, init_state = step(search.blank, start)
    cache[(search.blank,)] = (init_out, init_state)
    init_lm = None
    if ngram_lm is not None:
        init_lm = kenlm_mod.State()
        ngram_lm.BeginSentenceWrite(init_lm)
    kept_hyps = [_TDTHypothesis(score=0.0, y_sequence=[search.blank], dec_state=init_state, dec_out=[init_out], last_frame=0, ngram_lm_state=init_lm)]

    for time_idx in range(frames):
        hyps = [h for h in kept_hyps if h.last_frame == time_idx]
        kept_hyps = [h for h in kept_hyps if h.last_frame > time_idx]
        if not hyps:
            continue
        if zero_dur_idx is not None:
            hyps = _maes_prefix_search(hyps, time_idx, search, cfg, scores, zero_dur_idx, kenlm_mod, ngram_lm)
        list_b, list_nb = [], []
        for step_n in range(cfg.maes_num_steps):
            b_add, list_exp, nb_add = _maes_expand_hyps(
                hyps, time_idx, search, cfg, step, scores, cache, max_cand, min_nz_idx, kenlm_mod, ngram_lm
            )
            list_b.extend(b_add)
            list_nb.extend(nb_add)
            if not list_exp:
                kept_hyps = sorted(_merge_duplicate_hypotheses(kept_hyps + list_b + list_nb), key=lambda h: h.score, reverse=True)[:beam]
                break
            if step_n < cfg.maes_num_steps - 1:
                hyps = _merge_duplicate_hypotheses(list_exp)
                continue
            for hyp in list_exp:
                raw = np.asarray(scores(time_idx, hyp.dec_out[-1]), dtype=np.float64) / cfg.softmax_temperature
                lp, dlp = log_softmax(raw[:search.blank + 1]), log_softmax(raw[search.blank + 1:])
                di = int(np.argmax(dlp))
                di = min_nz_idx if di == zero_dur_idx else di
                hyp.score += float(lp[search.blank] + dlp[di])
                hyp.last_frame += search.durations[di]
            kept_hyps = sorted(_merge_duplicate_hypotheses(kept_hyps + list_b + list_exp + list_nb), key=lambda h: h.score, reverse=True)[:beam]
    best = _sort_nbest(kept_hyps, cfg.score_norm)[0]
    return best.y_sequence[1:], best.start_frames, best.token_durations


def _transducer_seconds_per_frame(ctx: Any) -> Optional[float]:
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
        hop, sr = front.get("hop_length"), front.get("sample_rate")
        if hop is None or sr is None:
            raise ContractRefusal("ZERO FALLBACK: transducer audio front end declares neither window_stride nor hop_length/sample_rate.")
        stride = float(hop) / float(sr)
    return float(subsampling) * float(stride)


class TransducerSteps:
    """The flow both branches run: sound -> encoder -> TDT search (greedy/beam/maes) -> text + timestamps."""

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
            tokens, start_frames, durations = greedy_search(frames, search, self._start(parts), step_fn, score_fn, return_timings=True)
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
        sec_per_frame = _transducer_seconds_per_frame(self.ctx)
        if sec_per_frame is None:
            if bool(resolved.get("global.word_timestamps", False)):
                raise ContractRefusal("ZERO FALLBACK (red line 23): runtime/defaults.json declares no `generation.word_timestamps`.")
            return
        tokenizer = self.ctx.modules.get("tokenizer")
        if tokenizer is None:
            return
        from neurobrix.core.module.audio.stt_timing import build_transducer_timestamps

        def ids_to_tokens(ids: List[int]) -> List[str]:
            sp = getattr(tokenizer, "_sp", None)
            if sp is not None and callable(getattr(sp, "id_to_piece", None)):
                return [str(sp.id_to_piece(int(i))) for i in ids]
            if callable(getattr(tokenizer, "convert_ids_to_tokens", None)):
                return list(tokenizer.convert_ids_to_tokens(ids))
            if callable(getattr(tokenizer, "id_to_token", None)):
                return [str(tokenizer.id_to_token(int(i))) for i in ids]
            inner = getattr(tokenizer, "_tokenizer", None)
            if inner is not None and callable(getattr(inner, "id_to_token", None)):
                return [str(inner.id_to_token(int(i)) or "") for i in ids]
            if callable(getattr(tokenizer, "token_bytes", None)):
                out_p: List[str] = []
                for i in ids:
                    raw = tokenizer.token_bytes(int(i))
                    if raw is None:
                        out_p.append("")
                    else:
                        txt = raw.decode("utf-8", errors="replace")
                        out_p.append(("▁" + txt[1:]) if txt.startswith(" ") else txt)
                return out_p
            return [tokenizer.decode([int(i)], skip_special_tokens=False) for i in ids]

        defaults = self.ctx.pkg.defaults or {}
        gen = defaults.get("generation") if isinstance(defaults.get("generation"), Mapping) else {}
        wt_cfg = gen.get("word_timestamps") if isinstance(gen.get("word_timestamps"), Mapping) else defaults.get("word_timestamps")
        where_wt = "runtime/defaults.json generation.word_timestamps"
        seg_seps = read_fact(wt_cfg, "segment_separators", where=where_wt, kind=list)
        default_gap = read_fact(wt_cfg, "segment_gap_threshold", where=where_wt, kind=int, nullable=True)
        gap_thresh = int(resolved["global.segment_gap_threshold"]) if resolved.get("global.segment_gap_threshold") is not None else default_gap
        supported_punct = {
            ch for tid in set(tokens)
            for ch in tokenizer.decode([tid], skip_special_tokens=True)
            if unicodedata.category(ch).startswith("P")
        }
        segments, words = build_transducer_timestamps(
            tokens, start_frames, durations,
            decode_ids_to_tokens=ids_to_tokens,
            decode_tokens_to_str=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
            seconds_per_frame=sec_per_frame, supported_punctuation=supported_punct,
            segment_delimiter_tokens=tuple(str(x) for x in seg_seps), segment_gap_threshold=gap_thresh,
        )
        resolved["global.segments"], resolved["global.words"], resolved["global.duration"] = segments, words, round(frames * sec_per_frame, 4)

    def _start(self, parts: Transducer) -> Dict[str, Any]:
        dag = self.ctx.executors[parts.decoder].dag
        return {name: self._zeros(parts.decoder, one_sound(dag, name)) for name in parts.states}

    def _step(self, parts: Transducer, token: int, states: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        made = ranked_outputs(self.ctx.executors[parts.decoder], {parts.token_input: self._tokens(parts.decoder, token), **states})
        beyond = {name: rank for name, rank in parts.states.items() if not 0 < rank < len(made)}
        if beyond:
            raise RuntimeError(f"ZERO FALLBACK: {parts.decoder!r} gives {len(made)} outputs, the container feeds its states from {beyond}.")
        return made[0], {name: made[rank] for name, rank in parts.states.items()}

    def _scored(self, parts: Transducer, vectors: Any, frame: int, row: Any) -> Any:
        made = ranked_outputs(self.ctx.executors[parts.joint], {
            parts.frame_input: self._fed(parts.joint, vectors[:, :, frame:frame + 1]),
            parts.row_input: self._fed(parts.joint, row),
        })
        return self._scores(made[0])


def one_sound(dag: Mapping[str, Any], name: str) -> Tuple[int, ...]:
    spec = dag["tensors"].get(f"input::{name}")
    if spec is None:
        raise RuntimeError(f"ZERO FALLBACK: the decoder's graph takes no input {name!r}.")
    return tuple(1 if dim is None else dim for dim in declared_dims(spec))


def ranked_outputs(executor: Any, inputs: Mapping[str, Any]) -> Sequence[Any]:
    from neurobrix.core.runtime.graph_executor import output_key
    dag = executor.dag
    made = executor.run(dict(inputs))
    return [made[output_key(dag["tensors"][tid], tid)] for tid in dag["output_tensor_ids"]]
