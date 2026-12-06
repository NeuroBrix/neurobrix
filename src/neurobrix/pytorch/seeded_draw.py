"""PyTorch-branch seeded CPU fp64 draw frontier (R30/R34).

Mirror of `nbxtensor.random.seeded_draw` for the compiled/PyTorch engine without importing `nbxtensor`.
Logits cross the boundary as fp64 CPU arrays (accepting both `torch.Tensor` and `np.ndarray`), run the same
vendor-faithful filter chain (repetition penalty -> temperature -> top-k -> top-p / min-p) and consume the same
CPU PCG64 (`np.random.default_rng`) / `np.random.RandomState` draw stream so compiled and Triton engines stay
bit-identical whenever incoming logits agree.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

import numpy as np
import torch

__all__ = [
    "SeededDrawStream",
    "apply_repetition_penalty",
    "draw_from_masked_logits",
    "draw_from_probabilities",
    "seeded_gaussian",
]

_DIAG_PATH = os.environ.get("NBX_DRAW_DIAG")


def _to_numpy(values: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
    """Convert a torch.Tensor, numpy array, or array-like to an owned CPU numpy ndarray copy."""
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
        if dtype is not None:
            return arr.astype(dtype, copy=True)
        return arr.copy()
    return np.array(values, dtype=dtype, copy=True)


def apply_repetition_penalty(logits: np.ndarray, seen_ids, penalty: float) -> np.ndarray:
    """Apply RepetitionPenaltyLogitsProcessor semantics in place on 1-D logits."""
    if not penalty or penalty == 1.0 or seen_ids is None:
        return logits
    ids = np.unique(np.asarray(list(seen_ids), dtype=np.int64))
    if ids.size == 0:
        return logits
    ids = ids[(ids >= 0) & (ids < logits.shape[0])]
    vals = logits[ids]
    logits[ids] = np.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def _write_diag(record: dict) -> None:
    if _DIAG_PATH:
        with open(_DIAG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


def _make_diag(draws: int, z: np.ndarray, kind: Optional[str] = None) -> Optional[dict]:
    if not _DIAG_PATH:
        return None
    top4 = np.argsort(z)[::-1][:4]
    rec = {
        "n": draws,
        "top4": [[int(i), round(float(z[i]), 6)] for i in top4],
        "margin": round(float(z[top4[0]] - z[top4[1]]), 6) if top4.size > 1 else None,
    }
    if kind is not None:
        rec["class"] = kind
    return rec


def draw_from_probabilities(
    logits,
    temperature: float,
    *,
    top_p: float = 1.0,
    seen_ids=None,
    repetition_penalty: float = 1.0,
    rng=None,
) -> int:
    """Sample one token id from 1-D logits via repetition penalty, temperature, and nucleus filtering."""
    z = _to_numpy(logits)
    apply_repetition_penalty(z, seen_ids, repetition_penalty)
    if temperature == 0.0:
        return int(np.argmax(z))
    probs = _softmax(z / temperature)
    if top_p < 1.0:
        order = np.argsort(-probs)
        cut = np.searchsorted(np.cumsum(probs[order]), top_p) + 1
        outside = np.ones_like(probs, dtype=bool)
        outside[order[:cut]] = False
        probs[outside] = 0.0
        probs = probs / probs.sum()
    return int((rng if rng is not None else np.random).choice(len(probs), p=probs))


def draw_from_masked_logits(
    logits,
    temperature: float,
    *,
    top_p: float = 1.0,
    min_p: float = 0.0,
    seen_ids=None,
    repetition_penalty: float = 1.0,
    rng=None,
) -> int:
    """Sample one token id from 1-D logits with min-p and nucleus logit masking before softmax."""
    z = _to_numpy(logits)
    apply_repetition_penalty(z, seen_ids, repetition_penalty)
    if temperature == 0.0:
        return int(np.argmax(z))
    if temperature != 1.0 and temperature > 0:
        z = z / temperature
    if min_p > 0:
        probs = _softmax(z)
        z[probs < min_p * probs.max()] = -np.inf
    if top_p < 1.0:
        order = np.argsort(-z)
        cut = np.searchsorted(np.cumsum(_softmax(z[order])), top_p) + 1
        z[order[cut:]] = -np.inf
    probs = np.maximum(_softmax(z), 0)
    probs = probs / probs.sum()
    return int((rng if rng is not None else np.random).choice(len(probs), p=probs))


def _chattts_window_penalty(z: np.ndarray, seen_ids, penalty: float, window: int) -> np.ndarray:
    """Apply ChatTTS-class frequency repetition penalty over the last `window` draws."""
    if not penalty or penalty == 1.0 or not seen_ids:
        return z
    ids = np.asarray(list(seen_ids)[-int(window):], dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < z.shape[0])]
    if ids.size == 0:
        return z
    freq = np.bincount(ids, minlength=z.shape[0]).astype(np.float64)
    alpha = np.power(float(penalty), freq)
    return np.where(z < 0, z * alpha, z / alpha)


class UnusableDistribution(ValueError):
    """A draw was asked of logits it cannot sample: a NaN or +inf logit, or every logit masked (-inf). Refused by
    name before the stream is drawn, so no draw is consumed."""


def _refuse_unusable(z: np.ndarray, where: str) -> None:
    """Refuse logits no draw can use: a NaN or +inf logit, or no finite logit at all. Read on the logits as they come
    in, before the greedy branch and before top-k / top-p, which would otherwise mask a NaN to -inf and draw on."""
    if np.isnan(z).any() or np.isposinf(z).any() or not np.isfinite(z).any():
        raise UnusableDistribution(f"SeededDrawStream.{where}: the probabilities are not finite (a NaN or +inf "
                                   "logit, or every logit masked); no token is drawn from them")


class SeededDrawStream:
    """Seeded uniform draw stream matching `nbxtensor.random.seeded_draw.SeededDrawStream` (R30)."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        self.draws = 0

    def _sample_inverse_cdf(self, p: np.ndarray, diag_rec: Optional[dict]) -> int:
        u = self._rng.random()
        self.draws += 1
        chosen = int(np.searchsorted(np.cumsum(p), u, side="right").clip(0, p.shape[0] - 1))
        if diag_rec is not None:
            diag_rec["chosen"] = chosen
            _write_diag(diag_rec)
        return chosen

    def draw(
        self,
        logits_fp64,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seen_ids=None,
        repetition_penalty: float = 1.0,
    ) -> int:
        """Sample one token id from a 1-D fp64 logits vector."""
        z = _to_numpy(logits_fp64, dtype=np.float64).reshape(-1)
        apply_repetition_penalty(z, seen_ids, repetition_penalty)
        _refuse_unusable(z, "draw")
        diag_rec = _make_diag(self.draws, z)
        if temperature is not None and temperature <= 0:
            greedy = int(np.argmax(z))
            if diag_rec is not None:
                diag_rec["chosen"] = greedy
                _write_diag(diag_rec)
            return greedy
        if temperature and temperature != 1.0:
            z = z / float(temperature)

        keep = np.ones(z.shape[0], dtype=bool)
        if top_k and 0 < top_k < z.shape[0]:
            kth = np.partition(z, -top_k)[-top_k]
            keep &= z >= kth

        zk = np.where(keep, z, -np.inf)
        zk = zk - zk.max()
        p = np.exp(zk)
        p /= p.sum()

        if top_p and 0.0 < top_p < 1.0:
            order = np.lexsort((np.arange(p.shape[0]), -p))
            csum = np.cumsum(p[order])
            cut = int(np.searchsorted(csum, top_p, side="left")) + 1
            mask = np.zeros(p.shape[0], dtype=bool)
            mask[order[:cut]] = True
            p = np.where(mask, p, 0.0)
            p /= p.sum()

        if not np.all(np.isfinite(p)):      # a temperature that overflows a logit to +inf: inf-inf above
            raise UnusableDistribution("SeededDrawStream.draw: the probabilities are not finite (a NaN or +inf logit, "
                                       "or every logit masked); no token is drawn from them")
        return self._sample_inverse_cdf(p, diag_rec)

    def draw_chattts(
        self,
        logits_fp64,
        temperature: float,
        top_p: float,
        top_k: int,
        min_tokens_to_keep: int = 3,
        seen_ids=None,
        repetition_penalty: float = 1.0,
        penalty_window: int = 16,
        eos_masked: bool = False,
        eos_id: int = -1,
    ) -> int:
        """Sample one token id via the ChatTTS-class warper chain."""
        z = _to_numpy(logits_fp64, dtype=np.float64).reshape(-1)
        _refuse_unusable(z, "draw_chattts")
        if temperature is not None and temperature <= 0:
            return int(np.argmax(z))
        if temperature and temperature != 1.0:
            z = z / float(temperature)
        z = _chattts_window_penalty(z, seen_ids, repetition_penalty, penalty_window)
        min_keep = max(1, int(min_tokens_to_keep))
        if top_p and 0.0 < top_p < 1.0:
            zs = z - z.max()
            pf = np.exp(zs)
            pf /= pf.sum()
            order = np.lexsort((np.arange(pf.shape[0]), -pf))
            csum = np.cumsum(pf[order])
            cut = max(int(np.searchsorted(csum, top_p, side="left")) + 1, min_keep)
            mask = np.zeros(pf.shape[0], dtype=bool)
            mask[order[:cut]] = True
            z = np.where(mask, z, -np.inf)
        if top_k and top_k > 0:
            k_eff = min(max(int(top_k), min_keep), z.shape[0])
            kth = np.partition(z, -k_eff)[-k_eff]
            z = np.where(z >= kth, z, -np.inf)
        if eos_masked and 0 <= eos_id < z.shape[0]:
            z[eos_id] = -np.inf
        diag_rec = _make_diag(self.draws, z, kind="chattts")
        _refuse_unusable(z, "draw_chattts")   # again: the eos mask or a temperature overflow can leave none usable
        zk = z - z[np.isfinite(z)].max()
        p = np.exp(zk)
        p[~np.isfinite(zk)] = 0.0
        p /= p.sum()
        return self._sample_inverse_cdf(p, diag_rec)


def seeded_gaussian(seed: int, shape) -> np.ndarray:
    """Seeded fp32 standard-normal draw matching `nbxtensor.random.seeded_draw.seeded_gaussian` (PCG64)."""
    return np.random.default_rng(int(seed)).standard_normal(
        size=tuple(int(d) for d in shape), dtype=np.float32
    )
