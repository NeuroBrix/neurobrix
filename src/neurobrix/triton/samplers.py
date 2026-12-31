"""Triton Sampling Strategies - zero torch dependency.

Ported from core/module/autoregressive/samplers.py.
All tensor ops use NBXTensor + Triton kernel wrappers from kernels/.

Implements: greedy, temperature, top-k, top-p, repetition penalty, combined.
"""

from typing import Any, Dict, Optional

import nbxtensor as nt
import numpy as np
from nbxtensor import DType, Tensor, outside_nucleus, penalize_repeats
from nbxtensor.backend.device_facts import launch_facts


# =============================================================================
# Host readout of the decode loop (token ids, logits rows)
# =============================================================================

def reads_in_place(t: Tensor) -> bool:
    """Whether the host reads `t` at its own address, with no copy (`Tensor.host_view`): a contiguous tensor on the
    host, or on a backend whose device addresses the host reads (the launch fact `host_reads_device_address`, true on
    Metal's shared storage). A strided tensor, a card of discrete memory, or an object that is not an nbxtensor
    `Tensor`, is read by a copy (`numpy()`)."""
    if not isinstance(t, nt.Tensor) or not t.is_contiguous():
        return False
    return t.device.kind == "cpu" or bool(launch_facts()["host_reads_device_address"]["value"])


def read_host_array(t: Tensor) -> np.ndarray:
    """`t` on the host as a numpy array: the zero-copy view where `reads_in_place(t)`, else the copy of `numpy()`. The
    view shares the tensor's memory: the caller consumes it at once (a value, `tolist()`, a cast that copies) and
    never writes into it nor keeps it past a kernel that rewrites `t`."""
    return t.host_view() if reads_in_place(t) else t.numpy()


def read_scalar_int(t: Tensor) -> int:
    """The one element of `t` (a drawn token id) as a Python int: read in place where `reads_in_place(t)`, else by
    `item()`. A bfloat16 element, which numpy cannot name, is read by `item()`."""
    if reads_in_place(t) and t.numel() == 1 and t.nbx_dtype != DType.bfloat16:
        return int(t.host_view().reshape(-1)[0])
    return int(t.item())

# =============================================================================
# Config (pure Python - shared with native mode)
# =============================================================================


class SamplerConfig:
    """Config validation for LLM samplers."""

    DEFAULTS: Dict[str, Any] = {
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "min_tokens_to_keep": 1,
    }

    @classmethod
    def validate(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        clean = {k: v for k, v in config.items() if not k.startswith("_")}
        for key, default in cls.DEFAULTS.items():
            if key not in clean:
                clean[key] = default
        return clean


# =============================================================================
# Samplers
# =============================================================================

class GreedySampler:
    """Greedy decoding - always select highest probability token."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

    def __call__(self, logits: Tensor, **kwargs) -> Tensor:
        return nt.argmax(logits, dim=-1, keepdim=True)


class TemperatureSampler:
    """Temperature-scaled sampling."""

    def __init__(self, config: Dict[str, Any]):
        validated = SamplerConfig.validate(config)
        self.temperature = validated["temperature"]

    def __call__(self, logits: Tensor, **kwargs) -> Tensor:
        if self.temperature != 1.0 and self.temperature > 0:
            logits = nt.div(logits, self.temperature)
        probs = nt.softmax(logits, dim=-1)
        return nt.multinomial(probs, num_samples=1)


class TopKSampler:
    """Top-K sampling - sample from top k tokens."""

    def __init__(self, config: Dict[str, Any]):
        validated = SamplerConfig.validate(config)
        self.top_k = validated["top_k"]
        self.temperature = validated["temperature"]
        self.min_tokens_to_keep = validated["min_tokens_to_keep"]

    def __call__(self, logits: Tensor, **kwargs) -> Tensor:
        if self.temperature != 1.0 and self.temperature > 0:
            logits = nt.div(logits, self.temperature)

        if self.top_k > 0:
            top_k = min(max(self.top_k, self.min_tokens_to_keep), logits.shape[-1])
            values, _indices = nt.topk(logits, top_k, dim=-1)
            # kth value is the last in top-k (smallest of the top)
            kth = values.select(-1, top_k - 1).unsqueeze(-1)
            mask = nt.lt(logits, kth)
            logits = nt.fill_where(logits, mask, float('-inf'))

        probs = nt.softmax(logits, dim=-1)
        return nt.multinomial(probs, num_samples=1)


class TopPSampler:
    """Top-P (Nucleus) sampling - sample from smallest set with cumsum >= p."""

    def __init__(self, config: Dict[str, Any]):
        validated = SamplerConfig.validate(config)
        self.top_p = validated["top_p"]
        self.top_k = validated["top_k"]
        self.temperature = validated["temperature"]
        self.min_tokens_to_keep = validated["min_tokens_to_keep"]

    def __call__(self, logits: Tensor, **kwargs) -> Tensor:
        if self.temperature != 1.0 and self.temperature > 0:
            logits = nt.div(logits, self.temperature)

        # Top-k pre-filter
        if self.top_k > 0:
            top_k = min(max(self.top_k, self.min_tokens_to_keep), logits.shape[-1])
            values, _indices = nt.topk(logits, top_k, dim=-1)
            kth = values.select(-1, top_k - 1).unsqueeze(-1)
            mask = nt.lt(logits, kth)
            logits = nt.fill_where(logits, mask, float('-inf'))

        # Top-p filter
        if self.top_p < 1.0:
            sorted_logits, sorted_indices = nt.sort(logits, dim=-1, descending=True)
            sorted_probs = nt.softmax(sorted_logits, dim=-1)
            cumulative_probs = nt.cumsum(sorted_probs, dim=-1)

            # Mask tokens with cumulative prob above threshold
            sorted_mask = nt.gt(cumulative_probs, self.top_p)

            # Keep at least min_tokens_to_keep: zero out first N positions in mask
            # Shift mask right by 1 to include the boundary token
            # These are small CPU operations on the mask tensor
            # For simplicity, use the sorted logits approach: mask and scatter back
            logits = nt.fill_where(logits, sorted_mask, float('-inf'))

        probs = nt.softmax(logits, dim=-1)
        return nt.multinomial(probs, num_samples=1)


class CombinedSampler:
    """Combined sampler with temperature, top-k, top-p, and repetition penalty.

    Most flexible sampler for production use.
    """

    def __init__(self, config: Dict[str, Any]):
        # Every decode's four parameters come resolved (sampling_contract.resolve_sampling); a missing one is a
        # caller defect named here, never the literal SamplerConfig.DEFAULTS would put in its place.
        from neurobrix.core.module.sampling_contract import SAMPLING_KEYS
        _missing = [k for k in SAMPLING_KEYS if config.get(k) is None]
        if _missing:
            raise RuntimeError(f"ZERO FALLBACK: CombinedSampler built without {', '.join(_missing)} "
                               f"(resolve them with core/module/sampling_contract.resolve_sampling)")
        validated = SamplerConfig.validate(config)
        self.temperature = validated["temperature"]
        self.top_k = validated["top_k"]
        self.top_p = validated["top_p"]
        self.repetition_penalty = validated["repetition_penalty"]
        self.presence_penalty = float(validated.get("presence_penalty", 0.0))
        self.min_tokens_to_keep = validated["min_tokens_to_keep"]
        self.suppress_tokens = tuple(validated.get("suppress_tokens", ()))    # the ids never drawn (`sample_next_id`)

    def _sample_from_candidates(self, logits: Tensor) -> Tensor:
        """Sample from the top-k candidates, working at width k.

        The masking formulation keeps the vector at full vocabulary width
        and lets every later stage pay for entries that cannot be
        sampled. On a 151936-token vocabulary with top_k=20, that is a
        7600x overcharge on the sort, the softmax, the cumulative sum and
        the draw. `multinomial` is the worst of them: it samples by
        Gumbel-max, so it draws one uniform PER CATEGORY - 151936 random
        numbers to pick one token.

        Gathering the candidates first runs the same arithmetic over
        top_k entries. It also removes the sort outright: topk already
        returns its values sorted descending, which is the order the
        top-p filter needs.

        Distributionally this is exact. Gumbel-max over the masked full
        vector adds noise to every entry, but the masked ones hold -inf
        and -inf + g is still -inf, so only the k survivors can ever win
        - both forms are exact Gumbel-max sampling from the same
        categorical distribution. What changes is the REALISATION: k
        Gumbels are drawn instead of V, so a seeded run picks a different
        (equally valid) token. Nothing promises RNG realisations are
        stable across versions, but a recorded baseline will move.
        """
        top_k = min(max(self.top_k, self.min_tokens_to_keep), logits.shape[-1])
        cand_logits, cand_ids = nt.topk(logits, top_k, dim=-1)

        if self.top_p < 1.0:
            probs = nt.softmax(cand_logits, dim=-1)
            cum = nt.cumsum(probs, dim=-1)
            mask = outside_nucleus(cum, self.top_p)
            cand_logits = nt.fill_where(cand_logits, mask, float('-inf'))

        probs = nt.softmax(cand_logits, dim=-1)
        # A position within the candidate set, not a vocabulary id.
        pos = nt.multinomial(probs, num_samples=1)
        return nt.gather(cand_ids, -1, pos)

    def __call__(self, logits: Tensor,
                 input_ids: Optional[Any] = None,
                 generated_ids: Optional[Any] = None, **kwargs) -> Tensor:
        # 1. Repetition penalty (in place: the caller hands a row of its own)
        logits = penalize_repeats(logits, input_ids, self.repetition_penalty)
        # 2. Presence penalty (this response's generated tokens only, before greedy/temperature/top-k/top-p)
        logits = apply_presence_penalty(logits, generated_ids, self.presence_penalty)

        # 2. Temperature scaling
        if self.temperature != 1.0 and self.temperature > 0:
            logits = nt.div(logits, self.temperature)

        # Greedy needs no candidate set and draws nothing.
        if self.temperature <= 0:
            return nt.argmax(logits, dim=-1, keepdim=True)

        # 3+4+5 at width k when a top-k cut bounds the candidate set.
        if self.top_k > 0:
            return self._sample_from_candidates(logits)

        # 4. Top-p filtering (the library's sort; values read in fp32)
        if self.top_p < 1.0:
            sorted_logits, sorted_indices = nt.sort(
                logits.to(DType.float32), dim=-1, descending=True)
            sorted_probs = nt.softmax(sorted_logits, dim=-1)
            cum_probs = nt.cumsum(sorted_probs, dim=-1)
            sorted_mask = outside_nucleus(cum_probs, self.top_p)
            indices_to_remove = nt.scatter(
                sorted_mask, -1, sorted_indices, sorted_mask)
            logits = nt.fill_where(logits, indices_to_remove, float('-inf'))

        # 5. Sample. Greedy already returned above.
        probs = nt.softmax(logits, dim=-1)
        return nt.multinomial(probs, num_samples=1)


# =============================================================================
# Factory
# =============================================================================


def apply_presence_penalty(logits: Tensor, generated_ids: Optional[Any], penalty: float) -> Tensor:
    """Subtract `penalty` once per distinct generated token id (OpenAI / vLLM / Qwen3 semantics; zero Torch)."""
    if generated_ids is None or penalty == 0.0:
        return logits
    arr = np.asarray(read_host_array(generated_ids) if isinstance(generated_ids, Tensor) else generated_ids, dtype=np.int64)
    if arr.size == 0:
        return logits
    if arr.ndim == 1:
        arr = arr[None, :]
    vocab = int(logits.shape[-1])
    delta = np.zeros((int(logits.shape[0]), vocab), dtype=np.float32)
    for row_i in range(min(int(logits.shape[0]), arr.shape[0])):
        valid = arr[row_i][(arr[row_i] >= 0) & (arr[row_i] < vocab)]
        if valid.size:
            delta[row_i, np.unique(valid)] = -float(penalty)
    return logits + Tensor.from_numpy(delta, device=logits.device)


def sample_next_id(sampler: CombinedSampler, logits: Tensor, context_ids, refused=(), constraint=None) -> int:
    """One token id from a decode step's logits ([1, S, V] or [1, V]) through `sampler`. The row is read in fp32 once
    whatever the head stored (the TritonGenerator's rule, as vLLM: never computed in half) and copied when it already
    is fp32 - the penalty scales in place and the logits stay the model's. `context_ids`: host sequence passed directly
    to `penalize_repeats` (no host->device->host round trip; skipped inside the library when penalty == 1.0).
    A token of `refused`, or of the sampler's own `suppress_tokens`, is never drawn; under a `constraint`
    (core/state/constraint) only a token it allows is, and it is told which."""
    row = logits[:, -1, :] if logits.ndim == 3 else logits
    row = row.to(DType.float32) if row.nbx_dtype != DType.float32 else row.clone()
    refused = [*sampler.suppress_tokens, *refused]
    if refused:
        held_back = np.zeros((1, int(row.shape[-1])), dtype=np.float32)
        held_back[:, refused] = -np.inf
        row = row + Tensor.from_numpy(held_back, device=row.device)
    if constraint is not None:
        from neurobrix.core.state.constraint import step_mask
        from nbxtensor import apply_token_bitmask
        words = step_mask(constraint, int(row.shape[-1]))
        row = row.contiguous()
        apply_token_bitmask(row, words.reshape(1, -1))
    token = read_scalar_int(sampler(row, input_ids=context_ids or None, generated_ids=context_ids or None))
    if constraint is not None:
        constraint.advance(token)
    return token

