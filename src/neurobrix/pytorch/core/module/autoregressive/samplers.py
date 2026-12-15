# core/module/autoregressive/samplers.py
"""
LLM Sampling Strategies.

Implements various token sampling methods for autoregressive language models:
- Greedy: Always pick highest probability token
- Top-K: Sample from top k tokens
- Top-P (Nucleus): Sample from smallest set with cumulative prob >= p
- Temperature: Scale logits before sampling

ZERO FALLBACK: Uses safe defaults for LLM sampling since they're user preferences.
"""
import torch
from abc import ABC, abstractmethod
from neurobrix.pytorch.core.device_utils import device_multinomial
from typing import Dict, Any, Optional
from neurobrix.core.module.autoregressive.samplers import SamplerConfig  # this file's pure names: one object, shared state


# =============================================================================
# Base Classes (moved from scheduler for proper separation)
# =============================================================================

class SamplerBase(ABC):
    """
    Base class for LLM sampling strategies.

    Used by: All autoregressive language models
    """

    @abstractmethod
    def __call__(
        self,
        logits: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """Sample next token(s) from logits."""
        pass

    @abstractmethod
    def process_logits(
        self,
        logits: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """Process/filter logits before sampling."""
        pass

    @classmethod
    @abstractmethod
    def from_config(cls, config: Dict[str, Any]) -> "SamplerBase":
        """Create sampler from config dict."""
        pass


# =============================================================================
# Sampler Implementations
# =============================================================================

class GreedySampler(SamplerBase):
    """
    Greedy decoding - always select highest probability token.

    Deterministic and fast. Good for factual/deterministic tasks.
    """

    def __init__(self, config: Dict[str, Any] | None = None):
        """Initialize (no config needed for greedy)."""
        self.config = config or {}

    def process_logits(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Greedy doesn't modify logits."""
        return logits

    def __call__(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Select highest probability token."""
        return torch.argmax(logits, dim=-1, keepdim=True)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GreedySampler":
        """Create sampler from config."""
        return cls(config)


class TemperatureSampler(SamplerBase):
    """
    Temperature-scaled sampling.

    Higher temperature = more random, lower = more deterministic.
    Temperature of 1.0 = no scaling.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize with temperature from config."""
        validated = SamplerConfig.validate(config)
        self.temperature = validated["temperature"]

    def process_logits(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Scale logits by temperature."""
        if self.temperature != 1.0 and self.temperature > 0:
            logits = logits / self.temperature
        return logits

    def __call__(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Sample from temperature-scaled distribution."""
        processed = self.process_logits(logits, **kwargs)
        probs = torch.softmax(processed, dim=-1)
        return device_multinomial(probs, num_samples=1)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TemperatureSampler":
        """Create sampler from config."""
        return cls(config)


class TopKSampler(SamplerBase):
    """
    Top-K sampling - sample from top k tokens.

    Limits vocabulary to top k most likely tokens.
    Good balance of quality and diversity.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize with top_k and temperature from config."""
        validated = SamplerConfig.validate(config)
        self.top_k = validated["top_k"]
        self.temperature = validated["temperature"]
        self.min_tokens_to_keep = validated["min_tokens_to_keep"]

    def process_logits(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Filter to top-k tokens."""
        # Temperature scaling
        if self.temperature != 1.0 and self.temperature > 0:
            logits = logits / self.temperature

        # Top-k filtering
        if self.top_k > 0:
            top_k = min(max(self.top_k, self.min_tokens_to_keep), logits.size(-1))
            # Get the kth largest value
            top_k_values = torch.topk(logits, top_k, dim=-1)
            kth_value = top_k_values.values[..., -1:]
            # Mask out tokens below kth value
            indices_to_remove = logits < kth_value
            logits = logits.masked_fill(indices_to_remove, float('-inf'))

        return logits

    def __call__(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Sample from top-k filtered distribution."""
        processed = self.process_logits(logits, **kwargs)
        probs = torch.softmax(processed, dim=-1)
        return device_multinomial(probs, num_samples=1)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TopKSampler":
        """Create sampler from config."""
        return cls(config)


class TopPSampler(SamplerBase):
    """
    Top-P (Nucleus) Sampling.

    Samples from smallest set of tokens whose cumulative probability >= p.
    Dynamically adjusts vocabulary size based on distribution.
    Most commonly used LLM sampling strategy.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize with top_p, top_k, and temperature from config."""
        validated = SamplerConfig.validate(config)
        self.top_p = validated["top_p"]
        self.top_k = validated["top_k"]
        self.temperature = validated["temperature"]
        self.min_tokens_to_keep = validated["min_tokens_to_keep"]

    def process_logits(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Filter using top-p (nucleus) sampling."""
        # Temperature scaling first
        if self.temperature != 1.0 and self.temperature > 0:
            logits = logits / self.temperature

        # Top-k filter (applied before top-p if specified)
        if self.top_k > 0:
            top_k = min(max(self.top_k, self.min_tokens_to_keep), logits.size(-1))
            kth_value = torch.topk(logits, top_k, dim=-1).values[..., -1:]
            indices_to_remove = logits < kth_value
            logits = logits.masked_fill(indices_to_remove, float('-inf'))

        # Top-p filter
        if self.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > self.top_p

            # Keep at least min_tokens_to_keep tokens
            sorted_indices_to_remove[..., :self.min_tokens_to_keep] = False

            # Shift to include the first token that exceeded the threshold
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            # Scatter back to original indices
            indices_to_remove = sorted_indices_to_remove.scatter(
                dim=-1,
                index=sorted_indices,
                src=sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, float('-inf'))

        return logits

    def __call__(self, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Sample from nucleus-filtered distribution."""
        processed = self.process_logits(logits, **kwargs)
        probs = torch.softmax(processed, dim=-1)
        return device_multinomial(probs, num_samples=1)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TopPSampler":
        """Create sampler from config."""
        return cls(config)


def _apply_repetition_penalty(
    logits: torch.Tensor,
    input_ids: Optional[torch.Tensor],
    penalty: float,
) -> None:
    """Apply repetition penalty in place to logits for previously generated tokens: once per distinct id of a row
    (an id outside the vocabulary is skipped), a positive logit divided by the penalty and any other multiplied by it.
    Computed on the device as one masked select, so it never reads the ids or the logits back to the host."""
    if input_ids is None or penalty == 1.0:
        return
    vocab_size = logits.size(-1)
    ids = input_ids.to(device=logits.device, dtype=torch.long)
    ids = torch.where((ids < 0) | (ids >= vocab_size), vocab_size, ids)     # the sink column drops it
    seen = torch.zeros(ids.size(0), vocab_size + 1, dtype=torch.bool, device=logits.device)
    seen.scatter_(1, ids, True)
    seen = seen[: logits.size(0), :vocab_size]
    rows = logits[: seen.size(0)]
    rows.copy_(torch.where(seen, torch.where(rows > 0, rows / penalty, rows * penalty), rows))


class RepetitionPenaltySampler(SamplerBase):
    """
    Repetition Penalty Sampler.

    Penalizes tokens that have appeared in the context.
    Reduces repetition in generated text.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize with repetition_penalty from config."""
        validated = SamplerConfig.validate(config)
        self.repetition_penalty = validated["repetition_penalty"]
        self.temperature = validated["temperature"]

    def process_logits(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Apply repetition penalty to logits."""
        _apply_repetition_penalty(logits, input_ids, self.repetition_penalty)

        # Temperature scaling
        if self.temperature != 1.0 and self.temperature > 0:
            logits = logits / self.temperature

        return logits

    def __call__(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Sample with repetition penalty applied."""
        processed = self.process_logits(logits, input_ids=input_ids, **kwargs)
        probs = torch.softmax(processed, dim=-1)
        return device_multinomial(probs, num_samples=1)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "RepetitionPenaltySampler":
        """Create sampler from config."""
        return cls(config)


class CombinedSampler(SamplerBase):
    """
    Combined Sampler with all filtering strategies.

    Applies temperature, top-k, top-p, and repetition penalty.
    Most flexible sampler for production use.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize with all sampling parameters."""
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
        self.min_tokens_to_keep = validated["min_tokens_to_keep"]

    def process_logits(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Apply all filtering strategies."""
        # 1. Repetition penalty
        _apply_repetition_penalty(logits, input_ids, self.repetition_penalty)

        # 2. Temperature scaling
        if self.temperature != 1.0 and self.temperature > 0:
            logits = logits / self.temperature

        # 3. Top-k filtering
        if self.top_k > 0:
            top_k = min(max(self.top_k, self.min_tokens_to_keep), logits.size(-1))
            kth_value = torch.topk(logits, top_k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth_value, float('-inf'))

        # 4. Top-p filtering
        if self.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

            sorted_indices_to_remove = cumulative_probs > self.top_p
            sorted_indices_to_remove[..., :self.min_tokens_to_keep] = False
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            indices_to_remove = sorted_indices_to_remove.scatter(
                dim=-1,
                index=sorted_indices,
                src=sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, float('-inf'))

        return logits

    def __call__(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Sample with all filters applied."""
        # Greedy needs no candidate set and draws nothing: the repetition penalty, then the argmax of the
        # logits (the Triton twin's greedy path). No top-k mask, no sort, no softmax over the vocabulary.
        if self.temperature <= 0:
            _apply_repetition_penalty(logits, input_ids, self.repetition_penalty)
            return logits.argmax(dim=-1, keepdim=True)
        processed = self.process_logits(logits, input_ids=input_ids, **kwargs)
        probs = torch.softmax(processed, dim=-1)
        return device_multinomial(probs, num_samples=1)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "CombinedSampler":
        """Create sampler from config."""
        return cls(config)


# =============================================================================
# Convenience functions
# =============================================================================

def sample_top_k(logits: torch.Tensor, k: int, temperature: float = 1.0) -> torch.Tensor:
    """Quick top-k sampling function."""
    sampler = TopKSampler({"top_k": k, "temperature": temperature})
    return sampler(logits)


def sample_top_p(logits: torch.Tensor, p: float, temperature: float = 1.0) -> torch.Tensor:
    """Quick top-p (nucleus) sampling function."""
    sampler = TopPSampler({"top_p": p, "temperature": temperature})
    return sampler(logits)


def sample_next_id(sampler: CombinedSampler, logits: torch.Tensor, context_ids) -> int:
    """One token id from a decode step's logits ([1, S, V] or [1, V]) through `sampler`; the repetition penalty reads
    `context_ids` (the ids the flow holds: generated ones for an embedding-fed decode). The row is copied first - the
    penalty scales in place and the logits stay the model's. The ids go to the device only when a penalty reads them,
    once per distinct id (the penalty acts once per distinct id: the same logits, bit for bit), as the Triton twin
    hands its host ids to one library call that skips a penalty of 1.0."""
    row = (logits[:, -1, :] if logits.dim() == 3 else logits).clone()
    ids = (torch.tensor([sorted(set(context_ids))], device=row.device)
           if context_ids and sampler.repetition_penalty != 1.0 else None)
    return int(sampler(row, input_ids=ids).reshape(-1)[0].item())
