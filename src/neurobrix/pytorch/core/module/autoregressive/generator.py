# core/module/autoregressive/generator.py
"""
NeuroBrix Autoregressive Generation Module.

Drives token-by-token generation for LLM-based models.
NOT a scheduler - this is a fundamentally different execution paradigm.

IMPORTANT DISTINCTION:
- Scheduler: Drives iterative denoising (20-50 steps, noise -> image)
- Generator: Token-by-token LLM generation (N tokens, prompt -> tokens)

VENDOR-LESS: No model vendor library imports.
DATA-DRIVEN: All parameters from runtime/defaults.json.

Usage Pattern:
    generator = AutoregressiveGenerator.from_config(config)
    generator.set_generation_params(device=torch.device("cuda:0"))

    for step_idx in generator:
        # Execute LM forward pass via GraphExecutor
        hidden = lm_executor.run({"hidden_states": current_input})

        # Get logits via head GraphExecutor
        logits = head_executor.run(hidden)["logits"]

        # Generator samples next token
        next_token, is_done = generator.step(logits, step_idx)

        if is_done:
            break

        # Prepare next input via embed/aligner GraphExecutors
        embed = embed_executor.run({"input_ids": next_token})
        aligned = aligner_executor.run(embed)
        current_input = aligned["output"]

    # Get all generated tokens
    all_tokens = generator.get_generated_tokens()

    # Decode via VQ decoder GraphExecutor
    image = decoder_executor.run({"input_ids": all_tokens})
"""

import os
import time

import torch
from typing import Dict, Any, List, Optional, Tuple, Iterator, Union
from dataclasses import dataclass, field

from neurobrix import decode_progress, decode_stop

from neurobrix.pytorch.core.module.autoregressive.samplers import SamplerBase, CombinedSampler


@dataclass
class GenerationState:
    """
    State container for autoregressive generation.

    Tracks:
    - Generated tokens so far
    - Step index
    - Whether generation is complete
    """
    generated_tokens: List[int] = field(default_factory=list)
    step_idx: int = 0
    is_done: bool = False
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


class AutoregressiveGenerator:
    """
    Generator for autoregressive token generation.

    NOT a scheduler. Drives the generation loop:
    1. Provides iterator for step-by-step generation
    2. Samples tokens from logits using configured sampler
    3. Tracks generated tokens and completion state

    DATA-DRIVEN: All parameters from config, no hardcoding.
    VENDOR-LESS: No janus/transformers imports.
    """
    constraint = None       # the request's decode constraint (core/state/constraint.py), set by the flow


    # Configuration
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    eos_token_id: "Union[int, List[int], None]"  # the tokenizer's EOS fact: id or list of ids

    # State
    _state: GenerationState
    _sampler: SamplerBase

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize generator from config.

        Args:
            config: Dict with generation parameters:
                - max_tokens: Maximum tokens to generate
                - temperature: Sampling temperature
                - top_p: Nucleus sampling threshold
                - top_k: Top-K sampling size (0 = disabled)
                - eos_token_id: the tokenizer's EOS fact (contract 2.3; None: no stop id)
        """
        self.config = config
        self._class_name = config.get("_class_name", "AutoregressiveGenerator")

        # Generation parameters - DATA-DRIVEN from config
        # Direct access for temperature/top_k/top_p - if missing, it's a builder bug (ZERO FALLBACK)
        self.max_tokens = config["max_tokens"]
        self.temperature = config["temperature"]
        self.top_p = config["top_p"]
        self.top_k = config["top_k"]
        self.repetition_penalty = config["repetition_penalty"]
        self.presence_penalty = float(config.get("presence_penalty", 0.0))
        self.eos_token_id = config["eos_token_id"]      # the tokenizer's EOS fact the flow put in (None: no stop id)
        # the contract types it int | list[int] | null: eos_token_id may be a single id
        # or a list of ids (e.g. <|im_end|> + <|endoftext|>). Normalize once;
        # the stop check is a membership test.
        _eos = self.eos_token_id
        if isinstance(_eos, (list, tuple)):
            self._eos_ids = frozenset(int(t) for t in _eos)
        elif _eos is not None:
            self._eos_ids = frozenset((int(_eos),))
        else:
            self._eos_ids = frozenset()

        # Prompt token IDs for repetition penalty context.
        # HuggingFace penalizes tokens from BOTH prompt and generated text.
        # Without prompt context, repetition penalty only sees generated tokens,
        # causing degraded output quality with sampling (temp > 0).
        self._prompt_ids: List[int] = []
        self._seen: Optional[torch.Tensor] = None   # the ids the repetition penalty reads, on the device (`_penalty_context`)
        self._seen_len = 0
        self._gen_seen: Optional[torch.Tensor] = None
        self._gen_seen_len = 0

        # Initialize state
        self._state = GenerationState()

        # Initialize sampler based on config
        self._sampler = self._create_sampler()

    def _create_sampler(self) -> SamplerBase:
        """
        Create token sampler based on config.

        DATA-DRIVEN sampler selection:
        - top_p < 1.0 -> TopPSampler (nucleus)
        - temperature != 1.0 -> TemperatureSampler
        - Otherwise -> CombinedSampler (handles all cases)
        """
        sampler_config = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_tokens_to_keep": 1,
            "repetition_penalty": self.repetition_penalty,
            "presence_penalty": self.presence_penalty,
        }

        # Use CombinedSampler for flexibility
        return CombinedSampler(sampler_config)

    def set_generation_params(self, device: torch.device) -> None:
        """The device the generation runs on (the flow sets it once the plan placed the component); the sampling
        parameters are read from the config at construction."""
        self._state.device = device

    def set_prompt_ids(self, prompt_ids: List[int]) -> None:
        """Set prompt token IDs for repetition penalty context."""
        self._prompt_ids = prompt_ids
        self._seen = None
        self._gen_seen = None
        self._gen_seen_len = 0

    def _penalty_context(self, device) -> Optional[torch.Tensor]:
        """The token ids the repetition penalty reads this step, `[1, n]` on `device`: None when there is no penalty
        (nothing is built or uploaded), else the prompt's distinct ids, uploaded once a request, followed by every
        sampled token, written into the same buffer on the device (`_remember`) - never read back nor uploaded a
        token at a time. The penalty acts once per distinct id, so a repeated id gives the logits of the full
        sequence, bit for bit."""
        if self.repetition_penalty == 1.0:
            return None
        if self._seen is None:
            prompt = sorted(set(self._prompt_ids))
            self._seen = torch.empty((1, len(prompt) + max(int(self.max_tokens), 1)), dtype=torch.long, device=device)
            self._seen[0, :len(prompt)] = torch.tensor(prompt, dtype=torch.long)
            self._seen_len = len(prompt)
        return self._seen[:, :self._seen_len] if self._seen_len else None

    def _presence_context(self, device: torch.device) -> Optional[torch.Tensor]:
        """This response's generated token ids for presence_penalty (never prompt or past turns)."""
        if self.presence_penalty == 0.0 or self._gen_seen is None or self._gen_seen_len == 0:
            return None
        return self._gen_seen[:, :self._gen_seen_len]

    def _remember(self, next_token: torch.Tensor) -> None:
        """The sampled token joins the repetition and presence penalty ids, device to device."""
        tok = next_token.reshape(-1)[:1].view(1, 1)
        if self._seen is not None:
            if self._seen_len == self._seen.size(1):
                self._seen = torch.cat([self._seen, torch.empty_like(self._seen)], dim=1)
            self._seen[:, self._seen_len:self._seen_len + 1].copy_(tok)
            self._seen_len += 1
        if self.presence_penalty != 0.0:
            if self._gen_seen is None:
                self._gen_seen = torch.empty((1, max(int(self.max_tokens), 1)), dtype=torch.long, device=next_token.device)
                self._gen_seen_len = 0
            if self._gen_seen_len == self._gen_seen.size(1):
                self._gen_seen = torch.cat([self._gen_seen, torch.empty_like(self._gen_seen)], dim=1)
            self._gen_seen[:, self._gen_seen_len:self._gen_seen_len + 1].copy_(tok)
            self._gen_seen_len += 1

    def reset(self) -> None:
        """Reset generator state for new generation."""
        self._state = GenerationState(device=self._state.device)
        self._seen = None
        self._gen_seen = None
        self._gen_seen_len = 0

    def __iter__(self) -> Iterator[int]:
        """
        Iterator for generation loop.

        Yields step indices from 0 to max_tokens-1.
        Use is_done property or return value from step() to check completion.
        """
        self.reset()
        for step_idx in range(self.max_tokens):
            if self._state.is_done:
                break
            self._state.step_idx = step_idx
            yield step_idx

    def step(
        self,
        logits: torch.Tensor,
        step_idx: int
    ) -> Tuple[torch.Tensor, bool]:
        """
        Sample next token from logits and take it (`sample`, then `commit`).

        Args:
            logits: Token logits from gen_head [batch, vocab_size]
            step_idx: Current step index

        Returns:
            (next_token, is_done): Token ID tensor and completion flag
        """
        next_token = self.sample(logits, step_idx)
        return next_token, self.commit(next_token, step_idx)

    def sample(self, logits: torch.Tensor, step_idx: int) -> torch.Tensor:
        """The next token, sampled on the logits' device and left there: nothing is read back to the host (the
        sampler handles temperature, top-k, top-p and the repetition penalty), so a flow may queue the next step
        before it reads the token (`commit`)."""
        # Validate logits shape
        if logits.dim() == 3:
            # [batch, seq, vocab] -> take last position
            logits = logits[:, -1, :]
        elif logits.dim() != 2:
            raise ValueError(
                f"Expected logits shape [batch, vocab] or [batch, seq, vocab], "
                f"got {list(logits.shape)}"
            )

        # The token context of the repetition penalty (prompt + generated): HuggingFace penalizes tokens from the
        # ENTIRE sequence, not just generated. Only when a penalty reads it, kept on the device (`_penalty_context`).
        context_ids = self._penalty_context(logits.device)

        # NBX_DECODE_TOPK=<jsonl>: per-step top-4 raw logits + top-2 margin
        # (src/neurobrix/project guidelines §8) - the measuring tool for a greedy
        # cross-engine token divergence: near-tie vs large-margin flip.
        # Mirrored in triton/generator.py; records pair by (engine, step).
        _topk_path = os.environ.get("NBX_DECODE_TOPK")
        if _topk_path:
            import json as _json
            _row = logits.reshape(-1, logits.shape[-1])[0].detach().float()
            _top = torch.topk(_row, 4)
            _vals = [float(x) for x in _top.values]
            with open(_topk_path, "a", encoding="utf-8") as _tf:
                _json.dump({"engine": "torch", "step": int(step_idx),
                            "ids": [int(i) for i in _top.indices],
                            "vals": [round(v, 6) for v in _vals],
                            "margin12": round(_vals[0] - _vals[1], 6)}, _tf)
                _tf.write("\n")

        # Sample using configured sampler
        # Sampler handles temperature, top-k, top-p, repetition penalty
        if self.constraint is not None:      # the Triton engine's same mask, torch-side
            from neurobrix.core.state.constraint import allowed_tokens, step_mask
            allowed = allowed_tokens(step_mask(self.constraint, logits.shape[-1]), logits.shape[-1])
            logits = logits.masked_fill(~torch.from_numpy(allowed).to(logits.device), float("-inf"))
        next_token = self._sampler(logits, input_ids=context_ids, generated_ids=self._presence_context(logits.device))
        self._remember(next_token)
        return next_token

    def commit(self, next_token: torch.Tensor, step_idx: int, token_id: Optional[int] = None) -> bool:
        """Take the sampled token: read it (`token_id` when the flow already read it back), advance the constraint,
        record it and say whether generation is done (EOS, the length bound or a requested stop)."""
        if token_id is None:
            token_id = int(next_token.squeeze().item())
        if self.constraint is not None:
            self.constraint.advance(token_id)
        self._state.generated_tokens.append(token_id)
        self._state.step_idx = step_idx

        # Check for EOS
        if token_id in self._eos_ids:
            self._state.is_done = True

        # Check for max tokens
        if len(self._state.generated_tokens) >= self.max_tokens:
            self._state.is_done = True

        # The stop seam (Studio request 3): a stop requested by the daemon's
        # control path ends the loop here, as if the length bound were reached
        # - the flow returns the tokens produced so far. stdlib-only (R33).
        if not self._state.is_done and decode_stop.requested(len(self._state.generated_tokens)):
            self._state.is_done = True

        prog_path = os.environ.get("NBX_DECODE_PROGRESS")
        if prog_path:
            # Documented diagnostic (src/neurobrix/project guidelines §8): buffer-immune
            # per-token decode trajectory with wall-clock, for pace measurement
            # on long/offloaded decodes. Default-off, zero hot-path cost.
            with open(prog_path, "a", encoding="utf-8") as pf:
                pf.write(f"t={time.time():.3f} step={step_idx} "
                         f"n={len(self._state.generated_tokens)} "
                         f"last={token_id} done={self._state.is_done}\n")

        # In-process sibling of the file diagnostic above (same event, same
        # site): feeds the daemon's streaming RPC for real-TTFT measurement.
        decode_progress.emit(step_idx, len(self._state.generated_tokens),
                             token_id, self._state.is_done)

        return self._state.is_done

    def get_generated_tokens(self) -> torch.Tensor:
        """
        Get all generated tokens as tensor.

        Returns:
            Tensor [num_tokens] with generated token IDs
        """
        return torch.tensor(
            self._state.generated_tokens,
            dtype=torch.long,
            device=self._state.device
        )

    def generated_since(self, count: int) -> List[int]:
        """The tokens generated after the first `count`."""
        return self._state.generated_tokens[count:]

    @property
    def is_done(self) -> bool:
        """Check if generation is complete."""
        return self._state.is_done

    @property
    def num_generated(self) -> int:
        """Number of tokens generated so far."""
        return len(self._state.generated_tokens)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "AutoregressiveGenerator":
        """Create generator from NBX config."""
        return cls(config)


class VQImageGenerator(AutoregressiveGenerator):
    """
    Specialized generator for VQ-based image generation.

    Extends AutoregressiveGenerator with:
    - Image size -> token count calculation
    - Codebook configuration
    - Image token grid management

    Used by models like Janus, LlamaGen, etc.
    """

    # VQ-specific configuration
    image_size: int
    patch_size: int
    codebook_size: int
    codebook_dim: int

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize VQ image generator.

        Args:
            config: Dict with:
                - image_size: Target image size in pixels
                - patch_size: VQ patch size (typically 16)
                - codebook_size: Number of VQ codes (vocab_size)
                - codebook_dim: Dimension of VQ embeddings
                - Plus all AutoregressiveGenerator params
        """
        # VQ-specific params - required by contract (no model defaults)
        from neurobrix.core.config.container_contract import read_count
        self.image_size = read_count(config, "image_size", where="VQImageGenerator config")
        self.patch_size = read_count(config, "patch_size", where="VQImageGenerator config")
        self.codebook_size = read_count(config, "codebook_size", where="VQImageGenerator config")
        self.codebook_dim = read_count(config, "codebook_dim", where="VQImageGenerator config")

        # Calculate token count from image size
        num_patches = self.image_size // self.patch_size
        max_tokens = num_patches * num_patches
        config["max_tokens"] = max_tokens
        config["vocab_size"] = self.codebook_size

        # Initialize base generator
        super().__init__(config)


    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "VQImageGenerator":
        """Create generator from NBX config."""
        return cls(config)
