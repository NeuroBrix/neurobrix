"""Triton Autoregressive Generator - zero torch dependency.

Ported from pytorch/core/module/autoregressive/generator.py.
Drives token-by-token generation using NBXTensor + Triton samplers.
"""

import os
import time

import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from neurobrix import decode_progress, decode_stop
from nbxtensor import DType, Tensor

from .samplers import CombinedSampler


@dataclass
class GenerationState:
    """State container for autoregressive generation."""
    generated_tokens: List[int] = field(default_factory=list)
    step_idx: int = 0
    is_done: bool = False
    device_idx: int = 0


class TritonGenerator:
    """Token-by-token generation loop with Triton samplers.

    Ported from AutoregressiveGenerator. Same interface, NBXTensor throughout.
    """
    constraint = None       # the request's decode constraint (core/state/constraint.py), set by the flow

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_tokens: int = config["max_tokens"]
        self.temperature: float = config["temperature"]
        self.top_p: float = config["top_p"]
        self.top_k: int = config["top_k"]
        self.repetition_penalty: float = config["repetition_penalty"]
        self.eos_token_id = config.get("eos_token_id")
        self.pad_token_id: Optional[int] = config.get("pad_token_id")
        # defaults.json is vendor-faithful: eos_token_id may be a single id
        # or a list of ids (e.g. <|im_end|> + <|endoftext|>). Normalize once;
        # the stop check is a membership test.
        _eos = self.eos_token_id
        if isinstance(_eos, (list, tuple)):
            self._eos_ids = frozenset(int(t) for t in _eos)
        elif _eos is not None:
            self._eos_ids = frozenset((int(_eos),))
        else:
            self._eos_ids = frozenset()
        self._prompt_ids: List[int] = []
        self._seen: Optional[set] = None            # distinct ids the repetition penalty has seen (`_penalty_context`)
        self._seen_generated = 0
        self._state = GenerationState()
        self._sampler = self._create_sampler()

    def _create_sampler(self) -> CombinedSampler:
        return CombinedSampler({
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_tokens_to_keep": 1,
            "repetition_penalty": self.repetition_penalty,
        })

    def set_generation_params(self, device_idx: int):
        """The device the generation runs on (the flow sets it once the plan placed the component); the sampling
        parameters are read from the config at construction."""
        self._state.device_idx = device_idx

    def set_prompt_ids(self, prompt_ids: List[int]):
        self._prompt_ids = prompt_ids
        self._seen = None

    def _penalty_context(self) -> Optional[List[int]]:
        """The token ids the repetition penalty reads this step: None when there is no penalty (nothing is built or
        uploaded), else the DISTINCT ids of the prompt and of what was generated, kept as a set that grows by one id a
        step instead of the whole sequence being rebuilt. The penalty acts once per distinct id, so this is the same
        logits as reading the full sequence, bit for bit."""
        if self.repetition_penalty == 1.0:
            return None
        if self._seen is None:
            self._seen = set(self._prompt_ids)
            self._seen_generated = 0
        generated = self._state.generated_tokens
        self._seen.update(generated[self._seen_generated:])
        self._seen_generated = len(generated)
        return sorted(self._seen) or None

    def reset(self):
        self._state = GenerationState(device_idx=self._state.device_idx)
        self._seen = None

    def __iter__(self) -> Iterator[int]:
        self.reset()
        from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
        for step_idx in range(decode_bound(self.max_tokens)):
            if self._state.is_done:
                break
            self._state.step_idx = step_idx
            yield step_idx

    def step(self, logits: Tensor, step_idx: int) -> Tuple[Tensor, bool]:
        """Sample the next token from the logits and take it (`sample`, then `commit`): (next_token_tensor, is_done)."""
        next_token = self.sample(logits, step_idx)
        return next_token, self.commit(next_token, step_idx)

    def sample(self, logits: Tensor, step_idx: int) -> Tensor:
        """The next token, sampled on the logits' device and left there: nothing is read back to the host, so a flow
        may queue the next step before it reads the token (`commit`). `logits`: [batch, vocab] or [batch, seq, vocab]."""
        if logits.ndim == 3:
            # [batch, seq, vocab] → [batch, vocab] - take last position
            logits = logits.select(1, logits.shape[1] - 1)
        elif logits.ndim != 2:
            raise ValueError(f"Expected logits [batch, vocab] or [batch, seq, vocab], "
                             f"got {logits.shape}")
        # The sampler computes in fp32 from end to end - penalties, temperature, sort, draw - as vLLM does
        # (`logits.to(torch.float32)` before any processing; the owner, 2026-10-26 19:21): the logits are read at
        # their width ONCE here, whatever the head stored (fp16 under the precision contract, bf16 on bf16
        # hardware), and never re-encoded in half. Cost: vocab x 4 bytes per step.
        # A pure greedy step (no temperature, no penalty, no constraint, no diagnostic) is an argmax, which reads the
        # logits at the width they have: widening to fp32 is exact and monotonic, the first of equal maxima wins in
        # every width, so the cast would change no token and costs vocab x 4 bytes a step.
        _topk_path = os.environ.get("NBX_DECODE_TOPK")
        pure_greedy = (self.temperature <= 0 and self.repetition_penalty == 1.0 and self.constraint is None
                       and not _topk_path)
        if logits.nbx_dtype != DType.float32 and not pure_greedy:
            logits = logits.to(DType.float32)

        # The context ids of the repetition penalty (None, and nothing uploaded, without one)
        context_ids = self._penalty_context()

        # NBX_DECODE_TOPK diagnostic - mirror of the compiled generator
        # (numpy at the diagnostic boundary, R33-safe).
        if _topk_path:
            import json as _json
            _row = np.asarray(logits.numpy(), dtype=np.float64).reshape(-1, logits.shape[-1])[0]
            _idx = np.argsort(-_row)[:4]
            _vals = [float(_row[i]) for i in _idx]
            with open(_topk_path, "a", encoding="utf-8") as _tf:
                _json.dump({"engine": "triton", "step": int(step_idx),
                            "ids": [int(i) for i in _idx],
                            "vals": [round(v, 6) for v in _vals],
                            "margin12": round(_vals[0] - _vals[1], 6)}, _tf)
                _tf.write("\n")

        if self.constraint is not None:      # the tokens the constraint disallows at -inf before the sampler reads them
            from nbxtensor import apply_token_bitmask
            from neurobrix.core.state.constraint import step_mask
            logits = logits.contiguous()
            words = step_mask(self.constraint, int(logits.shape[-1]))
            apply_token_bitmask(logits, np.broadcast_to(words, (int(logits.shape[0]), words.shape[-1])))
        return self._sampler(logits, input_ids=context_ids)

    def commit(self, next_token: Tensor, step_idx: int, token_id: Optional[int] = None) -> bool:
        """Take the sampled token: read it (`token_id` when the flow already read it back), advance the constraint,
        record it and say whether generation is done (EOS, the length bound or a requested stop)."""
        if token_id is None:
            token_id = int(next_token.item())
        if self.constraint is not None:
            self.constraint.advance(token_id)
        self._state.generated_tokens.append(token_id)
        self._state.step_idx = step_idx

        if token_id in self._eos_ids:
            self._state.is_done = True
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
        # decode_progress is stdlib-only (R33-safe).
        decode_progress.emit(step_idx, len(self._state.generated_tokens),
                             token_id, self._state.is_done)

        return self._state.is_done

    def get_generated_tokens(self) -> List[int]:
        """Return generated token IDs as Python list."""
        return list(self._state.generated_tokens)

    @property
    def is_done(self) -> bool:
        return self._state.is_done

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TritonGenerator":
        return cls(config)
