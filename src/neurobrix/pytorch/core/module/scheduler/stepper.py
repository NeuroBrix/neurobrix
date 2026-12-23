"""The PyTorch branch's diffusion stepper: the plan of the container's solver (`core.module.scheduler.solver`) applied
to torch tensors. The Triton branch's twin is `neurobrix.triton.scheduler.stepper`."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from neurobrix.core.module.scheduler.base import StepperBase
from neurobrix.core.module.scheduler.solver import Solver, Weights
from neurobrix.pytorch import run_stream
from neurobrix.pytorch.rng_pin import pinned_normal, pinned_seed


def _combined(weights: Weights, terms: Mapping[str, torch.Tensor]) -> torch.Tensor:
    total = None
    for name, weight in weights.items():
        part = terms[name] if weight == 1.0 else terms[name] * weight
        total = part if total is None else total + part
    return total


def _normal(shape: Sequence[int], dtype: torch.dtype, like: torch.Tensor) -> torch.Tensor:
    """A step's noise, placed as `like`: the pinned stream both branches draw from (NBX_FORCE_RAND_SEED), else the next
    draw of the run's stream (the creator's one generator, continued) in `dtype`, the latents' own."""
    drawn = (torch.from_numpy(pinned_normal(tuple(shape))) if pinned_seed() is not None
             else run_stream.next_normal(shape, dtype))
    return drawn.to(device=like.device, dtype=like.dtype)


class SchedulerStepper(StepperBase):

    def __init__(self, solver: Solver):
        super().__init__(solver)
        self._dtype = getattr(torch, solver.dtype.name)

    def scale_model_input(self, sample: torch.Tensor) -> torch.Tensor:
        """The latents as the denoiser reads them at the current step."""
        scale = self.solver.input_scale()
        return sample if scale == 1.0 else (sample.to(self._dtype) * scale).to(sample.dtype)

    def step(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        """The latents of the next step, in the dtype of `sample`; the arithmetic runs in the solver's own dtype."""
        plan = self.solver.plan()
        var_raw = None
        out_t = model_output.to(self._dtype)
        if getattr(self.solver, "keeps_variance", False):
            axis = 2 if sample.dim() == 3 else 1
            c = int(sample.shape[axis])
            if int(out_t.shape[axis]) == 2 * c:
                var_raw = out_t.narrow(axis, c, c)
                out_t = out_t.narrow(axis, 0, c)
        terms: Dict[str, Any] = dict(self._terms(sample.to(self._dtype), out_t))
        if plan.converted is not None:
            converted = _combined(plan.converted, terms)
            if plan.clip is not None:
                converted = converted.clamp(-plan.clip, plan.clip)
            # a prediction kept for later steps is the stepper's own: the denoiser may write over its output
            terms["m0"] = converted.clone() if self.solver.history and converted is terms["output"] else converted
        if plan.corrected is not None:
            terms["sample"] = _combined(plan.corrected, terms)
        for _ in range(plan.draws):
            _bs = getattr(self, "batch_slice", None)
            if _bs is not None and _bs[0] > 1:
                _full_n = _normal((_bs[0], *sample.shape[1:]), sample.dtype, terms["sample"])
                terms["noise"] = _full_n.narrow(0, _bs[1], 1)
            elif getattr(self.solver, "noise_batch", None) == "pair":
                _pair_n = _normal((int(sample.shape[0]) * 2, *sample.shape[1:]), sample.dtype, terms["sample"])
                terms["noise"] = _pair_n.narrow(0, 0, int(sample.shape[0]))
            else:
                terms["noise"] = _normal(sample.shape, sample.dtype, terms["sample"])
        if plan.learned_var is not None and var_raw is not None and "noise" in terms:
            min_log, max_log = plan.learned_var
            frac = (var_raw + 1.0) * 0.5
            std = torch.exp(0.5 * (frac * max_log + (1.0 - frac) * min_log))
            terms["noise"] = terms["noise"] * std
        following = _combined(plan.prev, terms).to(sample.dtype)
        self._keep(plan, terms)
        return following

    def add_noise(self, clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """`clean` latents noised to the current step."""
        kept, noised = self.noise_blend()
        return (clean.to(self._dtype) * kept + noise.to(self._dtype) * noised).to(clean.dtype)

    def checkpoint_state(self) -> Optional[Dict[str, Any]]:
        """What a cut run needs to continue as if it had not been, as numbers and numpy arrays; None when it cannot."""
        if not self.solver.resumable:
            return None
        held = {"history": [m.detach().cpu().numpy() for m in self._history]}
        if self._last_sample is not None:
            held["last_sample"] = self._last_sample.detach().cpu().numpy()
        return {**self.solver.checkpoint(), **held}

    def restore_state(self, state: Mapping[str, Any], like: torch.Tensor) -> None:
        """Continue from `checkpoint_state`'s numbers, the tensors on the device of the latents `like`."""
        self.solver.restore(state)
        self._history = [torch.from_numpy(m).to(like.device) for m in state["history"]]
        last = state.get("last_sample")
        self._last_sample = None if last is None else torch.from_numpy(last).to(like.device)
