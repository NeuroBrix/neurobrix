"""What the two branches' steppers share without a tensor: the solver they apply, its schedule and its position.

Each branch has one stepper (`neurobrix.pytorch.core.module.scheduler.stepper`, `neurobrix.triton.scheduler.stepper`):
it applies the solver's `StepPlan` to its own tensors and keeps the few a multistep solver reads again."""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

from neurobrix.core.module.scheduler.solver import Solver, StepPlan


class StepperBase:

    def __init__(self, solver: Solver):
        self.solver = solver
        self._forget()

    def _forget(self) -> None:
        self._history: List[Any] = []             # the converted predictions of the steps before, newest first
        self._last_sample: Any = None
        self._last_noise: Any = None

    @property
    def num_train_timesteps(self) -> int:
        return self.solver.num_train_timesteps

    @property
    def noise_dtype(self) -> str:
        """The dtype the creator draws the starting noise in."""
        return self.solver.facts["noise_dtype"]

    @property
    def latents_dtype(self) -> str:
        """The dtype the creator holds the latents in, from the starting noise to the last step."""
        return self.solver.facts["latents_dtype"]

    @property
    def shift_frames_pointer(self) -> Optional[str]:
        return self.solver.shift_frames_pointer

    @property
    def timesteps(self) -> List[float]:
        return self.solver.timesteps

    @property
    def init_noise_sigma(self) -> float:
        return self.solver.init_noise_sigma

    def set_timesteps(self, num_steps: int, *, image_seq_len: Optional[int] = None,
                      frames: Optional[int] = None) -> None:
        self.solver.set_timesteps(num_steps, image_seq_len=image_seq_len, frames=frames)
        self._forget()

    def set_begin_index(self, index: int) -> None:
        self.solver.set_begin_index(index)
        self._forget()

    def _keep(self, plan: StepPlan, terms: Mapping[str, Any]) -> None:
        """What the next steps read of this one: its converted prediction, and the latents its prediction was made for
        (the corrected ones when the solver corrects them)."""
        if self.solver.history and plan.converted is not None:
            self._history = [terms["m0"], *self._history][:self.solver.history]
        if self.solver.keeps_last_sample:
            self._last_sample = terms["sample"]
        if self.solver.keeps_last_noise and "noise" in terms:
            self._last_noise = terms["noise"]
        self.solver.advance()

    def _terms(self, sample: Any, output: Any) -> Mapping[str, Any]:
        """The tensors the plan of the current step names."""
        terms = {"sample": sample, "output": output, "last_sample": self._last_sample, "last_noise": self._last_noise}
        terms.update({f"m{k}": m for k, m in enumerate(self._history, start=1)})
        return terms

    def noise_blend(self) -> Tuple[float, float]:
        return self.solver.noise_blend()
