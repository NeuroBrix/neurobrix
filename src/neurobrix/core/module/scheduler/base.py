"""What the two branches' steppers share without a tensor: the solver they apply, its schedule and its position.

Each branch has one stepper (`neurobrix.pytorch.core.module.scheduler.stepper`, `neurobrix.triton.scheduler.stepper`):
it applies the solver's `StepPlan` to its own tensors and keeps the few a multistep solver reads again."""
from __future__ import annotations
import logging
import numpy as np

log = logging.getLogger(__name__)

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

    def set_custom_schedule(self, sigmas, timesteps) -> None:
        self.solver.set_custom_schedule(sigmas, timesteps)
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

    def snapshot_state(self) -> dict:
        """Snapshot mutable stepper and solver position without copying device tensors."""
        return {
            "history": list(self._history),
            "last_sample": self._last_sample,
            "last_noise": self._last_noise,
            "solver_ckpt": self.solver.checkpoint(),
        }

    def restore_state_snapshot(self, snap: Mapping[str, Any]) -> None:
        """Restore stepper and solver state captured by `snapshot_state`."""
        self._history = list(snap["history"])
        self._last_sample = snap["last_sample"]
        self._last_noise = snap["last_noise"]
        self.solver.restore(snap["solver_ckpt"])




def linear_quadratic_sigmas(
    num_steps: int,
    table_steps: int = 1000,
    first_time: float = 0.999,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact `linear_quadratic` schedule (`dpm_solver.py:855-885`) in strict `float32`.
    Returns `(sigmas_len_N_plus_1_f32, timesteps_len_N_int64)`."""
    n = int(num_steps)
    if n < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps!r}")
    ts = int(table_steps)
    if ts == 1:
        table = np.array([1.0], dtype=np.float32)
    else:
        s32, e32 = np.float32(1.0), np.float32(0.0)
        step32 = np.float32(e32 - s32) / np.float32(ts - 1)
        idx = np.arange(ts)
        half = ts // 2
        table = np.where(
            idx < half,
            (np.float64(s32) + idx.astype(np.float32).astype(np.float64) * np.float64(step32)).astype(np.float32),
            (np.float64(e32) - (ts - 1 - idx).astype(np.float32).astype(np.float64) * np.float64(step32)).astype(np.float32),
        )
    k = (n + 1) // 2
    m = n + 1 - k
    head = table[:k]
    i_arr = np.arange(1, m + 1, dtype=np.float32)
    tail = table[k] - (i_arr * i_arr) / np.float32(m * m) * table[k]
    tail[-1] = np.float32(0.0)
    sigmas = (np.concatenate([head, tail]).astype(np.float32) * np.float32(first_time)).astype(np.float32)
    timesteps = np.trunc(sigmas[:-1] * np.float32(1000.0)).astype(np.int64)
    return sigmas, timesteps


def resolve_step_spacing(
    defaults: Mapping[str, Any],
    resolved: Mapping[str, Any],
    *,
    scheduler_name: str,
    num_steps: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Resolve `generation.step_spacings` (`scheduler` or `linear_quadratic`). Returns `(sigmas, timesteps)` for
    `linear_quadratic`, or None when using the scheduler's own spacing."""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    sp = defaults.get("step_spacings")
    req = resolved.get("global.step_spacing")
    if not isinstance(sp, Mapping):
        if req and req != "scheduler":
            raise ContractRefusal(f"ZERO FALLBACK: container declares no `generation.step_spacings` for --step-spacing {req!r}.")
        return None
    extra_sp = set(sp) - {"default", "linear_quadratic", "source"}
    if extra_sp:
        raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra_sp)} in runtime/defaults.json step_spacings.")
    choice = str(req) if req is not None else read_fact(sp, "default", where="runtime/defaults.json step_spacings", kind=str)
    if choice == "scheduler":
        return None
    if choice != "linear_quadratic":
        raise ContractRefusal(f"ZERO FALLBACK: unknown --step-spacing {choice!r}; expected 'scheduler' or 'linear_quadratic'.")
    lq = sp.get("linear_quadratic")
    if not isinstance(lq, Mapping):
        raise ContractRefusal("ZERO FALLBACK: container declares no `step_spacings.linear_quadratic`.")
    wlq = "runtime/defaults.json step_spacings.linear_quadratic"
    extra_lq = set(lq) - {"schedulers", "table_steps", "first_time", "source"}
    if extra_lq:
        raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra_lq)} in {wlq}.")
    schedulers = list(read_fact(lq, "schedulers", where=wlq, kind=list))
    t_steps = read_fact(lq, "table_steps", where=wlq, kind=int)
    f_time = float(read_fact(lq, "first_time", where=wlq, kind=float))
    if schedulers and scheduler_name and scheduler_name not in schedulers:
        log.info("step_spacing 'linear_quadratic' is not supported by scheduler %r (supported: %s); using 'scheduler'.", scheduler_name, schedulers)
        return None
    return linear_quadratic_sigmas(num_steps, t_steps, f_time)
