"""The solvers of the diffusion loops, without a tensor: their tables, their timesteps, and for each step the weights
of its linear combinations. Each branch's stepper applies a `StepPlan` to its own tensors, so the two branches step by
one definition of every solver.

A step reads and writes these terms:
- `sample`: the latents the step starts from; `output`: the denoiser's prediction for them;
- `m0`: the prediction converted to what the solver integrates (the clean sample, or the noise); `m1`, `m2`...: the
  converted predictions of the steps before, newest first;
- `last_sample`: the latents the previous step started from (UniPC's corrector); `noise`: a standard normal draw.

The tables are computed in float64 and held in the dtype the creator keeps them in (`scheduler_state_dtype`), and the
weights are computed from them in that dtype. The formulas are the creators' and those of diffusers 0.38
(`schedulers/scheduling_*.py`), named at each class."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from neurobrix.core.module.scheduler import config as decl
from neurobrix.core.module.scheduler.flow import flow_euler

Weights = Dict[str, float]


class StepPlan(NamedTuple):
    """One step: `m0` from `converted` (None: the solver integrates the prediction itself), clamped to +-`clip`; then
    `sample` replaced by `corrected` when there is one; then the next latents, `prev`. `draws` normal draws are taken
    from the run's stream, the last one is `noise`."""
    prev: Weights
    converted: Optional[Weights] = None
    corrected: Optional[Weights] = None
    clip: Optional[float] = None
    draws: int = 0
    learned_var: Optional[Tuple[float, float]] = None


def beta_table(facts: Mapping[str, Any]) -> np.ndarray:
    """The training betas of the declared schedule, in float64."""
    steps, start, end = facts["num_train_timesteps"], facts["beta_start"], facts["beta_end"]
    if facts.get("trained_betas") is not None:
        return np.asarray(facts.get("trained_betas"), dtype=np.float64)
    schedule = facts["beta_schedule"]
    if schedule == "linear":
        return np.linspace(start, end, steps)
    if schedule == "scaled_linear":
        return np.linspace(start ** 0.5, end ** 0.5, steps) ** 2
    if schedule == "sigmoid":
        return (end - start) / (1.0 + np.exp(-np.linspace(-6.0, 6.0, steps))) + start
    bar = np.cos((np.arange(steps + 1) / steps + 0.008) / 1.008 * math.pi / 2) ** 2      # squaredcos_cap_v2
    return np.minimum(1.0 - bar[1:] / bar[:-1], 0.999)


def alphas_cumprod_table(facts: Mapping[str, Any]) -> np.ndarray:
    """The cumulated alphas in float64, with the CogVideoX signal-to-noise shift when the class has one and the rescale
    to a zero terminal signal-to-noise (arXiv:2305.08891, algorithm 1) when the container asks for it."""
    bar = np.cumprod(1.0 - beta_table(facts))
    if "snr_shift_scale" in facts:
        scale = facts["snr_shift_scale"]
        bar = bar / (scale + (1.0 - scale) * bar)
    if facts.get("rescale_betas_zero_snr", False):
        root = np.sqrt(bar)
        bar = ((root - root[-1]) * (root[0] / (root[0] - root[-1]))) ** 2
    return bar


def _x0_weights(prediction: str, alpha: Any, sigma: Any) -> Weights:
    """The clean sample from the prediction, on a variance-preserving pair (alpha, sigma)."""
    if prediction == "epsilon":
        return _weights(sample=1.0 / alpha, output=-sigma / alpha)
    if prediction == "v_prediction":
        return _weights(sample=alpha, output=-sigma)
    return {"output": 1.0}


def _eps_weights(prediction: str, alpha: Any, sigma: Any) -> Weights:
    """The noise from the prediction, on a variance-preserving pair (alpha, sigma)."""
    if prediction == "epsilon":
        return {"output": 1.0}
    if prediction == "v_prediction":
        return _weights(sample=sigma, output=alpha)
    return _weights(sample=1.0 / sigma, output=-alpha / sigma)


def _number(value: Any) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def _weights(**terms: Any) -> Weights:
    return {name: _number(value) for name, value in terms.items()}


def _differences(base: Any, integral: Any, coefs: List[Any], first: int) -> Weights:
    """`base * m<first>` plus `integral` times the sum of `coefs[k] * (m<first+k+1> - m<first>)`."""
    terms = {f"m{first + k + 1}": _number(integral * c) for k, c in enumerate(coefs)}
    return {f"m{first}": _number(base) - sum(terms.values()), **terms}


class Solver:
    """A run's schedule and its position in it. `set_timesteps` draws the schedule, `plan` gives the current step,
    `advance` moves to the next one."""

    #: converted predictions of earlier steps a step may read
    history = 0
    #: a step reads the latents the previous one started from
    keeps_last_sample = False
    keeps_last_noise = False
    keeps_variance = False
    #: a cut run can be continued from the numbers `checkpoint` holds (a solver that draws noise cannot: the state of
    #: the run's random stream is not in them)
    resumable = True

    def __init__(self, facts: Mapping[str, Any], where: str):
        self.facts, self.where = facts, where
        self.dtype = np.dtype(facts["scheduler_state_dtype"])
        self.num_train_timesteps: int = facts["num_train_timesteps"]
        self._all: Optional[np.ndarray] = None
        self._begin = self._index = 0

    # -- the schedule -----------------------------------------------------------------------------------------------

    def set_timesteps(self, num_steps: int, *, image_seq_len: Optional[int] = None,
                      frames: Optional[int] = None) -> None:
        num_steps = int(num_steps)
        if num_steps < 1:
            raise ValueError(f"a diffusion run takes at least one step, got {num_steps}")
        self._all = np.asarray(self._draw(num_steps, image_seq_len, frames), dtype=self.dtype)
        self._begin = self._index = 0

    def set_custom_schedule(self, sigmas: np.ndarray, timesteps: np.ndarray) -> None:
        """Install an explicit `(sigmas[N+1], timesteps[N])` schedule (e.g. video `linear_quadratic`)."""
        self._hold(np.asarray(sigmas[:-1], dtype=self.dtype), np.asarray(sigmas[-1], dtype=self.dtype))
        self._all = np.asarray(timesteps, dtype=self.dtype)
        self._begin = self._index = 0

    def _draw(self, num_steps: int, image_seq_len: Optional[int], frames: Optional[int]) -> np.ndarray:
        raise NotImplementedError

    @property
    def shift_frames_pointer(self) -> Optional[str]:
        """The runtime pointer of the latent frame count, when the schedule's shift reads one."""
        return None

    @property
    def timesteps(self) -> List[float]:
        """The raw timesteps still to run from the first one, in [0, num_train_timesteps]."""
        return [float(t) for t in self._drawn()[self._begin:]]

    def _drawn(self) -> np.ndarray:
        if self._all is None:
            raise RuntimeError(f"{type(self).__name__}: set_timesteps() comes before the first step")
        return self._all

    def set_begin_index(self, index: int) -> None:
        """Start at step `index` of the schedule (an image or a video is given with a strength below one); at its length,
        no step is left to run."""
        count = len(self._drawn())
        if not 0 <= int(index) <= count:
            raise ValueError(f"begin index {index} out of range for {count} timesteps")
        self._begin = self._index = int(index)

    # -- the steps --------------------------------------------------------------------------------------------------

    @property
    def done(self) -> int:
        """Steps already taken in this run."""
        return self._index - self._begin

    def plan(self) -> StepPlan:
        if self._index >= len(self._drawn()):
            raise RuntimeError(f"{type(self).__name__}: every one of the {len(self._all)} steps is already taken")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return self._plan(self._index)

    def _plan(self, i: int) -> StepPlan:
        raise NotImplementedError

    def advance(self) -> None:
        self._index += 1

    def set_probe_offset(self, offset: int) -> None:
        self._index = self._begin + int(offset)

    @property
    def init_noise_sigma(self) -> float:
        """What a standard normal draw is multiplied by to be this schedule's first latents."""
        return 1.0

    def input_scale(self) -> float:
        """What the latents are multiplied by before the denoiser reads them at the current step."""
        return 1.0

    def noise_blend(self) -> Tuple[float, float]:
        """(weight of clean latents, weight of noise) of latents noised to the current step."""
        raise NotImplementedError

    def checkpoint(self) -> Dict[str, int]:
        return {"step": self._index}

    def restore(self, state: Mapping[str, Any]) -> None:
        step = int(state["step"])
        if not self._begin <= step <= len(self._drawn()):
            raise ValueError(f"the checkpoint is at step {step} of a schedule of {len(self._all)}")
        self._index = step


# -- the walks on the cumulated alphas: DDIM and the two CogVideoX classes -------------------------------------------

class _AlphaWalk(Solver):

    def __init__(self, facts: Mapping[str, Any], where: str):
        super().__init__(facts, where)
        self.alphas_cumprod = alphas_cumprod_table(facts).astype(self.dtype)
        self._final = np.ones(1, self.dtype) if facts["set_alpha_to_one"] else self.alphas_cumprod[:1]

    def _draw(self, num_steps, image_seq_len, frames):
        self._stride = self.num_train_timesteps // num_steps
        total, spacing = self.num_train_timesteps, self.facts["timestep_spacing"]
        if spacing == "linspace":
            return np.linspace(0, total - 1, num_steps).round()[::-1]
        if spacing == "leading":
            return (np.arange(0, num_steps) * self._stride).round()[::-1] + self.facts["steps_offset"]
        return np.arange(total, 0, -total / num_steps).round() - 1

    def _bar(self, timestep: int) -> np.ndarray:
        return self.alphas_cumprod[timestep:timestep + 1]

    def _pair(self, i: int) -> Tuple[np.ndarray, np.ndarray, int]:
        """The cumulated alpha of step `i`, the one it steps to, and that one's timestep (negative: the end)."""
        t = int(self._all[i])
        to = t - self._stride
        return self._bar(t), (self._bar(to) if to >= 0 else self._final), to

    def noise_blend(self):
        bar = self._bar(int(self._drawn()[self._index]))
        return _number(np.sqrt(bar)), _number(np.sqrt(1 - bar))


class DDIM(_AlphaWalk):
    """DDIMScheduler (arXiv:2010.02502, formulas 12 and 16)."""

    def __init__(self, facts, where):
        super().__init__(facts, where)
        self.resumable = facts["eta"] == 0.0

    def _plan(self, i):
        bar, to, _ = self._pair(i)
        prediction, eta = self.facts["prediction_type"], self.facts["eta"]
        alpha, sigma = np.sqrt(bar), np.sqrt(1 - bar)
        deviation = eta * np.sqrt((1 - to) / (1 - bar) * (1 - bar / to))
        direction = np.sqrt(1 - to - deviation ** 2)
        prev = {"m0": _number(np.sqrt(to)),
                **{k: _number(direction * w) for k, w in _eps_weights(prediction, alpha, sigma).items()}}
        if eta:
            prev["noise"] = _number(deviation)
        return StepPlan(prev, converted=_x0_weights(prediction, alpha, sigma), draws=1 if eta else 0,
                        clip=self.facts["clip_sample_range"] if self.facts["clip_sample"] else None)


class CogVideoXDDIM(_AlphaWalk):
    """CogVideoXDDIMScheduler."""

    def _plan(self, i):
        bar, to, _ = self._pair(i)
        a = np.sqrt((1 - to) / (1 - bar))
        return StepPlan(_weights(sample=a, m0=np.sqrt(to) - np.sqrt(bar) * a),
                        converted=_x0_weights(self.facts["prediction_type"], np.sqrt(bar), np.sqrt(1 - bar)))


class CogVideoXDPM(_AlphaWalk):
    """CogVideoXDPMScheduler: a second-order step in the clean sample with fresh noise. Its creator draws one noise for
    the first-order step it always computes and another for the second-order step that replaces it."""

    history, resumable = 1, False

    @staticmethod
    def _log_snr(bar):
        return np.log(np.sqrt(bar / (1 - bar)))

    def _plan(self, i):
        bar, to, to_timestep = self._pair(i)
        h = self._log_snr(to) - self._log_snr(bar)
        keep = np.sqrt((1 - to) / (1 - bar)) * np.exp(-h)
        pull = -np.expm1(-2 * h) * np.sqrt(to)
        noise = np.sqrt(1 - to) * np.sqrt(1 - np.exp(-2 * h))
        converted = _x0_weights(self.facts["prediction_type"], np.sqrt(bar), np.sqrt(1 - bar))
        if self.done == 0 or to_timestep < 0:
            return StepPlan(_weights(sample=keep, m0=pull, noise=noise), converted=converted, draws=1)
        half = h / (2 * (self._log_snr(bar) - self._log_snr(self._bar(int(self._all[i - 1])))))      # 1 / (2 r)
        return StepPlan(_weights(sample=keep, m0=pull * (1 + half), m1=-pull * half, noise=noise),
                        converted=converted, draws=2)


# -- the walks on the sigmas -----------------------------------------------------------------------------------------

class _SigmaWalk(Solver):
    """A schedule of sigmas, the last of them the level the run ends at."""

    sigmas: np.ndarray

    def _sigma(self, i: int) -> np.ndarray:
        return self.sigmas[i:i + 1]

    def _hold(self, sigmas: np.ndarray, end: float) -> None:
        self.sigmas = np.append(sigmas, end).astype(self.dtype)


class _TrainSigmas(_SigmaWalk):
    """The sigmas read in the table of the training schedule."""

    def __init__(self, facts, where):
        super().__init__(facts, where)
        bar = alphas_cumprod_table(facts)
        if facts.get("rescale_betas_zero_snr", False):
            bar[-1] = 2.0 ** -24                  # the creators' own stand-in: the first sigma stays finite
        self._train = np.sqrt((1 - bar) / bar)

    def _read(self, timesteps: np.ndarray) -> np.ndarray:
        return np.interp(timesteps, np.arange(len(self._train)), self._train)


class EulerAncestral(_TrainSigmas):
    """EulerAncestralDiscreteScheduler."""

    resumable = False

    def _draw(self, num_steps, image_seq_len, frames):
        total, spacing = self.num_train_timesteps, self.facts["timestep_spacing"]
        if spacing == "linspace":
            timesteps = np.linspace(0, total - 1, num_steps)[::-1]
        elif spacing == "leading":
            timesteps = (np.arange(0, num_steps) * (total // num_steps)).round()[::-1] + self.facts["steps_offset"]
        else:
            timesteps = np.arange(total, 0, -total / num_steps).round() - 1
        self._hold(self._read(timesteps), 0.0)
        return timesteps

    @property
    def init_noise_sigma(self):
        self._drawn()
        top = self.sigmas.max()
        return _number(top if self.facts["timestep_spacing"] != "leading" else np.sqrt(top ** 2 + 1))

    def input_scale(self):
        self._drawn()
        return _number(1 / np.sqrt(self._sigma(self._index) ** 2 + 1))

    def noise_blend(self):
        self._drawn()
        return 1.0, _number(self._sigma(self._index))

    def _plan(self, i):
        sigma, to = self._sigma(i), self._sigma(i + 1)
        if self.facts["prediction_type"] == "epsilon":
            converted = _weights(sample=np.ones(1), output=-sigma)
        else:
            converted = _weights(sample=1 / (sigma ** 2 + 1), output=-sigma / np.sqrt(sigma ** 2 + 1))
        up = np.sqrt(to ** 2 * (sigma ** 2 - to ** 2) / sigma ** 2)
        kept = np.sqrt(to ** 2 - up ** 2) / sigma
        return StepPlan(_weights(sample=kept, m0=1 - kept, noise=up), converted=converted, draws=1)


class _Multistep(_TrainSigmas):
    """What DPM-Solver and UniPC share: the timesteps, the sigmas (the training table's, or a flow's), and the pair
    (alpha, sigma) with its half log signal-to-noise."""

    def __init__(self, facts, where):
        super().__init__(facts, where)
        self.order: int = facts["solver_order"]
        self.flow: bool = facts["use_flow_sigmas"]

    def _last_timestep(self) -> int:
        """The end of the training schedule the timesteps are spread over."""
        return self.num_train_timesteps

    def _draw(self, num_steps, image_seq_len, frames):
        total = self.num_train_timesteps
        if self.flow:
            if self.facts["flow_sigma_start"] == "one":
                sigmas = flow_euler.shifted(np.linspace(1.0, 0.0, num_steps + 1)[:-1], self.facts["flow_shift"])
            else:
                sigmas = flow_euler.shifted(1.0 - np.linspace(1.0, 1.0 / total, num_steps + 1),
                                            self.facts["flow_shift"])[:0:-1]
            self._hold(sigmas, 0.0 if self.facts["final_sigmas_type"] == "zero" else sigmas[-1])
            return np.trunc(sigmas * total)      # the scheduler itself cuts its steps to integers
        last, spacing = self._last_timestep(), self.facts["timestep_spacing"]
        if spacing == "linspace":
            timesteps = np.linspace(0, last - 1, num_steps + 1).round()[::-1][:-1]
        elif spacing == "leading":
            timesteps = (np.arange(0, num_steps + 1) * (last // (num_steps + 1))).round()[::-1][:-1]
            timesteps = timesteps + self.facts["steps_offset"]
        else:
            timesteps = np.arange(last, 0, -total / num_steps).round() - 1
        self._hold(self._read(timesteps), 0.0 if self.facts["final_sigmas_type"] == "zero" else self._train[0])
        return timesteps

    def _pair(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        sigma = self._sigma(i)
        if self.flow:
            return 1 - sigma, sigma
        alpha = 1 / np.sqrt(sigma ** 2 + 1)
        return alpha, sigma * alpha

    def _lambda(self, i: int) -> np.ndarray:
        alpha, sigma = self._pair(i)
        with np.errstate(divide="ignore"):
            return np.log(alpha) - np.log(sigma)

    def noise_blend(self):
        self._drawn()
        alpha, sigma = self._pair(self._index)
        return _number(alpha), _number(sigma)

    def _converted(self, i: int, clean: bool) -> Weights:
        """The prediction as the clean sample (`clean`) or as the noise."""
        alpha, sigma = self._pair(i)
        prediction = self.facts["prediction_type"]
        if prediction == "flow_prediction":       # the velocity noise - clean, on the schedule's own sigma
            level = self._sigma(i)
            return _weights(sample=np.ones(1), output=-level if clean else 1 - level)
        return (_x0_weights if clean else _eps_weights)(prediction, alpha, sigma)


class DPMMultistep(_Multistep):
    """DPMSolverMultistepScheduler, algorithms dpmsolver++ (arXiv:2211.01095, on the clean sample) and dpmsolver
    (arXiv:2206.00927, on the noise)."""

    def __init__(self, facts, where):
        super().__init__(facts, where)
        self.history = self.order - 1
        self.clean = facts["algorithm_type"] == "dpmsolver++"

    def _last_timestep(self):
        floor = self.facts["lambda_min_clipped"]
        return self.num_train_timesteps - int(np.searchsorted(-np.log(self._train)[::-1], floor))

    def _order_at(self, i: int) -> int:
        count, facts = len(self._all), self.facts
        short = facts["lower_order_final"] and count < 15
        if i == count - 1 and (facts["euler_at_final"] or short or facts["final_sigmas_type"] == "zero"):
            return 1
        return min(self.order, self.done + 1, 2 if i == count - 2 and short else 3)

    def _plan(self, i):
        order = self._order_at(i)
        alpha0, sigma0 = self._pair(i)
        alpha, sigma = self._pair(i + 1)
        here = self._lambda(i)
        h = self._lambda(i + 1) - here
        # the clean form integrates at z = -h over alpha, the noise form at z = h over sigma
        keep, scale, z = (sigma / sigma0, alpha, -h) if self.clean else (alpha / alpha0, sigma, h)
        phi1 = np.expm1(z)
        base = -scale * phi1
        if order == 1:
            terms = {"m0": _number(base)}
        else:
            r0 = (here - self._lambda(i - 1)) / h
            if order == 2:
                slope = 0.5 * base if self.facts["solver_type"] == "midpoint" else -scale * (phi1 / z - 1)
                corr = np.zeros_like(slope) if not np.all(np.isfinite(r0)) else slope / r0
                terms = {"m0": _number(base + corr), "m1": _number(-corr)}
            else:
                r1 = (self._lambda(i - 1) - self._lambda(i - 2)) / h
                slope = -scale * (phi1 / z - 1)
                bend = -scale * ((phi1 - z) / z ** 2 - 0.5)
                # D1 = a (m0 - m1) - b (m1 - m2), D2 = c (m0 - m1) - d (m1 - m2)
                a, b = (1 + r0 / (r0 + r1)) / r0, r0 / (r0 + r1) / r1
                c, d = 1 / (r0 + r1) / r0, 1 / (r0 + r1) / r1
                newer, older = slope * a + bend * c, -(slope * b + bend * d)
                terms = {"m0": _number(base + newer), "m1": _number(older - newer), "m2": _number(-older)}
        return StepPlan({"sample": _number(keep), **terms}, converted=self._converted(i, self.clean))


class UniPC(_Multistep):
    """UniPCMultistepScheduler (arXiv:2302.04867): a predictor of B(h) and a corrector that redoes the step before with
    the prediction just made."""

    keeps_last_sample = True

    def __init__(self, facts, where):
        super().__init__(facts, where)
        self.history = self.order
        self.clean = facts["predict_x0"]

    def _order_at(self, i: int) -> int:
        order = min(self.order, len(self._all) - i) if self.facts["lower_order_final"] else self.order
        return min(order, i - self._begin + 1)

    def _update(self, frm: int, order: int, newest: int, corrects: bool) -> Weights:
        """The step from `frm` to `frm + 1` on the converted predictions `m<newest>` (at `frm`), `m<newest + 1>`...;
        the corrector adds the one at `frm + 1`, `m0`."""
        alpha0, sigma0 = self._pair(frm)
        alpha, sigma = self._pair(frm + 1)
        here = self._lambda(frm)
        h = self._lambda(frm + 1) - here
        keep, scale, z = (sigma / sigma0, alpha, -h) if self.clean else (alpha / alpha0, sigma, h)
        phi1 = np.expm1(z)
        integral = z if self.facts["solver_type"] == "bh1" else phi1
        ratios = [(self._lambda(frm - k) - here) / h for k in range(1, order)] + [np.ones(1, self.dtype)]
        moments, moment, factorial = [], phi1 / z - 1, 1
        for k in range(1, order + 1):
            moments.append(moment * factorial / integral)
            factorial *= k + 1
            moment = moment / z - 1 / factorial
        rows = np.stack([np.concatenate(ratios) ** k for k in range(order)])
        right = np.concatenate(moments)
        if corrects:
            rho = np.full(1, 0.5, self.dtype) if order == 1 else np.linalg.solve(rows, right)
        elif order <= 2:
            rho = np.full(order - 1, 0.5, self.dtype)
        else:
            rho = np.linalg.solve(rows[:-1, :-1], right[:-1])
        slopes = [rho[k:k + 1] / ratios[k] for k in range(order - 1)]
        weights = _differences(-scale * phi1, -scale * integral, slopes, newest)
        if corrects:
            last = _number(-scale * integral * rho[-1:])
            weights["m0"] = last
            weights[f"m{newest}"] -= last
        return {"last_sample" if corrects else "sample": _number(keep), **weights}

    def _plan(self, i):
        corrected = None
        if self.done > 0 and i - 1 not in self.facts["disable_corrector"]:
            corrected = self._update(i - 1, self._order_at(i - 1), 1, True)
        return StepPlan(self._update(i, self._order_at(i), 0, False), converted=self._converted(i, self.clean),
                        corrected=corrected)


class FlowEuler(_SigmaWalk):
    """FlowMatchEulerDiscreteScheduler: a straight step along the velocity, on the sigmas its pipeline declares."""

    def __init__(self, facts, where):
        self._schedule = flow_euler.sigma_schedule_facts(facts["sigma_schedule"], where)
        if facts["use_dynamic_shifting"]:
            facts = {**facts, "dynamic_shift_length": flow_euler.dynamic_shift_length_facts(
                facts["dynamic_shift_length"], where)}
        super().__init__(facts, where)

    @property
    def shift_frames_pointer(self):
        return self.facts["dynamic_shift_length"].get("frames") if self.facts["use_dynamic_shifting"] else None

    def _draw(self, num_steps, image_seq_len, frames):
        shift = (flow_euler.dynamic_shift(self.facts, self.where, image_seq_len, frames)
                 if self.facts["use_dynamic_shifting"] else self.facts["shift"])
        sigmas = flow_euler.shifted(flow_euler.flow_sigma_schedule(
            self._schedule, num_steps, where=self.where, shift=shift,
            num_train_timesteps=self.num_train_timesteps), shift)
        if self.facts["invert_sigmas"]:
            sigmas = 1.0 - sigmas
        self._hold(sigmas, 1.0 if self.facts["invert_sigmas"] else 0.0)
        return sigmas * self.num_train_timesteps

    def noise_blend(self):
        self._drawn()
        sigma = _number(self._sigma(self._index))
        return (sigma, 1.0 - sigma) if self.facts["invert_sigmas"] else (1.0 - sigma, sigma)

    def _plan(self, i):
        return StepPlan(_weights(sample=np.ones(1), output=self._sigma(i + 1) - self._sigma(i)))


SOLVERS = {
    decl.DDIM: DDIM,
    decl.COGVIDEOX_DDIM: CogVideoXDDIM,
    decl.COGVIDEOX_DPM: CogVideoXDPM,
    decl.DPM_MULTISTEP: DPMMultistep,
    decl.UNIPC: UniPC,
    decl.EULER_ANCESTRAL: EulerAncestral,
    decl.FLOW_EULER: FlowEuler,
}


def solver_of(config: Mapping[str, Any], where: str) -> Solver:
    """The solver a container declares, from its `modules/scheduler/scheduler_config.json`."""
    facts = decl.scheduler_facts(config, where)
    name = facts["_class_name"]
    if name in (decl.SA_SOLVER, decl.IDDPM):
        from neurobrix.core.module.scheduler.sasolver_iddpm import IDDPM, SASolver
        return (SASolver if name == decl.SA_SOLVER else IDDPM)(facts, where)
    return SOLVERS[name](facts, where)

# Public aliases for sibling scheduler modules (brick_ratchet: no cross-module private imports)
AlphaWalk = _AlphaWalk
TrainSigmas = _TrainSigmas
eps_weights = _eps_weights
number = _number
weights = _weights
x0_weights = _x0_weights
