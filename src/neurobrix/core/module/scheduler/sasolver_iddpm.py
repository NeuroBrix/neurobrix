"""SA-Solver (C17) and Improved DDPM with respaced timesteps & learned variance (C17),
plus container-declared scheduler selection and flow-shift override (C17, C18).

Torch-free: computes only scalar StepPlan weights in numpy; both engine
branches apply the plan to their own tensors through their stepper.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.scheduler.solver import (
    Solver,
    StepPlan,
    TrainSigmas,
    alphas_cumprod_table,
    eps_weights,
    weights,
    x0_weights,
)


def _exp_neg_integral(order: int, a: float, b: float) -> float:
    e_end = math.exp(-b)
    e_diff = math.exp(b - a)
    if order == 0:
        return e_end * (e_diff - 1.0)
    if order == 1:
        return e_end * ((a + 1.0) * e_diff - (b + 1.0))
    if order == 2:
        return e_end * ((a * a + 2.0 * a + 2.0) * e_diff - (b * b + 2.0 * b + 2.0))
    if order == 3:
        return e_end * (
            (a ** 3 + 3.0 * a * a + 6.0 * a + 6.0) * e_diff
            - (b ** 3 + 3.0 * b * b + 6.0 * b + 6.0)
        )
    raise ValueError(f"Unsupported SA-Solver integral order {order}")


def _exp_pos_integral(order: int, a: float, b: float, tau: float) -> float:
    k = 1.0 + tau * tau
    ec, sc = k * b, k * a
    e_ec, e_neg = math.exp(ec), math.exp(-(ec - sc))
    if order == 0:
        return e_ec * (1.0 - e_neg) / k
    if order == 1:
        return e_ec * ((ec - 1.0) - (sc - 1.0) * e_neg) / (k * k)
    if order == 2:
        return e_ec * ((ec * ec - 2.0 * ec + 2.0) - (sc * sc - 2.0 * sc + 2.0) * e_neg) / (k ** 3)
    if order == 3:
        return e_ec * (
            (ec ** 3 - 3.0 * ec * ec + 6.0 * ec - 6.0)
            - (sc ** 3 - 3.0 * sc * sc + 6.0 * sc - 6.0) * e_neg
        ) / (k ** 4)
    raise ValueError(f"Unsupported SA-Solver integral order {order}")


def _lagrange_coeffs(lams: Sequence[float]) -> List[List[float]]:
    n = len(lams)
    if n == 1:
        return [[1.0]]
    out: List[List[float]] = []
    for i in range(n):
        poly, denom = [1.0], 1.0
        for j in range(n):
            if i == j:
                continue
            denom *= lams[i] - lams[j]
            nxt = [0.0] * (len(poly) + 1)
            for k, c in enumerate(poly):
                nxt[k] += c
                nxt[k + 1] -= c * lams[j]
            poly = nxt
        out.append([c / denom for c in poly])
    return out


def _sa_coeffs(lams: Sequence[float], a: float, b: float, tau: float, predict_x0: bool) -> List[float]:
    order = len(lams)
    lag = _lagrange_coeffs(lams)
    coeffs: List[float] = []
    for i in range(order):
        val = 0.0
        for j in range(order):
            deg = order - 1 - j
            integ = _exp_pos_integral(deg, a, b, tau) if predict_x0 else _exp_neg_integral(deg, a, b)
            val += lag[i][j] * integ
        coeffs.append(val)
    return coeffs


class SASolver(TrainSigmas):
    """SASolverScheduler (diffusers / Amendment 54): stochastic Adams-Bashforth + Adams-Moulton."""

    keeps_last_sample = True
    keeps_last_noise = True

    def __init__(self, facts: Mapping[str, Any], where: str):
        super().__init__(facts, where)
        self._p_order = int(facts["predictor_order"])
        self._c_order = int(facts["corrector_order"])
        self._predict_x0 = facts["algorithm_type"] == "data_prediction"
        self.history = max(self._p_order, self._c_order - 1)
        self._lower_nums = 0
        tau = facts["tau"]
        self._tau_val = float(tau["value"])
        self._tau_min = float(tau["from_timestep"])
        self._tau_max = float(tau["to_timestep"])

    def _tau_at(self, step_idx: int) -> float:
        t = float(self.timesteps[step_idx])
        return self._tau_val if self._tau_min <= t <= self._tau_max else 0.0

    def _alpha_sigma_lambda(self, sig_idx: int) -> Tuple[float, float, float]:
        s = float(np.asarray(self._sigma(sig_idx)).item())
        if self.facts.get("use_flow_sigmas", False):
            alpha, sigma = 1.0 - s, s
        else:
            alpha = 1.0 / math.sqrt(s * s + 1.0)
            sigma = s * alpha
        lam = math.log(max(alpha, 1e-30)) - math.log(max(sigma, 1e-30))
        return alpha, sigma, lam

    def _converted(self, i: int) -> Dict[str, float]:
        alpha, sigma, _ = self._alpha_sigma_lambda(i)
        fn = x0_weights if self._predict_x0 else eps_weights
        return fn(self.facts["prediction_type"], np.asarray(alpha, dtype=self.dtype), np.asarray(sigma, dtype=self.dtype))

    def _draw(self, num_steps: int, image_seq_len: Optional[int], frames: Optional[int]):
        self._lower_nums = 0
        ac = alphas_cumprod_table(self.facts)
        lam_all = np.log(np.sqrt(ac)) - np.log(np.sqrt(1.0 - ac))
        clipped_idx = int(np.searchsorted(lam_all[::-1], self.facts["lambda_min_clipped"]))
        last_t = self.num_train_timesteps - clipped_idx
        spacing = self.facts["timestep_spacing"]
        if spacing == "linspace":
            ts = np.round(np.linspace(0, last_t - 1, num_steps + 1))[::-1][:-1].astype(np.int64)
        elif spacing == "leading":
            ts = (np.arange(0, num_steps + 1) * (last_t // (num_steps + 1)))[::-1][:-1].astype(np.int64) + self.facts["steps_offset"]
        else:
            ts = np.round(np.arange(last_t, 0, -(self.num_train_timesteps / num_steps))).astype(np.int64) - 1
        sigmas_all = np.sqrt((1.0 - ac) / ac)
        if self.facts.get("use_flow_sigmas", False):
            shift = float(self.facts["flow_shift"])
            alphas = np.linspace(1.0, 1.0 / self.num_train_timesteps, num_steps + 1)
            s = 1.0 - alphas
            sigmas = np.flip(shift * s / (1.0 + (shift - 1.0) * s))[:-1].copy()
            ts = (sigmas * self.num_train_timesteps).astype(np.int64)
            self._hold(sigmas, float(sigmas[-1]))
        else:
            sigmas = np.interp(ts, np.arange(0, len(sigmas_all)), sigmas_all)
            self._hold(sigmas, float(sigmas_all[0]))
        return ts

    def _build_update(self, i: int, order: int, tau: float, is_corrector: bool) -> Dict[str, float]:
        if is_corrector:
            alpha_t, sigma_t, lam_t = self._alpha_sigma_lambda(i)
            alpha_s0, sigma_s0, lam_s0 = self._alpha_sigma_lambda(i - 1)
            sample_key, noise_key = "last_sample", "last_noise"
        else:
            alpha_t, sigma_t, lam_t = self._alpha_sigma_lambda(i + 1)
            alpha_s0, sigma_s0, lam_s0 = self._alpha_sigma_lambda(i)
            sample_key, noise_key = "sample", "noise"
        lams = [self._alpha_sigma_lambda(i - k)[2] for k in range(order)]
        names = [f"m{k}" for k in range(order)]
        h = lam_t - lam_s0
        g_coeffs = _sa_coeffs(lams, lam_s0, lam_t, tau, self._predict_x0)
        if order == 2 and self._predict_x0:
            k = 1.0 + tau * tau
            if is_corrector:
                corr = math.exp(k * lam_t) * (h / 2.0 - (h * k - 1.0 + math.exp(-k * h)) / (k * k * h))
                g_coeffs[0] += corr
                g_coeffs[1] -= corr
            elif i > 0:
                _, _, prev_lam = self._alpha_sigma_lambda(i - 1)
                corr = math.exp(k * lam_t) * (h * h / 2.0 - (h * k - 1.0 + math.exp(-k * h)) / (k * k)) / (lam_s0 - prev_lam)
                g_coeffs[0] += corr
                g_coeffs[1] -= corr
        terms: Dict[str, float] = {}
        if self._predict_x0:
            terms[sample_key] = math.exp(-(tau * tau) * h) * (sigma_t / max(sigma_s0, 1e-30))
            scale = (1.0 + tau * tau) * sigma_t * math.exp(-(tau * tau) * lam_t)
            for name, c in zip(names, g_coeffs):
                terms[name] = scale * c
            n_scale = sigma_t * math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * tau * tau * h)))
        else:
            terms[sample_key] = alpha_t / max(alpha_s0, 1e-30)
            scale = -(1.0 + tau * tau) * alpha_t
            for name, c in zip(names, g_coeffs):
                terms[name] = scale * c
            n_scale = tau * sigma_t * math.sqrt(max(0.0, math.exp(2.0 * h) - 1.0))
        if n_scale > 0.0:
            terms[noise_key] = n_scale
        return terms

    def _plan(self, i: int) -> StepPlan:
        n_steps = len(self.timesteps)
        corrected = None
        if i > 0 and self._lower_nums > 0:
            prev_c_ord = min(self._c_order, n_steps - (i - 1) + 1) if self.facts["lower_order_final"] else self._c_order
            prev_c_ord = min(prev_c_ord, max(1, self._lower_nums + 1))
            corrected = self._build_update(i, prev_c_ord, self._tau_at(i - 1), is_corrector=True)
        p_ord = min(self._p_order, n_steps - i) if self.facts["lower_order_final"] else self._p_order
        p_ord = min(p_ord, self._lower_nums + 1)
        prev = self._build_update(i, p_ord, self._tau_at(i), is_corrector=False)
        return StepPlan(prev, converted=self._converted(i), corrected=corrected, draws=1)

    def noise_blend(self) -> Tuple[float, float]:
        self._drawn()
        alpha, sigma, _ = self._alpha_sigma_lambda(self._index)
        return float(alpha), float(sigma)

    def advance(self) -> None:
        if self._lower_nums < self.history:
            self._lower_nums += 1
        super().advance()


def iddpm_respaced_timesteps(num_train_timesteps: int, num_steps: int) -> List[int]:
    """Exact `respace.py:12-59` cumulative float64 stride rounding (PixArt-alpha IDDPM)."""
    if num_steps < 1 or num_steps > num_train_timesteps:
        raise ValueError(f"num_steps must be in [1, {num_train_timesteps}], got {num_steps}")
    if num_steps == 1:
        return [0]
    frac_stride = float(num_train_timesteps - 1) / float(num_steps - 1)
    cur_idx = 0.0
    taken: List[int] = []
    for _ in range(num_steps):
        taken.append(round(cur_idx))
        cur_idx += frac_stride
    return taken


class IDDPM(Solver):
    """Improved DDPM (`PixArt-alpha/diffusion/model/respace.py` + `gaussian_diffusion.py`)."""

    def __init__(self, facts: Mapping[str, Any], where: str):
        super().__init__(facts, where)
        self.keeps_variance = facts["variance_type"] == "learned_range"
        self.guided_channels: Optional[int] = facts.get("guided_channels")
        self.noise_batch: Optional[str] = facts.get("noise_batch")
        self.text_mask: Optional[bool] = facts.get("text_mask")
        self._clip = 1.0 if facts["clip_sample"] else None
        self._base_ac = alphas_cumprod_table({**facts, "scheduler_state_dtype": "float64"}).astype(np.float64)
        self._r_betas = np.empty(0, dtype=np.float32)
        self._r_ac = np.empty(0, dtype=np.float32)
        self._r_ac_prev = np.empty(0, dtype=np.float32)
        self._r_post_var = np.empty(0, dtype=np.float32)
        self._r_post_log_var_clipped = np.empty(0, dtype=np.float32)

    def _draw(self, num_steps: int, image_seq_len: Optional[int], frames: Optional[int]):
        taken = iddpm_respaced_timesteps(self.num_train_timesteps, num_steps)
        new_betas = []
        last_ac = 1.0
        for idx in taken:
            ac_i = float(self._base_ac[idx])
            new_betas.append(1.0 - ac_i / last_ac)
            last_ac = ac_i
        betas = np.asarray(new_betas, dtype=np.float64)
        alphas = 1.0 - betas
        ac = np.cumprod(alphas, axis=0)
        ac_prev = np.append(1.0, ac[:-1])
        post_var = betas * (1.0 - ac_prev) / (1.0 - ac)
        clipped = np.append(post_var[1], post_var[1:]) if len(post_var) > 1 else np.maximum(post_var, 1e-20)
        self._r_betas = betas
        self._r_ac = ac
        self._r_ac_prev = ac_prev
        self._r_post_var = post_var
        self._r_post_log_var_clipped = np.log(np.maximum(clipped, 1e-20))
        return np.asarray(taken[::-1], dtype=np.int64)

    def noise_blend(self) -> Tuple[float, float]:
        self._drawn()
        r_idx = len(self._r_betas) - 1 - self._index
        ac_t = float(self._r_ac[r_idx])
        return math.sqrt(ac_t), math.sqrt(max(1.0 - ac_t, 0.0))

    def _plan(self, i: int) -> StepPlan:
        r_idx = len(self._r_betas) - 1 - i
        beta_t = float(self._r_betas[r_idx])
        ac_t = float(self._r_ac[r_idx])
        ac_prev = float(self._r_ac_prev[r_idx])
        c1 = math.sqrt(ac_prev) * beta_t / max(1.0 - ac_t, 1e-30)
        c2 = math.sqrt(max(1.0 - beta_t, 0.0)) * (1.0 - ac_prev) / max(1.0 - ac_t, 1e-30)
        conv = x0_weights(self.facts["prediction_type"], np.sqrt(ac_t), np.sqrt(1.0 - ac_t))
        if r_idx == 0:
            return StepPlan(weights(m0=c1, sample=c2), converted=conv, clip=self._clip, draws=0)
        if self.keeps_variance:
            min_log = float(self._r_post_log_var_clipped[r_idx])
            max_log = math.log(max(beta_t, 1e-20))
            return StepPlan(
                weights(m0=c1, sample=c2, noise=1.0),
                converted=conv, clip=self._clip, draws=1, learned_var=(min_log, max_log),
            )
        var = beta_t if self.facts["variance_type"] == "fixed_large" else float(self._r_post_var[r_idx])
        return StepPlan(weights(m0=c1, sample=c2, noise=math.sqrt(max(var, 1e-20))), converted=conv, clip=self._clip, draws=1)


def _resolve_named_scheduler(
    cache_path: Path, sched_decl: Any, requested: str, explicit_steps: bool, explicit_cfg: bool,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[int], Optional[float], List[str]]:
    if not isinstance(sched_decl, Mapping):
        return None, None, None, None, [f"--scheduler={requested!r} ignored: container declares no alternate schedulers."]
    choices = {k: v for k, v in sched_decl.items() if k != "default" and isinstance(v, Mapping)}
    if requested not in choices:
        raise ContractRefusal(f"Unknown scheduler {requested!r}; container supports: {sorted(choices)}.")
    entry = choices[requested]
    mod_name = str(entry["module"])
    cfg_path = cache_path / "modules" / mod_name / "scheduler_config.json"
    if not cfg_path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): scheduler module {cfg_path} does not exist.")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    d_steps = int(entry["num_inference_steps"]) if (not explicit_steps and entry.get("num_inference_steps") is not None) else None
    d_cfg = float(entry["guidance_scale"]) if (not explicit_cfg and entry.get("guidance_scale") is not None) else None
    return cfg, f"modules/{mod_name}/scheduler_config.json", d_steps, d_cfg, []


def resolve_scheduler_choice(
    pkg: Any,
    requested_scheduler: Optional[str],
    requested_flow_shift: Optional[float],
    explicit_steps: bool,
    explicit_cfg: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[int], Optional[float], List[str]]:
    """Resolve `--scheduler` and `--flow-shift` against `pkg.defaults[schedulers]` (Amendment 54 §3)."""
    defaults = getattr(pkg, "defaults", None) or {}
    sched_decl = defaults.get("schedulers")
    cache_path = Path(getattr(pkg, "cache_path", ""))
    cfg, where, d_steps, d_cfg, info = (
        _resolve_named_scheduler(cache_path, sched_decl, requested_scheduler, explicit_steps, explicit_cfg)
        if requested_scheduler else (None, None, None, None, [])
    )
    if requested_flow_shift is None:
        if where == "modules/scheduler/scheduler_config.json":
            return None, None, d_steps, d_cfg, info
        return cfg, where, d_steps, d_cfg, info
    val = float(requested_flow_shift)
    if val <= 0:
        raise ContractRefusal(f"--flow-shift must be > 0 (got {val}).")
    base_cfg_path = cache_path / "modules" / "scheduler" / "scheduler_config.json"
    if cfg is None and base_cfg_path.is_file():
        cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
        where = "modules/scheduler/scheduler_config.json"
    if cfg is not None:
        if cfg.get("use_flow_sigmas"):
            cfg = {**cfg, "flow_shift": val}
        elif cfg.get("_class_name") == "FlowMatchEulerDiscreteScheduler" and (
            not cfg.get("use_dynamic_shifting") or cfg.get("time_shift_type") == "linear"
        ):
            cfg = {**cfg, "shift": val, "use_dynamic_shifting": False}
        else:
            info.append(f"--flow-shift={val} ignored by active scheduler {cfg.get('_class_name')!r}.")
    return cfg, where, d_steps, d_cfg, info
