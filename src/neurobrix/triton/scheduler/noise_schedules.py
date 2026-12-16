"""Noise-schedule math for the triton schedulers - pure numpy (zero torch).

Mirror of pytorch/core/module/scheduler/utils/noise_schedules.py with torch -> numpy.
These run ONCE at scheduler construction / set_timesteps on tiny 1-D arrays
(betas/alphas/sigmas of length num_train_timesteps), never on the GPU latent -
so numpy on CPU is correct and torch-free.
"""
import math
import numpy as np


def get_beta_schedule(beta_schedule: str, num_timesteps: int,
                      beta_start: float, beta_end: float) -> np.ndarray:
    if beta_schedule == "linear":
        return np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
    if beta_schedule in ("scaled_linear",):
        return np.linspace(beta_start ** 0.5, beta_end ** 0.5,
                           num_timesteps, dtype=np.float64) ** 2
    if beta_schedule in ("cosine", "squaredcos_cap_v2"):
        s = 0.008
        steps = num_timesteps + 1
        t = np.linspace(0, num_timesteps, steps, dtype=np.float64) / num_timesteps
        acp = np.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
        acp = acp / acp[0]
        betas = 1 - (acp[1:] / acp[:-1])
        return np.clip(betas, 0, 0.999)
    raise RuntimeError(f"ZERO FALLBACK: unknown beta_schedule '{beta_schedule}'")


def betas_to_alphas_cumprod(betas: np.ndarray) -> np.ndarray:
    alphas = 1.0 - betas
    return np.cumprod(alphas, axis=0)


def alphas_cumprod_to_sigmas(alphas_cumprod: np.ndarray) -> np.ndarray:
    # sigma = sqrt((1 - acp) / acp)  (standard diffusion karras-free sigma)
    return np.sqrt((1.0 - alphas_cumprod) / alphas_cumprod)


def get_timesteps_linspace(num_inference_steps: int, num_train_timesteps: int) -> np.ndarray:
    # diffusers "linspace": linspace(0, T-1, n+1).round()[::-1][:-1]
    ts = np.linspace(0, num_train_timesteps - 1, num_inference_steps + 1)
    return ts.round()[::-1][:-1].copy().astype(np.int64)


def get_timesteps_leading(num_inference_steps: int, num_train_timesteps: int) -> np.ndarray:
    # diffusers "leading": (arange(n) * (T // n))[::-1]
    step_ratio = num_train_timesteps // num_inference_steps
    return (np.arange(0, num_inference_steps) * step_ratio)[::-1].copy().astype(np.int64)


def get_timesteps_np(spacing: str, num_inference_steps: int,
                     num_train_timesteps: int) -> np.ndarray:
    """Timestep schedule by spacing - numpy mirror of core get_timesteps
    (linspace / trailing share diffusers' linspace formula; leading is arange)."""
    if spacing in ("linspace", "trailing"):
        return get_timesteps_linspace(num_inference_steps, num_train_timesteps)
    if spacing == "leading":
        return get_timesteps_leading(num_inference_steps, num_train_timesteps)
    raise ValueError(
        f"ZERO FALLBACK: unknown timestep spacing '{spacing}'. "
        f"Supported: linspace, leading, trailing")


def karras_sigmas(num_inference_steps: int, sigma_min: float,
                  sigma_max: float, rho: float = 7.0) -> np.ndarray:
    """Karras sigma schedule (numpy mirror of core karras_sigmas)."""
    ramp = np.linspace(0, 1, num_inference_steps, dtype=np.float64)
    min_inv_rho = sigma_min ** (1.0 / rho)
    max_inv_rho = sigma_max ** (1.0 / rho)
    return (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho


def sigma_to_alpha_sigma_t(sigma: float, flow: bool):
    """(alpha_t, sigma_t) of a noise level `sigma`: (1 - sigma, sigma) on a flow-matching schedule, else the variance-
    preserving pair (1 / sqrt(sigma^2 + 1), sigma / sqrt(sigma^2 + 1)) - the DPM-Solver++ and UniPC rule."""
    if flow:
        return (1.0 - sigma), sigma
    alpha_t = 1.0 / (sigma ** 2 + 1.0) ** 0.5
    return alpha_t, sigma * alpha_t



def _triton_step_index(ts_np: np.ndarray, timestep) -> int:
    t = float(timestep.item()) if hasattr(timestep, "item") else float(timestep)
    return int(np.abs(ts_np - t).argmin())


def triton_vp_add_noise(alphas_cumprod: np.ndarray, original_samples, noise, timestep):
    t_val = int(round(float(timestep.item() if hasattr(timestep, "item") else timestep)))
    idx = max(0, min(len(alphas_cumprod) - 1, t_val))
    ab = float(alphas_cumprod[idx])
    a = ab ** 0.5
    s = max(0.0, 1.0 - ab) ** 0.5
    return (original_samples.float() * a + noise.float() * s).to(original_samples.dtype)


def triton_flow_add_noise(sigmas: np.ndarray, ts_np: np.ndarray, original_samples, noise, timestep, invert_sigmas: bool):
    if sigmas is None or ts_np is None:
        raise RuntimeError("ZERO FALLBACK: set_timesteps() must be called before add_noise().")
    sigma = float(sigmas[_triton_step_index(ts_np, timestep)])
    if invert_sigmas:
        out = original_samples.float() * sigma + noise.float() * (1.0 - sigma)
    else:
        out = original_samples.float() * (1.0 - sigma) + noise.float() * sigma
    return out.to(original_samples.dtype)


def triton_edm_add_noise(sigmas: np.ndarray, ts_np: np.ndarray, original_samples, noise, timestep):
    if sigmas is None or ts_np is None:
        raise RuntimeError("ZERO FALLBACK: set_timesteps() must be called before add_noise().")
    sigma = float(sigmas[_triton_step_index(ts_np, timestep)])
    return (original_samples.float() + noise.float() * sigma).to(original_samples.dtype)

class TritonScheduleBeginMixin:
    def set_begin_index(self, begin_index: int = 0) -> None:
        from neurobrix.core.module.scheduler.base import slice_schedule_begin
        slice_schedule_begin(self, begin_index)


class TritonMultistepNoiseMixin(TritonScheduleBeginMixin):
    def add_noise(self, original_samples, noise, timestep):
        if self.use_flow_sigmas:
            return triton_flow_add_noise(self.sigmas, self._ts_np, original_samples, noise, timestep, False)
        return triton_vp_add_noise(self.alphas_cumprod, original_samples, noise, timestep)
