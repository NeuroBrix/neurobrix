"""Triton DDIM scheduler — zero-torch mirror of
pytorch/core/module/scheduler/diffusion/ddim.py.

Denoising Diffusion Implicit Models (Song et al. 2020): deterministic at eta=0,
stochastic at eta>0. The alpha_cumprod / timestep schedule is CPU numpy
(init-time); every per-step op on the latent is Tensor × Python-float scalar
— no torch. Mirrors the core algorithm op-for-op (validated by a unit test vs the
core scheduler). eta>0 noise is drawn via the Tensor randn wrapper (honours
the `NBX_FORCE_RAND_SEED` pin).
"""
import numpy as np

import nbxtensor as nt
from nbxtensor import Tensor
from .noise_schedules import get_beta_schedule, betas_to_alphas_cumprod, get_timesteps_np


class TritonDDIMScheduler:
    def __init__(self, config: dict):
        self.config = config
        self.num_train_timesteps = int(config.get("num_train_timesteps", 1000))
        self.beta_start = float(config.get("beta_start", 0.0001))
        self.beta_end = float(config.get("beta_end", 0.02))
        self.beta_schedule = config.get("beta_schedule", "linear")
        self.prediction_type = config.get("prediction_type", "epsilon")
        self.timestep_spacing = config.get("timestep_spacing", "leading")
        self.clip_sample = bool(config.get("clip_sample", True))
        self.clip_sample_range = float(config.get("clip_sample_range", 1.0))
        self.eta = float(config.get("eta", 0.0))
        self.thresholding = bool(config.get("thresholding", False))

        betas = get_beta_schedule(self.beta_schedule, self.num_train_timesteps,
                                  self.beta_start, self.beta_end)
        self.alphas_cumprod = betas_to_alphas_cumprod(betas)   # [T] np.float64

        # CogVideoX DDIM variant — R30 mirror of core diffusion/ddim.py:
        # init-time alphas_cumprod transforms (SNR shift + zero-terminal-SNR
        # rescale, arXiv:2305.08891 Algorithm 1). Inert when keys absent.
        snr_shift_scale = config.get("snr_shift_scale")
        if snr_shift_scale:
            self.alphas_cumprod = self.alphas_cumprod / (
                snr_shift_scale + (1 - snr_shift_scale) * self.alphas_cumprod)
        if config.get("rescale_betas_zero_snr"):
            ab_sqrt = np.sqrt(self.alphas_cumprod)
            ab_0 = ab_sqrt[0].copy()
            ab_T = ab_sqrt[-1].copy()
            ab_sqrt = (ab_sqrt - ab_T) * (ab_0 / (ab_0 - ab_T))
            self.alphas_cumprod = ab_sqrt ** 2

        self.final_alpha_cumprod = 1.0

        self.num_inference_steps = None
        self._ts_np = None           # np.int64 [N]
        self.timesteps = None        # list[Tensor [1]]
        self._timesteps_host = None  # list[int] — host-side cache
        self._step_index = None

    def set_timesteps(self, num_inference_steps: int, device=None, **kwargs):
        self.num_inference_steps = num_inference_steps
        if self.timestep_spacing == "trailing":
            # DDIM-standard trailing — R30 mirror of core diffusion/ddim.py
            # (round(arange(T, 0, -T/N)) - 1; the shared helper's trailing is
            # the DPM++ convention, off by ±1 on most entries).
            step_ratio = self.num_train_timesteps / num_inference_steps
            self._ts_np = (np.round(np.arange(
                self.num_train_timesteps, 0, -step_ratio)).astype(np.int64) - 1)
        else:
            self._ts_np = get_timesteps_np(self.timestep_spacing, num_inference_steps,
                                           self.num_train_timesteps).astype(np.int64)
        self._timesteps_host = [int(t) for t in self._ts_np]
        self.timesteps = [Tensor.from_numpy(np.array([float(t)], dtype=np.float32))
                          for t in self._ts_np]
        self._step_index = None

    def _resolve_timestep_host(self, timestep) -> int:
        """Return host int timestep without D2H .item() when cached."""
        if not isinstance(timestep, Tensor):
            return int(timestep)
        if self._timesteps_host is not None:
            if self._step_index is not None and 0 <= self._step_index < len(self._timesteps_host):
                return int(self._timesteps_host[self._step_index])
            if self.timesteps is not None:
                for idx, ts_tensor in enumerate(self.timesteps):
                    if ts_tensor is timestep:
                        return int(self._timesteps_host[idx])
        return int(timestep.item())

    def _init_step_index(self, timestep):
        t = self._resolve_timestep_host(timestep)
        self._step_index = int(np.abs(self._ts_np - t).argmin())

    @property
    def step_index(self):
        return self._step_index

    def scale_model_input(self, sample: Tensor, timestep) -> Tensor:
        return sample  # DDIM does not scale the input

    @property
    def init_noise_sigma(self) -> float:
        return 1.0

    def step(self, model_output: Tensor, timestep, sample: Tensor,
             return_dict: bool = True, **kwargs):
        if self.num_inference_steps is None:
            raise RuntimeError("ZERO FALLBACK: set_timesteps() before step()")
        if self.thresholding:
            raise NotImplementedError(
                "ZERO FALLBACK: triton DDIM dynamic thresholding unwired "
                "(needs a percentile reduction kernel) — follow-up workstream. "
                "clip_sample is supported.")
        # Variance prediction → keep first half of the channels.
        if (model_output.ndim >= 2 and sample.ndim >= 2
                and model_output.shape[1] == sample.shape[1] * 2):
            model_output = model_output.narrow(1, 0, sample.shape[1]).contiguous()
        if self._step_index is None:
            self._init_step_index(timestep)

        t = self._resolve_timestep_host(timestep)
        if self.timestep_spacing == "trailing":
            # Diffusers-DDIM convention (DDIM/CogVideoX): constant stride
            # prev = t - T // N (prev < 0 → final_alpha; prev == 0 → table[0]).
            # R30 mirror of core diffusion/ddim.py — under trailing the list
            # gaps alternate (rounding), so next-list-entry drifts off the
            # vendor trajectory. Legacy non-trailing path untouched.
            prev_t = t - self.num_train_timesteps // self.num_inference_steps
            a_t = float(self.alphas_cumprod[int(t)])
            a_prev = (float(self.alphas_cumprod[int(prev_t)])
                      if prev_t >= 0 else self.final_alpha_cumprod)
        else:
            if self._step_index == len(self._ts_np) - 1:
                prev_t = 0
            else:
                prev_t = int(self._ts_np[self._step_index + 1])

            a_t = float(self.alphas_cumprod[int(t)])
            a_prev = (float(self.alphas_cumprod[int(prev_t)])
                      if prev_t > 0 else self.final_alpha_cumprod)
        sqrt_a_t = a_t ** 0.5
        sqrt_1m_a_t = (1.0 - a_t) ** 0.5
        sqrt_a_prev = a_prev ** 0.5

        if self.prediction_type == "epsilon":
            pred_x0 = (sample - model_output * sqrt_1m_a_t) * (1.0 / max(sqrt_a_t, 1e-8))
            pred_eps = model_output
        elif self.prediction_type == "v_prediction":
            pred_x0 = sample * sqrt_a_t - model_output * sqrt_1m_a_t
            pred_eps = model_output * sqrt_a_t + sample * sqrt_1m_a_t
        else:  # "sample"
            pred_x0 = model_output
            pred_eps = (sample - pred_x0 * sqrt_a_t) * (1.0 / max(sqrt_1m_a_t, 1e-8))

        if self.clip_sample:
            pred_x0 = nt.clamp(pred_x0, -self.clip_sample_range, self.clip_sample_range)

        variance = max((1.0 - a_prev) / max(1.0 - a_t, 1e-12)
                       * (1.0 - a_t / max(a_prev, 1e-12)), 0.0)
        sigma = self.eta * (variance ** 0.5)
        dir_coeff = max(1.0 - a_prev - sigma ** 2, 0.0) ** 0.5
        prev = pred_x0 * sqrt_a_prev + pred_eps * dir_coeff
        if self.eta > 0 and sigma > 0:
            import nbxtensor
            prev = prev + nbxtensor.randn_like(sample) * sigma

        self._step_index += 1
        return ({"prev_sample": prev, "pred_original_sample": pred_x0}
                if return_dict else prev)
