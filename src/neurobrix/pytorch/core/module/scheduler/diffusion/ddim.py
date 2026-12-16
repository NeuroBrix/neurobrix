# pytorch/core/module/scheduler/diffusion/ddim.py
"""
DDIM Scheduler - Denoising Diffusion Implicit Models.

Song et al., 2020 - https://arxiv.org/abs/2010.02502

Deterministic sampling with eta=0, stochastic with eta>0.
Simple, stable, reference implementation.

ZERO FALLBACK: All required values from NBX config.
"""
import torch
from ..utils.helpers import vp_add_noise
from typing import Dict, Any, Union, Optional
from neurobrix.core.module.scheduler.base import DiffusionSchedulerBase, PredictionType
from neurobrix.core.module.scheduler.config import DDIMSchedulerConfig
from neurobrix.pytorch.core.module.scheduler.utils.noise_schedules import get_beta_schedule, betas_to_alphas
from neurobrix.pytorch.core.module.scheduler.utils.timestep_utils import get_timesteps
from neurobrix.pytorch.core.module.scheduler.utils.helpers import init_step_index, threshold_sample


class DDIMScheduler(DiffusionSchedulerBase):
    """
    DDIM Scheduler (Song et al., 2020).

    Deterministic sampling with eta=0.
    Simple, stable, reference implementation.

    ZERO FALLBACK: All required values MUST come from NBX config.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize from config dict.

        ZERO FALLBACK: Required keys must be in config.
        """
        # ZERO FALLBACK validation (DDIM-specific - no DPM++ keys required)
        validated = DDIMSchedulerConfig.validate(config, "DDIMScheduler")

        # REQUIRED values - guaranteed present after validation
        self.num_train_timesteps = validated["num_train_timesteps"]
        beta_start = validated["beta_start"]
        beta_end = validated["beta_end"]
        beta_schedule = validated["beta_schedule"]
        self.prediction_type = PredictionType(validated["prediction_type"])
        self.timestep_spacing = validated["timestep_spacing"]

        # OPTIONAL values (safe defaults from validator)
        self.clip_sample = validated.get("clip_sample", True)
        self.clip_sample_range = validated.get("clip_sample_range", 1.0)
        self.eta = validated.get("eta", 0.0)  # 0 = deterministic DDIM
        self.thresholding = validated["thresholding"]
        self.sample_max_value = validated["sample_max_value"]
        self.steps_offset = validated["steps_offset"]
        # ZERO HARDCODE: Get from config instead of hardcoding 0.995
        self.dynamic_thresholding_ratio = validated.get("dynamic_thresholding_ratio", 0.995)

        # Compute noise schedule
        betas = get_beta_schedule(
            beta_schedule,
            self.num_train_timesteps,
            beta_start,
            beta_end
        )
        self.alphas, self.alphas_cumprod = betas_to_alphas(betas)

        # CogVideoX DDIM variant (CogVideoXDDIMScheduler) - two init-time
        # alphas_cumprod transforms, faithful to the vendor source
        # (diffusers schedulers/scheduling_ddim_cogvideox.py); the step math
        # itself is algebraically standard DDIM eta=0 (their a_t/b_t form
        # expands to it), so only the schedule table differs. Inert when the
        # config keys are absent (plain DDIM/DDPM unchanged).
        snr_shift_scale = validated.get("snr_shift_scale")
        if snr_shift_scale:
            self.alphas_cumprod = self.alphas_cumprod / (
                snr_shift_scale + (1 - snr_shift_scale) * self.alphas_cumprod)
        if validated.get("rescale_betas_zero_snr"):
            # Zero-terminal-SNR rescale (arXiv:2305.08891 Algorithm 1),
            # applied directly on alphas_cumprod as the vendor does.
            ab_sqrt = self.alphas_cumprod.sqrt()
            ab_0 = ab_sqrt[0].clone()
            ab_T = ab_sqrt[-1].clone()
            ab_sqrt = (ab_sqrt - ab_T) * (ab_0 / (ab_0 - ab_T))
            self.alphas_cumprod = ab_sqrt ** 2

        self.final_alpha_cumprod = torch.tensor(1.0)

        # State
        self.num_inference_steps: Optional[int] = None
        self.timesteps: Optional[torch.Tensor] = None
        self._step_index: Optional[int] = None

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Optional[torch.device] = None,
        **kwargs
    ) -> None:
        """Set timesteps for inference."""
        self.num_inference_steps = num_inference_steps
        # every spacing through the shared helpers - trailing included, the vendor's formula for DDIM as for the
        # others since 2026-10-30 (DDIM carried its own copy while the shared one computed linspace)
        self.timesteps = get_timesteps(
            self.timestep_spacing,
            num_inference_steps,
            self.num_train_timesteps
        )

        if device is not None:
            self.timesteps = self.timesteps.to(device)
            self.alphas_cumprod = self.alphas_cumprod.to(device)

        self._step_index = None


    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: Union[int, torch.Tensor]) -> torch.Tensor:
        return vp_add_noise(self.alphas_cumprod, original_samples, noise, timestep)

    def _init_step_index(self, timestep: Union[int, torch.Tensor]) -> None:
        """Initialize step index from timestep using shared helper."""
        assert self.timesteps is not None
        self._step_index = init_step_index(self.timesteps, timestep)

    @property
    def step_index(self):
        return self._step_index

    def _threshold_sample(self, sample: torch.Tensor) -> torch.Tensor:
        """Dynamic thresholding from Imagen using shared helper."""
        return threshold_sample(sample, self.dynamic_thresholding_ratio, self.sample_max_value)

    def _resolve_alphas(self, timestep_val, device):
        """Return `(alpha_prod_t, alpha_prod_t_prev)` on `device` for the current step."""
        assert self._step_index is not None and self.timesteps is not None
        # Previous timestep
        if self.timestep_spacing == "trailing":
            # Diffusers-DDIM convention (DDIM/CogVideoX): constant stride
            # prev = t - T // N, with prev < 0 → final_alpha and prev == 0 →
            # alphas_cumprod[0]. Under trailing the list gaps alternate 33/34
            # (rounding), so the next-list-entry convention below drifts off
            # the vendor trajectory by ~1 table row per step (0.022 over a
            # 30-step v-pred denoise). Gated on the (previously unused)
            # trailing path so legacy DDIM/DDPM behavior is untouched.
            prev_timestep = int(timestep_val) - (self.num_train_timesteps // self.num_inference_steps)
            alpha_prod_t_prev = self.alphas_cumprod[int(prev_timestep)] if prev_timestep >= 0 else self.final_alpha_cumprod
        else:
            prev_timestep = 0 if self._step_index == len(self.timesteps) - 1 else int(self.timesteps[self._step_index + 1].item())
            alpha_prod_t_prev = self.alphas_cumprod[int(prev_timestep)] if prev_timestep > 0 else self.final_alpha_cumprod
        alpha_prod_t = self.alphas_cumprod[int(timestep_val)]
        # Ensure on same device
        if alpha_prod_t.device != device:
            alpha_prod_t = alpha_prod_t.to(device)
            alpha_prod_t_prev = alpha_prod_t_prev.to(device)
        return alpha_prod_t, alpha_prod_t_prev

    def _predict_x0_eps(self, model_output, sample, sqrt_alpha_prod_t, sqrt_one_minus_alpha_prod_t):
        """Convert model output into `(pred_x0, pred_epsilon)` and apply thresholding/clipping."""
        # Predict x0 based on prediction type
        if self.prediction_type == PredictionType.EPSILON:
            pred_x0 = (sample - sqrt_one_minus_alpha_prod_t * model_output) / sqrt_alpha_prod_t.clamp(min=1e-8)
            pred_epsilon = model_output
        elif self.prediction_type == PredictionType.V_PREDICTION:
            pred_x0 = sqrt_alpha_prod_t * sample - sqrt_one_minus_alpha_prod_t * model_output
            pred_epsilon = sqrt_alpha_prod_t * model_output + sqrt_one_minus_alpha_prod_t * sample
        else:
            pred_x0 = model_output
            pred_epsilon = (sample - sqrt_alpha_prod_t * pred_x0) / sqrt_one_minus_alpha_prod_t.clamp(min=1e-8)
        # Thresholding
        if self.thresholding:
            pred_x0 = self._threshold_sample(pred_x0)
        elif self.clip_sample:
            pred_x0 = pred_x0.clamp(-self.clip_sample_range, self.clip_sample_range)
        return pred_x0, pred_epsilon

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[int, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
        **kwargs
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """
        DDIM step.

        Matches diffusers DDIMScheduler.step() behavior.
        """
        if self.num_inference_steps is None:
            raise RuntimeError(
                "ZERO FALLBACK: set_timesteps() must be called before step()"
            )

        # Handle variance prediction (8-channel output)
        if model_output.shape[1] == sample.shape[1] * 2:
            model_output, _ = model_output.chunk(2, dim=1)

        # Initialize step index if needed
        if self._step_index is None:
            self._init_step_index(timestep)

        timestep_val = timestep.item() if isinstance(timestep, torch.Tensor) else timestep
        # Alpha values
        alpha_prod_t, alpha_prod_t_prev = self._resolve_alphas(timestep_val, sample.device)
        # Sqrt values
        sqrt_alpha_prod_t = alpha_prod_t ** 0.5
        sqrt_one_minus_alpha_prod_t = (1 - alpha_prod_t) ** 0.5
        sqrt_alpha_prod_t_prev = alpha_prod_t_prev ** 0.5
        pred_x0, pred_epsilon = self._predict_x0_eps(
            model_output, sample, sqrt_alpha_prod_t, sqrt_one_minus_alpha_prod_t
        )

        # DDIM formula
        # sigma = eta * sqrt((1-alpha_prev)/(1-alpha) * (1 - alpha/alpha_prev))
        variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
        variance = variance.clamp(min=0)
        sigma = self.eta * (variance ** 0.5)

        # Direction pointing to x_t
        pred_direction = (1 - alpha_prod_t_prev - sigma ** 2).clamp(min=0) ** 0.5 * pred_epsilon

        # x_{t-1}
        prev_sample = sqrt_alpha_prod_t_prev * pred_x0 + pred_direction

        # SAMPLE
        # Add noise if eta > 0
        if self.eta > 0:
            from neurobrix.pytorch import run_stream
            if run_stream.active():
                # A seeded run: the run stream's next draw (the vendor's one generator, continued).
                noise = run_stream.next_normal(tuple(sample.shape)).to(device=sample.device, dtype=sample.dtype)
            else:
                noise = torch.randn(
                    sample.shape,
                    generator=generator,
                    device=sample.device,
                    dtype=sample.dtype
                )
            prev_sample = prev_sample + sigma * noise

        # Increment step index
        assert self._step_index is not None
        self._step_index += 1

        if return_dict:
            return {"prev_sample": prev_sample, "pred_original_sample": pred_x0}
        return prev_sample


    def scale_model_input(
        self,
        sample: torch.Tensor,
        timestep: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        """DDIM doesn't scale input."""
        return sample

    @property
    def init_noise_sigma(self) -> float:
        """Initial noise sigma."""
        return 1.0

    # --- resumable renders (see core/runtime/render_checkpoint.py) ---------

    def checkpoint_state(self):
        """Resumable: this solver's step is a function of (sample, sigma) with
        no history across steps, so only the step index travels."""
        return {"_step_index": self._step_index}

    def restore_state(self, state) -> None:
        self._step_index = state.get("_step_index")

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "DDIMScheduler":
        """Create scheduler from NBX config."""
        return cls(config)
