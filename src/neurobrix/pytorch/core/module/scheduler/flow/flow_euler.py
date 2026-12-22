# pytorch/core/module/scheduler/flow/flow_euler.py
"""
Flow Euler Scheduler for Flux and SD3.

Implements flow matching ODE solver using Euler method.

CRITICAL: shift parameter differs between models:
- Flux: shift=3.0
- SD3: shift=1.0

ZERO FALLBACK: shift MUST come from NBX config.
"""
import torch
from typing import Dict, Any, Union, Optional
from neurobrix.core.module.scheduler.base import FlowSchedulerBase
from neurobrix.pytorch.core.module.scheduler.utils.helpers import flow_add_noise
from neurobrix.core.module.scheduler.config import FlowSchedulerConfig
from neurobrix.core.module.scheduler.flow.flow_euler import dynamic_shift_mu, flow_sigma_schedule, validate_dynamic_shift_length, validate_sigma_schedule  # this file's pure names: one object, shared state


class FlowEulerScheduler(FlowSchedulerBase):
    """
    Flow Matching Euler Scheduler.

    For flow matching: dx/dt = v(x, t)
    Integration: x_{t-dt} = x_t - dt * v

    Used by: Flux, SD3, Rectified Flow models.

    ZERO FALLBACK: shift parameter MUST come from NBX config.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize from config dict.

        ZERO FALLBACK: Required keys must be in config.
        """
        # ZERO FALLBACK validation for flow scheduler
        validated = FlowSchedulerConfig.validate(config, "FlowEulerScheduler")

        # REQUIRED values - CRITICAL for correct output
        self.num_train_timesteps = validated["num_train_timesteps"]
        self.shift = validated["shift"]  # CRITICAL: 3.0 for Flux, 1.0 for SD3

        # OPTIONAL values
        self.base_image_seq_len = validated.get("base_image_seq_len", 256)
        self.max_image_seq_len = validated.get("max_image_seq_len", 4096)
        self.base_shift = validated.get("base_shift", 0.5)
        self.max_shift = validated.get("max_shift", 1.15)
        self.invert_sigmas = validated.get("invert_sigmas", False)
        # The PIPELINE's sigma schedule, when it is not the scheduler's own
        # linspace: a value the container carries (registry `sigma_schedule`
        # on the scheduler component, merged into this config by the executor).
        # Read from the raw config: the validator keeps only scheduler keys.
        self.sigma_schedule = validate_sigma_schedule(config.get("sigma_schedule"))
        # The LENGTH the pipeline's dynamic shift reads, when it is not the total
        # token count (registry `dynamic_shift_length`, carried like sigma_schedule).
        self.dynamic_shift_length = validate_dynamic_shift_length(config.get("dynamic_shift_length"))
        self.shift_frames_pointer = (self.dynamic_shift_length or {}).get("frames")

        # State
        self.num_inference_steps: Optional[int] = None
        self.timesteps: torch.Tensor = torch.empty(0)
        self.sigmas = None
        self._step_index = 0

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Optional[torch.device] = None,
        **kwargs
    ) -> None:
        """
        Set timesteps for inference.

        The sigmas run 1 -> 0 (0 -> 1 inverted); the timesteps the loop reads are
        the raw `sigma * num_train_timesteps` every scheduler emits (contract 2.2:
        the denoiser's declared timestep_scale and convention apply to them).
        """
        self.num_inference_steps = num_inference_steps

        # Dynamic shift based on image size (for Flux)
        image_seq_len = kwargs.get("image_seq_len", None)
        if image_seq_len is not None:
            # Compute dynamic shift
            mu = dynamic_shift_mu(self.dynamic_shift_length, self._calculate_mu,
                                  image_seq_len, kwargs.get("frames"))
        else:
            mu = self.shift

        # Flow sigmas: 1 → 0 - the scheduler's own linspace, or the
        # pipeline's declared schedule family (data-driven, never a model name).
        if self.sigma_schedule is None or self.sigma_schedule["family"] == "linspace":
            sigmas = torch.linspace(1, 0, num_inference_steps + 1)[:-1]   # byte-stable as before
        else:
            sigmas = torch.tensor(
                flow_sigma_schedule(self.sigma_schedule, num_inference_steps), dtype=torch.float32)

        # Apply shift (time-shifting for better denoising)
        if mu != 1.0:
            sigmas = self._apply_shift(sigmas, mu)

        # Inverted-sigma flow (Mochi: invert_sigmas=True). Diffusers'
        # FlowMatchEulerDiscreteScheduler flips the schedule with
        # `sigmas = 1 - sigmas` and a TERMINAL sigma of 1 (not 0):
        # the trajectory runs 0 -> 1 and the velocity convention is reversed.
        # Without this, the denoising direction is wrong and the latents never
        # leave the noise distribution (uniform-noise output). Gated on
        # invert_sigmas, so non-inverted flow models (Flux/SD3/Wan) are
        # untouched.
        if self.invert_sigmas:
            sigmas = 1.0 - sigmas

        self.sigmas = sigmas
        self.timesteps = sigmas * self.num_train_timesteps

        if device is not None:
            self.timesteps = self.timesteps.to(device)
            self.sigmas = self.sigmas.to(device)

        self._step_index = 0

    def _calculate_mu(self, image_seq_len: int) -> float:
        """Calculate dynamic shift (mu) based on image sequence length."""
        # Linear interpolation between base_shift and max_shift
        m = (self.max_shift - self.base_shift) / (self.max_image_seq_len - self.base_image_seq_len)
        b = self.base_shift - m * self.base_image_seq_len
        mu = image_seq_len * m + b
        return mu

    def _apply_shift(self, timesteps: torch.Tensor, mu: float) -> torch.Tensor:
        """Apply time shift transformation."""
        # shift * t / (1 + (shift - 1) * t)
        return mu * timesteps / (1 + (mu - 1) * timesteps)

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: Union[float, torch.Tensor]) -> torch.Tensor:
        return flow_add_noise(self.sigmas, self.timesteps, original_samples, noise, timestep, self.invert_sigmas)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[float, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
        **kwargs
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Flow Euler step.

        For flow matching: x_{t-1} = x_t + dt * v
        where dt = sigma_{i+1} - sigma_i (negative since going 1→0). The step
        reads the sigmas at its own step index (the raw `timestep` is the
        denoiser's input, not the step's), as diffusers' FlowMatchEuler does.
        """
        if self.num_inference_steps is None:
            raise RuntimeError(
                "ZERO FALLBACK: set_timesteps() must be called before step()"
            )

        sigma = self.sigmas[self._step_index].item()
        # Next sigma. The terminal sigma is 1.0 for inverted flow (Mochi) and
        # 0.0 otherwise - mirrors the torch.cat([sigmas, ones/zeros]) terminal
        # append in diffusers FlowMatchEulerDiscreteScheduler.
        if self._step_index < len(self.sigmas) - 1:
            sigma_next = self.sigmas[self._step_index + 1].item()
        else:
            sigma_next = 1.0 if self.invert_sigmas else 0.0

        # dt is negative (going from 1 to 0)
        dt = sigma_next - sigma

        # Euler step: x_{t-1} = x_t + dt * v
        # Since dt is negative and v points from noise to data,
        # this moves us from noise towards data
        prev_sample = sample + dt * model_output

        self._step_index += 1

        if return_dict:
            return {"prev_sample": prev_sample}
        return prev_sample

    def scale_model_input(
        self,
        sample: torch.Tensor,
        timestep: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """
        Scale model input.

        Flow models typically don't scale input.
        """
        return sample


    @property
    def init_noise_sigma(self) -> float:
        """Initial noise sigma (1.0 for flow matching)."""
        return 1.0

    # --- resumable renders (see core/runtime/render_checkpoint.py) ---------

    def checkpoint_state(self):
        """Resumable: this solver's step is a function of (sample, sigma) with
        no history across steps, so only the step index travels."""
        return {"_step_index": self._step_index}

    def restore_state(self, state) -> None:
        self._step_index = state.get("_step_index")

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "FlowEulerScheduler":
        """Create scheduler from NBX config."""
        return cls(config)


class RectifiedFlowScheduler(FlowSchedulerBase):
    """
    Rectified Flow Scheduler.

    Direct path ODE from noise to data.
    Used by: Rectified Flow models, InstaFlow.

    ZERO FALLBACK: All required values from NBX config.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize from config dict."""
        validated = FlowSchedulerConfig.validate(config, "RectifiedFlowScheduler")

        self.num_train_timesteps = validated["num_train_timesteps"]
        self.shift = validated.get("shift", 1.0)

        self.num_inference_steps: Optional[int] = None
        self.timesteps: torch.Tensor = torch.empty(0)
        self.sigmas = None
        self._step_index = 0

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Optional[torch.device] = None,
        **kwargs
    ) -> None:
        """Set timesteps for inference: sigmas 1 -> 0, timesteps the raw `sigma * num_train_timesteps`."""
        self.num_inference_steps = num_inference_steps

        # Linear sigmas from 1 to 0
        self.sigmas = torch.linspace(1, 0, num_inference_steps + 1)[:-1]
        self.timesteps = self.sigmas * self.num_train_timesteps

        if device is not None:
            self.sigmas = self.sigmas.to(device)
            self.timesteps = self.timesteps.to(device)

        self._step_index = 0

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: Union[float, torch.Tensor]) -> torch.Tensor:
        return flow_add_noise(self.sigmas, self.timesteps, original_samples, noise, timestep, False)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[float, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
        **kwargs
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """Rectified flow step."""
        if self.num_inference_steps is None:
            raise RuntimeError(
                "ZERO FALLBACK: set_timesteps() must be called before step()"
            )

        # Get dt on the sigmas at this step's index
        sigma = self.sigmas[self._step_index].item()
        if self._step_index < len(self.sigmas) - 1:
            sigma_next = self.sigmas[self._step_index + 1].item()
        else:
            sigma_next = 0.0

        dt = sigma_next - sigma

        # Euler step
        prev_sample = sample + dt * model_output

        self._step_index += 1

        if return_dict:
            return {"prev_sample": prev_sample}
        return prev_sample

    def scale_model_input(
        self,
        sample: torch.Tensor,
        timestep: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """Scale model input (no scaling for rectified flow)."""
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
    def from_config(cls, config: Dict[str, Any]) -> "RectifiedFlowScheduler":
        """Create scheduler from NBX config."""
        return cls(config)
