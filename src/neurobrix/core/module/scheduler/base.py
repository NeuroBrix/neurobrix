"""
NeuroBrix Universal Scheduler System.

Provides unified interfaces for all scheduler types:
- DiffusionSchedulerBase: Image/Video/Audio diffusion models
- FlowSchedulerBase: Flow matching models (Flux, SD3)
- SamplerBase: LLM token sampling

Enterprise Grade: ZERO DIFFUSERS DEPENDENCY at runtime.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union
from enum import Enum


class PredictionType(Enum):
    """Model output prediction type."""
    EPSILON = "epsilon"           # Predicts noise
    V_PREDICTION = "v_prediction" # Predicts velocity
    SAMPLE = "sample"             # Predicts clean sample (x0)
    FLOW = "flow"                 # Predicts flow vector (for flow matching)
    FLOW_PREDICTION = "flow_prediction"  # Flow prediction (Sana, newer flow models)


# =============================================================================
# LEGACY INTERFACE (for backward compatibility)
# =============================================================================

class Scheduler(ABC):
    """
    Abstract base class for all schedulers (legacy interface).
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize scheduler with config.

        Args:
            config: Configuration dictionary (from scheduler_config.json)
        """
        self.config = config
        self.timesteps = None
        self.sigmas = None
        self.num_inference_steps = None

    @abstractmethod
    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Optional[Union[str, Any]] = None
    ):
        """
        Sets the discrete timesteps used for the diffusion chain.

        Args:
            num_inference_steps: Number of diffusion steps used to generate samples.
            device: Device to place timesteps on.
        """
        pass

    @abstractmethod
    def step(
        self,
        model_output: Any,
        timestep: Union[float, Any],
        sample: Any,
        return_dict: bool = True
    ) -> Union[Any, Dict[str, Any]]:
        """
        Predict the sample at the previous timestep by reversing the SDE.

        Args:
            model_output: Direct output from learned diffusion model.
            timestep: Current discrete timestep in the diffusion chain.
            sample: Current instance of sample being created by diffusion process.
            return_dict: Whether to return a dict or tuple.

        Returns:
            The predicted sample at the previous timestep (x_t-1).
        """
        pass


    @abstractmethod
    def scale_model_input(
        self,
        sample: Any,
        timestep: Optional[Union[float, Any]] = None
    ) -> Any:
        """
        Ensures interchangeability with schedulers that need to scale the denoising model input.
        """
        pass


# =============================================================================
# DIFFUSION SCHEDULER BASE
# =============================================================================

class DiffusionSchedulerBase(ABC):
    """
    Base class for diffusion schedulers.

    Used by: Image diffusion, Video diffusion, Audio diffusion
    Models: SD, SDXL, PixArt, Kandinsky, SVD, AnimateDiff, AudioLDM, etc.
    """

    # Configuration
    num_train_timesteps: int
    prediction_type: PredictionType

    # State
    timesteps: Optional[Any]
    num_inference_steps: Optional[int]

    # ------------------------------------------------------------------
    # Resumable renders - see core/runtime/render_checkpoint.py
    # ------------------------------------------------------------------
    #
    # A render checkpoint can only resume correctly if the scheduler's
    # per-step state is carried with the latent. Multistep solvers (UniPC,
    # DPM++) keep a history of previous model outputs, so a resume that
    # restored only the latent would silently produce a DIFFERENT image
    # from the uninterrupted run - the exact class of silent-wrong result
    # this engine refuses.
    #
    # The default is therefore "cannot be resumed". A scheduler opts in by
    # returning its state; one that does not is refused by the checkpoint,
    # loudly, and the render restarts from step 0.

    def checkpoint_state(self) -> Optional[Dict[str, Any]]:
        """Per-step state to carry across a resume, or None if not resumable.

        Returns plain, serialisable values only (ints, lists, numpy arrays)
        - the triton engine has the same need and R33 keeps torch out of
        that tree, so the state crosses as data, not as tensors.

        An empty dict means "resumable, and I carry nothing"; None means
        "do not resume me".
        """
        return None

    def restore_state(self, state: Dict[str, Any]) -> None:
        """Restore what `checkpoint_state` returned. Never called when that
        returned None."""
        raise NotImplementedError(
            f"{type(self).__name__} declared itself resumable but did not "
            f"implement restore_state()"
        )

    @abstractmethod
    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Any,
        **kwargs
    ) -> None:
        """Configure the timestep schedule."""
        pass

    @abstractmethod
    def step(
        self,
        model_output: Any,
        timestep: Union[int, Any],
        sample: Any,
        return_dict: bool = True,
        **kwargs
    ) -> Union[Dict[str, Any], Any]:
        """Compute one denoising step."""
        pass


    @abstractmethod
    def scale_model_input(
        self,
        sample: Any,
        timestep: Union[int, Any],
    ) -> Any:
        """Scale the model input if required."""
        pass

    def set_begin_index(self, begin_index: int = 0) -> None:
        slice_schedule_begin(self, begin_index)

    @property
    @abstractmethod
    def init_noise_sigma(self) -> float:
        """Initial noise sigma for sampling."""
        pass

    @classmethod
    @abstractmethod
    def from_config(cls, config: Dict[str, Any]) -> "DiffusionSchedulerBase":
        """Create scheduler from NBX config."""
        pass


# =============================================================================
# FLOW SCHEDULER BASE
# =============================================================================

class FlowSchedulerBase(ABC):
    """
    Base class for flow matching schedulers.

    Used by: Flux, Stable Diffusion 3, Rectified Flow models
    """

    num_train_timesteps: int
    timesteps: Any

    # ------------------------------------------------------------------
    # Resumable renders - see core/runtime/render_checkpoint.py
    # ------------------------------------------------------------------
    #
    # A render checkpoint can only resume correctly if the scheduler's
    # per-step state is carried with the latent. Multistep solvers (UniPC,
    # DPM++) keep a history of previous model outputs, so a resume that
    # restored only the latent would silently produce a DIFFERENT image
    # from the uninterrupted run - the exact class of silent-wrong result
    # this engine refuses.
    #
    # The default is therefore "cannot be resumed". A scheduler opts in by
    # returning its state; one that does not is refused by the checkpoint,
    # loudly, and the render restarts from step 0.

    def checkpoint_state(self) -> Optional[Dict[str, Any]]:
        """Per-step state to carry across a resume, or None if not resumable.

        Returns plain, serialisable values only (ints, lists, numpy arrays)
        - the triton engine has the same need and R33 keeps torch out of
        that tree, so the state crosses as data, not as tensors.

        An empty dict means "resumable, and I carry nothing"; None means
        "do not resume me".
        """
        return None

    def restore_state(self, state: Dict[str, Any]) -> None:
        """Restore what `checkpoint_state` returned. Never called when that
        returned None."""
        raise NotImplementedError(
            f"{type(self).__name__} declared itself resumable but did not "
            f"implement restore_state()"
        )

    @abstractmethod
    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Any,
        **kwargs
    ) -> None:
        """Configure timestep schedule (typically 0->1 for flow)."""
        pass

    @abstractmethod
    def step(
        self,
        model_output: Any,
        timestep: Union[float, Any],
        sample: Any,
        return_dict: bool = True,
        **kwargs
    ) -> Union[Dict[str, Any], Any]:
        """Compute one flow step."""
        pass

    @abstractmethod
    def scale_model_input(
        self,
        sample: Any,
        timestep: Union[float, Any],
    ) -> Any:
        """Scale input for flow models."""
        pass

    def set_begin_index(self, begin_index: int = 0) -> None:
        slice_schedule_begin(self, begin_index)

    @classmethod
    @abstractmethod
    def from_config(cls, config: Dict[str, Any]) -> "FlowSchedulerBase":
        """Create scheduler from NBX config."""
        pass


# =============================================================================
# LLM SAMPLER BASE (imported from autoregressive module)
# =============================================================================
# SamplerBase is semantically for LLM token sampling, not diffusion scheduling.
# The canonical definition lives in core.module.autoregressive.samplers.
# Re-exported here for backward compatibility only.

def validate_begin_index(timesteps, begin_index: int) -> int:
    if timesteps is None or len(timesteps) == 0:
        raise RuntimeError("ZERO FALLBACK: set_timesteps() must be called before set_begin_index().")
    idx = int(begin_index)
    if idx < 0 or idx >= len(timesteps):
        raise ValueError(
            f"ZERO FALLBACK: begin_index {idx} out of range for {len(timesteps)} timesteps."
        )
    return idx


def slice_schedule_begin(sched, begin_index: int) -> None:
    idx = validate_begin_index(sched.timesteps, begin_index)
    sched.timesteps = sched.timesteps[idx:]
    if getattr(sched, "_ts_np", None) is not None:
        sched._ts_np = sched._ts_np[idx:]
    if getattr(sched, "sigmas", None) is not None:
        sched.sigmas = sched.sigmas[idx:]
    sched._step_index = 0
    if hasattr(sched, "solver_order") and hasattr(sched, "model_outputs"):
        sched.model_outputs = [None] * sched.solver_order
        sched.lower_order_nums = 0
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [None] * sched.solver_order
        if hasattr(sched, "last_sample"):
            sched.last_sample = None
        if hasattr(sched, "this_order"):
            sched.this_order = 0


def __getattr__(name):
    # Resolved on request, never at import: the samplers module is part of
    # the ATen branch (R33) and the scheduler base is loaded by both engines.
    if name == "SamplerConfig":
        from neurobrix.core.module.autoregressive.samplers import SamplerConfig
        return SamplerConfig
    if name == "SamplerBase":
        from neurobrix import branch_door
        return branch_door.module("core", "module.autoregressive.samplers", mode="compiled").SamplerBase
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
