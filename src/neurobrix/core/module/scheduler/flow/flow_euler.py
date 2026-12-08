# core/scheduler/flow/flow_euler.py
"""
Flow Euler Scheduler for Flux and SD3.

Implements flow matching ODE solver using Euler method.

CRITICAL: shift parameter differs between models:
- Flux: shift=3.0
- SD3: shift=1.0

ZERO FALLBACK: shift MUST come from NBX config.
"""

import math

from ..config import SchedulerConfigError


# ---------------------------------------------------------------------------
# Pipeline sigma schedules (R30: mirrored, numpy-only, in triton/scheduler/flow_euler.py)
# ---------------------------------------------------------------------------

SIGMA_SCHEDULE_FAMILIES = ("linspace", "linspace_inclusive", "linear_quadratic")


def validate_sigma_schedule(decl):
    """The declared pipeline sigma schedule, checked; None = the scheduler's linspace."""
    if decl is None:
        return None
    if not isinstance(decl, dict) or decl.get("family") not in SIGMA_SCHEDULE_FAMILIES:
        raise SchedulerConfigError(
            f"ZERO FALLBACK: unknown sigma_schedule {decl!r}; families: {SIGMA_SCHEDULE_FAMILIES}.")
    if decl["family"] == "linear_quadratic" and not isinstance(decl.get("threshold_noise"), (int, float)):
        raise SchedulerConfigError(
            f"ZERO FALLBACK: sigma_schedule linear_quadratic needs a numeric threshold_noise, got {decl!r}.")
    return dict(decl)


DYNAMIC_SHIFT_LENGTH_FAMILIES = ("total", "per_frame_sqrt_frames")


def validate_dynamic_shift_length(decl):
    """The length a pipeline's dynamic shift is computed from, as the container declares it.

    total (absent): mu = lin(image_seq_len) — FluxPipeline's calculate_shift over every packed token.
    per_frame_sqrt_frames: mu = lin(image_seq_len / frames) * sqrt(frames) — hpcai-tech Open-Sora v2,
    opensora/utils/sampling.py get_schedule (`shift_alpha = get_res_lin_function(...)(image_seq_len)`
    over ONE frame's tokens, then `shift_alpha *= math.sqrt(num_frames)` over the latent frames).
    `frames` names the runtime pointer holding the latent frame count (e.g. runtime.latent_frames).
    """
    if decl is None:
        return None
    if not isinstance(decl, dict) or decl.get("family") not in DYNAMIC_SHIFT_LENGTH_FAMILIES:
        raise SchedulerConfigError(
            f"ZERO FALLBACK: unknown dynamic_shift_length {decl!r}; families: {DYNAMIC_SHIFT_LENGTH_FAMILIES}.")
    if decl["family"] == "per_frame_sqrt_frames" and not (
            isinstance(decl.get("frames"), str) and decl["frames"].startswith("runtime.")):
        raise SchedulerConfigError(
            f"ZERO FALLBACK: dynamic_shift_length per_frame_sqrt_frames needs `frames`, the runtime pointer "
            f"of the latent frame count (e.g. runtime.latent_frames), got {decl!r}.")
    return dict(decl)


def dynamic_shift_mu(decl, calculate_mu, image_seq_len: int, frames) -> float:
    if decl is None or decl["family"] == "total":
        return calculate_mu(image_seq_len)
    if frames is None:
        raise SchedulerConfigError(
            f"ZERO FALLBACK: dynamic_shift_length per_frame_sqrt_frames needs the latent frame count "
            f"({decl['frames']}); the caller passed none.")
    frames = int(frames)
    if frames < 1 or image_seq_len % frames:
        raise SchedulerConfigError(
            f"ZERO FALLBACK: dynamic_shift_length per_frame_sqrt_frames: {image_seq_len} packed tokens do not "
            f"split into {frames} frame(s) ({decl['frames']}).")
    return calculate_mu(image_seq_len // frames) * math.sqrt(frames)


def flow_sigma_schedule(decl, num_steps: int):
    """The flow sigmas 1 -> 0 (before shift and inversion), num_steps of them.

    linspace: `linspace(1, 0, n + 1)[:-1]` (the scheduler's own).
    linear_quadratic: genmo's schedule, as diffusers' MochiPipeline passes it
    (pipelines/mochi/pipeline_mochi.py L61-75, from genmo models infer.py L77):
    `linear_steps` (default n // 2) linear steps up to threshold_noise, then a
    quadratic to 1; returned as 1 - x.
    """
    import numpy as np
    if decl is None or decl.get("family") == "linspace":
        return np.linspace(1, 0, num_steps + 1)[:-1]
    if decl.get("family") == "linspace_inclusive":
        return np.linspace(1.0, 0.0, num_steps)
    thr = float(decl["threshold_noise"])
    linear_steps = decl.get("linear_steps")
    linear_steps = num_steps // 2 if linear_steps is None else int(linear_steps)
    if linear_steps < 1 or linear_steps >= num_steps:
        raise SchedulerConfigError(
            f"ZERO FALLBACK: sigma_schedule linear_quadratic needs 1 <= linear_steps < steps; "
            f"got linear_steps={linear_steps} at {num_steps} step(s) (the vendor's schedule "
            f"divides by linear_steps and by the quadratic steps).")
    lin = [i * thr / linear_steps for i in range(linear_steps)]
    diff = linear_steps - thr * num_steps
    q_steps = num_steps - linear_steps
    q_coef = diff / (linear_steps * q_steps ** 2)
    l_coef = thr / linear_steps - 2 * diff / (q_steps ** 2)
    const = q_coef * (linear_steps ** 2)
    quad = [q_coef * (i ** 2) + l_coef * i + const for i in range(linear_steps, num_steps)]
    return np.array([1.0 - x for x in lin + quad], dtype=np.float64)


# SEP-b scaffold: the names of this file bound to a library live in its PyTorch branch copy
# (neurobrix.pytorch.core.module.scheduler.flow.flow_euler; the Triton branch runs neurobrix.triton.scheduler),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, "pytorch")
