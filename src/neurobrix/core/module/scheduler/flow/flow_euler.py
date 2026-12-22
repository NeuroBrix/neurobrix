"""The sigmas of a flow-matching Euler run as its creator's pipeline draws them (contract 2.4): the declared family of
the schedule, its shift, and the length a dynamic shift is computed from."""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import numpy as np

from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.module.scheduler.config import refuse

SIGMA_SCHEDULE_FAMILIES = ("linspace", "linspace_inclusive", "linear_quadratic", "linspace_to_sigma_min")
DYNAMIC_SHIFT_LENGTH_FAMILIES = ("total", "per_frame_sqrt_frames")


def sigma_schedule_facts(decl: Mapping[str, Any], where: str) -> Dict[str, Any]:
    """The declared `sigma_schedule`: its family, and the two numbers the linear-quadratic one takes."""
    where = f"{where} sigma_schedule"
    facts = {"family": read_fact(decl, "family", where=where, kind=str, allowed=SIGMA_SCHEDULE_FAMILIES)}
    if facts["family"] == "linear_quadratic":
        facts["threshold_noise"] = float(read_fact(decl, "threshold_noise", where=where, kind=float))
        facts["linear_steps"] = read_fact(decl, "linear_steps", where=where, kind=int, nullable=True)
    return facts


def dynamic_shift_length_facts(decl: Mapping[str, Any], where: str) -> Dict[str, Any]:
    """The length a pipeline's dynamic shift is computed from.

    total: mu = lin(image_seq_len), FluxPipeline's calculate_shift over every packed token.
    per_frame_sqrt_frames: mu = lin(image_seq_len / frames) * sqrt(frames) - hpcai-tech Open-Sora v2,
    opensora/utils/sampling.py get_schedule (`shift_alpha = get_res_lin_function(...)(image_seq_len)`
    over ONE frame's tokens, then `shift_alpha *= math.sqrt(num_frames)` over the latent frames).
    `frames` names the runtime pointer holding the latent frame count (e.g. runtime.latent_frames)."""
    where = f"{where} dynamic_shift_length"
    facts = {"family": read_fact(decl, "family", where=where, kind=str, allowed=DYNAMIC_SHIFT_LENGTH_FAMILIES)}
    if facts["family"] == "per_frame_sqrt_frames":
        facts["frames"] = read_fact(decl, "frames", where=where, kind=str)
        if not facts["frames"].startswith("runtime."):
            raise refuse(where, f"'frames' = {facts['frames']!r}; the contract requires the runtime pointer of the "
                                f"latent frame count (e.g. runtime.latent_frames).")
    return facts


def dynamic_shift(facts: Mapping[str, Any], where: str, image_seq_len: Optional[int], frames: Optional[int]) -> float:
    """The shift of a run whose container shifts by the length of its latents: linear between (base_image_seq_len,
    base_shift) and (max_image_seq_len, max_shift), applied as it is (`time_shift_type: linear`) or as its exponential:
    exp(mu) / (exp(mu) + 1 / sigma - 1) is `shifted` by exp(mu)."""
    if image_seq_len is None:
        raise refuse(where, "'use_dynamic_shifting' is true and the flow gives no packed latent length to shift by.")
    slope = (facts["max_shift"] - facts["base_shift"]) / (facts["max_image_seq_len"] - facts["base_image_seq_len"])

    def lin(length: int) -> float:
        return length * slope + facts["base_shift"] - slope * facts["base_image_seq_len"]

    decl = facts["dynamic_shift_length"]
    form = math.exp if facts["time_shift_type"] == "exponential" else float
    if decl["family"] == "total":
        return form(lin(image_seq_len))
    if frames is None:
        raise refuse(where, f"'dynamic_shift_length' reads the latent frame count ({decl['frames']}) and the flow "
                            f"gives none.")
    frames = int(frames)
    if frames < 1 or image_seq_len % frames:
        raise refuse(where, f"'dynamic_shift_length' per_frame_sqrt_frames: {image_seq_len} packed tokens do not split "
                            f"into {frames} frame(s) ({decl['frames']}).")
    return form(lin(image_seq_len // frames) * math.sqrt(frames))


def shifted(sigmas: Any, shift: float) -> Any:
    return shift * sigmas / (1 + (shift - 1) * sigmas)


def flow_sigma_schedule(decl: Mapping[str, Any], num_steps: int, *, where: str, shift: float,
                        num_train_timesteps: int) -> np.ndarray:
    """The `num_steps` sigmas a pipeline hands its scheduler, from noise to image, before the shift and the inversion.

    linspace: `linspace(1, 0, n + 1)[:-1]`. linspace_inclusive: `linspace(1, 0, n)`.
    linear_quadratic: genmo's schedule, as diffusers' MochiPipeline passes it (pipelines/mochi/pipeline_mochi.py
    L61-75, from genmo models infer.py L77): `linear_steps` (null: n // 2) linear steps up to threshold_noise, then a
    quadratic to 1; returned as 1 - x.
    linspace_to_sigma_min: the pipeline hands the scheduler a step count alone, and it draws them down to its own
    smallest sigma, 1 / num_train_timesteps shifted once."""
    family = decl["family"]
    if family == "linspace":
        return np.linspace(1.0, 0.0, num_steps + 1)[:-1]
    if family == "linspace_inclusive":
        return np.linspace(1.0, 0.0, num_steps)
    if family == "linspace_to_sigma_min":
        return np.linspace(1.0, shifted(1.0 / num_train_timesteps, shift), num_steps)
    thr, linear_steps = decl["threshold_noise"], decl["linear_steps"]
    linear_steps = num_steps // 2 if linear_steps is None else linear_steps
    if linear_steps < 1 or linear_steps >= num_steps:
        raise refuse(where, f"'sigma_schedule' linear_quadratic takes 1 <= linear_steps < steps; got {linear_steps} "
                            f"linear step(s) for {num_steps} step(s).")
    lin = [i * thr / linear_steps for i in range(linear_steps)]
    diff = linear_steps - thr * num_steps
    q_steps = num_steps - linear_steps
    q_coef = diff / (linear_steps * q_steps ** 2)
    l_coef = thr / linear_steps - 2 * diff / (q_steps ** 2)
    const = q_coef * (linear_steps ** 2)
    quad = [q_coef * (i ** 2) + l_coef * i + const for i in range(linear_steps, num_steps)]
    return np.array([1.0 - x for x in lin + quad], dtype=np.float64)
