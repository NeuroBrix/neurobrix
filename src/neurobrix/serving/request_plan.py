"""The plan a served request needs: a daemon plans once, at its load, at the size its container declares; a request of
another size, frame count or batch is planned again before its first step, by the planner `run` plans with.

Before: a diffusion request of another size ran its whole denoising under the load's plan and was refused at the decoder
(CogVideoX, 360x240 under a 480x720 plan), every step paid.

Contract. `input_config_of` in: the request's keys as the daemon receives them, the `InputConfig` in force, the
container's runtime defaults, topology and cache path. Out: the `InputConfig` this request is planned with, or None when
its axes are the ones in force: a request at the planned size plans nothing. Each axis is resolved by the run's own rule
(`run.planned_size`, `request_config.request_batch`), from the request then the container, never from the request before.
Decides nothing of the plan, holds no tensor.

An upscaler whose network takes the photo's size is loaded without a plan (`waits_for_a_request`): its first request is
planned before its first step, then each one of another size.

A decode session's plan prices its reach, not an image's size: of its axes only a batch larger than the planned one (an
image generation the request guides) is planned again, for the plan of the larger batch holds the smaller.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Mapping, Optional

from neurobrix import branch_door as _branch_door
from neurobrix.core.runtime_values import resolve

#: the request's axes: the `InputConfig` field, and how a refusal names it
AXES = {"height": "height", "width": "width", "num_frames": "frames", "batch_size": "batch"}


def request_of(params: Mapping[str, Any]) -> SimpleNamespace:
    """The request's size facts, under the names a run's rules read them by."""
    return SimpleNamespace(height=params.get("height"), width=params.get("width"), num_frames=params.get("num_frames"),
                           guidance_scale=params.get("cfg"), input_image=params.get("image_path"),
                           last_image=params.get("last_image_path"))


def input_config_of(params: Mapping[str, Any], planned: Any, defaults: Mapping[str, Any], topology: Mapping[str, Any],
                    cache_path: Any, decode_session: bool) -> Optional[Any]:
    """The `InputConfig` the request is planned with, None when `planned` holds it."""
    from neurobrix.cli.commands.run import planned_size
    asked = request_of(params)
    request_batch = _branch_door.names("prism", "request_config", "request_batch")[0]
    batch_size, guidance_passes = request_batch(asked, defaults, 1, topology, cache_path)
    fields = {"batch_size": batch_size, "guidance_passes": guidance_passes}
    if decode_session:
        return dataclasses.replace(planned, **fields) if batch_size > planned.batch_size else None
    fields["height"], fields["width"] = planned_size(asked, defaults, cache_path)
    fields["num_frames"] = resolve("num_frames", asked, defaults, default=None)
    if all(getattr(planned, k) == v for k, v in fields.items()):
        return None
    return dataclasses.replace(planned, **fields)


def waits_for_a_request(input_config: Any, cache_path: Any) -> bool:
    """Whether a load has no size to plan at: an upscaler's network reads the photo's own (`planned_size` of a request
    that names nothing gives none), so its first request is the first thing there is to plan."""
    from neurobrix.core.module.vision.input_processor import is_upscaler
    return is_upscaler(cache_path) and None in (input_config.height, input_config.width)


def said(input_config: Any) -> str:
    """The axes of `input_config`, for a log line or a refusal: `height 240, width 360, frames 49, batch 2`."""
    return ", ".join(f"{name} {getattr(input_config, field)}" for field, name in AXES.items()
                     if getattr(input_config, field) is not None)
