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
image generation the request guides) is planned again, for the plan of the larger batch holds the smaller. A request to
speak also sizes the parts of the voice: its prompt where the flow reads it in one pass (`ONE_PASS`), its sound to copy;
one that hands a component more than the plan in force priced (`_outgrows`) is planned again. So does a request about
images, videos and sounds: its largest medium for each tower, its whole conversation for the language model.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Mapping, Optional

from neurobrix import branch_door as _branch_door
from neurobrix.core.runtime_values import resolve

#: the flows that read their whole prompt in one pass, whatever the chunk a session's plan priced
ONE_PASS = ("dual_ar", "next_token_diffusion")
#: what a request says of the text to speak and of the voices to speak it in, as the run's variables
VOICE = ("mode", "prompt", "speaker", "no_voice", "reference_audio", "reference_text")
#: under this key a request carries (its flow, the rows of its prompt), once they are read
READ = "_flow_read"
#: the request's axes: the `InputConfig` field, and how a refusal names it
AXES = {"height": "height", "width": "width", "num_frames": "frames", "batch_size": "batch"}


def request_of(params: Mapping[str, Any]) -> SimpleNamespace:
    """The request's size facts, under the names a run's rules read them by."""
    return SimpleNamespace(height=params.get("height"), width=params.get("width"), num_frames=params.get("num_frames"),
                           guidance_scale=params.get("cfg"), cfg_2=params.get("cfg_2"),
                           input_image=params.get("image_path"), last_image=params.get("last_image_path"),
                           video=params.get("video_path"), video_at=params.get("video_at"),
                           video_frames=params.get("video_frames"), mask_image=params.get("mask_path"),
                           mode=params.get("mode"), input_video=params.get("input_video"),
                           **{name: params.get(name) for name in ("num_images", "pag_scale", "guidance_mode",
                                                                  "negative_prompt", "tile", "tile_pad", "tile_overlap",
                                                                  "patches_size", "padding", "pre_pad")})


def flow_of(params: Mapping[str, Any], topology: Mapping[str, Any], cache_path: Any, name: Optional[str]) -> Any:
    """The flow of a request to a model that sees or hears: its media, or the turns that hold them, and its voice."""
    voice = {f"global.{key}": params[key] for key in VOICE if params.get(key) is not None}
    return _branch_door.names("prism", "flow_bindings", "FlowBindings")[0](
        topology, cache_path, name, image_path=params.get("image_path"),
        video_path=params.get("video_path") or params.get("input_video"), fps=params.get("fps"),
        sound_path=params.get("audio_path"), messages=params.get("messages"), voice=voice)


def input_config_of(params: Mapping[str, Any], planned: Any, defaults: Mapping[str, Any], topology: Mapping[str, Any],
                    cache_path: Any, decode_session: bool) -> Optional[Any]:
    """The `InputConfig` the request is planned with, None when `planned` holds it."""
    from neurobrix.cli.commands.run import planned_size
    asked = request_of(params)
    request_batch = _branch_door.names("prism", "request_config", "request_batch")[0]
    batch_size, guidance_passes = request_batch(asked, defaults, 1, topology, cache_path)
    fields = {"batch_size": batch_size, "guidance_passes": guidance_passes}
    if decode_session:
        spoken = _spoken_config(params, planned, defaults, topology, cache_path)
        rf = params.get("rope_factor")
        if rf is not None:
            from neurobrix.core.runtime.long_context import effective_long_context_window, parse_long_context
            if parse_long_context(defaults) is not None:
                cur_w = effective_long_context_window(defaults, serve_mode=True, rope_factor=getattr(planned, "rope_factor", None), max_context=getattr(planned, "max_context", None)) or 0
                new_w = effective_long_context_window(defaults, serve_mode=True, rope_factor=float(rf), max_context=getattr(planned, "max_context", None)) or 0
                if new_w > cur_w:
                    return dataclasses.replace(spoken or planned, rope_factor=float(rf), **fields)
        if spoken is not None:
            return dataclasses.replace(spoken, **fields)
        return dataclasses.replace(planned, **fields) if batch_size > planned.batch_size else None
    from neurobrix.core.module.vision.vace_inputs import vace_video_geometry
    clip = vace_video_geometry(cache_path, topology, defaults, asked.video, asked.mask_image) if asked.video else None
    if clip is not None:
        fields["height"], fields["width"], fields["num_frames"] = clip
    else:
        fields["height"], fields["width"] = planned_size(asked, defaults, cache_path)
        fields["num_frames"] = resolve("num_frames", asked, defaults, default=None)
    from neurobrix.core.runtime.resolution.i2v_spec import frames_told_of
    fields["told_frames"] = frames_told_of(asked, cache_path, topology, str(cache_path), fields["num_frames"])
    if all(getattr(planned, k) == v for k, v in fields.items()):
        return None
    return dataclasses.replace(planned, **fields)


def _spoken_config(params, planned, defaults, topology, cache_path) -> Optional[Any]:
    """`planned` with the voice and the prompt of a request to speak, or the media and the turns of a request about them;
    None when the plan in force already holds them."""
    from neurobrix.core.flow.speech_cfm import causal_ar_bucket
    from neurobrix.core.runtime.prompt_length import run_prompt_tokens
    from neurobrix.core.flow.base import requests_speech
    kind = topology["flow"].get("type")
    read, rows = params.get(READ) or (None, None)
    if read is not None and not (read.seen or read.heard or read.messages):
        read = rows = None                                                 # a text alone is prefilled as the plan has it
    one_pass = kind in ONE_PASS and params.get("prompt")
    # an answer said aloud is as long as its tokens and the voice named make it
    if not (read or one_pass or params.get("reference_audio") or kind == "tts_llm" or requests_speech(params.get("mode"))):
        return None
    voice = {f"global.{name}": params[name] for name in VOICE if params.get(name)}
    flow = read or _branch_door.names("prism", "flow_bindings", "FlowBindings")[0](
        topology, cache_path, getattr(planned.flow, "container_name", None), voice=voice)
    flow.graph = planned.flow.graph                                      # read once a load, not once a request
    asked = dataclasses.replace(planned, flow=flow, decode_tokens=params.get("max_tokens") or planned.decode_tokens)
    if one_pass:
        rows = run_prompt_tokens(cache_path, params["prompt"], defaults, params.get("max_tokens"), voice=voice,
                                 check_window=False)
    if rows:
        window = defaults["lm_config"]["max_position_embeddings"]
        # a power of two, a whole number of the cache's pages: the next longer prompt is not planned yet again
        asked = dataclasses.replace(asked, seq_len=max(planned.seq_len or 0, min(causal_ar_bucket(rows), window)))
    return asked if _outgrows(asked, planned, topology) else None


def _outgrows(asked: Any, planned: Any, topology: Mapping[str, Any]) -> bool:
    """Whether a component is handed more of an axis by the request `asked` than the plan solved for `planned` priced."""
    profiler = _branch_door.names("prism", "profiler", "ActivationProfiler")[0]
    for comp in topology["components"]:
        held = profiler(planned.flow.graph(comp)).build_symbol_map(planned, placement_floor=True)
        now = profiler(asked.flow.graph(comp)).build_symbol_map(asked, placement_floor=True)
        if any(extent > held.get(symbol, 0) for symbol, extent in now.items()):
            return True
    return False


def waits_for_a_request(input_config: Any, cache_path: Any) -> bool:
    """Whether a load has no size to plan at: an upscaler's network reads the photo's own (`planned_size` of a request
    that names nothing gives none), so its first request is the first thing there is to plan."""
    from neurobrix.core.module.vision.input_processor import is_upscaler
    return is_upscaler(cache_path) and None in (input_config.height, input_config.width)


def said(input_config: Any) -> str:
    """The axes of `input_config`, for a log line or a refusal: `height 240, width 360, frames 49, batch 2`."""
    return ", ".join(f"{name} {getattr(input_config, field)}" for field, name in AXES.items()
                     if getattr(input_config, field) is not None)
