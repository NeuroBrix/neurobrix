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
images, videos and sounds: its largest medium for each tower, its whole conversation for the language model. A component
the request never loads (`unloaded_by_request`) is compared with nothing: a text after an image keeps the image's plan.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Mapping, Optional

from neurobrix import branch_door as _branch_door
from neurobrix.core.module.vision.visual_detail import asked_detail
from neurobrix.core.runtime.speech_model import ASKED
from neurobrix.core.runtime_values import resolve

#: the flows that read their whole prompt in one pass, whatever the chunk a session's plan priced
ONE_PASS = ("dual_ar", "next_token_diffusion", "tts_llm")
#: what a request says of the text to speak and of the voices to speak it in, as the run's variables
VOICE = ("mode", "prompt", "speaker", "no_voice", "reference_audio", "reference_text", *ASKED)
#: under this key a request carries (its flow, the rows of its prompt), once they are read
READ = "_flow_read"
#: the request's axes: the `InputConfig` field, and how a refusal names it
AXES = {"height": "height", "width": "width", "num_frames": "frames", "batch_size": "batch"}


def request_of(params: Mapping[str, Any]) -> SimpleNamespace:
    """The request's size facts, under the names a run's rules read them by."""
    from neurobrix.core.guidance_cascade import CHOICES, SCALES
    _gnames = {n for names in SCALES.values() for n in names if n not in ("cfg", "guidance_scale", "cfg_2")} | set(CHOICES.values())
    _copied = ("num_images", "tile", "tile_pad", "tile_overlap", "patches_size", "padding", "pre_pad", *sorted(_gnames))
    return SimpleNamespace(height=params.get("height"), width=params.get("width"), num_frames=params.get("num_frames"),
                           guidance_scale=params.get("cfg"), cfg_2=params.get("cfg_2"),
                           input_image=params.get("image_path"), last_image=params.get("last_image_path"),
                           video=params.get("video_path"), video_at=params.get("video_at"),
                           video_frames=params.get("video_frames"), mask_image=params.get("mask_path"),
                           reference_image=params.get("reference_images") or params.get("reference_image"),
                           mode=params.get("mode"), input_video=params.get("input_video"),
                           set=params.get("set"),
                           no_resolution_binning=bool(params.get("no_resolution_binning", False)),
                           **{name: params.get(name) for name in _copied})


def flow_of(params: Mapping[str, Any], topology: Mapping[str, Any], cache_path: Any, name: Optional[str]) -> Any:
    """The flow of a request to a model that sees or hears: its media, or the turns that hold them, and its voice."""
    voice = {f"global.{key}": params[key] for key in VOICE if params.get(key) is not None}
    return _branch_door.names("prism", "flow_bindings", "FlowBindings")[0](
        topology, cache_path, name, image_path=params.get("image_path"),
        video_path=params.get("video_path") or params.get("input_video"), detail=asked_detail(params),
        sound_path=params.get("audio_path"), messages=params.get("messages"), voice=voice)


def _duplex_resolved(params: Mapping[str, Any], planned: Any):
    """Whether duplex mode (or duplex_window) changed relative to `planned`, and the updated `resolved` dict."""
    planned_resolved = dict(getattr(planned, "resolved", None) or {})
    planned_duplex = bool(planned_resolved.get("global.duplex"))
    req_duplex = bool(params.get("duplex"))
    req_window = params.get("duplex_window")
    planned_window = planned_resolved.get("global.duplex_window")
    changed = (
        req_duplex != planned_duplex
        or (req_duplex and req_window is not None and req_window != planned_window)
    )
    next_resolved = dict(planned_resolved)
    if req_duplex:
        next_resolved["global.duplex"] = True
        if req_window is not None:
            next_resolved["global.duplex_window"] = req_window
    else:
        next_resolved.pop("global.duplex", None)
        next_resolved.pop("global.duplex_window", None)
    return changed, next_resolved


def input_config_of(params: Mapping[str, Any], planned: Any, defaults: Mapping[str, Any], topology: Mapping[str, Any],
                    cache_path: Any, decode_session: bool, max_cache_len: Optional[int] = None) -> Optional[Any]:
    """The `InputConfig` the request is planned with, None when `planned` holds it."""
    from neurobrix.cli.commands.run import planned_size
    asked = request_of(params)
    request_batch = _branch_door.names("prism", "request_config", "request_batch")[0]
    batch_size, guidance_passes = request_batch(asked, defaults, 1, topology, cache_path)
    fields = {"batch_size": batch_size, "guidance_passes": guidance_passes}
    if hasattr(planned, "lora_path") or params.get("lora_path") is not None:
        fields["lora_path"] = params.get("lora_path")
    duplex_changed, next_resolved = _duplex_resolved(params, planned)
    if duplex_changed:
        fields["resolved"] = next_resolved
    if decode_session:
        spoken = _spoken_config(params, planned, defaults, topology, cache_path, max_cache_len=max_cache_len)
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
        return (dataclasses.replace(planned, **fields)
                if batch_size > planned.batch_size
                or fields.get("lora_path") != getattr(planned, "lora_path", None)
                or duplex_changed
                else None)
    from neurobrix.core.module.vision.vace_inputs import vace_video_geometry
    clip = vace_video_geometry(cache_path, topology, defaults, asked.video, asked.mask_image) if asked.video else None
    if clip is not None:
        fields["height"], fields["width"], fields["num_frames"] = clip
    else:
        fields["height"], fields["width"] = planned_size(asked, defaults, cache_path)
        from neurobrix.core.flow.video_start import video_start
        if asked.video and video_start(cache_path, topology, str(cache_path)) is not None:
            from neurobrix.core.module.vision.video_frames import frame_count
            fields["num_frames"] = int(frame_count(str(asked.video)))
        else:
            fields["num_frames"] = resolve("num_frames", asked, defaults, default=None)
    from neurobrix.core.module.vision.vace_inputs import reference_count
    refs = reference_count(asked.reference_image, cache_path, topology, str(cache_path))
    if refs is not None:                     # said even at none: the plan in force may hold the references of another request
        fields["vace_num_refs"] = refs
    from neurobrix.core.runtime.resolution.i2v_spec import frames_told_of
    fields["told_frames"] = frames_told_of(asked, cache_path, topology, str(cache_path), fields["num_frames"])
    if all(getattr(planned, k) == v for k, v in fields.items()):
        return _slower_config(params, planned, topology, cache_path)
    return dataclasses.replace(planned, **fields)


def _slower_config(params, planned, topology, cache_path) -> Optional[Any]:
    """`planned` at the speed a voice that reads phonemes is asked, None where the plan in force holds its frames."""
    from neurobrix.core.flow.spoken_request import reads_by_phonemes
    if not reads_by_phonemes(topology) or params.get("speed") is None or planned.flow is None:
        return None
    asked = dataclasses.replace(planned, flow=_flow_of({"global.speed": params["speed"]}, planned, topology, cache_path))
    return asked if _outgrows(asked, planned, topology) else None


def _flow_of(voice, planned, topology, cache_path, sound: Optional[str] = None) -> Any:
    """The bindings of a request that says `voice`, or `sound` again in it; the graphs are read once a load, not once a request."""
    flow = _branch_door.names("prism", "flow_bindings", "FlowBindings")[0](
        topology, cache_path, getattr(planned.flow, "container_name", None), voice=voice, sound_path=sound)
    flow.graph = planned.flow.graph
    return flow


def _spoken_config(params, planned, defaults, topology, cache_path, max_cache_len: Optional[int] = None) -> Optional[Any]:
    """`planned` with the voice and the prompt of a request to speak, or the media and the turns of a request about them;
    None when the plan in force already holds them."""
    from neurobrix.core.flow.speech_cfm import causal_ar_bucket
    from neurobrix.core.runtime.prompt_length import model_context_window, run_prompt_tokens
    from neurobrix.core.flow.base import requests_speech
    flow_cfg = topology["flow"]
    kind = flow_cfg.get("type")
    is_conversing = bool(flow_cfg.get("vlm")) or kind in ("vlm", "audio_llm")
    orig_read, orig_rows = params.get(READ) or (None, None)
    read, rows = orig_read, orig_rows
    req_decode = params.get("max_tokens")
    eff_decode = int(req_decode or getattr(planned, "decode_tokens", None) or defaults.get("max_tokens") or 0)
    has_cache = is_conversing and max_cache_len is not None and int(max_cache_len) > 0
    exceeds_cache = has_cache and (int(orig_rows or 0) + eff_decode) > int(max_cache_len)
    if read is not None and not (read.seen or read.heard or read.messages) and not exceeds_cache:
        read = rows = None                                                 # a text alone is prefilled as the plan has it
    one_pass = kind in ONE_PASS and params.get("prompt")
    # an answer said aloud is as long as its tokens and the voice named make it
    if not (read or one_pass or exceeds_cache or params.get("reference_audio") or kind == "tts_llm" or requests_speech(params.get("mode"))):
        return None
    voice = {f"global.{name}": params[name] for name in VOICE if params.get(name)}
    if read is not None:
        flow = read
    elif one_pass or params.get("reference_audio") or kind == "tts_llm" or requests_speech(params.get("mode")):
        flow = _flow_of(voice, planned, topology, cache_path, params.get("audio_path") if kind == "tts_llm" else None)
    else:
        flow = planned.flow
    if flow is not None and planned.flow is not None:
        flow.graph = planned.flow.graph                                    # read once a load, not once a request
    planned_decode = int(getattr(planned, "decode_tokens", None) or 0)
    next_decode = (max(planned_decode, eff_decode) or None) if exceeds_cache else (req_decode or planned.decode_tokens)
    asked = dataclasses.replace(planned, flow=flow, decode_tokens=next_decode)
    if one_pass:
        rows = run_prompt_tokens(cache_path, params["prompt"], defaults, params.get("max_tokens"), voice=voice,
                                 check_window=False)
    elif has_cache and not exceeds_cache:
        rows = None                                                        # decoder prefills in planned chunks within the cache
    if rows:
        # a power of two, a whole number of the cache's pages: the next longer prompt is not planned yet again; within
        # the window of a model that declares one (a voice is held by its tables of positions, checked where they are read)
        held = causal_ar_bucket(rows)
        asked = dataclasses.replace(asked, seq_len=max(planned.seq_len or 0, min(held, model_context_window(defaults) or held)))
    grew_kv = exceeds_cache and (
        int(asked.decode_tokens or 0) > planned_decode
        or int(asked.seq_len or 0) > int(planned.seq_len or 0)
    )
    if grew_kv or _another_decoder(asked, planned):
        _warm_flow_bindings(asked, topology)
        return asked
    return asked if _outgrows(asked, planned, topology) else None


def _another_decoder(asked: Any, planned: Any) -> bool:
    """Whether the request decodes on another speech model than the one the cache of the plan in force is on."""
    from neurobrix.core.runtime.lm_facts import decode_lm_component
    decoder = decode_lm_component(asked.flow.topology)
    return decoder is not None and decoder != decode_lm_component(planned.flow.topology)


def _warm_flow_bindings(config: Any, topology: Mapping[str, Any]) -> None:
    """Populate per-instance FlowBindings media caches while ephemeral spool files of `config` still exist."""
    flow = getattr(config, "flow", None)
    if flow is None:
        return
    if hasattr(flow, "freeze_media"):
        flow.freeze_media(config)
        return
    profiler = _branch_door.names("prism", "profiler", "ActivationProfiler")[0]
    for comp in topology["components"]:
        profiler(flow.graph(comp)).build_symbol_map(config, placement_floor=True)


def _never_loaded(config: Any, mode: Optional[str]) -> set:
    """The components the request `config` was made for never loads when its answer is a `mode` (None: not known); none for
    the plan of a load, which no request asked for and which prices every component."""
    from neurobrix.cli.commands.run import inputs_carried
    from neurobrix.core.flow.base import unloaded_by_request
    flow = config.flow
    if not (flow.messages or flow.seen or flow.heard or flow.voice):
        return set()
    media = dict(flow.seen)                                                # those of its turns too
    said = {name.removeprefix("global."): value for name, value in flow.voice.items()}
    carried = inputs_carried(SimpleNamespace(**{**said, "input_image": media.get("image"), "input_video": media.get("video"),
                                                 "audio": next(iter(flow.heard), None)}))
    return unloaded_by_request(flow.topology, mode=mode, inputs=carried, duplex=bool((getattr(config, "resolved", None) or {}).get("global.duplex")))


def _outgrown(asked: Any, planned: Any, topology: Mapping[str, Any]) -> list:
    """[(component, symbol, what the plan priced, what the request hands it)] of every axis a component the request loads
    is handed more of by the request `asked` than the plan solved for `planned` priced: nothing, for a component the
    request of that plan never loaded."""
    profiler = _branch_door.names("prism", "profiler", "ActivationProfiler")[0]
    mode = asked.flow.voice.get("global.mode")
    idle = _never_loaded(asked, mode)
    # a request whose mode is not known may load any leg: the plan's own mode then says nothing of what it lacks
    unpriced = _never_loaded(planned, mode and planned.flow.voice.get("global.mode"))
    beyond = []
    for comp in topology["components"]:
        if comp in idle:
            continue
        held = {} if comp in unpriced else profiler(planned.flow.graph(comp)).build_symbol_map(planned, placement_floor=True)
        now = profiler(asked.flow.graph(comp)).build_symbol_map(asked, placement_floor=True)
        beyond += [(comp, symbol, held.get(symbol, 0), extent) for symbol, extent in now.items()
                   if extent > held.get(symbol, 0)]
    return beyond


def _outgrows(asked: Any, planned: Any, topology: Mapping[str, Any]) -> bool:
    """Whether a component is handed more of an axis by the request `asked` than the plan solved for `planned` priced."""
    if not _outgrown(asked, planned, topology):
        return False
    _warm_flow_bindings(asked, topology)
    return True


def said_beyond(asked: Any, planned: Any, topology: Mapping[str, Any]) -> str:
    """The component axes that sent a request back to the planner, for its refusal: "; model.vision_tower seq_len 2304
    (planned 135)". Also names `seq_len` or `decode_tokens` when a KV request outgrew the planned cache."""
    parts = []
    for field in ("seq_len", "decode_tokens"):
        now = int(getattr(asked, field, None) or 0)
        held = int(getattr(planned, field, None) or 0)
        if now > held:
            parts.append(f"; {field} {now} (planned {held})")
    if asked.flow is not planned.flow and asked.flow is not None and planned.flow is not None:
        def name(comp, symbol):
            graph = asked.flow.graph(comp) or {}
            symbols = ((graph.get("symbolic_context") or {}).get("symbols") or {})
            return (symbols.get(symbol) or {}).get("name") or symbol
        parts.extend(
            f"; {comp} {name(comp, symbol)} {now} (planned {held})"
            for comp, symbol, held, now in _outgrown(asked, planned, topology)
        )
    asked_dup = bool((getattr(asked, "resolved", None) or {}).get("global.duplex"))
    planned_dup = bool((getattr(planned, "resolved", None) or {}).get("global.duplex"))
    if asked_dup != planned_dup:
        parts.append("; duplex on" if asked_dup else "; duplex off")
    return "".join(parts)


def waits_for_a_request(input_config: Any, cache_path: Any) -> bool:
    """Whether a load has no size to plan at: an upscaler's network reads the photo's own (`planned_size` of a request
    that names nothing gives none), so its first request is the first thing there is to plan."""
    from neurobrix.core.module.vision.input_processor import is_upscaler
    return is_upscaler(cache_path) and None in (input_config.height, input_config.width)


def said(input_config: Any) -> str:
    """The axes of `input_config`, for a log line or a refusal: `height 240, width 360, frames 49, batch 2`."""
    return ", ".join(f"{name} {getattr(input_config, field)}" for field, name in AXES.items()
                     if getattr(input_config, field) is not None)


def parse_set_overrides(items) -> dict:
    """Parse `--set key=value` overrides into typed values (JSON list/object, bool, int, float, or str)."""
    import json
    import logging
    log = logging.getLogger(__name__)
    out = {}
    for item in items or ():
        if "=" not in str(item):
            log.warning(f"Warning: --set {item} ignored: expected key=value")
            continue
        key, value = str(item).split("=", 1)
        stripped = value.strip()
        if stripped[:1] in ("[", "{"):
            try:
                value = json.loads(stripped)
            except ValueError as exc:
                raise SystemExit(
                    f"--set {key}: value starts with {stripped[:1]!r} so it "
                    f"is read as JSON, and it does not parse ({exc}). "
                    f"Quote it differently rather than have it silently "
                    f"become a string.")
        elif value.lower() in ("true", "false"):
            value = value.lower() == "true"
        elif value.isdigit():
            value = int(value)
        else:
            try:
                value = float(value)
            except ValueError:
                pass
        out[key] = value
    return out
