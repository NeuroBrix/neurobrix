"""How many rows the language model of a model that sees or hears reads in its prompt pass, before anything runs: the
text as its flow writes it, and one row per vector of the images, the video and the sounds of the request. Each count is
made by the function the run calls, for both branches."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.runtime.connections import index_connections, output_extents, split_port

Graphs = Callable[[str], Mapping[str, Any]]


def prompt_rows(topology: Mapping[str, Any], cache_path, graph: Graphs, asked: Mapping[str, Any], visual,
                heard: Optional[str]) -> Optional[int]:
    """The rows of the prompt pass of a request whose variables are `asked` (`global.prompt`, `global.system`, the mode,
    the voice), with its `visual` (`visual.Visual`, an image or a video) and the sound to listen to `heard`; None for a
    flow whose prompt holds neither, or a request that states nothing to read."""
    flow = topology.get("flow") or {}
    if flow.get("type") == "audio_llm":
        return _listened_rows(topology, cache_path, graph, asked, heard) if heard else None
    if not flow.get("vlm") or not asked.get("global.prompt"):
        return None
    return _placed_rows(topology, cache_path, graph, asked, visual, heard)


def _context(topology, cache_path, asked: Mapping[str, Any]):
    """What the flow's prompt functions read of a run: the container's files, its tokenizer and the request's variables."""
    from neurobrix.core.runtime.heard_sounds import container_defaults
    from neurobrix.core.runtime.lm_facts import defaults_of_the_request
    from neurobrix.core.runtime.prompt_length import container_tokenizer
    defaults = defaults_of_the_request(container_defaults(cache_path), topology, asked.get("global.mode"))
    return SimpleNamespace(pkg=SimpleNamespace(cache_path=cache_path, defaults=defaults),
                           modules={"tokenizer": container_tokenizer(cache_path)},
                           variable_resolver=SimpleNamespace(
                               resolved=dict(asked), get=lambda name, default=None: asked.get(name, default)))


def _placed_rows(topology, cache_path, graph: Graphs, asked, visual, heard) -> int:
    from neurobrix.core.flow.base import tts_template
    from neurobrix.core.flow.placed_prompt import placed_prompt
    from neurobrix.core.flow.reference_turn import reference_turn
    from neurobrix.core.runtime.heard_sounds import tower_vectors
    flow, voice = topology["flow"], reference_turn(topology, cache_path, asked)
    sounds = tower_vectors(topology, cache_path, graph, heard, asked)
    turn = placed_prompt(_context(topology, cache_path, asked), flow["vlm"], str(asked["global.prompt"]),
                         () if visual is None else (visual,), sounds, voice)
    speaks, _ends = tts_template(flow.get("speech") or {}, asked.get("global.mode"), "audio" if sounds else None)
    return len(turn.ids) + len(speaks)


def spliced_vectors(topology: Mapping[str, Any], cache_path, comp: str, graph: Graphs, visual, heard: Optional[str],
                    voice: Mapping[str, Any]) -> Dict[str, List[int]]:
    """{input name: [vectors, width]} of the vectors a language model that puts them at their places itself is handed
    beside its prompt: those of the image or the video, those of every sound; one row of zeros where the request has none.
    Empty for any other component."""
    from neurobrix.core.runtime.heard_sounds import tower_vectors
    from neurobrix.core.runtime.lm_facts import decode_lm_component
    if not (topology.get("flow") or {}).get("vlm") or decode_lm_component(topology) != comp:
        return {}
    widths = {t["input_name"]: t["shape"][-1] for t in graph(comp)["tensors"].values() if t.get("input_name")}
    handed = {}
    if "vision_hidden_states" in widths:
        handed["vision_hidden_states"] = [1 if visual is None else visual.count, widths["vision_hidden_states"]]
    if "audio_hidden_states" in widths:
        handed["audio_hidden_states"] = [sum(tower_vectors(topology, cache_path, graph, heard, voice)) or 1,
                                         widths["audio_hidden_states"]]
    return handed


def _listened_rows(topology, cache_path, graph: Graphs, asked, heard: str) -> int:
    from neurobrix.core.flow.audio_utils import resolve_audio_llm_prompt_ids
    ctx = _context(topology, cache_path, asked)
    before, after = resolve_audio_llm_prompt_ids(ctx.variable_resolver.resolved, ctx.pkg.defaults,
                                                 ctx.modules["tokenizer"])
    return len(before) + listened_stages(topology, cache_path, graph, heard)[1] + len(after)


def listened_stages(topology: Mapping[str, Any], cache_path, graph: Graphs,
                    heard: str) -> Tuple[Dict[str, Dict[str, List[int]]], int]:
    """({stage: {input name: shape}}, the vectors of the whole sound) of the stages an `audio_llm` flow runs before its
    language model: the first on the features of a window of the sound, each other on what the one before it made."""
    from neurobrix.core.flow.audio_utils import model_config_path, pooled_frames_shape
    from neurobrix.core.flow.shared_steps import stage_execution
    from neurobrix.core.module.audio.mel_dsp import audio_front_end, features_extent, fixed_window_mels
    from neurobrix.core.runtime.input_extents import first_input_dims
    audio = topology["flow"]["audio"]
    stages = [stage["component"] for stage in audio["stages"] if stage_execution(stage) == "forward"]
    front = audio_front_end(model_config_path(cache_path))
    features = list(features_extent(front, str(heard), first_input_dims(graph(stages[0]))))
    windows = fixed_window_mels(str(heard), front) if front["type"] == "whisper_mel" else None
    listened, feeds = audio["input"]["variable"], index_connections(topology)
    shapes, made = {}, []
    for stage in stages:
        shapes[stage] = {}
        for name, ports in feeds.get(stage, {}).items():
            source = next((port for port in ports if port == listened or not port.startswith("global.")), None)
            if source is None:
                continue                                         # a length the run hands it: a value, no extent
            if source == listened:
                shapes[stage][name] = features
                continue
            producer, output = split_port(source, topology["components"])
            made = output_extents(graph(producer), output, shapes[producer], source)
            width = next(spec["shape"][-1] for spec in graph(stage)["tensors"].values() if spec.get("input_name") == name)
            shapes[stage][name] = pooled_frames_shape(made, width) or made
    last = output_extents(graph(stages[-1]), "output_0", shapes[stages[-1]], f"{stages[-1]}.output_0")
    return shapes, int(last[1]) * (1 if windows is None else len(windows))
