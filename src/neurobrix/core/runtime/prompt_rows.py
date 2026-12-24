"""How many rows the language model of a model that sees or hears reads in its prompt pass, before anything runs: the
text as its flow writes it, and one row per vector of the images, the video and the sounds of the request. Each count is
made by the function the run calls, for both branches."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from neurobrix.core.flow.conversation import MESSAGES, SEEN, media_of, sounds_said
from neurobrix.core.runtime.connections import index_connections, output_extents, split_port

Graphs = Callable[[str], Mapping[str, Any]]


def prompt_rows(topology: Mapping[str, Any], cache_path, graph: Graphs, asked: Mapping[str, Any], visuals: Sequence[Any],
                heard: Sequence[str], messages: Optional[Sequence[Mapping[str, Any]]] = None) -> Optional[int]:
    """The rows of the prompt pass of a request whose variables are `asked` (`global.prompt`, `global.system` or
    the turns `messages`, the mode, the voice), with its `visuals` (`visual.Visual`, images or videos) and the sounds to
    listen to `heard`; None for a flow whose prompt holds neither, or a request that states nothing to read."""
    flow, asked = topology["flow"], {**asked, **({MESSAGES: messages} if messages else {})}
    if flow.get("type") == "audio_llm":
        return _listened_rows(topology, cache_path, graph, _with_its_sounds(asked, heard), heard)
    if not flow.get("vlm") or not (asked.get("global.prompt") or asked.get(MESSAGES)):
        return None
    return _placed_rows(topology, cache_path, graph, _with_its_sounds(asked, heard), visuals, heard)


def prompt_text(topology: Mapping[str, Any], cache_path, tokenizer, asked: Mapping[str, Any], shown: Sequence[str] = ()) -> str:
    """The conversation of a request to a model that sees or hears, as the text its creator's template makes of it: a mark
    stands for each medium. `shown`: the senses of what is shown beside a prompt. A sound to transcribe is no conversation:
    an empty text."""
    from neurobrix.core.flow.conversation import is_a_sound_alone
    from neurobrix.core.flow.placed_prompt import conversation_of, written_conversation
    flow = topology["flow"]
    if flow.get("type") == "audio_llm" and is_a_sound_alone(asked):
        return ""
    ctx, block = _context(topology, cache_path, asked, tokenizer), flow.get("vlm") or flow
    return written_conversation(ctx, block, conversation_of(ctx, block, asked.get("global.prompt"), [SimpleNamespace(sense=s) for s in shown]))[0]


def media_asked(messages: Optional[Sequence[Mapping[str, Any]]], image=None, video=None,
                sound=None) -> Tuple[List[Tuple[str, str]], List[str]]:
    """(the images and videos a request shows, each with its sense, the sounds it gives to listen to), in order: those its
    turns `messages` hold, or the ones given beside its prompt."""
    if messages:
        return ([(part["type"], part["path"]) for part in media_of(messages, *SEEN)],
                list(sounds_said(messages)))
    return [(sense, str(path)) for sense, path in (("image", image), ("video", video)) if path], [str(sound)] if sound else []


def _with_its_sounds(asked: Mapping[str, Any], heard: Sequence[str]) -> Dict[str, Any]:
    """`asked` with the sound of a request that is no conversation, which the plan states beside its variables."""
    return dict(asked) if asked.get(MESSAGES) or not heard else {**asked, "global.audio_path": heard[0]}


def _context(topology, cache_path, asked: Mapping[str, Any], tokenizer=None):
    """What the flow's prompt functions read of a run: the container's files, its tokenizer and the request's variables."""
    from neurobrix.core.runtime.heard_sounds import container_defaults
    from neurobrix.core.runtime.lm_facts import defaults_of_the_request
    from neurobrix.core.runtime.prompt_length import container_tokenizer
    defaults = defaults_of_the_request(container_defaults(cache_path), topology, asked)
    return SimpleNamespace(pkg=SimpleNamespace(cache_path=cache_path, defaults=defaults, topology=topology),
                           modules={"tokenizer": tokenizer or container_tokenizer(cache_path)},
                           variable_resolver=SimpleNamespace(
                               resolved=dict(asked), get=lambda name, default=None: asked.get(name, default)))


def _placed_rows(topology, cache_path, graph: Graphs, asked, visuals, heard) -> int:
    from neurobrix.core.flow.base import tts_template
    from neurobrix.core.flow.placed_prompt import conversation_of, placed_prompt
    from neurobrix.core.flow.reference_turn import reference_turn
    from neurobrix.core.runtime.heard_sounds import tower_vectors
    flow, voice = topology["flow"], reference_turn(topology, cache_path, asked)
    sounds = tower_vectors(topology, cache_path, graph, heard, asked)
    ctx = _context(topology, cache_path, asked)
    turn = placed_prompt(ctx, flow["vlm"], conversation_of(ctx, flow["vlm"], asked.get("global.prompt"), visuals), visuals,
                         sounds, voice)
    speaks, _ends = tts_template(flow.get("speech"), asked.get("global.mode"), "audio" if sounds else None)
    return len(turn.ids) + len(speaks)


def spliced_vectors(topology: Mapping[str, Any], cache_path, comp: str, graph: Graphs, visuals: Sequence[Any], heard: Sequence[str],
                    voice: Mapping[str, Any]) -> Dict[str, List[int]]:
    """{input name: [vectors, width]} of the vectors a language model that puts them at their places itself is handed
    beside its prompt: those of every image and video, those of every sound; one row of zeros where the request has none.
    Empty for any other component."""
    from neurobrix.core.runtime.heard_sounds import tower_vectors
    from neurobrix.core.runtime.lm_facts import decode_lm_component
    if not topology["flow"].get("vlm") or decode_lm_component(topology) != comp:
        return {}
    widths = {t["input_name"]: t["shape"][-1] for t in graph(comp)["tensors"].values() if t.get("input_name")}
    handed = {}
    if "vision_hidden_states" in widths:
        handed["vision_hidden_states"] = [sum(visual.count for visual in visuals) or 1, widths["vision_hidden_states"]]
    if "audio_hidden_states" in widths:
        handed["audio_hidden_states"] = [sum(tower_vectors(topology, cache_path, graph, heard, voice)) or 1,
                                         widths["audio_hidden_states"]]
    return handed


def _listened_rows(topology, cache_path, graph: Graphs, asked, heard: Sequence[str]) -> Optional[int]:
    from neurobrix.core.flow.audio_llm import heard_prompt
    if not heard and not asked.get("global.prompt") and not asked.get(MESSAGES):
        return None
    vectors = [listened_stages(topology, cache_path, graph, sound)[1] for sound in heard]
    return len(heard_prompt(_context(topology, cache_path, asked), vectors).ids)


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
