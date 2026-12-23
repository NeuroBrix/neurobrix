"""What each component that reads a sound of the request receives, before anything runs: what a plan sizes that component
at. The sound is prepared by the function the run calls, for both branches."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence

import numpy as np

from neurobrix.core.config.container_contract import read_member


def sound_shapes(topology: Mapping[str, Any], cache_path, comp: str, graph: Callable[[str], Mapping[str, Any]],
                 heard: Sequence[str], voice: Mapping[str, Any]) -> Dict[str, Any]:
    """{input name of `comp`: its shape, or the array itself where its values are lengths a graph reads} for the sounds to
    listen to `heard` (`--audio`) and the voice the request asks for (`voice`, its variables: the mode, the sound to
    imitate, the speaker), at the longest pass; empty for a component that reads neither, or a request without its sound."""
    flow = topology.get("flow") or {}
    audio, vlm = flow.get("audio") or {}, flow.get("vlm") or {}
    listened = audio.get("input") or {}
    if heard and listened.get("modality") == "audio" and comp == audio["stages"][0]["component"]:
        from neurobrix.core.runtime.input_extents import first_input_dims
        from neurobrix.core.module.audio.mel_dsp import audio_front_end, features_extent
        front, declared = audio_front_end(Path(cache_path) / "modules" / "processor"), first_input_dims(graph(comp))
        shape = max((features_extent(front, str(sound), declared) for sound in heard), key=np.prod)
        return {edge["to"].partition(".")[2]: shape for edge in topology["connections"]
                if edge["from"] == listened["variable"] and edge["to"].partition(".")[0] == comp}
    if heard and flow.get("type") == "audio_llm":
        from neurobrix.core.runtime.prompt_rows import listened_stages
        # the language model: none
        return _largest([listened_stages(topology, cache_path, graph, sound)[0].get(comp, {}) for sound in heard])
    if comp in (vlm.get("audio_component"), vlm.get("audio_projection_component")):
        passes = _tower_passes(topology, cache_path, graph, heard, voice)
        return _longest(passes if comp == vlm["audio_component"] else
                        _projection_passes(cache_path, comp, graph(vlm["audio_component"]), passes))
    if flow.get("type") == "next_token_diffusion":
        return {}                     # its voices, one a speaker of the text: `spoken_lengths.next_token_shapes`
    if comp == ((flow.get("dual_ar") or {}).get("reference") or {}).get("component"):
        return _longest(_recordings(topology, cache_path, comp, graph, voice))
    from neurobrix.core.flow.audio_utils import reference_audio_path
    imitated = reference_audio_path(dict(voice))
    passes = [] if imitated is None else _encoder_passes(topology, cache_path, comp, graph, imitated)
    return _longest([*passes, *(one for sound in heard for one in _said_again(topology, comp, graph, sound))])


def _recordings(topology, cache_path, comp, graph, voice) -> List[Mapping[str, np.ndarray]]:
    """The pass of a dual-AR prompt's encoder on each recording of the voices to imitate."""
    from neurobrix.core.flow.dual_ar import reference_sound, references_asked
    from neurobrix.core.flow.speech_ref_dsp import bound_inputs
    held, defaults = SimpleNamespace(_dag=graph(comp)), container_defaults(cache_path)
    return [{name: array for name, array, _ in bound_inputs(comp, held, reference_sound(path, topology, defaults))}
            for path, _ in references_asked(voice)]


def _said_again(topology, comp, graph, heard: str) -> List[Mapping[str, np.ndarray]]:
    """The pass of the speech tokenizer on the sound another voice says again; none for any other component or flow."""
    from neurobrix.core.runtime.speech_model import VOICE_CONVERSION
    from neurobrix.core.flow.speech_ref_dsp import source_token_mel, token_mel_inputs
    flow = topology.get("flow") or {}
    if flow.get("type") != VOICE_CONVERSION or comp != flow["speech"]["components"].get("speech_tokenizer"):
        return []
    held = SimpleNamespace(_dag=graph(comp))
    return [{name: array for name, array, _ in token_mel_inputs(comp, held, source_token_mel(heard, topology))}]


def codes_said_again(topology, graph, heard: str) -> int:
    """The codes the speech tokenizer makes of the sound another voice says again."""
    comp = topology["flow"]["speech"]["components"]["speech_tokenizer"]
    return int(np.prod(_first_output(graph(comp), _said_again(topology, comp, graph, heard)[0])))


def _largest(shapes: Sequence[Mapping[str, Sequence[int]]]) -> Dict[str, Any]:
    """The one of `shapes` ({input name: shape}) that holds the most values."""
    return dict(max(shapes, key=lambda one: sum(int(np.prod(shape)) for shape in one.values())))


def _longest(passes: Iterable[Mapping[str, np.ndarray]]) -> Dict[str, Any]:
    """The largest of `passes` ({input name: array}): a count in place of its array's shape would lose its value."""
    largest = max(passes, key=lambda one: sum(array.size for array in one.values()), default={})
    return {name: array if array.dtype.kind in "iu" else array.shape for name, array in largest.items()}


def _tower_context(topology, cache_path, graph, heard, voice):
    """(the form in which the language model of a model that also sees receives a sound, the context its readers read,
    the sounds it hears in order: the voice it speaks in, then those of its conversation)."""
    from neurobrix.core.flow.reference_turn import reference_turn
    from neurobrix.core.flow.sound_passes import form_of
    from neurobrix.core.runtime.lm_facts import lm_component
    turn = reference_turn(topology, cache_path, voice)
    sounds = [*([] if turn is None else [turn.sound]), *heard]
    if not sounds:
        return None, None, []
    ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=cache_path, defaults=container_defaults(cache_path)))
    return (form_of(topology["flow"]["vlm"], lm_component(topology), lambda name: graph(name)["tensors"], cache_path),
            ctx, sounds)


def _tower_passes(topology, cache_path, graph, heard, voice) -> List[Mapping[str, np.ndarray]]:
    """The passes of the tower of a model that also sees: on the voice it speaks in, then on the sounds of its conversation."""
    from neurobrix.core.flow.placed_prompt import sound_inputs
    from neurobrix.core.flow.sound_passes import POSED, READERS
    form, ctx, sounds = _tower_context(topology, cache_path, graph, heard, voice)
    if form == POSED:
        return [sound_inputs(ctx, topology["flow"]["vlm"], sound) for sound in sounds]
    return [one.inputs for sound in sounds for one in READERS[form](ctx, sound)]


def tower_vectors(topology, cache_path, graph, heard, voice) -> List[int]:
    """The vectors the language model of a model that also sees reads of each sound it hears, in their order. A tower that
    marks the ones to keep learns their number as it runs: the most it can keep."""
    from neurobrix.core.flow.sound_passes import POSED, READERS
    form, ctx, sounds = _tower_context(topology, cache_path, graph, heard, voice)
    if form != POSED:
        return [sum(one.count for one in READERS[form](ctx, sound)) for sound in sounds]
    vlm = topology["flow"]["vlm"]
    tower, projection = graph(vlm["audio_component"]), vlm.get("audio_projection_component")
    made = _tower_passes(topology, cache_path, graph, heard, voice)
    if projection is not None:
        made, tower = _projection_passes(cache_path, projection, tower, made), graph(projection)
    return [_first_output(tower, inputs)[-2] for inputs in made]


def _first_output(graph: Mapping[str, Any], inputs: Mapping[str, np.ndarray]) -> List[int]:
    from neurobrix.core.runtime.connections import output_extents
    return output_extents(graph, "output_0", inputs, "output_0")


def _projection_passes(cache_path, projection: str, tower: Mapping[str, Any], passes) -> List[Mapping[str, np.ndarray]]:
    """What the projection after a tower is handed for each of the tower's `passes`: the tower's vectors [1, N, width],
    at the extents its graph declares for its first output. Their values are not known before the tower ran."""
    from neurobrix.core.flow.placed_prompt import sole_input
    name = sole_input(cache_path, projection)
    return [{name: np.broadcast_to(np.float32(0), (1, *_first_output(tower, inputs))[-3:])} for inputs in passes]


def _encoder_passes(topology, cache_path, comp, graph, imitated: str) -> List[Mapping[str, np.ndarray]]:
    """The passes of the encoders of a speech leg a voice to imitate goes through (its fingerprint, its codes, and the
    windows of a speech model that hears the voice too)."""
    from neurobrix.core.flow.speech_ref_dsp import ReferenceVoice, bound_inputs, token_mel_inputs
    flow, held = topology.get("flow") or {}, SimpleNamespace(_dag=None)

    def handed(bind, *arrays) -> Dict[str, np.ndarray]:
        held._dag = graph(comp)
        return {name: array for name, array, _ in bind(comp, held, *arrays)}
    parts, speaks = (flow.get("speech") or {}).get("components") or {}, flow.get("type") == "tts_llm"
    if comp == parts.get("speaker_encoder"):
        return [handed(bound_inputs, ReferenceVoice(imitated, topology, cache_path).fingerprint_features())]
    if comp == parts.get("speech_tokenizer"):
        voice = ReferenceVoice(imitated, topology, cache_path)
        return [handed(token_mel_inputs, mel) for mel in (*voice.token_mels(), *([voice.prompt_mel()[0]] if speaks else []))]
    if speaks:
        from neurobrix.core.runtime.speech_model import tts_llm_stages
        if comp == tts_llm_stages(topology)[0]["component"]:
            return [handed(bound_inputs, ReferenceVoice(imitated, topology, cache_path).voice_windows())]
    return []


def code_counts(topology, graph, voice) -> List[int]:
    """The codes the tokenizer of a speech leg makes of each of its runs on `voice` (`speech_ref_dsp.ReferenceVoice`)."""
    from neurobrix.core.flow.speech_ref_dsp import token_mel_inputs
    comp = topology["flow"]["speech"]["components"]["speech_tokenizer"]
    held = SimpleNamespace(_dag=graph(comp))
    return [int(np.prod(_first_output(graph(comp), {name: array for name, array, _ in token_mel_inputs(comp, held, mel)})))
            for mel in voice.token_mels()]


def container_defaults(cache_path) -> Mapping[str, Any]:
    """The values a container gives a request that names none (`runtime/defaults.json`)."""
    return read_member(Path(cache_path) / "runtime" / "defaults.json")
