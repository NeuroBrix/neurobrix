"""The shape each component that reads a sound of the request receives it in, before anything runs: what a plan sizes
that component at. The sound is prepared by the function the run calls, for both branches."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Optional

from neurobrix.core.config.container_contract import read_member


def sound_shapes(topology: Mapping[str, Any], cache_path, comp: str, graph: Callable[[str], Mapping[str, Any]],
                 heard: Optional[str], imitated: Optional[str]) -> Dict[str, tuple]:
    """{input name of `comp`: shape} for the sound to listen to `heard` (`--audio`) or the voice to imitate `imitated`
    (`--reference-audio`); empty for a component that reads neither, or a request without its sound."""
    flow = topology.get("flow") or {}
    audio, vlm = flow.get("audio") or {}, flow.get("vlm") or {}
    listened = audio.get("input") or {}
    if heard and listened.get("modality") == "audio" and comp == audio["stages"][0]["component"]:
        from neurobrix.core.runtime.input_extents import first_input_dims
        from neurobrix.core.module.audio.mel_dsp import audio_front_end, features_extent
        shape = features_extent(audio_front_end(Path(cache_path) / "modules" / "processor"), str(heard),
                                first_input_dims(graph(comp)))
        return {edge["to"].partition(".")[2]: shape for edge in topology["connections"]
                if edge["from"] == listened["variable"] and edge["to"].partition(".")[0] == comp}
    if heard and comp == vlm.get("audio_component"):
        from neurobrix.core.flow.placed_prompt import sound_inputs
        from neurobrix.core.module.audio.vlm_sound import FRAMES, kind_of
        if kind_of(cache_path) not in FRAMES:
            return {}
        inputs = sound_inputs(SimpleNamespace(pkg=SimpleNamespace(cache_path=cache_path)), vlm, heard)
        return {name: array.shape for name, array in inputs.items()}
    if imitated and comp == ((flow.get("dual_ar") or {}).get("reference") or {}).get("component"):
        from neurobrix.core.flow.dual_ar import reference_sound
        from neurobrix.core.flow.speech_ref_dsp import bound_inputs
        sound = reference_sound(imitated, topology, read_member(Path(cache_path) / "runtime" / "defaults.json"))
        return {name: array.shape for name, array, _ in bound_inputs(comp, SimpleNamespace(_dag=graph(comp)), sound)}
    return {}
