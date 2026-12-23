"""The voice a language model hears before it speaks in it (contract 2.6 `flow.speech.reference_turn`), for both branches:
a request for speech opens with a system turn that holds, in order, a text, the sound of the voice and a text.

The sound is the request's (`--reference-audio`), opened as any sound its model hears, or the one the creator provides
with the voice asked (`runtime/speech_constants.safetensors`, `<speaker_constants>.<voice>.sound`, 16-bit samples). A
system text of the request stands in the place of the second text. Host values only; a fact a container lacks is a
refusal that names it."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional, Union

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.audio_utils import reference_audio_path
from neurobrix.core.flow.base import hears_its_voice
from neurobrix.core.flow.speech_cfm import speaker_key

WHERE = "topology.json flow.speech"
CONSTANTS = "runtime/speech_constants.safetensors"


class ReferenceTurn(NamedTuple):
    """`sound`: the path of the voice's sound, or its samples at the rate the model hears; `before` and `after`, the
    texts around it."""
    before: str
    sound: Union[str, np.ndarray]
    after: str


def reference_turn(topology: Mapping[str, Any], cache_path, resolved: Mapping[str, Any]) -> Optional[ReferenceTurn]:
    """The turn a request opens with, `resolved` its variables; None for one that asks no speech, or whose model does not
    hear the voice."""
    speech = (topology.get("flow") or {}).get("speech") or {}
    if not hears_its_voice(speech, resolved.get("global.mode")):
        return None
    turn, where = read_fact(speech, "reference_turn", where=WHERE, kind=dict), f"{WHERE}.reference_turn"
    before, after = (read_fact(turn, key, where=where, kind=str) for key in ("before", "after"))
    asked = resolved.get("global.system")
    path = reference_audio_path(resolved)
    return ReferenceTurn(before, path if path is not None else _provided_sound(speech, cache_path, resolved),
                         str(asked) if asked else after)


def _provided_sound(speech: Mapping[str, Any], cache_path, resolved: Mapping[str, Any]) -> np.ndarray:
    """The samples of the sound the creator provides with the voice asked, at the rate its model hears."""
    from neurobrix.core.module.audio.vlm_sound import loading_of
    from neurobrix.nbx.weight_presence import read_safetensors_header
    path = Path(cache_path) / CONSTANTS
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the container holds no {CONSTANTS}, the voices its creator "
                              f"provides.")
    header, start = read_safetensors_header(str(path))
    name = f"{speaker_key(speech, resolved, header)[0]}.sound"
    if name not in header:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {CONSTANTS} has no '{name}', the sound the language model "
                              f"hears before it speaks in this voice.")
    entry = header[name]
    if entry["dtype"] != "I16" or len(entry["shape"]) != 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {CONSTANTS} '{name}' is {entry['dtype']} {entry['shape']}; a "
                              f"voice's sound is I16 [samples].")
    where = f"{WHERE}.speaker_encoder_dsp"
    own = read_fact(read_fact(speech, "speaker_encoder_dsp", where=WHERE, kind=dict), "sample_rate", where=where, kind=int)
    if (heard := loading_of(cache_path)[1]) != own:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): '{name}' is at {own} Hz ({where}) and the model hears at "
                              f"{heard} Hz; the container names no resampler between the two.")
    at, end = entry["data_offsets"]
    with open(path, "rb") as held:
        held.seek(start + at)
        samples = np.frombuffer(held.read(end - at), "<i2")
    return samples.astype(np.float32) / 32768.0
