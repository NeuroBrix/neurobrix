"""What each component of a model's voice is handed at most when it speaks its answer: what a plan sizes that component at.

The voice draws its codes until it ends them, or its creator's most (contract 2.6 `flow.speech.max_new_token`; the
request's `max_tokens` where the language model itself draws them). The text and the codes of the answer are not known
before the run: each length is the greatest the run may reach. Pure Python, for both branches."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional

import numpy as np

from neurobrix.core.config.container_contract import read_count, read_fact

SPEECH = "topology.json flow.speech"


class SpokenAnswer(NamedTuple):
    """The most tokens of text an answer says (`text`, None where no text conditions the codes) and codes it is said in."""
    text: Optional[int]
    codes: int


def spoken_shapes(topology: Mapping[str, Any], cache_path, comp: str, graph: Callable[[str], Mapping[str, Any]],
                  voice: Mapping[str, Any], decode_tokens: Optional[int]) -> Dict[str, List[int]]:
    """{input name of `comp`: its shape} when `comp` is of the part of a voice that turns codes into a sound, or of the
    decoder that draws them after an answer; empty for any other component, a request that says nothing aloud, and a
    talker of a whole question, whose pieces are sized by its text."""
    from neurobrix.core.flow.spoken_prompt import answers_a_whole_prompt
    flow = topology.get("flow") or {}
    speech = flow.get("speech") or {}
    parts, draws = speech.get("components") or {}, flow.get("type") == "tts_llm"
    role = next((name for name, held in parts.items() if held == comp and name in _HANDED), None)
    if role is None or answers_a_whole_prompt(speech) or not (draws or voice.get("global.mode") in (None, "audio")):
        return {}
    said = _answer(speech, cache_path, draws, decode_tokens)
    return _HANDED[role](_Speech(topology, cache_path, speech, parts, graph, voice, said), comp)


def next_token_shapes(topology: Mapping[str, Any], comp: str,
                      graph: Callable[[str], Mapping[str, Any]]) -> Dict[str, List[int]]:
    """{input name of `comp`: its shape} when `comp` runs beside the decoder of a next-token diffusion, one sound latent a
    step: the head on that latent in its two guidance passes, the sound tokenizer on it, the feature tokenizer on the piece
    of sound it makes, each connector on one row. Empty for any other component."""
    from neurobrix.core.runtime.connections import output_extents
    from neurobrix.core.runtime.lm_facts import next_token_parts
    if (topology.get("flow") or {}).get("type") != "next_token_diffusion":
        return {}
    parts = next_token_parts(topology)
    if comp == parts.diffusion_head:
        return _at(graph(comp), {0: 2})
    if comp in (parts.acoustic_connector, parts.semantic_connector):
        return _at(graph(comp), {0: 1, 1: 1})
    latent = _at(graph(parts.acoustic_tokenizer), {0: 1, 2: 1})
    if comp == parts.acoustic_tokenizer:
        return latent
    if comp != parts.semantic_tokenizer:
        return {}
    samples = output_extents(graph(parts.acoustic_tokenizer), "output_0", latent, f"{parts.acoustic_tokenizer}.output_0")[-1]
    return _at(graph(comp), {0: 1, 2: samples})


def token_codec_shapes(topology: Mapping[str, Any], cache_path, comp: str) -> Dict[str, List[int]]:
    """{input name of `comp`: its shape} when `comp` is the codec a language model's audio tokens are decoded by, one window
    of frames a pass (contract 2.6 `audio_codes`); empty for any other component."""
    from neurobrix.core.flow.audio_utils import audio_code_stages, audio_token_codec
    from neurobrix.core.runtime.heard_sounds import container_defaults
    if comp not in [stage.get("component") for stage in audio_code_stages(topology.get("flow") or {})]:
        return {}
    codec = audio_token_codec(container_defaults(cache_path), topology, topology["components"], "the plan")
    return {} if codec is None else {name: [1, codec.window_frames * len(places)] for name, places in codec.layout.items()}


class _Speech(NamedTuple):
    topology: Mapping[str, Any]
    cache_path: Any
    speech: Mapping[str, Any]
    parts: Mapping[str, str]
    graph: Callable[[str], Mapping[str, Any]]
    voice: Mapping[str, Any]
    said: SpokenAnswer


def _answer(speech, cache_path, draws: bool, decode_tokens: Optional[int]) -> SpokenAnswer:
    from neurobrix.core.runtime.heard_sounds import container_defaults
    most = decode_tokens or container_defaults(cache_path).get("max_tokens")
    if draws:
        from neurobrix.core.runtime_values import require_max_tokens
        return SpokenAnswer(None, int(most or require_max_tokens(container_defaults(cache_path))))
    codes = read_count(speech, "max_new_token", SPEECH)
    # an answer no one bounds: the voice, which ends at `codes`, gives each token one code at least
    return SpokenAnswer(min(int(most), codes) if most else codes, codes)


def _at(graph: Mapping[str, Any], extents: Mapping[int, int], *names: str) -> Dict[str, List[int]]:
    """{input: its shape in `graph` with `extents` {axis: length} (from the front, or from the back when negative)}."""
    out = {}
    for tensor in graph["tensors"].values():
        name = tensor.get("input_name")
        if name and (not names or name in names):
            shape = list(tensor["shape"])
            for axis, length in extents.items():
                if -len(shape) <= axis < len(shape):
                    shape[axis] = length
            out[name] = shape
    return out


def _text(s: _Speech, comp: str):
    return _at(s.graph(comp), {0: 1, 1: s.said.text})


def _projected(s: _Speech, comp: str):
    return _at(s.graph(comp), {0: s.said.text})


def _drawn(s: _Speech, comp: str):
    """One code a step."""
    return _at(s.graph(comp), {0: 1, 1: 1})


def _backbone(s: _Speech, comp: str):
    """The whole context again at each code: the text, the two tokens that close it, the codes before the last one; a
    causal decoder is handed it filled up to a power of two."""
    from neurobrix.core.flow.speech_cfm import backbone_rows
    graph = s.graph(comp)
    return _at(graph, {0: 1, 1: backbone_rows(graph, s.said.text + 2 + s.said.codes - 1)})


def _prompt(s: _Speech):
    """(codes, mel frames) of the voice spoken in: the sound to copy, the voice asked, or, when the request names none, the
    longest of the container's."""
    from neurobrix.core.flow.audio_utils import reference_audio_path
    from neurobrix.core.flow.speech_cfm import constant_shapes, speaker_key
    from neurobrix.core.flow.speech_ref_dsp import ReferenceVoice
    path = reference_audio_path(dict(s.voice))
    if path is not None:
        from neurobrix.core.runtime.heard_sounds import code_counts
        voice = ReferenceVoice(path, s.topology, s.cache_path)
        codes = voice.joined_tokens([np.zeros((1, n), np.int64) for n in code_counts(s.topology, s.graph, voice)])
        mel, codes = voice.fitted_mel(codes)
        return codes.shape[1], len(mel)
    shapes = constant_shapes(s.cache_path)
    default = read_fact(s.speech, "default_speaker", where=SPEECH, kind=str, nullable=True)
    if s.voice.get("global.speaker") or default:
        keys = [speaker_key(s.speech, dict(s.voice), shapes)[0]]
    else:
        keys = [name[:-len(".prompt_tokens")] for name in shapes if name.endswith(".prompt_tokens")]
    return max((shapes[f"{key}.prompt_tokens"][-1], shapes[f"{key}.prompt_mel"][0]) for key in keys)


def _encoder(s: _Speech, comp: str):
    from neurobrix.core.flow.speech_cfm import ENCODER_PROMPT_INPUT
    codes, frames = _prompt(s)
    graph = s.graph(comp)
    return {**_at(graph, {0: 1}), **_at(graph, {0: 1, 1: codes + s.said.codes}, "token"),
            **_at(graph, {0: 1, 1: frames}, ENCODER_PROMPT_INPUT)}


def _mel_frames(s: _Speech):
    """(the frames the solver integrates, those of the voice at their head, which the sound leaves out)."""
    from neurobrix.core.flow.speech_cfm import encoder_trim
    from neurobrix.core.runtime.connections import output_extents
    encoder = s.parts["flow_encoder"]
    vocoder = read_fact(s.speech, "vocoder", where=SPEECH, kind=dict)
    made = output_extents(s.graph(encoder), "output_0", _encoder(s, encoder), f"{encoder}.output_0")
    return made[1] - encoder_trim(vocoder), _prompt(s)[1]


def _solver(s: _Speech, comp: str):
    """Both guidance passes at once."""
    graph, frames = s.graph(comp), _mel_frames(s)[0]
    long = [t["input_name"] for t in graph["tensors"].values() if t.get("input_name") and len(t["shape"]) == 3]
    return {**_at(graph, {0: 2}), **_at(graph, {0: 2, 2: frames}, *long)}


def _vocoder(s: _Speech, comp: str):
    frames, of_the_voice = _mel_frames(s)
    return _at(s.graph(comp), {0: 1, 2: frames - of_the_voice})


_HANDED = {"text_embedding": _text, "hidden_projection": _projected, "backbone": _backbone, "codec_head": _drawn,
           "codec_embedding": _drawn, "flow_encoder": _encoder, "flow_decoder": _solver, "vocoder": _vocoder}
