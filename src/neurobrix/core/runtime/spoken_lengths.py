"""What each component of a model's voice is handed at most when it speaks its answer: what a plan sizes that component at.

The voice draws its codes until it ends them, or its creator's most (contract 2.6 `flow.speech.max_new_token`, or
`talker_sampling.max_new_tokens` of a talker that draws its codes a frame at a time; the request's `max_tokens` where the
language model itself draws them; the codes of the sound itself where another voice says it again). The text and the codes of the answer are not known before the run: each length is the
greatest the run may reach. One is not: a talker of a whole question draws GROUPS of codes, a few of them far longer than a
sound ever repeats one, so its sound is counted at the slowest pace of the voices. Pure Python, for both branches."""
from __future__ import annotations

import dataclasses
import math
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional

import numpy as np

from neurobrix.core.config.container_contract import read_count, read_fact

SPEECH = "topology.json flow.speech"
_MEDIA_CACHE: ContextVar[Optional[Dict[str, Any]]] = ContextVar("spoken_media_cache", default=None)


@contextmanager
def use_media_cache(cache: Optional[Dict[str, Any]]):
    token = _MEDIA_CACHE.set(cache)
    try:
        yield
    finally:
        _MEDIA_CACHE.reset(token)


class SpokenAnswer(NamedTuple):
    """The most tokens of text an answer says (`text`, None where no text conditions the codes) and codes it is said in."""
    text: Optional[int]
    codes: int


def spoken_shapes(topology: Mapping[str, Any], cache_path, comp: str, graph: Callable[[str], Mapping[str, Any]],
                  voice: Mapping[str, Any], decode_tokens: Optional[int], prompt_rows: Optional[int]) -> Dict[str, List[int]]:
    """{input name of `comp`: its shape} when `comp` is of the part of a voice that turns codes into a sound, or of the
    decoder that draws them after an answer; empty for any other component and a request that says nothing aloud.
    `prompt_rows`: the rows of the question, which a talker that draws a frame at a time, or one conditioned on the whole
    question, reads again before the answer."""
    from neurobrix.core.flow.spoken_prompt import answers_a_whole_prompt
    from neurobrix.core.runtime.speech_model import SPEAKS_CODES, VOICE_CONVERSION
    flow = topology["flow"]
    speech = flow.get("speech") or {}
    parts, draws = speech.get("components") or {}, flow.get("type") in SPEAKS_CODES
    handed = _SAID_WHOLE if answers_a_whole_prompt(speech) else _TALKED if "predictor" in parts else _HANDED
    role = next((name for name, held in parts.items() if held == comp and name in handed), None)
    if role is None or not (draws or voice.get("global.mode") in (None, "audio")):
        return {}
    media_cache = _MEDIA_CACHE.get()
    if flow["type"] == VOICE_CONVERSION:
        if media_cache is not None and "voice_conversion_codes" in media_cache:
            vc_codes = media_cache["voice_conversion_codes"]
        else:
            from neurobrix.core.runtime.heard_sounds import codes_said_again
            vc_codes = codes_said_again(topology, graph, voice["global.audio_path"])
            if media_cache is not None:
                media_cache["voice_conversion_codes"] = vc_codes
        said = SpokenAnswer(None, vc_codes)
    else:
        said = _answer(speech, cache_path, draws, decode_tokens)
    return handed[role](_Speech(topology, cache_path, speech, parts, graph, voice, said, prompt_rows, media_cache), comp)


def next_token_shapes(topology: Mapping[str, Any], cache_path, comp: str, graph: Callable[[str], Mapping[str, Any]],
                      request: Mapping[str, Any]) -> Dict[str, List[int]]:
    """{input name of `comp`: its shape} when `comp` runs beside the decoder of a next-token diffusion, one sound latent a
    step: the head on that latent in its two guidance passes, the sound tokenizer on it, the feature tokenizer on the piece
    of sound it makes, each connector on one row. Before the first step the encoder reads the voices of the `request`, and
    the sound's connector their latents. Empty for any other component."""
    from neurobrix.core.runtime.connections import output_extents
    from neurobrix.core.runtime.lm_facts import next_token_parts
    if topology["flow"].get("type") != "next_token_diffusion":
        return {}
    parts = next_token_parts(topology)
    if comp == parts.diffusion_head:
        return _at(graph(comp), {0: 2})
    if comp in (parts.acoustic_encoder, parts.acoustic_connector):
        from neurobrix.core.flow.speaker_voices import voices_shape
        voices, samples, rows = voices_shape(topology, cache_path, request)
        return _at(graph(comp), {0: max(voices, 1), 2: max(samples, 1)} if comp == parts.acoustic_encoder else {0: max(voices, 1), 1: max(rows, 1)})
    if comp == parts.semantic_connector:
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
    if comp not in [stage.get("component") for stage in audio_code_stages(topology["flow"])]:
        return {}
    codec = audio_token_codec(container_defaults(cache_path), topology, topology["components"], "the plan")
    return {} if codec is None else {name: [1, codec.window_frames * len(places)] for name, places in codec.layout.items()}


def spoken_frames(topology: Mapping[str, Any], cache_path, graph: Mapping[str, Any], request: Mapping[str, Any]) -> Dict[str, int]:
    """{symbol id: the most frames a segment lasts} for the length a stage of a voice that reads phonemes makes, which its
    container bounds by no expression of its inputs: it is as long as its longest token lasts at the slowest speed of the
    request (contract `generation.max_frames_per_token`). Empty for any other graph."""
    from neurobrix.core.components.speaking_rate import frames_per_token, rate_of
    from neurobrix.core.components.text_to_phonemes import ENDS, front_end_of, most_phonemes
    from neurobrix.core.runtime.heard_sounds import container_defaults
    from neurobrix.core.runtime.symbols import output_symbols, symbol_table
    stages = spoken_stages(topology)
    if not stages or cache_path is None:
        return {}
    born = [sid for sid in output_symbols(graph) if symbol_table(graph)[sid]["constraints"]["max"] is None]
    if not born or graph.get("component_name") not in stages:
        return {}
    defaults = container_defaults(cache_path)
    most = rate_of(request.get("global.speed"), defaults).most_frames(
        most_phonemes(front_end_of(topology, cache_path), request), ENDS, frames_per_token(defaults))
    return dict.fromkeys(born, most)


def spoken_stages(topology: Mapping[str, Any]) -> List[str]:
    """The components a voice that reads phonemes runs for each segment, in their order; none for any other model."""
    from neurobrix.core.flow.spoken_request import reads_by_phonemes
    if not reads_by_phonemes(topology):
        return []
    return [stage.get("component") for stage in (topology["flow"].get("audio") or {}).get("stages") or ()]


def plan_by_length(solve: Callable[..., Any], input_config: Any, replan: bool, lengths: Optional[Mapping[str, Mapping[str, int]]]) -> Any:
    """Prism's plan of a request part of whose lengths are born as it runs (`FlowBindings.lengths_awaited`): the frames
    of a voice, known once its predictor has spoken and rarely near the most they may be.

    The plan at the most they may be stands wherever it holds: nothing is decided again on the way. Where it does not,
    the components fed by such a length are planned at a half, a quarter... of it, the longest that holds, and the plan
    names the lengths it covers (`ExecutionPlan.awaited_lengths`): a longer one is decided when it is made
    (`replan.cover_the_length_made`). Their producer keeps its price at the most. Where none holds, the plan is the one
    of the most, on the memory free now.

    `solve(input_config, replan)`: Prism's plan, solved again on a busy machine when `replan`. `lengths`: what the
    components' lengths are now known to be ({component: {symbol: extent}}), planned as they are; empty, a plan made while
    the request runs in place of one at the most: at the most again."""
    flow = getattr(input_config, "flow", None)

    def covering(known: Mapping[str, Mapping[str, int]], again: bool) -> Any:
        plan = solve(dataclasses.replace(input_config, flow=flow.at_lengths(known)), again)
        plan.awaited_lengths = {comp: dict(extents) for comp, extents in known.items()}
        return plan

    def holds(asked: Callable[[], Any]) -> Any:
        try:
            plan = asked()
        except RuntimeError:            # Prism's refusal: said by the last solve below, where nothing shorter holds
            return None
        return None if getattr(plan, "execution_door", None) else plan

    if lengths:
        return covering(lengths, replan)
    shares = flow.shares_of_a_length(input_config) if replan and lengths is None and flow is not None else ()
    if shares:
        plan = holds(lambda: solve(input_config, False))
        for share in shares:
            plan = plan or holds(lambda: covering(flow.lengths_awaited(input_config, share), False))
        if plan is not None:
            return plan
    return solve(input_config, replan)


class _Speech(NamedTuple):
    topology: Mapping[str, Any]
    cache_path: Any
    speech: Mapping[str, Any]
    parts: Mapping[str, str]
    graph: Callable[[str], Mapping[str, Any]]
    voice: Mapping[str, Any]
    said: SpokenAnswer
    prompt_rows: Optional[int]
    media_cache: Optional[Dict[str, Any]] = None


def _answer(speech, cache_path, draws: bool, decode_tokens: Optional[int]) -> SpokenAnswer:
    from neurobrix.core.flow.spoken_prompt import answers_a_whole_prompt
    from neurobrix.core.runtime.heard_sounds import container_defaults
    most = decode_tokens or container_defaults(cache_path).get("max_tokens")
    if draws:
        from neurobrix.core.runtime_values import require_max_tokens
        return SpokenAnswer(None, int(most or require_max_tokens(container_defaults(cache_path))))
    if answers_a_whole_prompt(speech):
        return SpokenAnswer(None, read_count(speech, "max_new_token", SPEECH))
    if "predictor" in speech["components"]:
        codes = read_count(read_fact(speech, "talker_sampling", where=SPEECH, kind=dict), "max_new_tokens", f"{SPEECH}.talker_sampling")
    else:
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
    if s.media_cache is not None and "prompt" in s.media_cache:
        return s.media_cache["prompt"]
    from neurobrix.core.flow.audio_utils import reference_audio_path
    from neurobrix.core.flow.speech_cfm import constant_shapes, speaker_key
    from neurobrix.core.flow.speech_ref_dsp import ReferenceVoice
    path = reference_audio_path(dict(s.voice))
    if path is not None:
        from neurobrix.core.runtime.heard_sounds import code_counts
        voice = ReferenceVoice(path, s.topology, s.cache_path)
        codes = voice.joined_tokens([np.zeros((1, n), np.int64) for n in code_counts(s.topology, s.graph, voice)])
        mel, codes = voice.fitted_mel(codes)
        res = (codes.shape[1], len(mel))
        if s.media_cache is not None:
            s.media_cache["prompt"] = res
        return res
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


def _solver(s: _Speech, comp: str, frames=_mel_frames):
    """Both guidance passes at once."""
    graph, frames = s.graph(comp), frames(s)[0]
    return _at(graph, {0: 2, 2: frames})


def _vocoder(s: _Speech, comp: str, frames=_mel_frames):
    frames, of_the_voice = frames(s)
    return _at(s.graph(comp), {0: 1, 2: frames - of_the_voice})


_HANDED = {"text_embedding": _text, "hidden_projection": _projected, "backbone": _backbone, "codec_head": _drawn,
           "codec_embedding": _drawn, "flow_encoder": _encoder, "flow_decoder": _solver, "vocoder": _vocoder}


# -- a talker that draws a frame of codes at a time: the first by its decoder, the others of the frame by its predictor

def _layout(s: _Speech) -> Mapping[str, Any]:
    return read_fact(s.speech, "assistant_layout", where=SPEECH, kind=dict)


def _question(s: _Speech, comp: str):
    """The rows of a turn at most: the question's, all of them the text's or the vectors of what it shows."""
    return _at(s.graph(comp), {0: 1, 1: s.prompt_rows})


def _turns(s: _Speech, comp: str):
    """The longest of the turns projected one by one: the question, or the head of the answer and its tokens but the last."""
    answer = read_count(_layout(s), "first_text_index", f"{SPEECH}.assistant_layout") + s.said.text - 1
    return _at(s.graph(comp), {0: 1, 1: max(s.prompt_rows, answer)})


def _frame_backbone(s: _Speech, comp: str):
    """The whole context again at each frame: the question, the head of the answer (`assistant_layout`: the rows it keeps,
    the pads, the row that opens the speech and the first of the text), the frames before the last one."""
    layout, where = _layout(s), f"{SPEECH}.assistant_layout"
    head = read_count(layout, "keep_prefix", where) + read_count(layout, "pad_count", where) + 2
    rows, graph = s.prompt_rows + head + s.said.codes - 1, s.graph(comp)
    return {**_at(graph, {0: 1, 1: rows}, "inputs_embeds"), **_at(graph, {1: 1, 2: rows}, "position_ids")}


def _specials(s: _Speech, comp: str):
    return _at(s.graph(comp), {0: 1, 1: len(read_fact(_layout(s), "codec_specials_order", where=SPEECH, kind=list))})


def _frame(s: _Speech, comp: str):
    """What the decoder made, its code, then each code of the frame but the last."""
    graph, codes = s.graph(comp), read_count(s.speech, "num_code_groups", SPEECH)
    return {**_at(graph, {0: 1}), **_at(graph, {0: 1, 1: codes}, "inputs_embeds", "position_ids")}


def _window(s: _Speech, comp: str):
    """The codes of one pass: a chunk and those before it."""
    vocoder, where = read_fact(s.speech, "vocoder", where=SPEECH, kind=dict), f"{SPEECH}.vocoder"
    most = read_count(vocoder, "chunk_size", where) + read_count(vocoder, "left_context_size", where)
    return _at(s.graph(comp), {0: 1, 2: min(s.said.codes, most)})


_TALKED = {"text_projection": _turns, "hidden_projection": _question, "backbone": _frame_backbone, "codec_head": _drawn,
           "codec_embedding": _specials, "predictor": _frame, "predictor_embedding": _drawn, "vocoder": _window}


# -- a talker of a whole question: one table for all its tokens, each a group of sound codes, one piece of the text at a time

def _asks_a_voice(s: _Speech) -> bool:
    """Whether the request gives the sound of a voice, which then says the prompt itself, without a question before it."""
    from neurobrix.core.flow.audio_utils import reference_audio_path
    return reference_audio_path(dict(s.voice)) is not None


def _piece_rows(s: _Speech) -> int:
    """The rows a piece is said from: the marks, the question where there is one, the voice's print, and the tokens of the
    voice, one a code at most (its words, the piece and the padding stand beside them)."""
    layout, where = read_fact(s.speech, "prompt_layout", where=SPEECH, kind=dict), f"{SPEECH}.prompt_layout"
    marks = sum(len(read_fact(layout, key, where=where, kind=list)) for key in ("before_condition", "after_condition", "after_speaker"))
    return marks + 2 + (0 if _asks_a_voice(s) else s.prompt_rows) + _prompt(s)[0]


def _piece_table(s: _Speech, comp: str):
    return _at(s.graph(comp), {0: 1, 1: _piece_rows(s)})


def _piece_backbone(s: _Speech, comp: str):
    from neurobrix.core.flow.speech_cfm import backbone_rows
    graph = s.graph(comp)
    return _at(graph, {0: 1, 1: backbone_rows(graph, _piece_rows(s) + s.said.codes - 1)})


def _print(s: _Speech, comp: str):
    return _at(s.graph(comp), {0: 1})


def _piece_codes(s: _Speech, comp: str):
    """The codes of the voice, unless it is copied, then those of the longest piece (`sentences.max_length` signs) said at
    the slowest pace: the most codes a sign of the words of a declared voice takes in its sound, or of the copied one's."""
    from neurobrix.core.flow.speech_cfm import constant_shapes
    codes, frames = _prompt(s)
    words = read_fact(s.speech, "speaker_texts", where=SPEECH, kind=dict)
    prefix, shapes = read_fact(s.speech, "speaker_constants", where=SPEECH, kind=str), constant_shapes(s.cache_path)
    paces = [shapes[f"{prefix}.{name}.prompt_tokens"][-1] / len(text) for name, text in words.items()]
    if _asks_a_voice(s) and s.voice.get("global.reference_text"):
        paces.append(codes / len(s.voice["global.reference_text"]))
    longest = read_count(read_fact(s.speech, "sentences", where=SPEECH, kind=dict), "max_length", f"{SPEECH}.sentences")
    rows = (codes if frames else 0) + math.ceil(longest * max(paces))
    return {**_at(s.graph(comp), {0: 1}), **_at(s.graph(comp), {0: 1, 1: rows}, "token")}


def _piece_frames(s: _Speech):
    """(the frames the solver integrates, those of the voice at their head)."""
    from neurobrix.core.runtime.connections import output_extents
    encoder = s.parts["flow_encoder"]
    return output_extents(s.graph(encoder), "output_0", _piece_codes(s, encoder), f"{encoder}.output_0")[1], _prompt(s)[1]


_SAID_WHOLE = {"backbone": _piece_backbone, "codec_head": _drawn, "codec_embedding": _piece_table, "hidden_projection": _question,
               "speaker_projection": _print, "flow_encoder": _piece_codes, "flow_decoder": partial(_solver, frames=_piece_frames),
               "vocoder": partial(_vocoder, frames=_piece_frames)}
