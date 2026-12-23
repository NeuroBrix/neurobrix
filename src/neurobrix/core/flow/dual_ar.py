"""The prompt a dual-AR slow model reads, in numpy, for both branches: a grid of columns `[id, code 1 .. code N]`, the
turn of each reference voice of the request before the text to say (contract 2.6 `flow.dual_ar`).

A reference is a sound and the words it says. Its turn is the speaker tag, the words, one column per code frame of the
sound, then `end_id`; the codes are given by the container's own encoder, `flow.dual_ar.reference.component`. Every
value is the container's, refused by name when missing."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Callable, List, Mapping, NamedTuple, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.flow.audio_utils import encode_no_special, request_voice_from_resolved, speaker_tag_ids
from neurobrix.core.flow.speech_ref_dsp import bound_inputs, held_component
from neurobrix.core.module.audio.sound_loading import read_sound, sound_loading

log = logging.getLogger(__name__)

WHERE = "topology.json flow.dual_ar"


class ReferenceTurn(NamedTuple):
    """The words a reference sound says and its codes [codebooks, frames]."""
    words: str
    codes: np.ndarray


def _dual_ar(topology: Mapping[str, Any]) -> dict:
    flow = read_fact(topology, "flow", where="topology.json", kind=dict)
    return read_fact(flow, "dual_ar", where="topology.json flow", kind=dict)


def reference_sound(path: str, topology: Mapping[str, Any], defaults: Mapping[str, Any]) -> np.ndarray:
    """The sound at `path` as the encoder reads it, [1, 1, samples]: opened and brought to the container's rate by its
    creator's tools, then zeros after it up to a whole number of code frames."""
    facts, where = read_fact(_dual_ar(topology), "reference", where=WHERE, kind=dict), f"{WHERE}.reference"
    rate = read_fact(defaults, "sample_rate", where="runtime/defaults.json", kind=int)
    wave = read_sound(path, sound_loading(facts, where), rate)
    per_frame = read_fact(facts, "frame_samples", where=where, kind=int)
    most = read_fact(facts, "max_frames", where=where, kind=int)
    frames = -(-len(wave) // per_frame)
    if frames > most:
        raise RuntimeError(f"ZERO FALLBACK: {path} lasts {len(wave) / rate:.1f} s, {frames} code frames; this model's "
                           f"encoder reads {most} at most ({most * per_frame / rate:.1f} s, {where}.max_frames). Give a "
                           f"shorter --reference-audio.")
    return np.pad(wave, (0, frames * per_frame - len(wave)))[None, None]


def references_asked(asked: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """(the recording, the words it says) of each reference of a request, in the order given."""
    paths, words = (_several(asked.get(f"global.{name}")) for name in ("reference_audio", "reference_text"))
    refuse_half_a_reference(paths, words)
    return list(zip(paths, words))


def _several(given: Any) -> List[str]:
    return [str(one) for one in (given if isinstance(given, (list, tuple)) else [given]) if one is not None and str(one).strip()]


def reference_turns(ctx, run: Callable[[str, List[List[Tuple[str, np.ndarray, str]]]], List[np.ndarray]]) -> List[ReferenceTurn]:
    """The request's reference voices as turns of the prompt, none without one. `run(component, sounds)` is the branch's
    own: it runs the encoder on each of `sounds`, its inputs as (name, array, dtype), and gives their codes on the host."""
    references = references_asked(ctx.variable_resolver.resolved)
    if not references:
        return []
    topology, defaults = ctx.pkg.topology, ctx.pkg.defaults
    facts = read_fact(_dual_ar(topology), "reference", where=WHERE, kind=dict)
    component = held_component(read_fact(facts, "component", where=f"{WHERE}.reference", kind=str), "reference encoder",
                               ctx.executors)

    sounds = [bound_inputs(component, ctx.executors[component], reference_sound(path, topology, defaults)) for path, _ in references]
    return [ReferenceTurn(words, np.asarray(codes, np.int64)[0])
            for (_, words), codes in zip(references, run(component, sounds))]


def prompt_length(topology: Mapping[str, Any], defaults: Mapping[str, Any], tokenizer, asked: Mapping[str, Any]) -> int:
    """The positions of the prompt of a request (`asked`, its variables), before anything runs: the flow's own columns, the
    turn of each reference voice holding one column per code frame of its sound, whatever its codes will be."""
    from neurobrix.core.flow.audio_utils import apply_tts_template, dual_ar_ids, dual_ar_prompt_ids, tts_llm_token_ids
    from neurobrix.core.module.tokenizer.contract import facts_of
    begin, modality, _ = dual_ar_ids(topology, defaults)
    speaker, template = request_voice_from_resolved(asked), defaults.get("tts_prompt_template")
    text = apply_tts_template(asked["global.prompt"], template, voice=speaker, defaults=defaults)
    ids = dual_ar_prompt_ids(tts_llm_token_ids(tokenizer, text, templated=template is not None),
                             facts_of(tokenizer, "dual_ar plan").bos_token_id, modality, tokenizer, voice=speaker, defaults=defaults)
    turns = []
    for path, words in references_asked(asked):
        per_frame = read_fact(_dual_ar(topology)["reference"], "frame_samples", where=f"{WHERE}.reference", kind=int)
        frames = reference_sound(path, topology, defaults).shape[-1] // per_frame
        turns.append(ReferenceTurn(words, np.zeros((1, frames), np.int64)))
    ctx = SimpleNamespace(pkg=SimpleNamespace(topology=topology, defaults=defaults), modules={"tokenizer": tokenizer},
                          variable_resolver=SimpleNamespace(resolved=asked))
    return len(prompt_columns(ctx, ids, turns, 1, begin))


def refuse_half_a_reference(path: Any, words: Any) -> None:
    """The creator's prompt takes a reference sound and its words together; one alone would be left out unsaid, and as many
    recordings as texts are needed (`path` and `words`: one each, or the list of them)."""
    from neurobrix.core.runtime.request_options import MissingInput
    for given, missing, flag, what in ((path, words, "--reference-text", "the words the recording says"),
                                       (words, path, "--reference-audio", "the recording that says these words")):
        if given and not missing:
            raise MissingInput(flag, f"a voice is imitated from a recording and the words it says: pass {flag}, {what}.")
    recordings, texts = len(_several(path)), len(_several(words))
    if recordings != texts:
        raise MissingInput("--reference-text" if texts < recordings else "--reference-audio",
                           f"each recording of a voice goes with the words it says, in the same order: {recordings} "
                           f"--reference-audio and {texts} --reference-text were given.")


def prompt_columns(ctx, prompt_ids: List[int], turns: List[ReferenceTurn], codebooks: int, semantic_begin_id: int
                   ) -> List[List[int]]:
    """The prompt's columns: `prompt_ids` (`dual_ar_prompt_ids`: the modality id, then the text's turn) with the
    reference `turns` between the two. A code column carries `semantic_begin_id` plus its first code, then its codes;
    every other column carries zeros after its id. A prompt past `max_prompt_tokens` is refused."""
    block, defaults, tokenizer = _dual_ar(ctx.pkg.topology), ctx.pkg.defaults, ctx.modules.get("tokenizer")

    def said(ids) -> List[List[int]]:
        return [[int(i)] + [0] * codebooks for i in ids]
    columns = said(prompt_ids[:1])
    for turn in turns:
        if turn.codes.shape[0] != codebooks:
            raise ContractRefusal(f"ZERO FALLBACK: the reference encoder gave {turn.codes.shape[0]} codebooks and the "
                                  f"slow model's grid carries {codebooks}.")
        tag = speaker_tag_ids(tokenizer, request_voice_from_resolved(ctx.variable_resolver.resolved), defaults)
        columns += said(tag + encode_no_special(tokenizer, turn.words))
        columns += [[semantic_begin_id + frame[0]] + frame for frame in turn.codes.T.tolist()]
        columns += said([read_fact(block["reference"], "end_id", where=f"{WHERE}.reference", kind=int)])
    columns += said(prompt_ids[1:])
    most = read_fact(block, "max_prompt_tokens", where=WHERE, kind=int)
    if len(columns) > most:
        raise RuntimeError(f"ZERO FALLBACK: the prompt holds {len(columns)} positions, its reference voice included, and "
                           f"this model takes {most} at most ({WHERE}.max_prompt_tokens).")
    return columns
