"""What a speech-token TTS flow (`tts_llm`) reads before its speech LM decodes, in Python, for both branches: the text its
creator's tokenizer receives, the rows its position tables hold. Which speech LM that is: `speech_model`."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Mapping, MutableMapping, Optional, Sequence

from neurobrix.core.config.container_contract import read_fact, read_member
from neurobrix.core.components.program_apart import ProgramApart
from neurobrix.core.runtime.speech_model import SpeechModel, speech_model

log = logging.getLogger(__name__)

DEFAULTS = "tts_llm runtime/defaults.json"


def ruled_text(text: str, rules: Mapping[str, Any], where: str) -> str:
    """`text` as the creator rewrites it before its tokenizer (contract, `text_rules`): the six rules, in their order."""
    empty = read_fact(rules, "empty_text", where=where, kind=str)
    capitalize = read_fact(rules, "capitalize_first", where=where, kind=bool)
    collapse = read_fact(rules, "collapse_whitespace", where=where, kind=bool)
    replacements = read_fact(rules, "replacements", where=where, kind=list)
    enders = read_fact(rules, "sentence_enders", where=where, kind=list)
    mark = read_fact(rules, "final_mark", where=where, kind=str)
    if not text:
        return empty
    if capitalize and text[0].islower():
        text = text[0].upper() + text[1:]
    if collapse:
        text = " ".join(text.split())
    for old, new in replacements:
        text = text.replace(old, new)
    text = text.rstrip(" ")
    return text if text.endswith(tuple(enders)) else text + mark


def spoken_text(prompt: str, spoken: SpeechModel, cache_path, kept: MutableMapping[str, Any]) -> str:
    """`prompt` as the creator of the speech model `spoken` writes it before its tokenizer: its `text_rules`, then, for a
    model of many languages, the rules of the language. `kept`: what a session keeps open (`LanguageRules`)."""
    where = f"modules/{spoken.tokenizer}/tokenizer_config.json"
    member = read_member(Path(cache_path) / "modules" / spoken.tokenizer / "tokenizer_config.json")
    before = read_fact(member, "text_rules", where=where, kind=dict)
    if spoken.name is None:
        return ruled_text(prompt, before, f"{where} text_rules")
    from neurobrix.core.components.language_steps import LanguageRules
    rules = LanguageRules(cache_path, spoken.tokenizer, kept).read_as(spoken.reading, spoken.name)
    if spoken.reading is not None:
        before = {**before, "capitalize_first": rules.fact("capitalize_first", bool)}
    return rules.written(ruled_text(prompt, before, f"{where} text_rules"), spoken.name, spoken.language)


def tts_llm_text_ids(modules: MutableMapping[str, Any], prompt: Optional[str], defaults: Mapping[str, Any], cache_path,
                     spoken: SpeechModel) -> List[int]:
    """The text ids the speech LM is fed: `spoken_text`, its spaces written as `text_space_marker` so the vocabulary keeps
    them, by the tokenizer of the speech model among the container's `modules`, between `start_text_token` and
    `stop_text_token`."""
    if prompt is None:
        raise RuntimeError("ZERO FALLBACK: TTS model requires global.prompt.")
    tokenizer = modules.get(spoken.tokenizer)
    if tokenizer is None:
        raise RuntimeError(f"ZERO FALLBACK: TTS model requires its tokenizer module '{spoken.tokenizer}'.")
    start, stop = (read_fact(defaults, key, where=DEFAULTS, kind=int) for key in ("start_text_token", "stop_text_token"))
    space = read_fact(defaults, "text_space_marker", where=DEFAULTS, kind=str)
    ids = tokenizer.encode(spoken_text(prompt, spoken, cache_path, modules).replace(" ", space), padding=False, add_special_tokens=False)
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [start, *(int(i) for i in ids), stop]


def prompt_length(topology: Mapping[str, Any], defaults: Mapping[str, Any], cache_path, asked: Mapping[str, Any]) -> int:
    """The rows the speech LM of a request (`asked`, its variables) reads before its first code: those its voice's encoder
    makes, a length its graph states, the text's, and its start tokens."""
    from neurobrix.core.flow.audio_utils import speech_start_positions
    from neurobrix.core.module.tokenizer.sp_tokenizer import load_tokenizer_from_path
    spoken = speech_model(topology, asked)
    folder, kept = Path(cache_path) / "modules" / spoken.tokenizer, {}
    kept[spoken.tokenizer] = load_tokenizer_from_path(folder, f"modules/{spoken.tokenizer}")
    try:
        text = len(tts_llm_text_ids(kept, asked.get("global.prompt"), defaults, cache_path, spoken))
    finally:
        for program in kept.values():
            if isinstance(program, ProgramApart):
                program.close()
    return voice_rows(read_member(Path(cache_path) / "components" / spoken.cond_encoder / "graph.json"), spoken.cond_encoder) \
        + text + len(speech_start_positions(defaults, DEFAULTS))


def voice_rows(graph: Mapping[str, Any], component: str) -> int:
    """The rows the encoder of a voice makes, whatever the voice."""
    out = graph["tensors"][graph["output_tensor_ids"][0]]
    dims = (out.get("symbolic_shape") or {}).get("dims") or out["shape"]
    if not isinstance(dims[1], int):
        raise RuntimeError(f"ZERO FALLBACK: the output length of {component} is symbolic ({dims[1]!r}): the rows the speech "
                           f"model reads before its text cannot be counted.")
    return dims[1]


def holds_positions(table: Sequence, positions: int, what: str) -> None:
    """Refuses a run whose `what` takes `positions` positions when the learned `table` holds fewer: a row the creator's
    model does not have is not replaced by its last one."""
    rows = int(table.shape[0])
    if positions > rows:
        raise RuntimeError(f"ZERO FALLBACK: {what} takes {positions} positions and this model's table holds {rows}; "
                           f"the request is refused before anything is generated.")
