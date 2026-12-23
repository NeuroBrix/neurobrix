"""What a speech-token TTS flow (`tts_llm`) reads before its speech LM decodes, in Python, for both branches: the
stages of its topology, the text its creator's tokenizer receives, the rows its position tables hold."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member

log = logging.getLogger(__name__)

DEFAULTS = "tts_llm runtime/defaults.json"

#: The component that turns a voice into the speech LM's first rows (its speaker projection and resampler).
COND_ENCODER = "cond_enc"


def tts_llm_stages(topology: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(the voice encoder's stage, the speech LM's stage) of `flow.stages`, each by its declared `role`. The sound
    is the speech leg's (`flow.speech`), no stage of this list."""
    where = "topology.json flow"
    stages = read_fact(topology["flow"], "stages", where=where, kind=list)
    found = {read_fact(stage, "role", where=f"{where}.stages[{i}]", kind=str): stage for i, stage in enumerate(stages)}
    missing = [role for role in ("speaker_embedding", "speech_lm") if role not in found]
    if missing:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): no stage of {where}.stages has the role {missing[0]!r}; a "
                              f"speech-token TTS runs one stage of each role, speaker_embedding and speech_lm.")
    return found["speaker_embedding"], found["speech_lm"]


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


def tts_llm_text_ids(tokenizer, prompt: str, defaults: Mapping[str, Any], cache_path) -> List[int]:
    """The text ids the speech LM is fed: the prompt by its creator's `text_rules`, its spaces written as
    `text_space_marker` so the vocabulary keeps them, between `start_text_token` and `stop_text_token`."""
    start, stop = (read_fact(defaults, key, where=DEFAULTS, kind=int) for key in ("start_text_token", "stop_text_token"))
    space = read_fact(defaults, "text_space_marker", where=DEFAULTS, kind=str)
    member = Path(cache_path) / "modules" / "tokenizer" / "tokenizer_config.json"
    where = "modules/tokenizer/tokenizer_config.json"
    rules = read_fact(read_member(member), "text_rules", where=where, kind=dict)
    text = ruled_text(prompt, rules, f"{where} text_rules")
    ids = tokenizer.encode(text.replace(" ", space), padding=False, add_special_tokens=False)
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [start, *(int(i) for i in ids), stop]


def holds_positions(table: Sequence, positions: int, what: str) -> None:
    """Refuses a run whose `what` takes `positions` positions when the learned `table` holds fewer: a row the creator's
    model does not have is not replaced by its last one."""
    rows = int(table.shape[0])
    if positions > rows:
        raise RuntimeError(f"ZERO FALLBACK: {what} takes {positions} positions and this model's table holds {rows}; "
                           f"the request is refused before anything is generated.")
