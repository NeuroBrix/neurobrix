"""
AudioLLMEngine - Audio-Conditioned LLM Flow

Handles models where audio is encoded, projected, and fed as embeddings
to an autoregressive LLM decoder: Voxtral, Granite Speech, Canary-Qwen.

Pattern: encoder(audio) → projector → LLM(inputs_embeds) → text

ZERO SEMANTIC: No knowledge of specific models.
ZERO HARDCODE: All parameters from NBX container.

Here, what both branches and the plan read alike of a request: whether it is a transcription or a conversation, the
prompt it makes, and the scale of the adapter its language model runs with.
"""
from __future__ import annotations

import logging
from typing import Any, List, Mapping, NamedTuple, Optional

from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.flow.placed_prompt import DEFAULTS, LM_CONFIG, PlacedPrompt, PlacedRun, placed_prompt

log = logging.getLogger(__name__)


def heard_prompt(ctx, vectors: Optional[int]) -> PlacedPrompt:
    """The prompt of the request, `vectors` the vectors of its sound (None: it has none). A sound alone is transcribed: the
    creator's own ids around it (`stt_prefix_ids`, `stt_suffix_ids`). Anything else is a turn of the creator's chat
    template, a place for each vector of the sound."""
    from neurobrix.core.runtime.lm_facts import transcribes
    asked = ctx.variable_resolver.resolved
    if not transcribes(asked):
        return placed_prompt(ctx, ctx.pkg.topology["flow"], str(asked.get("global.prompt") or ""),
                             sounds=() if vectors is None else (vectors,))
    defaults = ctx.pkg.defaults
    before, after = ([int(i) for i in read_fact(defaults, name, where=DEFAULTS, kind=list)]
                     for name in ("stt_prefix_ids", "stt_suffix_ids"))
    spoken = _language_ids(ctx, asked.get("global.language"))
    if spoken:
        after = [*after[:-1], *spoken, *after[-1:]]
    place = read_fact(read_fact(defaults, "lm_config", where=DEFAULTS, kind=dict), "audio_token_id", where=LM_CONFIG, kind=int)
    return PlacedPrompt([*before, *[place] * vectors, *after],
                        (PlacedRun("audio", len(before), len(before) + vectors, 0, None),))


def _language_ids(ctx, language: Optional[str]) -> List[int]:
    """The ids that tell a transcription the `language` of its sound (`stt_language_text`, written before the last id of
    `stt_suffix_ids`); none where the request names none, or leaves the model to find it (`auto`)."""
    if not language or str(language).lower() == "auto":
        return []
    text = read_fact(ctx.pkg.defaults, "stt_language_text", where=DEFAULTS, kind=str, nullable=True)
    if text is None:
        return []
    return [int(i) for i in ctx.modules["tokenizer"].encode(text.replace("{language}", str(language)), padding=False,
                                                            add_special_tokens=False)]


class AdapterScale(NamedTuple):
    """The scale of the adapter beside a language model's own weights: the `component` it is in, the `input` of its graph
    that takes it, and its `value` for this request."""
    component: str
    input: str
    value: float


def adapter_scale(defaults: Mapping[str, Any], heard: bool) -> Optional[AdapterScale]:
    """The scale for a request with a sound (`heard`) or without; None for a model whose creator put no adapter on it."""
    adapter = read_fact(defaults, "adapter", where=DEFAULTS, kind=dict, nullable=True)
    if adapter is None:
        return None
    where = f"{DEFAULTS} adapter"
    return AdapterScale(*(read_fact(adapter, name, where=where, kind=str) for name in ("component", "input")),
                        read_fact(adapter, "with_sound" if heard else "without_sound", where=where, kind=float))
