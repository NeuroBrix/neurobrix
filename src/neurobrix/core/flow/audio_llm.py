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
from pathlib import Path
from typing import Any, List, Mapping, NamedTuple, Optional, Sequence

from neurobrix.core.config.container_contract import read_fact, read_member
from neurobrix.core.flow.conversation import is_a_sound_alone
from neurobrix.core.flow.placed_prompt import DEFAULTS, LM_CONFIG, PlacedPrompt, PlacedRun, conversation_of, placed_prompt

log = logging.getLogger(__name__)


def heard_prompt(ctx, vectors: Sequence[int]) -> PlacedPrompt:
    """The prompt of the request, `vectors` the vectors of each of its sounds in order. A sound alone is transcribed: the
    creator's own ids around it (`stt_prefix_ids`, `stt_suffix_ids`). Anything else is a conversation in the creator's chat
    template, a place for each vector of each sound."""
    asked = ctx.variable_resolver.resolved
    if not is_a_sound_alone(asked):
        flow = ctx.pkg.topology["flow"]
        return placed_prompt(ctx, flow, conversation_of(ctx, flow, asked.get("global.prompt")), sounds=vectors)
    count, = vectors
    defaults = ctx.pkg.defaults
    before, after = ([int(i) for i in read_fact(defaults, name, where=DEFAULTS, kind=list)]
                     for name in ("stt_prefix_ids", "stt_suffix_ids"))
    spoken = _language_ids(ctx, asked.get("global.language"))
    after = [*after[:-1], *spoken, *after[-1:]]
    place = read_fact(read_fact(defaults, "lm_config", where=DEFAULTS, kind=dict), "audio_token_id", where=LM_CONFIG, kind=int)
    return PlacedPrompt([*before, *[place] * count, *after],
                        (PlacedRun("audio", len(before), len(before) + count, 0, None),))


def own_vectors(ctx, sounds: Sequence[str]) -> List[Optional[int]]:
    """For each of `sounds`, how many of the first vectors made of it are its own where its creator completes it with
    zeros up to the longest of the request (`mel_dsp.front_end_for`); None where all are."""
    from neurobrix.core.flow.audio_utils import model_config_path
    from neurobrix.core.module.audio.mel_dsp import front_end_for
    from neurobrix.core.runtime.prompt_rows import listened_stages
    if len(sounds) < 2 or "completed_to" not in front_end_for(model_config_path(ctx.nbx_path_str), sounds):
        return [None] * len(sounds)
    graph = lambda component: read_member(Path(ctx.pkg.cache_path) / "components" / component / "graph.json")   # noqa: E731
    return [listened_stages(ctx.pkg.topology, ctx.pkg.cache_path, graph, sound)[1] for sound in sounds]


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
