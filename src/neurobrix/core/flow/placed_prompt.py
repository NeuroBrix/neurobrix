"""The prompt of a model that reads the vectors of an image or of a sound at places of its own prompt, for both
branches: which token holds each vector, where the text goes, and the ids the rows of the text are read at.

The user's turn is rendered by the creator's chat template from its parts (contract 2.6 `flow.vlm.prompt_order`), so
the template writes one mark per image and per sound. Each mark then becomes its opening token, one place per vector
and its closing token, as the creator's processor writes them. What the
sound's component is handed and which of its vectors are kept are read here too. Host values only: no tensor of a branch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.module.audio.vlm_sound import read_sound, sound_facts
from neurobrix.core.module.tokenizer.chat_template import vlm_thinking_template_kwargs
from neurobrix.core.module.tokenizer.contract import facts_of, image_prompt_texts, read_tokenizer_config

LM_CONFIG = "runtime/defaults.json lm_config"
ORDER_WHERE = "topology.json flow.vlm"
SENSES = ("image", "video", "audio")


class PlacedPrompt(NamedTuple):
    """`ids`, the whole prompt; `row_ids`, the same with the pad id at every place, which a per-layer table is read at
    (a creator's `per_layer_inputs`); `spans`, the places [start, end) of each sense."""
    ids: List[int]
    row_ids: List[int]
    spans: Dict[str, Tuple[int, int]]

    def pieces(self) -> List[Tuple[str, int, int]]:
        """The prompt in order: ("text", start, end) and (sense, start, end)."""
        out, at = [], 0
        for sense, (start, end) in sorted(self.spans.items(), key=lambda item: item[1]):
            out += [("text", at, start), (sense, start, end)]
            at = end
        return [piece for piece in out + [("text", at, len(self.ids))] if piece[1] < piece[2]]


def places_patches_and_sounds(cache_path) -> bool:
    """Whether this container's images are patches at stated positions (contract 2.5 `type: patch_pos_grid`), whose
    vectors, and those of its sounds, are read at places of the prompt."""
    member = read_member(Path(cache_path) / "modules" / "processor" / "preprocessor_config.json")
    return read_fact(member, "type", where="modules/processor/preprocessor_config.json", kind=str) == "patch_pos_grid"


def prompt_parts(vlm: Mapping[str, Any], prompt: str, senses) -> List[Dict[str, str]]:
    """The parts of the user's turn, in the order the creator asks for (`flow.vlm.prompt_order`)."""
    order = read_fact(vlm, "prompt_order", where=ORDER_WHERE, kind=list)
    if len(set(order)) != len(order) or not set(order) <= {*SENSES, "text"} or not {*senses, "text"} <= set(order):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {ORDER_WHERE} 'prompt_order' = {order}; it names the text "
                              f"and each sense the model reads once, {sorted(senses)} among them for this request.")
    return [{"type": "text", "text": prompt} if part == "text" else {"type": part}
            for part in order if part == "text" or part in senses]


def placed_prompt(ctx, vlm: Mapping[str, Any], prompt: str, vectors: Mapping[str, int]) -> PlacedPrompt:
    """The prompt whose turn holds `vectors[sense]` places for each sense of the request; a request with none is the
    text alone, and asks the container for no fact of an image or of a sound."""
    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is None:
        raise RuntimeError("ZERO FALLBACK: vlm flow requires the embedded tokenizer.")
    content = prompt_parts(vlm, prompt, tuple(vectors)) if vectors else prompt
    ids = [int(i) for i in tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
        **vlm_thinking_template_kwargs(ctx, tokenizer))]
    if not vectors:
        return PlacedPrompt(ids, ids, {})
    pad = facts_of(tokenizer, "vlm prompt").require_one("pad_token_id")
    marks = {}                                                     # place id -> (sense, opening ids, closing ids)
    for sense in vectors:
        place, opening, closing = _writes(ctx, tokenizer, sense)
        if ids.count(place) != 1:
            raise RuntimeError(f"ZERO FALLBACK: the chat template wrote {ids.count(place)} mark(s) of token {place} for "
                               f"one {sense}; its places cannot be told from the prompt's own text.")
        marks[place] = (sense, opening, closing)
    out, rows, spans = [], [], {}
    for token in ids:
        if token not in marks:
            out.append(token)
            rows.append(token)
            continue
        sense, opening, closing = marks[token]
        start, count = len(out) + len(opening), vectors[sense]
        spans[sense] = (start, start + count)
        out += [*opening, *[token] * count, *closing]
        rows += [*opening, *[pad] * count, *closing]
    return PlacedPrompt(out, rows, spans)


def _writes(ctx, tokenizer, sense: str) -> Tuple[int, List[int], List[int]]:
    """(the id at each place, the ids that open them, the ids that close them) of `sense`: a sound's three are ids of
    the container's `lm_config`, an image is opened and closed by the texts of its tokenizer."""
    lm = read_fact(ctx.pkg.defaults, "lm_config", where="runtime/defaults.json", kind=dict)
    place = read_fact(lm, f"{sense}_token_id", where=LM_CONFIG, kind=int)
    if sense == "audio":
        return place, *([read_fact(lm, f"audio_{end}_token_id", where=LM_CONFIG, kind=int)] for end in ("start", "end"))
    opening, closing = image_prompt_texts(
        read_tokenizer_config(Path(ctx.pkg.cache_path) / "modules" / "tokenizer"), "vlm prompt tokenizer_config.json")
    return place, *([int(i) for i in tokenizer.encode(text, padding=False, add_special_tokens=False)]
                    for text in (opening, closing))


def sole_input(cache_path, component: str) -> str:
    """The name of the one input of `component`'s graph; a graph with another number of them is refused."""
    tensors = read_member(Path(cache_path) / "components" / component / "graph.json").get("tensors") or {}
    names = [spec.get("input_name") for spec in tensors.values() if spec.get("is_input")]
    if len(names) != 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): components/{component}/graph.json takes {names}; the "
                              f"vectors handed to it are one tensor.")
    return names[0]


def sound_inputs(ctx, vlm: Mapping[str, Any], audio_path) -> Dict[str, Any]:
    """What the component that reads the sound (`flow.vlm.audio_component`) is handed, by input name, as host arrays."""
    component = read_fact(vlm, "audio_component", where=ORDER_WHERE, kind=str)
    facts = sound_facts(ctx.pkg.cache_path)
    sound = read_sound(audio_path, facts)
    if sound.real is None:
        return {sole_input(ctx.pkg.cache_path, component): sound.frames}
    return {"input_features": sound.frames, "input_features_mask": sound.real}


def kept_output(vlm: Mapping[str, Any], inputs: Mapping[str, Any]) -> Optional[int]:
    """The place, in the outputs of the sound's component, of the mask of the vectors to keep (contract 2.6
    `flow.vlm.audio_valid_output`): a front end that marks its real frames has one, the other keeps every vector."""
    if "input_features_mask" not in inputs:
        return None
    return read_fact(vlm, "audio_valid_output", where=ORDER_WHERE, kind=int)


def kept_places(mask, count: int, where: str) -> List[int]:
    """The vectors a boolean host mask `[1, count]` keeps, in order."""
    if mask.dtype != bool or mask.reshape(-1).shape != (count,):
        raise RuntimeError(f"ZERO FALLBACK: {where} is a {mask.dtype} mask of shape {mask.shape} over {count} vectors.")
    places = [int(i) for i in mask.reshape(-1).nonzero()[0]]
    if not places:
        raise RuntimeError(f"ZERO FALLBACK: {where} keeps no vector of this sound.")
    return places
