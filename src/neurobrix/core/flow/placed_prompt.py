"""The prompt of a model that reads the vectors of an image, of a video or of a sound at places of its own prompt, for
both branches: which token holds each vector, where the text goes, and the ids the rows of the text are read at.

The prompt is made as text, the way the creators' processors make it: the conversation (`conversation.py`) is rendered with
one mark per image, video and sound where the user put it - by the creator's chat template, or, one turn, by the container's
`prompt_template` (2.7.4) when it carries no other - each mark becomes what its creator writes for it (opening token, one place per
vector, closing token; a row, a slice or a group of frames at a time), and the whole is encoded once. What the sound's
component is handed and which of its vectors are kept are read here too. Host values only: no tensor of a branch.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.flow.conversation import MESSAGES, SEEN, ConversationRefused, checked, media_of, one_turn, sounds_of, system_text
from neurobrix.core.flow.reference_turn import ReferenceTurn, text_to_say
from neurobrix.core.module.audio.vlm_sound import FRAMES, read_sound, sound_facts
from neurobrix.core.module.tokenizer.chat_template import (
    refuse_an_unplaced_system, tokenizer_chat_template_text, vlm_thinking_template_kwargs, with_its_json_rewritten,
)
from neurobrix.core.module.tokenizer.contract import facts_of, image_prompt_texts, read_tokenizer_config
from neurobrix.core.module.vision.heard_video import BY_TIME, heard_video_facts, in_order_of_time
from neurobrix.core.module.vision.visual import Visual
from neurobrix.core.module.vision.visual_facts import MEMBER, front_end

DEFAULTS = "runtime/defaults.json"
LM_CONFIG = f"{DEFAULTS} lm_config"
_log = logging.getLogger(__name__)
ORDER_WHERE = "topology.json flow.vlm"
_MARKS = re.compile(r"\{(text|modality|audio)\}")
#: the mark of the container's `prompt_template` that stands for each sense
TEMPLATE_MARKS = {"image": "modality", "video": "modality", "audio": "audio"}


#: what a request sees, whose vectors are held end to end in the order the prompt meets them, a video among its images
SIGHT = "sight"


def _kind(sense: str) -> str:
    return SIGHT if sense in SEEN else sense


class PlacedRun(NamedTuple):
    """An unbroken run of places [start, end) of `sense`: the vectors `at`, `at + end - start` of all the request sees
    (its images and videos, one after the other) or hears; `cells`, the
    (time, height, width) they are laid on when the model counts positions on three planes, `step`, the positions
    between two of them in time, and how it is `laid` when it is of a video heard with its sound."""
    sense: str
    start: int
    end: int
    at: int
    cells: Optional[Tuple[int, int, int]]
    step: float = 1.0
    laid: Optional["Laid"] = None


class Laid(NamedTuple):
    """Where a run stands among those of a video and its sound, which share one set of positions: the `planes` [3, n] of its
    places, counted from the first of the set, and the positions `after` it, none but for the last run of the set."""
    planes: np.ndarray
    after: int


class PlacedPrompt(NamedTuple):
    """`ids`, the whole prompt, and the `runs` of places in it, in order."""
    ids: List[int]
    runs: Tuple[PlacedRun, ...]

    def row_ids(self, pad: int) -> List[int]:
        """The ids with `pad` at every place, which a per-layer table is read at (a creator's `per_layer_inputs`)."""
        rows = list(self.ids)
        for run in self.runs:
            rows[run.start:run.end] = [pad] * (run.end - run.start)
        return rows

    def pieces(self) -> List[Tuple[str, int, int]]:
        """The prompt in order: ("text", start, end) of its ids, and (`SIGHT` or "audio", start, end) of the vectors of what
        it sees or hears."""
        out, at = [], 0
        for run in self.runs:
            out += [("text", at, run.start), (_kind(run.sense), run.at, run.at + run.end - run.start)]
            at = run.end
        return [piece for piece in (*out, ("text", at, len(self.ids))) if piece[2] > piece[1]]

    def spans(self, *senses: str) -> Tuple[Tuple[int, int], ...]:
        """The places [start, end) of `senses`."""
        return tuple((run.start, run.end) for run in self.runs if run.sense in senses)

    def segments(self, start: int = 0, end: Optional[int] = None) -> List[Tuple[str, int, Any]]:
        """The prompt [start, end) in order for positions on three planes: text (a sound counts as text), grids of cells with
        the positions between two of their steps in time, and the runs of a video and its sound, laid together (`Laid`)."""
        out, at, end = [], start, len(self.ids) if end is None else end
        for run in self.runs:
            if run.start < start or run.start >= end:
                continue
            if run.start > at:
                out.append(("text", run.start - at, None))
            out.append(("laid", run.end - run.start, run.laid) if run.laid is not None else
                       ("text", run.end - run.start, None) if run.cells is None
                       else ("visual", run.end - run.start, (*run.cells, run.step)))
            at = run.end
        return out + ([("text", end - at, None)] if at < end else [])


class VLMRequest(NamedTuple):
    """What a request asks a model that answers about images and sounds: the turns of its conversation, and the images,
    videos and sounds they hold, in the order they are met."""
    messages: List[Dict[str, Any]]
    visuals: Tuple[Visual, ...]
    sounds: Tuple[str, ...]


def read_request(ctx, vlm: Mapping[str, Any]) -> VLMRequest:
    """The request, from the variables the container names (contract 2.6)."""
    resolved = ctx.variable_resolver.resolved
    name = read_fact(vlm, "image_variable", where=ORDER_WHERE, kind=str)
    visuals = resolved.get(name)
    visuals = () if visuals is None else (visuals,) if isinstance(visuals, Visual) else visuals
    if not isinstance(visuals, (tuple, list)) or not all(isinstance(v, Visual) for v in visuals):
        raise RuntimeError(f"ZERO FALLBACK: '{name}' carries an image or a video as the container prepares it "
                           f"(--input-image, --input-video), not {type(visuals).__name__}.")
    prompt = resolved.get(read_fact(vlm, "prompt_variable", where=ORDER_WHERE, kind=str))
    messages = conversation_of(ctx, vlm, prompt, visuals)
    if [part["type"] for part in media_of(messages, *SEEN)] != [v.sense for v in visuals]:
        raise RuntimeError(f"ZERO FALLBACK: the conversation shows {len(media_of(messages, *SEEN))} image(s) or video(s) and "
                           f"'{name}' carries {len(visuals)}.")
    sounds = tuple(sounds_of(resolved))
    if resolved.get("global.mode") == "image":
        if sounds or any(v.sense != "image" for v in visuals):
            raise RuntimeError("ZERO FALLBACK: --mode image makes an image from the text alone; it does not accept videos or sounds.")
        topo = getattr(ctx.pkg, "topology", None) or {}
        ref_decl = ((topo.get("flow") or {}).get("image_gen") or {}).get("reference")
        if visuals and not isinstance(ref_decl, dict):
            raise RuntimeError("ZERO FALLBACK: --mode image makes an image from the text alone; this container declares no "
                               "flow.image_gen.reference for image editing.")
    return VLMRequest(messages, tuple(visuals), sounds)


def conversation_of(ctx, vlm: Mapping[str, Any], prompt: Optional[str], visuals: Sequence[Visual] = ()) -> List[Dict[str, Any]]:
    """The turns a request asks an answer to: the ones it states, else its `prompt` with its media, one turn, in the order
    its creator asks for (`prompt_order`, or the marks of the container's `prompt_template`)."""
    resolved = ctx.variable_resolver.resolved
    if resolved.get(MESSAGES):
        return checked(resolved[MESSAGES])
    sounds = sounds_of(resolved)
    media = [*({"type": v.sense} for v in visuals), *({"type": "audio"} for _ in sounds)]
    if not prompt and not media:
        raise RuntimeError("ZERO FALLBACK: a request asks something in words or shows something: pass --prompt, --input-image, "
                           "--input-video, --audio or --messages.")
    prompt = text_to_say(ctx.pkg.defaults, resolved, prompt)
    return one_turn(*_order_of(ctx, vlm, media), str(prompt or ""), media, system_text(resolved))


def a_users_turn(topology: Mapping[str, Any], defaults: Mapping[str, Any], asked: Mapping[str, Any],
                 media: Sequence[Mapping[str, str]]) -> List[Dict[str, Any]]:
    """The conversation of a request that asks about several `media` ({type, path}), `asked` its variables: one turn of
    the user, in the order its creator asks for; its media alone when it says nothing of them."""
    from neurobrix.core.runtime.lm_facts import defaults_of_the_request
    flow = topology["flow"]
    ctx = SimpleNamespace(pkg=SimpleNamespace(defaults=defaults_of_the_request(defaults, topology, asked)),
                          variable_resolver=SimpleNamespace(resolved=asked))
    turns = one_turn(*_order_of(ctx, flow.get("vlm") or flow, media), str(asked.get("global.prompt") or ""), media, system_text(asked))
    turns[-1]["content"] = [part for part in turns[-1]["content"] if part.get("text") != ""]
    return turns


def _order_of(ctx, vlm: Mapping[str, Any], media: Sequence[Any]) -> Tuple[List[str], str]:
    """(the order of a turn's media and text, where the container states it)."""
    if not media:
        return ["text"], ORDER_WHERE
    template = ctx.variable_resolver.resolved.get("global.prompt_template")
    if not template:
        template = None if "prompt_order" in vlm or _only_hears(vlm) else \
            read_fact(ctx.pkg.defaults, "prompt_template", where=DEFAULTS, kind=str, nullable=True)
    if template is not None:
        named = {"modality": "image", "audio": "audio", "text": "text"}
        marks = _marks_of(template, {"text", *(TEMPLATE_MARKS[part["type"]] for part in media)})
        return [named[mark] for mark in marks], f"{DEFAULTS} prompt_template"
    where = "topology.json flow" if _only_hears(vlm) else ORDER_WHERE
    return read_fact(vlm, "prompt_order", where=where, kind=list), where


def _marks_of(template: str, needed) -> List[str]:
    """The marks of a `template` in order, each of `needed` there once."""
    marks = _MARKS.findall(template)
    for name in sorted(needed):
        if marks.count(name) != 1:
            raise RuntimeError(f"ZERO FALLBACK: the prompt template writes {{{name}}} {marks.count(name)} times, and this "
                               f"request needs it once: {template[:120]!r}")
    return marks


def time_scale(ctx, visual: Visual) -> float:
    """The positions between two cells in time of an image or a video: one, or for a model that counts seconds
    (`lm_config.position_id_per_seconds`) that many a second, a video's groups `second_per_grid` seconds apart."""
    config = read_fact(ctx.pkg.defaults, "lm_config", where=DEFAULTS, kind=dict)
    if "position_id_per_seconds" not in config:
        return 1.0
    a_second = float(read_fact(config, "position_id_per_seconds", where=LM_CONFIG, kind=int))
    if visual.sense == "image" or visual.facts["frame_layout"] is not None:
        return a_second
    return a_second * read_fact(visual.facts, "second_per_grid", where=f"{MEMBER} video", kind=float)


def places_patches_and_sounds(cache_path) -> bool:
    """Whether this container's images are patches at stated positions (contract 2.5 `type: patch_pos_grid`), whose
    vectors, and those of its sounds, are read at places of the prompt."""
    return front_end(cache_path) == "patch_pos_grid"


def _only_hears(vlm: Mapping[str, Any]) -> bool:
    """Whether the facts of the turn are those of a flow that hears and does not see (`flow`, not its `vlm`)."""
    return vlm.get("type") == "audio_llm"


class _Places(NamedTuple):
    """An unbroken run of `count` places of `sense`, the id `token` at each: a `PlacedRun` before the prompt is encoded."""
    sense: str
    token: int
    count: int
    cells: Optional[Tuple[int, int, int]] = None
    step: float = 1.0
    laid: Optional[Laid] = None


class _Written(NamedTuple):
    """What stands in the prompt for one image, video or sound, or for a video with its own sound: its text, its runs of
    places, and the tokens it opens and closes with."""
    text: str
    runs: Tuple[_Places, ...]
    bounds: Tuple[str, str]


class _Tokens:
    """The tokens a container names by id (contract 2.7.2 `lm_config`), as text."""

    def __init__(self, ctx, tokenizer):
        self.cache_path, self._tokenizer = Path(ctx.pkg.cache_path), tokenizer
        self._config = read_fact(ctx.pkg.defaults, "lm_config", where=DEFAULTS, kind=dict)

    def id(self, name: str) -> int:
        return read_fact(self._config, f"{name}_token_id", where=LM_CONFIG, kind=int)

    def text_or_none(self, name: str) -> str:
        """`text`, empty for a token the creator does not write (null)."""
        if read_fact(self._config, f"{name}_token_id", where=LM_CONFIG, kind=int, nullable=True) is None:
            return ""
        return self.text(name)

    def text(self, name: str) -> str:
        token = self.id(name)
        text = self._tokenizer.decode([token], skip_special_tokens=False)
        if [int(i) for i in self._tokenizer.encode(text, padding=False, add_special_tokens=False)] != [token]:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {LM_CONFIG} '{name}_token_id' = {token} is no token of "
                                  f"this container's tokenizer (it reads {text!r}).")
        return text

    def bounds(self, visual: Visual) -> Tuple[str, str]:
        """What opens and closes one picture: the texts of the tokenizer for a model that names no such id, else two ids
        of the container - a video written as one run has its own when its creator gives it some."""
        if visual.facts["type"] == "patch_pos_grid":
            return image_prompt_texts(read_tokenizer_config(self.cache_path / "modules" / "tokenizer"),
                                      "vlm prompt tokenizer_config.json")
        own = visual.sense == "video" and visual.facts["frame_layout"] is None and "video_start_token_id" in self._config
        return tuple(self.text(f"{'video' if own else 'image'}_{end}") for end in ("start", "end"))


def _visual_written(tokens: _Tokens, visual: Visual, index: int, step: float) -> _Written:
    """An image, or a video's groups of frames, as its creator writes it; `index`: its rank among the request's."""
    facts, kind = visual.facts, visual.facts["type"]
    name = "image" if visual.sense == "image" else facts["placeholder"]
    place = tokens.text(name)
    if kind == "longest_edge_patch_grid":                  # each row is closed by a token, the last one by another
        rows = visual.groups[0].runs
        breaks = [tokens.text("image_break")] * (len(rows) - 1) + [tokens.text("image_end")]
        return _Written("".join(place * n + end for n, end in zip(rows, breaks)),
                        tuple(_Places(visual.sense, tokens.id(name), n) for n in rows), ("", ""))
    layout = facts.get("frame_layout")
    if layout is None:
        text = _picture(tokens, visual, visual.groups[0], index)
    else:
        text = facts["frame_separator"].join(layout.format(frame=_picture(tokens, visual, g, index), **_instant(g.seconds))
                                             for g in visual.groups)
    return _Written(text + facts.get("text_after", ""),
                    tuple(run for group in visual.groups for run in _places_of(tokens, visual, group, step)), tokens.bounds(visual))


def _picture(tokens: _Tokens, visual: Visual, group, index: int) -> str:
    """An image, or a group of frames, between its tokens, with its rank and its slices where its creator writes them."""
    facts, (opening, closing) = visual.facts, tokens.bounds(visual)
    place = tokens.text("image" if visual.sense == "image" else facts["placeholder"])
    text = opening + place * group.runs[0] + closing
    if facts.get("use_image_id"):
        text = f"{tokens.text('image_id_start')}{index}{tokens.text('image_id_end')}{text}"
    if group.slices is not None:
        columns, rows = group.slices
        one = tokens.text("slice_start") + place * group.runs[1] + tokens.text("slice_end")
        text += "\n".join([one * columns] * rows)
    return text


def _places_of(tokens: _Tokens, visual: Visual, group, step: float) -> List[_Places]:
    token = tokens.id("image" if visual.sense == "image" else visual.facts["placeholder"])
    return [_Places(visual.sense, token, n, group.cells, step) for n in group.runs]


def _instant(seconds: Optional[float]) -> Dict[str, Any]:
    if seconds is None:
        return {}
    whole = int(seconds)
    return {"seconds": seconds, "whole_seconds": whole, "mm": f"{whole // 60:02d}", "ss": f"{whole % 60:02d}"}


def _sound_written(tokens: _Tokens, count: int, block: Mapping[str, Any]) -> _Written:
    """A sound of `count` vectors: one run between the tokens its creator opens and closes it with, then the text it adds."""
    opening, closing = tokens.text_or_none("audio_start"), tokens.text_or_none("audio_end")
    after = read_fact(block, "text_after", where=f"{MEMBER} audio", kind=str) if "text_after" in block else None
    suffix = after if after is not None else ""
    return _Written(opening + tokens.text("audio") * count + closing + suffix, (_Places("audio", tokens.id("audio"), count),),
                    (opening, closing))


def _heard_video_written(tokens: _Tokens, visual: Visual, index: int, step: float, sounds: Sequence[int],
                         block: Mapping[str, Any], heard: Mapping[str, Any]) -> _Written:
    """A video and its own sound, whose stretches make `sounds` vectors each, the way its creator has them `heard`."""
    if heard["method"] == BY_TIME:
        return _laid_by_time(tokens, visual, step, sounds[0], heard)
    parts, waiting = [], iter(sounds)
    for group in visual.groups:
        parts.append(_Written(_picture(tokens, visual, group, index), tuple(_places_of(tokens, visual, group, step)), ("", "")))
        if not group.between and sounds:
            parts.append(_sound_written(tokens, next(waiting), block))
    # what follows a frame is its sound, then the sheet of the frames in between: the groups are in that order already
    return _Written(heard["separator"].join(part.text for part in parts), tuple(run for part in parts for run in part.runs), ("", ""))


def _laid_by_time(tokens: _Tokens, visual: Visual, step: float, count: int, heard: Mapping[str, Any]) -> _Written:
    """One run of the vectors of a video and of its sound in the order of their instants, on one set of positions."""
    (frames, high, wide), (opening, closing) = visual.groups[0].cells, tokens.bounds(visual)
    apart = heard["position_id_per_seconds"] * read_fact(visual.facts, "second_per_grid", where=f"{MEMBER} video", kind=float)
    name, text, runs = visual.facts["placeholder"], [], []
    order = in_order_of_time(frames, apart, count)
    for stretch in order:
        if stretch.frame is None:
            sense, token, planes = "audio", "audio", np.broadcast_to(np.arange(stretch.at, stretch.at + stretch.count), (3, stretch.count))
        else:
            tall, across = (side.reshape(-1) for side in np.indices((high, wide)))
            sense, token, planes = visual.sense, name, np.stack([np.full(high * wide, int(np.float32(stretch.frame) * np.float32(step))), tall, across])
        after = int(planes.max()) + 1 if stretch is order[-1] else 0
        runs.append(_Places(sense, tokens.id(token), planes.shape[1], laid=Laid(planes.astype(np.int64), after)))
        text.append(tokens.text(token) * planes.shape[1])
    return _Written("".join((opening, tokens.text("audio_start"), *text, tokens.text("audio_end"), closing)), tuple(runs), (opening, closing))


def placed_prompt(ctx, vlm: Mapping[str, Any], messages: Sequence[Mapping[str, Any]], visuals: Sequence[Visual] = (),
                  sounds: Sequence[int] = (), voice: Optional[ReferenceTurn] = None) -> PlacedPrompt:
    """The prompt of the conversation `messages`, with a place for each vector of `visuals` and of `sounds` (their counts of
    vectors) where their turns hold them, the first of `sounds` being the sound of a `voice` heard before them; a
    conversation with none is its text alone, and asks the container for no fact of an image or of a sound."""
    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is None:
        raise RuntimeError("ZERO FALLBACK: a prompt with a chat template requires the embedded tokenizer.")
    items = _items(ctx, vlm, messages, visuals, sounds, voice) if visuals or sounds else []
    text, marks = written_conversation(ctx, vlm, messages, voice)
    text, written = _with_marks_written(text, marks, items)
    ids = [int(i) for i in tokenizer.encode(text, padding=False, add_special_tokens=False)]
    facts = facts_of(tokenizer, "vlm prompt")
    if facts.add_bos_token and ids[:1] != [bos := facts.require_one("bos_token_id")]:       # a chat template may write its own
        ids = [bos, *ids]
    return PlacedPrompt(ids, _runs(ids, written))


def _items(ctx, vlm: Mapping[str, Any], messages, visuals: Sequence[Visual], sounds: Sequence[int],
           voice: Optional[ReferenceTurn]) -> List[Tuple[str, _Written]]:
    """What stands for each image, video and sound, in the order the conversation meets them."""
    media, spoken = media_of(messages), [] if voice is None else voice.sounds
    wanted = [1] * len(spoken) + [1 if part["type"] == "audio" else len(part.get("heard", ())) for part in media]
    if sum(wanted) != len(sounds) or len(media_of(messages, *SEEN)) != len(visuals):
        raise RuntimeError(f"ZERO FALLBACK: the conversation holds {len(media_of(messages, *SEEN))} image(s) or video(s) and "
                           f"{sum(wanted)} sound(s); {len(visuals)} and {len(sounds)} were read.")
    tokens = _Tokens(ctx, ctx.modules["tokenizer"])
    facts = {} if _only_hears(vlm) or not sounds else read_member(Path(ctx.pkg.cache_path) / MEMBER)["audio"]
    counts, seen, heard = iter(sounds), enumerate(visuals), heard_video_facts(vlm)
    met = [("audio", _sound_written(tokens, next(counts), facts)) for _ in spoken]
    for part, takes in zip(media, wanted[len(spoken):]):
        own = [next(counts) for _ in range(takes)]
        if part["type"] == "audio":
            met.append(("audio", _sound_written(tokens, own[0], facts)))
            continue
        index, visual = next(seen)
        given = (tokens, visual, index, time_scale(ctx, visual))
        met.append((visual.sense, _heard_video_written(*given, own, facts, heard) if "heard" in part else _visual_written(*given)))
    # a stretch of a video past the end of its sound has no vector; anything else has some
    if any(not sum(run.count for run in item.runs) for _, item in met):
        raise RuntimeError("ZERO FALLBACK: an image, a video or a sound of this request made no vector.")
    return met


def _template_of(ctx, vlm: Mapping[str, Any]) -> Optional[str]:
    """The text of one turn: the request's own, else the container's `prompt_template` when no chat template writes its
    conversations (null then, or a model that only hears)."""
    asked = ctx.variable_resolver.resolved.get("global.prompt_template")
    if asked or _only_hears(vlm) or tokenizer_chat_template_text(ctx.modules.get("tokenizer")):
        return asked or None
    return read_fact(ctx.pkg.defaults, "prompt_template", where=DEFAULTS, kind=str, nullable=True)


def _own_mark(sense: str, index: int) -> str:
    return f"<|nbx {sense} {index}|>"


def written_conversation(ctx, vlm: Mapping[str, Any], messages: Sequence[Mapping[str, Any]],
                         voice: Optional[ReferenceTurn] = None) -> Tuple[str, List[str]]:
    """(the conversation as text, the mark that stands in it for each image, video and sound, the `voice`'s first)."""
    template, media = _template_of(ctx, vlm), media_of(messages)
    own = [_own_mark(part["type"], i) for i, part in enumerate(media)]
    if template is not None:
        if voice is not None:
            raise RuntimeError("ZERO FALLBACK: a request for speech opens with the turn its model hears the voice in, and "
                               "--set global.prompt_template leaves it no place. Remove the setting.")
        extra_ctk = (getattr(ctx.variable_resolver, "resolved", None) or {}).get("global.chat_template_kwargs")
        if extra_ctk:
            import logging
            _pp_log = logging.getLogger(__name__)
            _pp_log.info("ignoring --template-arg %s: prompt_template renders this turn instead of a chat template",
                         sorted(extra_ctk.keys()) if isinstance(extra_ctk, dict) else extra_ctk)
        return _in_one_turn(template, messages, own, ctx.pkg.defaults), own
    tokenizer = ctx.modules["tokenizer"]
    path, waiting = Path(ctx.pkg.cache_path) / MEMBER, iter(own)
    in_parts = voice is not None or any(isinstance(message["content"], list) for message in messages)
    member = read_member(path) if in_parts else {}
    separator = read_fact(member, "part_separator", where=MEMBER, kind=str) if "part_separator" in member else None
    if any("heard" in part for part in media):               # a creator that reads it a second at a time joins every part so
        separator = heard_video_facts(vlm).get("separator", separator)
    marks = own
    if media and separator is None:                          # the template writes a mark of its own for each part
        tokens = _Tokens(ctx, tokenizer)
        marks = [tokens.text(part["type"]) for part in media]
    turns = [_for_its_template(message, separator, waiting) for message in messages]
    if voice is not None:
        heard = _own_mark("voice", 0)
        separator = read_fact(member, "part_separator", where=MEMBER, kind=str)
        said = turns[1:] if turns[0]["role"] == "system" else turns
        turns = [{"role": "system", "content": separator.join(voice.parts(heard))}, *said]
        marks = [*(heard for _ in voice.sounds), *marks]
    return _through_its_chat_template(ctx, tokenizer, turns), marks


def _for_its_template(message: Mapping[str, Any], separator: Optional[str], own) -> Dict[str, Any]:
    """`message` as its creator's template reads it: its parts, or the one text a creator who joins them itself makes of
    them (`preprocessing.part_separator`), each medium being the next mark of `own`."""
    if isinstance(message["content"], str):
        return dict(message)
    if separator is None:
        return {**message, "content": [part if part["type"] == "text" else {"type": part["type"]} for part in message["content"]]}
    return {**message, "content": separator.join(part["text"] if part["type"] == "text" else next(own) for part in message["content"])}


def _through_its_chat_template(ctx, tokenizer, turns: Sequence[Mapping[str, Any]]) -> str:
    """`turns` as the creator's chat template writes them, with the arguments its container gives it (`chat_template_kwargs`)
    under the request's; the template's own refusal is said in its words."""
    resolved = ctx.variable_resolver.resolved
    facts = facts_of(tokenizer, "vlm prompt")
    if "normalizes_tool_json" in facts.config and read_fact(facts.config, "normalizes_tool_json", where=facts.where, kind=bool):
        turns = [with_its_json_rewritten(turn) for turn in turns]
    from neurobrix.core.module.tokenizer.chat_template import place_tools_for_template, tokenizer_chat_template_text
    creator_s = read_fact(facts.config, "chat_template_kwargs", where=facts.where, kind=dict, nullable=True) or {}
    kwargs = {"add_generation_prompt": True, **creator_s, **vlm_thinking_template_kwargs(ctx, tokenizer), **_asked_of_its_template(ctx, tokenizer)}
    turns = place_tools_for_template(
        list(turns), kwargs, resolved.get("global.tools"),
        tokenizer_chat_template_text(tokenizer),
        family=(getattr(ctx.pkg, "manifest", None) or {}).get("family"),
    )
    from jinja2.exceptions import TemplateError
    written = lambda turns: tokenizer.apply_chat_template(list(turns), **{**kwargs, "tokenize": False})   # noqa: E731
    try:
        try:
            return written(turns)
        except TypeError:                     # a template that joins the text of a turn to its own takes no parts there
            return written([_as_a_text(turn) for turn in turns])
    except (TemplateError, TypeError) as refusal:
        raise ConversationRefused(f"this model's chat template refuses the conversation: {refusal}") from refusal


def _asked_of_its_template(ctx, tokenizer) -> Dict[str, Any]:
    """The variables of the chat template a request sets itself (`--template-arg`, `--documents`, `--citations`): what the
    template does not read is said and left out."""
    from neurobrix.core.module.tokenizer.chat_template import apply_document_kwargs, resolve_template_kwargs, tokenizer_chat_template_text
    template, asked = tokenizer_chat_template_text(tokenizer), ctx.variable_resolver.resolved
    given, notes = resolve_template_kwargs(asked.get("global.chat_template_kwargs"), template, defaults=ctx.pkg.defaults)
    notes = [*notes, *apply_document_kwargs(given, asked.get("global.documents"), asked.get("global.controls"), template)]
    for note in notes:
        _log.info(note)
    return given


def _as_a_text(turn: Mapping[str, Any]) -> Dict[str, Any]:
    """`turn` with a content of one part that is a text given as that text."""
    content = turn["content"]
    alone = isinstance(content, list) and [part["type"] for part in content] == ["text"]
    return {**turn, "content": content[0]["text"]} if alone else dict(turn)


def _in_one_turn(template: str, messages: Sequence[Mapping[str, Any]], own: Sequence[str], defaults: Mapping[str, Any]) -> str:
    """A conversation of one turn in a `template` that writes one: a history, or a part it would move, is refused."""
    system = messages[0]["content"] if messages[0]["role"] == "system" else None
    said = messages[1:] if messages[0]["role"] == "system" else messages
    if len(said) != 1 or said[0]["role"] != "user":
        raise ConversationRefused("this container writes one question of the user (`prompt_template`) and states no chat "
                                  "template: it keeps no history.")
    content = said[0]["content"]
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    spots = [{"text": "text", "audio": "audio"}.get(part["type"], "modality") for part in parts]
    order = _marks_of(template, {"text", *spots})
    met = [spot for i, spot in enumerate(spots) if i == 0 or spots[i - 1] != spot]
    if met != [mark for mark in order if mark in spots]:
        raise ConversationRefused(f"this container's `prompt_template` writes a turn in the order {', '.join(order)}; the request "
                                  f"gives {', '.join(met)}, and a part is never moved.")
    text = "".join(part["text"] for part in parts if part["type"] == "text")
    return behind_its_system_text(filled(template, text, [p["type"] for p in parts if p["type"] != "text"], own), system, defaults)


def behind_its_system_text(turn: str, system: Optional[str], defaults: Mapping[str, Any]) -> str:
    """`turn`, written in the container's own template, behind the request's `system` text or else its container's
    `system_prompt` (contract 2.7.3), a blank line between them; an empty text writes neither. A container that states no
    such key has no place for the request's."""
    if "system_prompt" not in defaults:
        refuse_an_unplaced_system(system, "its prompt is written in the container's own template")
        return turn
    text = system or read_fact(defaults, "system_prompt", where=DEFAULTS, kind=str)
    return f"{text}\n\n{turn}" if text else turn


def filled(template: str, prompt: str, senses: Sequence[str] = (), own: Sequence[str] = ()) -> str:
    """`template` with `{text}` the prompt and `{modality}`, `{audio}` the marks of the request's images and sounds; a
    mark the request has nothing for disappears, with the line break that parts it from the text."""
    held = {name: "".join(m for s, m in zip(senses, own) if TEMPLATE_MARKS[s] == name) for name in ("modality", "audio")}
    return re.sub(_MARKS.pattern + r"(\n?)",
                  lambda m: prompt + m[2] if m[1] == "text" else held[m[1]] + m[2] if held[m[1]] else "", template)


def _with_marks_written(text: str, marks: Sequence[str], items: Sequence[Tuple[str, _Written]]):
    """(`text` with each mark replaced by what stands for its item, the items in the order of the text). Opening and
    closing tokens the template already wrote around a mark are not written twice."""
    if not items:
        return text, []
    waiting: Dict[str, List[Tuple[str, _Written]]] = {}
    for mark, item in zip(marks, items):
        waiting.setdefault(mark, []).append(item)
    out, order, at = [], [], 0
    found = list(re.finditer("|".join(re.escape(mark) for mark in waiting), text))
    for mark, held in waiting.items():
        if (count := sum(m[0] == mark for m in found)) != len(held):
            raise RuntimeError(f"ZERO FALLBACK: the chat template wrote {count} mark(s) {mark!r} for {len(held)} "
                               f"{held[0][0]}(s); its places cannot be told from the prompt's own text.")
    for m in found:
        item = waiting[m[0]].pop(0)
        opening, closing = item[1].bounds
        start, end = m.span()
        if text[at:start].endswith(opening) and text.startswith(closing, end):
            start, end = start - len(opening), end + len(closing)
        out += [text[at:start], item[1].text]
        order.append(item)
        at = end
    return "".join(out) + text[at:], order


def _runs(ids: Sequence[int], written: Sequence[Tuple[str, _Written]]) -> Tuple[PlacedRun, ...]:
    """The runs of places in the encoded prompt, checked against what was written: a tokenizer that does not give the
    places back, or a prompt that writes some of its own, is refused."""
    places = {run.token for _, item in written for run in item.runs}
    found, start = [], None
    for i, token in enumerate((*ids, None)):
        if start is not None and token != ids[start]:
            found.append((ids[start], start, i))
            start = None
        if start is None and token in places:
            start = i
    runs = [run for _, item in written for run in item.runs if run.count]
    wanted = [(run.token, run.count) for run in runs]
    found = _apart(found, wanted)
    if [(token, end - start) for token, start, end in found] != wanted:
        raise RuntimeError(f"ZERO FALLBACK: the encoded prompt holds {len(found)} run(s) of places, "
                           f"{sum(end - start for _, start, end in found)} in all, for {len(wanted)} written, "
                           f"{sum(n for _, n in wanted)} in all; its places cannot be told from the prompt's own text.")
    out, at = [], {}
    for run, (_, start, end) in zip(runs, found):
        kind = _kind(run.sense)
        out.append(PlacedRun(run.sense, start, end, at.get(kind, 0), run.cells, run.step, run.laid))
        at[kind] = at.get(kind, 0) + run.count
    return tuple(out)


def _apart(found: Sequence[Tuple[int, int, int]], wanted: Sequence[Tuple[int, int]]) -> List[Tuple[int, int, int]]:
    """The `found` runs (token, start, end), those that touch taken apart at the lengths `wanted`: a creator that writes
    nothing around a sound leaves no token between two of them."""
    out, lengths = [], iter(wanted)
    for token, start, end in found:
        while start < end:
            place, length = next(lengths, (token, end - start))
            if place != token or length > end - start:
                return list(found)
            out.append((token, start, start + length))
            start += length
    return out


def sole_input(cache_path, component: str) -> str:
    """The name of the one input of `component`'s graph; a graph with another number of them is refused."""
    where = f"components/{component}/graph.json"
    graph = read_member(Path(cache_path) / where)
    tensors = read_fact(graph, "tensors", where=where, kind=dict)
    names = [spec.get("input_name") for spec in tensors.values() if isinstance(spec, Mapping) and spec.get("is_input")]
    if len(names) != 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} takes {names}; the "
                              f"vectors handed to it are one tensor.")
    return names[0]


def sound_inputs(ctx, vlm: Mapping[str, Any], audio_path) -> Dict[str, Any]:
    """What the component that reads the sound (`flow.vlm.audio_component`) is handed, by input name, as host arrays."""
    component = read_fact(vlm, "audio_component", where=ORDER_WHERE, kind=str)
    sound = read_sound(audio_path, sound_facts(ctx.pkg.cache_path, FRAMES))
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
