"""The prompt of a model that reads the vectors of an image, of a video or of a sound at places of its own prompt, for
both branches: which token holds each vector, where the text goes, and the ids the rows of the text are read at.

The prompt is made as text, the way the creators' processors make it: the user's turn is rendered with one mark per
image, video and sound - by the creator's chat template from its parts (contract 2.6 `flow.vlm.prompt_order`), or by the
container's `prompt_template` (2.7.4) - each mark becomes what its creator writes for it (opening token, one place per
vector, closing token; a row, a slice or a group of frames at a time), and the whole is encoded once. What the sound's
component is handed and which of its vectors are kept are read here too. Host values only: no tensor of a branch.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.flow.reference_turn import ReferenceTurn
from neurobrix.core.module.audio.vlm_sound import FRAMES, read_sound, sound_facts
from neurobrix.core.module.tokenizer.chat_template import (
    refuse_an_unplaced_system, request_turns, vlm_thinking_template_kwargs,
)
from neurobrix.core.module.tokenizer.contract import facts_of, image_prompt_texts, read_tokenizer_config
from neurobrix.core.module.vision.visual import Visual
from neurobrix.core.module.vision.visual_facts import MEMBER, front_end

DEFAULTS = "runtime/defaults.json"
LM_CONFIG = f"{DEFAULTS} lm_config"
ORDER_WHERE = "topology.json flow.vlm"
SENSES = ("image", "audio")
#: the mark of the container's `prompt_template` that stands for each sense
TEMPLATE_MARKS = {"image": "modality", "video": "modality", "audio": "audio"}


class PlacedRun(NamedTuple):
    """An unbroken run of places [start, end): the vectors `at`, `at + end - start` of `sense`; `cells`, the
    (time, height, width) they are laid on when the model counts positions on three planes."""
    sense: str
    start: int
    end: int
    at: int
    cells: Optional[Tuple[int, int, int]]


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
        """The prompt in order: ("text", start, end) of its ids and (sense, start, end) of that sense's vectors."""
        out, at = [], 0
        for run in self.runs:
            out += [("text", at, run.start), (run.sense, run.at, run.at + run.end - run.start)]
            at = run.end
        return [piece for piece in (*out, ("text", at, len(self.ids))) if piece[2] > piece[1]]

    def spans(self, *senses: str) -> Tuple[Tuple[int, int], ...]:
        """The places [start, end) of `senses`."""
        return tuple((run.start, run.end) for run in self.runs if run.sense in senses)

    def segments(self, time_scale: float) -> List[Tuple[str, int, Optional[Tuple[int, int, int, float]]]]:
        """The prompt in order for positions on three planes: text (a sound counts as text) and grids of cells, whose
        steps in time are `time_scale` positions apart."""
        out, at = [], 0
        for run in self.runs:
            if run.start > at:
                out.append(("text", run.start - at, None))
            out.append(("text", run.end - run.start, None) if run.cells is None
                       else ("visual", run.end - run.start, (*run.cells, time_scale)))
            at = run.end
        return out + ([("text", len(self.ids) - at, None)] if at < len(self.ids) else [])


class VLMRequest(NamedTuple):
    """What a request asks a model that answers about images and sounds."""
    prompt: str
    visuals: Tuple[Visual, ...]
    audio_path: Optional[str]


def read_request(ctx, vlm: Mapping[str, Any]) -> VLMRequest:
    """The request, from the variables the container names (contract 2.6)."""
    resolved = ctx.variable_resolver.resolved
    prompt = resolved.get(read_fact(vlm, "prompt_variable", where=ORDER_WHERE, kind=str))
    if not prompt:
        raise RuntimeError("ZERO FALLBACK: vlm flow requires a text prompt.")
    name = read_fact(vlm, "image_variable", where=ORDER_WHERE, kind=str)
    visuals = resolved.get(name)
    visuals = () if visuals is None else (visuals,) if isinstance(visuals, Visual) else visuals
    if not isinstance(visuals, (tuple, list)) or not all(isinstance(v, Visual) for v in visuals):
        raise RuntimeError(f"ZERO FALLBACK: '{name}' carries an image or a video as the container prepares it "
                           f"(--input-image, --input-video), not {type(visuals).__name__}.")
    if len({v.sense for v in visuals}) > 1:
        raise RuntimeError("ZERO FALLBACK: one visual modality per request - provide --input-image or --input-video, "
                           "not both.")
    audio_path = resolved.get("global.audio_path")
    if resolved.get("global.mode") == "image" and (visuals or audio_path is not None):
        raise RuntimeError("ZERO FALLBACK: --mode image makes an image from the text alone; this request also carries an "
                           "image, a video or a sound.")
    return VLMRequest(str(prompt), tuple(visuals), audio_path)


def time_scale(ctx, visuals: Sequence[Visual]) -> float:
    """The positions between two cells in time of an image or a video: one, or for a model that counts seconds
    (`lm_config.position_id_per_seconds`) that many a second, a video's groups `second_per_grid` seconds apart."""
    config = read_fact(ctx.pkg.defaults, "lm_config", where=DEFAULTS, kind=dict)
    if not visuals or "position_id_per_seconds" not in config:
        return 1.0
    a_second = float(read_fact(config, "position_id_per_seconds", where=LM_CONFIG, kind=int))
    if visuals[0].sense == "image" or visuals[0].facts["frame_layout"] is not None:
        return a_second
    return a_second * read_fact(visuals[0].facts, "second_per_grid", where=f"{MEMBER} video", kind=float)


def places_patches_and_sounds(cache_path) -> bool:
    """Whether this container's images are patches at stated positions (contract 2.5 `type: patch_pos_grid`), whose
    vectors, and those of its sounds, are read at places of the prompt."""
    return front_end(cache_path) == "patch_pos_grid"


def _only_hears(vlm: Mapping[str, Any]) -> bool:
    """Whether the facts of the turn are those of a flow that hears and does not see (`flow`, not its `vlm`)."""
    return vlm.get("type") == "audio_llm"


def prompt_parts(vlm: Mapping[str, Any], prompt: str, senses: Sequence[str]) -> List[Dict[str, str]]:
    """The parts of the user's turn, in the order the creator asks for (`flow.vlm.prompt_order`): the text and one part
    per item of `senses`. A video stands where an image does."""
    where = "topology.json flow" if _only_hears(vlm) else ORDER_WHERE
    order = read_fact(vlm, "prompt_order", where=where, kind=list)
    spots = ["image" if sense == "video" else sense for sense in senses]
    if len(set(order)) != len(order) or not set(order) <= {*SENSES, "text"} or not {*spots, "text"} <= set(order):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'prompt_order' = {order}; it names the text "
                              f"and each sense the model reads once, {sorted(set(spots))} among them for this request.")
    return [part for name in order for part in
            ([{"type": "text", "text": prompt}] if name == "text" else
             [{"type": sense} for sense, spot in zip(senses, spots) if spot == name])]


class _Written(NamedTuple):
    """What stands in the prompt for one image, video or sound: its text, the id at each place, its runs of places with
    their cells, and the tokens it opens and closes with."""
    text: str
    place: int
    runs: Tuple[Tuple[int, Optional[Tuple[int, int, int]]], ...]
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


def _visual_written(tokens: _Tokens, visual: Visual, index: int) -> _Written:
    """An image, or a video's groups of frames, as its creator writes it; `index`: its rank among the request's."""
    facts, kind = visual.facts, visual.facts["type"]
    name = "image" if visual.sense == "image" else facts["placeholder"]
    place = tokens.text(name)
    if kind == "longest_edge_patch_grid":                  # each row is closed by a token, the last one by another
        rows = visual.groups[0].runs
        breaks = [tokens.text("image_break")] * (len(rows) - 1) + [tokens.text("image_end")]
        return _Written("".join(place * n + end for n, end in zip(rows, breaks)), tokens.id(name),
                        tuple((n, None) for n in rows), ("", ""))
    opening, closing = tokens.bounds(visual)

    def picture(group) -> str:
        text = opening + place * group.runs[0] + closing
        if facts.get("use_image_id"):
            text = f"{tokens.text('image_id_start')}{index}{tokens.text('image_id_end')}{text}"
        if group.slices is not None:
            columns, rows = group.slices
            one = tokens.text("slice_start") + place * group.runs[1] + tokens.text("slice_end")
            text += "\n".join([one * columns] * rows)
        return text

    layout = facts.get("frame_layout")
    if layout is None:
        text = picture(visual.groups[0])
    else:
        text = facts["frame_separator"].join(layout.format(frame=picture(g), **_instant(g.seconds)) for g in visual.groups)
    return _Written(text + facts.get("text_after", ""), tokens.id(name),
                    tuple((n, group.cells) for group in visual.groups for n in group.runs), (opening, closing))


def _instant(seconds: Optional[float]) -> Dict[str, Any]:
    if seconds is None:
        return {}
    whole = int(seconds)
    return {"seconds": seconds, "whole_seconds": whole, "mm": f"{whole // 60:02d}", "ss": f"{whole % 60:02d}"}


def _sound_written(tokens: _Tokens, count: int, block: Mapping[str, Any]) -> _Written:
    """A sound of `count` vectors: one run between the tokens its creator opens and closes it with, then the text it adds."""
    opening, closing = tokens.text_or_none("audio_start"), tokens.text_or_none("audio_end")
    after = read_fact(block, "text_after", where=f"{MEMBER} audio", kind=str) if "text_after" in block else ""
    return _Written(opening + tokens.text("audio") * count + closing + after, tokens.id("audio"), ((count, None),),
                    (opening, closing))


def placed_prompt(ctx, vlm: Mapping[str, Any], prompt: str, visuals: Sequence[Visual] = (),
                  sounds: Sequence[int] = (), voice: Optional[ReferenceTurn] = None) -> PlacedPrompt:
    """The prompt whose turn holds a place for each vector of `visuals` and of `sounds` (their counts of vectors), the
    first of `sounds` in the turn before it when that is the sound of a `voice`; a request with none is the text alone,
    and asks the container for no fact of an image or of a sound."""
    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is None:
        raise RuntimeError("ZERO FALLBACK: a prompt with a chat template requires the embedded tokenizer.")
    items: List[Tuple[str, _Written]] = []
    if visuals or sounds:
        if min((*sounds, *(v.count for v in visuals))) <= 0:
            raise RuntimeError("ZERO FALLBACK: an image, a video or a sound of this request made no vector.")
        tokens = _Tokens(ctx, tokenizer)
        facts = {} if _only_hears(vlm) or not sounds else read_member(Path(ctx.pkg.cache_path) / MEMBER)["audio"]
        heard = [("audio", _sound_written(tokens, n, facts)) for n in sounds]
        first = 0 if voice is None else 1
        items = [*heard[:first], *((v.sense, _visual_written(tokens, v, i)) for i, v in enumerate(visuals)), *heard[first:]]
    senses = [sense for sense, _ in items]
    text, marks = _rendered(ctx, vlm, prompt, senses, voice)
    text, written = _with_marks_written(text, marks, items)
    ids = [int(i) for i in tokenizer.encode(text, padding=False, add_special_tokens=False)]
    if _template_of(ctx, vlm) is not None and facts_of(tokenizer, "vlm prompt").add_bos_token:
        ids = [facts_of(tokenizer, "vlm prompt").require_one("bos_token_id"), *ids]      # a chat template writes its own
    return PlacedPrompt(ids, _runs(ids, written))


def _template_of(ctx, vlm: Mapping[str, Any]) -> Optional[str]:
    """The text the turn is written in: the request's own, else the container's `prompt_template` (null, or a model that
    only hears: its tokenizer's chat template writes the turn)."""
    asked = ctx.variable_resolver.resolved.get("global.prompt_template")
    if asked or _only_hears(vlm):
        return asked or None
    return read_fact(ctx.pkg.defaults, "prompt_template", where=DEFAULTS, kind=str, nullable=True)


def _own_mark(sense: str, index: int) -> str:
    return f"<|nbx {sense} {index}|>"


def _rendered(ctx, vlm: Mapping[str, Any], prompt: str, senses: Sequence[str],
              voice: Optional[ReferenceTurn] = None) -> Tuple[str, List[str]]:
    """(the turn as text, the mark that stands in it for each of `senses`, the first one in the `voice`'s turn)."""
    tokenizer, template = ctx.modules.get("tokenizer"), _template_of(ctx, vlm)
    own = [_own_mark(sense, i) for i, sense in enumerate(senses)]
    system = ctx.variable_resolver.resolved.get("global.system")
    if voice is not None:
        if template is not None:
            raise RuntimeError("ZERO FALLBACK: a request for speech opens with the turn its model hears the voice in, and "
                               "--set global.prompt_template leaves it no place. Remove the setting.")
        separator = read_fact(read_member(Path(ctx.pkg.cache_path) / MEMBER), "part_separator", where=MEMBER, kind=str)
        system = separator.join((voice.before, own[0], voice.after))
        of_the_voice, senses, own = own[:1], senses[1:], own[1:]
    else:
        of_the_voice = []
    if template is not None:
        return behind_its_system_text(filled(template, prompt, senses, own), system, ctx.pkg.defaults), own
    content: Any = prompt
    marks = own
    if senses:
        parts = prompt_parts(vlm, prompt, senses)
        member = read_member(Path(ctx.pkg.cache_path) / MEMBER)
        if "part_separator" in member:                 # a creator who joins the parts itself: its template takes a text
            waiting = {sense: [m for s, m in zip(senses, own) if s == sense] for sense in senses}
            content = read_fact(member, "part_separator", where=MEMBER, kind=str).join(
                part["text"] if part["type"] == "text" else waiting[part["type"]].pop(0) for part in parts)
        else:
            tokens = _Tokens(ctx, tokenizer)
            content, marks = parts, [tokens.text(sense) for sense in senses]
    from neurobrix.core.module.tokenizer.chat_template import (
        apply_document_kwargs,
        resolve_template_kwargs,
        tokenizer_chat_template_text,
    )
    tpl_kwargs = dict(vlm_thinking_template_kwargs(ctx, tokenizer))
    tpl_text = tokenizer_chat_template_text(tokenizer)
    extra_ctk = ctx.variable_resolver.get("global.chat_template_kwargs", default=None)
    notes = []
    if extra_ctk:
        res_ctk, ctk_notes = resolve_template_kwargs(extra_ctk, tpl_text, defaults=ctx.pkg.defaults)
        tpl_kwargs.update(res_ctk)
        notes.extend(ctk_notes)
    notes.extend(apply_document_kwargs(
        tpl_kwargs,
        ctx.variable_resolver.get("global.documents", default=None),
        ctx.variable_resolver.get("global.controls", default=None),
        tpl_text,
    ))
    if notes:
        import logging
        _pp_log = logging.getLogger(__name__)
        for _n in notes:
            _pp_log.info(_n)
    return tokenizer.apply_chat_template(request_turns(content, system), tokenize=False,
                                         add_generation_prompt=True, **tpl_kwargs), [*of_the_voice, *marks]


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
    for name in ("text", *(name for name, marks in held.items() if marks)):
        if template.count(f"{{{name}}}") != 1:
            raise RuntimeError(f"ZERO FALLBACK: the prompt template writes {{{name}}} {template.count(f'{{{name}}}')} "
                               f"times, and this request needs it once: {template[:120]!r}")
    return re.sub(r"\{(text|modality|audio)\}(\n?)",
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
    places = {item.place for _, item in written}
    found, start = [], None
    for i, token in enumerate((*ids, None)):
        if start is not None and token != ids[start]:
            found.append((ids[start], start, i))
            start = None
        if start is None and token in places:
            start = i
    wanted = [(item.place, n) for _, item in written for n, _ in item.runs]
    if [(token, end - start) for token, start, end in found] != wanted:
        raise RuntimeError(f"ZERO FALLBACK: the encoded prompt holds {len(found)} run(s) of places, "
                           f"{sum(end - start for _, start, end in found)} in all, for {len(wanted)} written, "
                           f"{sum(n for _, n in wanted)} in all; its places cannot be told from the prompt's own text.")
    out, at, spots = [], {}, iter(found)
    for sense, item in written:
        for n, cells in item.runs:
            _, start, end = next(spots)
            out.append(PlacedRun(sense, start, end, at.get(sense, 0), cells))
            at[sense] = at.get(sense, 0) + n
    return tuple(out)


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
