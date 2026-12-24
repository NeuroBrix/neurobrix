"""The prompt that holds the places of images, videos and sounds (core/flow/placed_prompt.py), both branches' one brick:
what stands around each is what its creator's processor writes, the parts go in the order the container declares, and
every fact it needs is refused by name when absent. The texts expected here are written out from the creators' code
(transformers `processing_glm4v`, `processing_qwen3_vl`, `processing_gemma4`, `mistral_common`; the creators' own files
of Janus-Pro, MiniCPM-o 4.5 and Ming-Lite-Omni 1.5)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import placed_prompt as brick
from neurobrix.core.module.vision.visual import Visual, VisualGroup
from neurobrix.core.module.vision.visual_facts import visual_facts
from tests.unit.tokenizer_facts import config
from tests.unit.vlm_container import BARE, CREATORS, MARKS, NAMES, MarkTokenizer, front_end, graph_of

class Container:
    """A request's context over the container of `creator`."""

    def __init__(self, root, creator, names=None, order=None, template=..., texts=None, resolved=None, **facts):
        ids, parts, own, declared = CREATORS[creator]
        front_end(root, creator)
        tokens = root / "modules" / "tokenizer" / "tokenizer_config.json"
        tokens.parent.mkdir(parents=True, exist_ok=True)
        tokens.write_text(json.dumps(config(**{"boi_token": "<i>", "eoi_token": "</i>", **(texts or {})})))
        self.root, self.tokenizer = root, MarkTokenizer(MARKS, parts, **facts)
        self.vlm = {} if own else {"prompt_order": order or declared}
        resolved = resolved or {}
        self.ctx = SimpleNamespace(
            modules={"tokenizer": self.tokenizer}, variable_resolver=SimpleNamespace(
                resolved=resolved, get=lambda key, default=None: resolved.get(key, default)),
            pkg=SimpleNamespace(cache_path=str(root), defaults={
                "lm_config": {f"{n}_token_id": NAMES[n] for n in (ids if names is None else names)},
                "prompt_template": own if template is ... else template}))

    def seen(self, sense, *groups):
        return Visual(sense, (), groups, visual_facts(self.root, sense))

    def turn(self, *visuals, sounds=(), prompt="say"):
        self.ctx.variable_resolver.resolved.update({"global.audio_path": "a.wav"} if sounds else {})
        return brick.placed_prompt(self.ctx, self.vlm, brick.conversation_of(self.ctx, self.vlm, prompt, visuals), visuals, sounds)

    def text(self, turn):
        return self.tokenizer.decode(turn.ids, skip_special_tokens=False)


SQUARE = VisualGroup((4,), (1, 2, 2))
SLICED = VisualGroup((2, 2, 2, 2, 2), None, None, (2, 2))
FRAMES = [VisualGroup((2,), (1, 1, 2), 0.25), VisualGroup((2,), (1, 1, 2), 65.75)]
FILM = [VisualGroup((8,), (2, 2, 2))]

WRITTEN = [
    ("glm", "image", [SQUARE], "<user><i>[I][I][I][I]</i>say<bot>"),
    ("glm", "video", FRAMES, "<user><v><i>[I][I]</i>0<i>[I][I]</i>65</v>say<bot>"),
    ("qwen3_vl", "image", [SQUARE], "<user><i>[I][I][I][I]</i>say<bot>"),
    ("qwen3_vl", "video", FRAMES, "<user><0.2 seconds><i>[V][V]</i><65.8 seconds><i>[V][V]</i>say<bot>"),
    ("qwen3_omni", "image", [SQUARE], "<user><i>[I][I][I][I]</i>say<bot>"),
    ("qwen3_omni", "video", FILM, "<user><i>[V][V][V][V][V][V][V][V]</i>say<bot>"),
    ("gemma", "image", [SQUARE], "<user><i>[I][I][I][I]</i>say<bot>"),
    ("gemma", "video", FRAMES, "<user>00:00 <i>[V][V]</i> 01:05 <i>[V][V]</i>say<bot>"),
    ("devstral", "image", [VisualGroup((3, 3))], "<user>say[I][I][I]<br>[I][I][I]</i><bot>"),
    ("devstral", "image", [VisualGroup((3,))], "<user>say[I][I][I]</i><bot>"),
    ("janus", "image", [VisualGroup((4,))], "U: <i>[I][I][I][I]</i>\nsay\nA:"),
    ("minicpm", "image", [VisualGroup((2,))], "<user><n>0</n><i>[I][I]</i>\nsay<bot>"),
    ("minicpm", "image", [SLICED], "<user><n>0</n><i>[I][I]</i><s>[I][I]</s><s>[I][I]</s>\n<s>[I][I]</s><s>[I][I]</s>\nsay<bot>"),
    ("minicpm", "image", [VisualGroup((1, 1, 1, 1), None, None, (3, 1))], "<user><n>0</n><i>[I]</i><s>[I]</s><s>[I]</s><s>[I]</s>\nsay<bot>"),
    ("minicpm", "image", [VisualGroup((1, 1, 1), None, None, (1, 2))], "<user><n>0</n><i>[I]</i><s>[I]</s>\n<s>[I]</s>\nsay<bot>"),
    ("minicpm", "video", [VisualGroup((2,)), VisualGroup((2,))], "<user><i>[I][I]</i>\n<i>[I][I]</i>\nsay<bot>"),
    ("ming", "image", [SQUARE], "U<i>[I][I][I][I]</i>\nsayA"),
    ("ming", "video", FILM, "U<v>[I][I][I][I][I][I][I][I]</v>\nsayA"),
]


@pytest.mark.parametrize("creator,sense,groups,text", WRITTEN, ids=lambda v: v if isinstance(v, str) and len(v) < 12 else "")
def test_an_image_or_a_video_is_written_as_its_creator_writes_it(creator, sense, groups, text, tmp_path):
    held = Container(tmp_path, creator)
    seen = held.seen(sense, *groups)
    turn = held.turn(seen)
    assert held.text(turn) == text
    counts = [n for g in groups for n in g.runs]
    assert {run.sense for run in turn.runs} == {sense} and [run.end - run.start for run in turn.runs] == counts
    assert [run.at for run in turn.runs] == [sum(counts[:i]) for i in range(len(counts))]
    assert [run.cells for run in turn.runs] == [g.cells for g in groups for _ in g.runs]
    places = [i for run in turn.runs for i in range(run.start, run.end)]
    assert places == [i for i, token in enumerate(turn.ids) if token in (9, 10)] and len(places) == seen.count


TWICE = [
    ("glm", "<user><i>[I][I][I][I]</i><i>[I][I]</i>say<bot>"), ("qwen3_vl", "<user><i>[I][I][I][I]</i><i>[I][I]</i>say<bot>"),
    ("qwen3_omni", "<user><i>[I][I][I][I]</i><i>[I][I]</i>say<bot>"), ("gemma", "<user><i>[I][I][I][I]</i><i>[I][I]</i>say<bot>"),
    ("devstral", "<user>say[I][I][I][I]</i>[I][I]</i><bot>"), ("janus", "U: <i>[I][I][I][I]</i><i>[I][I]</i>\nsay\nA:"),
    ("minicpm", "<user><n>0</n><i>[I][I][I][I]</i>\n<n>1</n><i>[I][I]</i>\nsay<bot>"),
    ("ming", "U<i>[I][I][I][I]</i>\n<i>[I][I]</i>\nsayA")]


@pytest.mark.parametrize("creator,text", TWICE)
def test_several_images_stand_in_their_order(creator, text, tmp_path):
    held = Container(tmp_path, creator)
    turn = held.turn(held.seen("image", VisualGroup((4,))), held.seen("image", VisualGroup((2,))))
    assert held.text(turn) == text and [(run.end - run.start, run.at) for run in turn.runs] == [(4, 0), (2, 4)]


SOUNDS = [
    ("qwen3_omni", "<user><a>[A][A][A]</a>say<bot>", "<user><i>[I][I]</i><a>[A][A][A]</a>say<bot>"),
    ("gemma", "<user>say<a>[A][A][A]</a><bot>", "<user><i>[I][I]</i>say<a>[A][A][A]</a><bot>"),
    ("minicpm", "<user><a>[A][A][A]</a>\nsay<bot>", "<user><n>0</n><i>[I][I]</i>\n<a>[A][A][A]</a>\nsay<bot>"),
    ("ming", "Usay<a>[A][A][A]</a>A", "U<i>[I][I]</i>\nsay<a>[A][A][A]</a>A")]


@pytest.mark.parametrize("creator,alone,both", SOUNDS)
def test_a_sound_stands_between_its_two_tokens_where_the_order_puts_it(creator, alone, both, tmp_path):
    held = Container(tmp_path, creator)
    turn = held.turn(sounds=[3])
    assert held.text(turn) == alone and [run.sense for run in turn.runs] == ["audio"]
    turn = held.turn(held.seen("image", VisualGroup((2,))), sounds=[3])
    assert held.text(turn) == both
    assert [(run.sense, run.end - run.start, run.at) for run in turn.runs] == [("image", 2, 0), ("audio", 3, 0)]


@pytest.mark.parametrize("after,written", [("\n", "<a>[A][A]</a>\n"), ("", "<a>[A][A]</a>"), (..., "<a>[A][A]</a>")])
def test_the_text_a_creator_writes_after_a_sound_is_the_container_s(after, written, tmp_path):
    held, block = Container(tmp_path, "gemma"), {} if after is ... else {"text_after": after}
    assert brick._sound_written(brick._Tokens(held.ctx, held.tokenizer), 2, block).text == written


def test_the_text_after_a_sound_is_read_from_the_front_end(tmp_path):
    held = Container(tmp_path, "gemma")
    member = tmp_path / "modules" / "processor" / "preprocessor_config.json"
    settings = json.loads(member.read_text())
    member.write_text(json.dumps({**settings, "audio": {**settings["audio"], "text_after": "!"}}))
    assert "[A][A]</a>!" in held.text(held.turn(sounds=[2]))


@pytest.mark.parametrize("creator,text", [("glm", "<user>say<bot>"), ("minicpm", "<user>say<bot>"), ("janus", "U: say\nA:"),
                                          ("ming", "UsayA")])
def test_a_text_alone_asks_for_no_fact_of_a_sense(creator, text, tmp_path):
    held = Container(tmp_path, creator, names=())
    held.vlm = {}
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").unlink()
    turn = held.turn()
    assert held.text(turn) == text and turn.runs == () and turn.pieces() == [("text", 0, len(turn.ids))]
    assert held.tokenizer.turns == ([] if creator in ("janus", "ming") else ["say"])


@pytest.mark.parametrize("order,text", [
    (["image", "audio", "text"], "<user><i>[I][I]</i><a>[A][A][A]</a>say<bot>"),
    (["audio", "text", "image"], "<user><a>[A][A][A]</a>say<i>[I][I]</i><bot>"),
    (["text", "image", "audio"], "<user>say<i>[I][I]</i><a>[A][A][A]</a><bot>")])
def test_the_parts_are_written_in_the_declared_order(order, text, tmp_path):
    held = Container(tmp_path, "gemma", order=order)
    turn = held.turn(held.seen("image", VisualGroup((2,))), sounds=[3])
    assert held.text(turn) == text
    ((content,),) = [held.tokenizer.turns]
    assert [part["type"] for part in content] == order and {"type": "text", "text": "say"} in content


@pytest.mark.parametrize("order", [["audio", "text"], ["image", "audio"], ["image", "image", "text"],
                                   ["image", "text", "video"]], ids="-".join)
def test_an_order_that_does_not_place_the_request_is_refused(order, tmp_path):
    held = Container(tmp_path, "gemma", order=order)
    with pytest.raises(ContractRefusal, match="prompt_order"):
        held.turn(held.seen("image", SQUARE))


def test_the_places_are_read_in_pieces_in_rows_and_in_segments(tmp_path):
    held = Container(tmp_path, "qwen3_omni")
    held.ctx.pkg.defaults["lm_config"]["position_id_per_seconds"] = 13
    turn = held.turn(held.seen("video", *FILM), sounds=[3])
    assert turn.pieces() == [("text", 0, 2), ("sight", 0, 8), ("text", 10, 12), ("audio", 0, 3), ("text", 15, 20)]
    assert turn.spans("video", "image") == ((2, 10),) and turn.spans("audio") == ((12, 15),) and turn.spans("image") == ()
    assert turn.segments() == [("text", 2, None), ("visual", 8, (2, 2, 2, 26.0)), ("text", 2, None),
                                   ("text", 3, None), ("text", 5, None)]
    assert turn.segments(12, 20) == [("text", 3, None), ("text", 5, None)] and turn.segments(0, 12) == turn.segments()[:3]
    rows = turn.row_ids(0)
    assert rows[2:10] == [0] * 8 and rows[12:15] == [0] * 3 and [r for r in rows if r] == [i for i in turn.ids if i not in (8, 10)]


NEEDS = {("glm", "image"): ("image", "image_start", "image_end"), ("glm", "video"): ("image", "video", "image_start", "image_end"),
         ("devstral", "image"): ("image", "image_break", "image_end"), ("gemma", "video"): ("video",),
         ("minicpm", "image"): ("image", "image_start", "image_end", "image_id_start", "image_id_end", "slice_start", "slice_end"),
         ("gemma", "audio"): ("audio", "audio_start", "audio_end"), ("ming", "video"): ("image", "video_end")}


@pytest.mark.parametrize("creator,sense,name", [(c, s, n) for (c, s), names in NEEDS.items() for n in names])
def test_an_id_the_container_does_not_give_is_refused(creator, sense, name, tmp_path):
    held = Container(tmp_path, creator, names=[n for n in CREATORS[creator][0] if n != name])
    groups = {"devstral": [VisualGroup((2, 2))], "minicpm": [SLICED]}.get(creator, FILM if creator == "ming" else FRAMES)
    with pytest.raises(ContractRefusal, match=f"'{name}_token_id'"):
        held.turn(sounds=[2]) if sense == "audio" else held.turn(held.seen(sense, *groups))


def test_an_id_the_tokenizer_does_not_hold_is_refused(tmp_path):
    held = Container(tmp_path, "glm")
    held.ctx.pkg.defaults["lm_config"]["image_token_id"] = 1005
    held.tokenizer.texts[1005] = ""
    with pytest.raises(ContractRefusal, match="'image_token_id' = 1005 is no token"):
        held.turn(held.seen("image", SQUARE))


def test_an_id_whose_text_reads_back_as_other_ids_is_refused(tmp_path):
    held = Container(tmp_path, "glm")
    held.tokenizer.texts[NAMES["image"]] = "II"
    with pytest.raises(ContractRefusal, match="'image_token_id' = 9 is no token"):
        held.turn(held.seen("image", SQUARE))


@pytest.mark.parametrize("template,text", [
    ("<i>{modality}</i>{text}", "<i>[I][I]</i>say"), ("<i>{modality}{text}", "<i><i>[I][I]</i>say"),
    ("{modality}</i>{text}", "<i>[I][I]</i></i>say")], ids=["both", "opening", "closing"])
def test_the_tokens_around_an_image_are_the_template_s_when_it_writes_both(template, text, tmp_path):
    held = Container(tmp_path, "janus", template=template)
    assert held.text(held.turn(held.seen("image", VisualGroup((2,))))) == text


def test_a_run_at_an_end_of_the_prompt_or_beside_another_leaves_no_empty_text():
    turn = brick.PlacedPrompt([9, 9, 8, 7, 9], (brick.PlacedRun("image", 0, 2, 0, None), brick.PlacedRun("audio", 2, 3, 0, None),
                                                brick.PlacedRun("image", 4, 5, 2, None)))
    assert turn.pieces() == [("sight", 0, 2), ("audio", 0, 1), ("text", 3, 4), ("sight", 2, 3)]


@pytest.mark.parametrize("key", ["boi_token", "eoi_token"])
def test_an_image_text_the_creator_does_not_write_is_refused(key, tmp_path):
    held = Container(tmp_path, "gemma", texts={key: None})
    with pytest.raises(ContractRefusal, match=key):
        held.turn(held.seen("image", SQUARE))


@pytest.mark.parametrize("written,count", [("", 0), ("[A][A]", 2)])
def test_a_mark_the_template_does_not_write_once_is_refused(written, count, tmp_path):
    held = Container(tmp_path, "gemma")
    held.tokenizer.parts = {**BARE, "audio": written}
    with pytest.raises(RuntimeError, match=f"wrote {count} mark"):
        held.turn(sounds=[2])


@pytest.mark.parametrize("creator,prompt", [("gemma", "what is [A]?"), ("janus", "what is [I]?"), ("minicpm", "is [I] a mark?")])
def test_a_prompt_that_writes_a_place_itself_is_refused(creator, prompt, tmp_path):
    held = Container(tmp_path, creator)
    why = "wrote 2 mark" if creator == "gemma" else r"2 run\(s\) of places, 3 in all, for 1 written, 2 in all"
    with pytest.raises(RuntimeError, match=why):
        held.turn(sounds=[2], prompt=prompt) if creator == "gemma" else held.turn(held.seen("image", VisualGroup((2,))), prompt=prompt)


def test_a_prompt_may_write_the_marks_of_a_template_as_text(tmp_path):
    held = Container(tmp_path, "janus")
    assert held.text(held.turn(prompt="{text} {modality}")) == "U: {text} {modality}\nA:"
    assert "\n{text} {audio}\n" in held.text(held.turn(held.seen("image", VisualGroup((2,))), prompt="{text} {audio}"))


@pytest.mark.parametrize("template,why", [("U: {modality}A:", "writes {text} 0 times"), ("U: {text}A:", "writes {modality} 0 times"),
                                          ("{modality}{modality}{text}", "writes {modality} 2 times")])
def test_a_template_without_a_place_for_the_request_is_refused(template, why, tmp_path):
    held = Container(tmp_path, "janus", template=template)
    with pytest.raises(RuntimeError, match=why):
        held.turn(held.seen("image", VisualGroup((2,))))


def test_the_template_of_a_request_is_read_before_the_containers(tmp_path):
    held = Container(tmp_path, "janus", resolved={"global.prompt_template": "Q {text}"})
    assert held.text(held.turn()) == "Q say"


@pytest.mark.parametrize("creator", ["janus", "gemma"])
@pytest.mark.parametrize("asks,writes,first", [(True, False, 5), (True, True, 5), (False, True, 5), (False, False, None)])
def test_the_first_token_a_creator_asks_for_is_there_once_whoever_writes_it(creator, asks, writes, first, tmp_path):
    held = Container(tmp_path, creator, bos_token_id=5, add_bos_token=asks,
                     **({"template": "<user>U: {modality}{text}"} if creator == "janus" else {}))
    held.tokenizer.ids["<user>"], held.tokenizer.texts[5] = (5 if writes else 2), "<user>"
    ids = held.turn().ids
    assert ids.count(5) == (first is not None) and ids[0] == (first or 2)


def test_a_container_that_does_not_say_who_writes_its_turn_is_refused(tmp_path):
    held = Container(tmp_path, "glm")
    del held.ctx.pkg.defaults["prompt_template"]
    with pytest.raises(ContractRefusal, match="'prompt_template'"):
        held.turn()


@pytest.mark.parametrize("sense,vectors", [("image", 0), ("audio", 0)])
def test_a_sense_that_made_no_vector_is_refused(sense, vectors, tmp_path):
    held = Container(tmp_path, "gemma")
    with pytest.raises(RuntimeError, match="made no vector"):
        held.turn(sounds=[vectors]) if sense == "audio" else held.turn(held.seen("image", VisualGroup((vectors,))))


def test_one_empty_sense_among_others_is_refused(tmp_path):
    held = Container(tmp_path, "gemma")
    with pytest.raises(RuntimeError, match="made no vector"):
        held.turn(held.seen("image", SQUARE), sounds=[0])


# -- the request -----------------------------------------------------------------------------------------------------

VLM = {"prompt_variable": "global.prompt", "image_variable": "global.pixel_values", "prompt_order": ["image", "audio", "text"]}
SAID = [{"role": "user", "content": "say"}]


def _asked(tmp_path, vlm=VLM, creator="qwen3_omni", **resolved):
    held = Container(tmp_path, creator, resolved={f"global.{k}": v for k, v in resolved.items()})
    return held, brick.read_request(held.ctx, vlm)


def test_a_request_is_read_from_the_variables_the_container_names(tmp_path):
    seen = Container(tmp_path, "glm").seen("image", SQUARE)
    said, shown = {"type": "text", "text": "say"}, {"type": "image"}
    assert _asked(tmp_path, prompt="say", pixel_values=seen, audio_path="a.wav")[1] == (
        [{"role": "user", "content": [shown, {"type": "audio"}, said]}], (seen,), ("a.wav",))
    assert _asked(tmp_path, prompt="say", pixel_values=[seen, seen])[1] == (
        [{"role": "user", "content": [shown, shown, said]}], (seen, seen), ())
    assert _asked(tmp_path, {**VLM, "prompt_variable": "global.ask", "image_variable": "global.images"}, ask="say",
                  images=seen)[1].visuals == (seen,)
    assert _asked(tmp_path, prompt="say")[1] == (SAID, (), ())


@pytest.mark.parametrize("carried", ["pixel_values", "audio_path", None])
def test_an_image_is_made_from_the_text_alone(carried, tmp_path):
    given = {"prompt": "say", **({} if carried is None else
                                 {carried: "a.wav" if carried == "audio_path" else Container(tmp_path, "ming").seen("image", SQUARE)})}
    assert _asked(tmp_path, mode="text", **given)[1].messages[-1]["role"] == "user"
    if carried is None:
        assert _asked(tmp_path, mode="image", **given)[1] == (SAID, (), ())
    else:
        with pytest.raises(RuntimeError, match="--mode image makes an image from the text alone"):
            _asked(tmp_path, mode="image", **given)


@pytest.mark.parametrize("missing", ["image_variable", "prompt_variable"])
def test_a_variable_the_container_does_not_name_is_refused(missing, tmp_path):
    with pytest.raises(ContractRefusal, match=missing):
        _asked(tmp_path, {k: v for k, v in VLM.items() if k != missing}, prompt="say")


def test_a_request_this_flow_cannot_place_is_refused(tmp_path):
    held = Container(tmp_path, "glm")
    with pytest.raises(RuntimeError, match="asks something in words or shows something: pass --prompt, --input-image"):
        _asked(tmp_path, prompt="")
    with pytest.raises(RuntimeError, match="not ndarray"):
        _asked(tmp_path, prompt="say", pixel_values=np.zeros((1, 3, 4, 4)))
    with pytest.raises(RuntimeError, match="not int"):
        _asked(tmp_path, prompt="say", pixel_values=4)
    with pytest.raises(RuntimeError, match="not list"):
        _asked(tmp_path, prompt="say", pixel_values=[held.seen("image", SQUARE), np.zeros((1, 3, 4, 4))])
    two = [{"role": "user", "content": [{"type": "image", "path": "a"}, {"type": "image", "path": "b"}]}]
    with pytest.raises(RuntimeError, match=r"shows 2 image\(s\) or video\(s\) and 'global.pixel_values' carries 1"):
        _asked(tmp_path, messages=two, pixel_values=held.seen("image", SQUARE))


def _through(tmp_path, turns, template, resolved=None, voice=None, creator="qwen3_omni", sounds=(), **facts):
    """What the chat template `template` (a function of the turns and its variables) is given for `turns`, and the prompt."""
    held, given = Container(tmp_path, creator, resolved=resolved, **facts), []
    held.tokenizer.apply_chat_template = lambda turns, **said: given.append((turns, said)) or template(turns)
    prompt = brick.placed_prompt(held.ctx, held.vlm, turns, (), sounds, voice)
    return given, held.text(prompt)


def test_the_template_is_told_what_the_container_and_the_request_say(tmp_path):
    given, _ = _through(tmp_path, SAID, lambda turns: "x", {"global.tools": ["f"]}, chat_template_kwargs={"tone": "dry", "add_generation_prompt": False})
    assert given == [(SAID, {"tokenize": False, "add_generation_prompt": False, "tone": "dry", "tools": ["f"]})]


def test_a_container_that_does_not_say_its_template_s_arguments_is_refused(tmp_path, monkeypatch):
    from tests.unit import tokenizer_facts
    monkeypatch.delitem(tokenizer_facts.BASE, "chat_template_kwargs")
    with pytest.raises(ContractRefusal, match="'chat_template_kwargs'"):
        _through(tmp_path, SAID, lambda turns: "x")


def test_a_template_that_takes_no_parts_is_given_the_text_of_a_turn(tmp_path):
    parts = [{"role": "user", "content": [{"type": "text", "text": "say"}]}]
    given, text = _through(tmp_path, parts, lambda turns: "<user>" + turns[0]["content"])
    assert text == "<user>say" and [turns for turns, _ in given] == [parts, SAID]


def test_the_voice_heard_first_takes_the_place_of_the_system_text(tmp_path):
    """The system text is already in the turn of the voice (`reference_turn`): the template reads one system turn."""
    from neurobrix.core.flow.reference_turn import ReferenceTurn
    turns = [{"role": "system", "content": "be brief"}, {"role": "user", "content": [{"type": "audio", "path": "a"}, {"type": "text", "text": "say"}]}]
    write = lambda turns: "".join(f"({turn['role']}){turn['content']}" for turn in turns)   # noqa: E731
    given, text = _through(tmp_path, turns, write, voice=ReferenceTurn(("as",), "v.wav", ("be brief",)), creator="minicpm", sounds=(2, 1))
    assert [turn["role"] for turn in given[0][0]] == ["system", "user"]
    assert text == "(system)as\n<a>[A][A]</a>\nbe brief(user)<a>[A]</a>\nsay"


@pytest.mark.parametrize("creator,sense,config,scale", [
    ("qwen3_omni", "image", {"position_id_per_seconds": 13}, 13.0), ("qwen3_omni", "video", {"position_id_per_seconds": 13}, 26.0),
    ("glm", "video", {"position_id_per_seconds": 13}, 13.0), ("qwen3_vl", "video", {}, 1.0)])
def test_the_steps_in_time_are_the_creators(creator, sense, config, scale, tmp_path):
    """Qwen3-Omni counts 13 positions a second, and two seconds between two groups of a video's frames."""
    held = Container(tmp_path, creator)
    held.ctx.pkg.defaults["lm_config"] = config
    assert brick.time_scale(held.ctx, held.seen(sense, *FILM)) == scale


def test_a_video_without_the_time_between_its_groups_is_refused(tmp_path):
    held = Container(tmp_path, "qwen3_omni")
    held.ctx.pkg.defaults["lm_config"] = {"position_id_per_seconds": 13}
    front_end(tmp_path, "qwen3_omni", video={"second_per_grid": ...})
    with pytest.raises(ContractRefusal, match="second_per_grid"):
        brick.time_scale(held.ctx, held.seen("video", *FILM))


# -- the sound's component -------------------------------------------------------------------------------------------

def test_the_one_input_of_a_component_is_read_on_its_graph(tmp_path):
    graph = tmp_path / "components" / "c" / "graph.json"
    graph.parent.mkdir(parents=True)
    graph.write_text(json.dumps(graph_of({"x": ("float32", [1])})))
    assert brick.sole_input(tmp_path, "c") == "x"
    graph.write_text(json.dumps(graph_of({"x": ("float32", [1]), "y": ("float32", [1])})))
    with pytest.raises(ContractRefusal, match="components/c/graph.json"):
        brick.sole_input(tmp_path, "c")


@pytest.mark.parametrize("mask", [np.ones((1, 4), bool), np.ones((1, 5), np.int64)], ids=["length", "dtype"])
def test_a_mask_that_is_not_one_flag_per_vector_is_refused(mask):
    with pytest.raises(RuntimeError, match="over 5 vectors"):
        brick.kept_places(mask, 5, "'tower' output 1")


def test_the_flow_is_chosen_by_the_declared_front_end(tmp_path):
    with pytest.raises(ContractRefusal, match="preprocessor_config.json"):
        brick.places_patches_and_sounds(tmp_path)
    for creator, placed in (("gemma", True), ("glm", False)):
        front_end(tmp_path, creator)
        assert brick.places_patches_and_sounds(tmp_path) is placed


def test_a_prompt_without_its_tokenizer_and_an_order_that_forgets_a_sense_are_refused():
    ctx = SimpleNamespace(modules={}, variable_resolver=SimpleNamespace(resolved={"global.prompt_template": ""}))
    with pytest.raises(RuntimeError, match="requires the embedded tokenizer"):
        brick.placed_prompt(ctx, {}, SAID)
    with pytest.raises(ContractRefusal, match=r"topology.json flow.vlm 'prompt_order' = \['text'\]"):
        brick.one_turn(["text"], "topology.json flow.vlm", "a", [{"type": "image"}])
    with pytest.raises(ContractRefusal, match=r"topology.json flow 'prompt_order' = \['text'\]"):
        brick.one_turn(["text"], "topology.json flow", "a", [{"type": "audio"}])
    assert brick._template_of(ctx, {"type": "audio_llm"}) is None


@pytest.mark.parametrize("rewrites", [True, False])
def test_the_json_of_the_tools_is_written_again_for_a_creator_that_does_so(rewrites, tmp_path):
    """mistral-common reads the arguments and the results of its tools and writes them again: an empty one is an empty object."""
    call = lambda arguments: {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": arguments}}]}   # noqa: E731
    answer = lambda text: {"role": "tool", "content": text, "tool_call_id": "a"}   # noqa: E731
    turns = [*SAID, call({"b": "é"}), answer('{"a":1}'), call(""), answer(""), call('{"c":2}'), answer("22 degrees"), {"role": "assistant", "content": '{"a":1}'}]
    given, _ = _through(tmp_path, turns, lambda turns: "x", normalizes_tool_json=rewrites)
    assert given[0][0] == ([*SAID, call('{"b": "é"}'), answer('{"a": 1}'), call("{}"), answer("{}"), call('{"c": 2}'), answer("22 degrees"),
                            {"role": "assistant", "content": '{"a":1}'}] if rewrites else turns)
    said = lambda *parts: answer([{"type": "text", "text": text} for text in parts])   # noqa: E731
    shown = answer([{"type": "image"}, {"type": "text", "text": '{"a":1}'}])
    turns = [*SAID, call(""), said('{"x": ', "1}"), said("", "22", "degrees"), said(""), shown]
    given, _ = _through(tmp_path, turns, lambda turns: "x", normalizes_tool_json=rewrites)
    assert given[0][0] == ([*SAID, call("{}"), answer('{"x": 1}'), answer("22\n\ndegrees"), answer("{}"), shown] if rewrites else turns)


@pytest.mark.parametrize("counts", [(2,), (2, 1, 1), ()])
def test_a_conversation_and_the_sounds_read_for_it_are_the_same_number(counts, tmp_path):
    two = [{"role": "user", "content": [{"type": "audio", "path": "a"}, {"type": "audio", "path": "b"}]}]
    held = Container(tmp_path, "qwen3_omni")
    with pytest.raises(RuntimeError, match=r"0 image\(s\) or video\(s\) and 2 sound\(s\); 1 and"):
        brick.placed_prompt(held.ctx, held.vlm, two, [held.seen("image", SQUARE)], counts)


def test_a_conversation_and_the_images_read_for_it_are_the_same_number(tmp_path):
    held = Container(tmp_path, "qwen3_omni")
    with pytest.raises(RuntimeError, match=r"0 image\(s\) or video\(s\) and 0 sound\(s\); 1 and 0"):
        brick.placed_prompt(held.ctx, held.vlm, SAID, [held.seen("image", SQUARE)], ())
