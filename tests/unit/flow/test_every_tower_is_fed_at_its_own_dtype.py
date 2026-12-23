"""What each component of a vision-language model is handed, and what its language model reads, on both branches, for the
model of every creator and for each request it takes: the text alone, an image, several, a video, a sound, both senses.

A creator runs a vision tower, its projection, an audio tower, its projection and the language model each in the dtype
it chose; the plan carries them one by one. Each cell walks the flow from the request to the language model under plans
where any two components differ at least once, and reads every input of every component: a floating one is at that
component's own dtype, another at the one its graph declares. The context is read back as text: the vectors stand where
the creator's processor writes their places, in the order the container gives (`_vlm_walk`)."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision.visual import Visual, VisualGroup, VisualPass
from tests.unit.flow._component_dtypes import SIDES, Side, plans_apart
from tests.unit.flow._vlm_walk import APROJ, AUDIO, COMPONENTS, GRAPHS, H, HEARD, KEPT, LM, PROJ, SEEN, VISION, F32, Walk
from tests.unit.vlm_container import graph_of

IMAGE, IMAGES = [("image", [4])], [("image", [4]), ("image", [2])]
#: an image, a video, an image: the vectors of what is seen are one row, in the order of the prompt
SEEN_MIXED, FILMED_MIXED = [*IMAGE, ("video", [2, 2]), ("image", [2])], [*IMAGE, ("video", [8]), ("image", [2])]
FILM, FRAMES, SLICES = [("video", [8])], [("video", [2, 2])], [("image", [(2, 2, 2)])]

#: creator, the request's images or video, a sound or none, what its language model reads (`*` a vector of the images or
#: of the video, `~` one of the sound)
REQUESTS = [
    ("glm", [], False, "<user>say<bot>"),
    ("glm", IMAGE, False, "<user><i>****</i>say<bot>"),
    ("glm", IMAGES, False, "<user><i>****</i><i>**</i>say<bot>"),
    ("glm", FRAMES, False, "<user><v><i>**</i>0<i>**</i>65</v>say<bot>"),
    ("qwen3_vl", [], False, "<user>say<bot>"),
    ("qwen3_vl", IMAGE, False, "<user><i>****</i>say<bot>"),
    ("qwen3_vl", IMAGES, False, "<user><i>****</i><i>**</i>say<bot>"),
    ("qwen3_vl", FRAMES, False, "<user><0.2 seconds><i>**</i><65.8 seconds><i>**</i>say<bot>"),
    ("qwen3_omni", [], False, "<user>say<bot>"),
    ("qwen3_omni", IMAGE, False, "<user><i>****</i>say<bot>"),
    ("qwen3_omni", IMAGES, False, "<user><i>****</i><i>**</i>say<bot>"),
    ("qwen3_omni", FILM, False, "<user><i>********</i>say<bot>"),
    ("qwen3_omni", [], True, "<user><a>~~~</a>say<bot>"),
    ("glm", SEEN_MIXED, False, "<user><i>****</i><v><i>**</i>0<i>**</i>65</v><i>**</i>say<bot>"),
    ("qwen3_vl", SEEN_MIXED, False, "<user><i>****</i><0.2 seconds><i>**</i><65.8 seconds><i>**</i><i>**</i>say<bot>"),
    ("qwen3_omni", IMAGE, True, "<user><i>****</i><a>~~~</a>say<bot>"),
    ("qwen3_omni", FILMED_MIXED, True, "<user><i>****</i><i>********</i><i>**</i><a>~~~</a>say<bot>"),
    ("gemma", SEEN_MIXED, True, "<user><i>****</i>00:00 <i>**</i> 01:05 <i>**</i><i>**</i>say<a>~~~</a><bot>"),
    ("minicpm", IMAGE, True, "<user><n>0</n><i>****</i>\n<a>~~</a>\nsay<bot>"),
    ("minicpm", SEEN_MIXED, True, "<user><i>****</i>\n<i>**</i>\n<i>**</i>\n<i>**</i>\n<a>~~</a>\nsay<bot>"),
    ("ming", FILMED_MIXED, True, "U<i>****</i>\n<v>********</v>\n<i>**</i>\nsay<a>~~~~~</a>A"),
    ("gemma", [], False, "<user>say<bot>"),
    ("gemma", IMAGE, False, "<user><i>****</i>say<bot>"),
    ("gemma", IMAGES, False, "<user><i>****</i><i>**</i>say<bot>"),
    ("gemma", FRAMES, False, "<user>00:00 <i>**</i> 01:05 <i>**</i>say<bot>"),
    ("gemma", [], True, "<user>say<a>~~~</a><bot>"),
    ("gemma", IMAGE, True, "<user><i>****</i>say<a>~~~</a><bot>"),
    ("gemma_12b", [], False, "<user>say<bot>"),
    ("gemma_12b", IMAGE, False, "<user><i>****</i>say<bot>"),
    ("gemma_12b", [], True, "<user>say<a>~~~~~~</a><bot>"),
    ("gemma_12b", IMAGES, True, "<user><i>****</i><i>**</i>say<a>~~~~~~</a><bot>"),
    ("devstral", [], False, "<user>say<bot>"),
    ("devstral", [("image", [(2, 2)])], False, "<user>say**<br>**</i><bot>"),
    ("devstral", [("image", [(2, 2)]), ("image", [(2,)])], False, "<user>say**<br>**</i>**</i><bot>"),
    ("janus", [], False, "U: say\nA:"),
    ("janus", IMAGE, False, "U: <i>****</i>\nsay\nA:"),
    ("janus", IMAGES, False, "U: <i>****</i><i>**</i>\nsay\nA:"),
    ("minicpm", [], False, "<user>say<bot>"),
    ("minicpm", IMAGE, False, "<user><n>0</n><i>****</i>\nsay<bot>"),
    ("minicpm", SLICES, False, "<user><n>0</n><i>**</i><s>**</s><s>**</s>\nsay<bot>"),
    ("minicpm", IMAGES, False, "<user><n>0</n><i>****</i>\n<n>1</n><i>**</i>\nsay<bot>"),
    ("minicpm", FRAMES, False, "<user><i>**</i>\n<i>**</i>\nsay<bot>"),
    ("minicpm", [], True, "<user><a>~~</a>\nsay<bot>"),
    ("ming", [], False, "UsayA"),
    ("ming", IMAGE, False, "U<i>****</i>\nsayA"),
    ("ming", IMAGES, False, "U<i>****</i>\n<i>**</i>\nsayA"),
    ("ming", FILM, False, "U<v>********</v>\nsayA"),
    ("ming", [], True, "Usay<a>~~~~~</a>A"),
    ("ming", IMAGE, True, "U<i>****</i>\nsay<a>~~~~~</a>A"),
]


def _called(request):
    creator, visuals, sound, _ = request
    return "-".join([creator, *(f"{sense}{len(counts)}" for sense, counts in visuals), *(["sound"] * sound)])


def _numbered(text, heard):
    """`text` with the vectors numbered: every one of the sense, in order, `heard` for the sound's."""
    seen, sounds = iter(range(100)), iter(heard)
    return "".join(f"v{next(seen)}" if c == "*" else f"a{next(sounds)}" if c == "~" else c for c in text)


def _wide_ones(plan):
    return "+".join(c for c, dtype in plan.items() if dtype == "float32")


HEARD_BY = {"gemma": [i for i, kept in enumerate(KEPT) if kept]}          # the others keep every vector
EVERY_REQUEST = pytest.mark.parametrize("request_", REQUESTS, ids=_called)


@SIDES
@pytest.mark.parametrize("plan", plans_apart(COMPONENTS), ids=_wide_ones)
@EVERY_REQUEST
def test_each_component_is_fed_at_its_own_dtype_and_the_prompt_is_read_as_its_creator_writes_it(
        request_, plan, side, tmp_path, monkeypatch):
    creator, visuals, sound, text = request_
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, visuals, sound, plan).go()
    asked = [VISION, PROJ] * bool(visuals) + [AUDIO, APROJ] * sound + [LM]
    want = walk.expected_dtypes(*(component for component in asked if component in GRAPHS[creator]))
    runs = {c: len(walk.counts[VISION]) if c in (VISION, PROJ) else 1 for c in want}
    assert walk.fed == {c: [inputs] * runs[c] for c, inputs in want.items()}
    assert walk.read() == _numbered(text, HEARD_BY.get(creator, range(100)))


PLACES_ON_A_LINE = {"gemma", "gemma_12b", "devstral", "janus", "minicpm"}
#: `<user><i>****</i>say<bot>`: an image of 2 x 2 between text; `U<i>****</i>\nsayA` is as long
AN_IMAGE = [[0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 8], [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8], [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8]]
#: two groups of 2 x 2 frames whose steps are 1 place, or 26 (13 a second, two seconds a group), apart
A_FILM = {step: [[0, 1] + [2] * 4 + [2 + step] * 4 + [3 + step + k for k in range(last)],
                 [0, 1] + [2, 2, 3, 3] * 2 + [max(3, 2 + step) + 1 + k for k in range(last)],
                 [0, 1] + [2, 3] * 4 + [max(3, 2 + step) + 1 + k for k in range(last)]]
          for step, last in ((1, 6), (26, 5))}


@SIDES
@EVERY_REQUEST
def test_the_positions_are_one_a_token_or_the_cells_of_an_image_on_three_planes(request_, side, tmp_path, monkeypatch):
    creator, visuals, sound, _ = request_
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, visuals, sound).go()
    places, count = walk.positions(), walk.host("inputs_embeds").shape[1]
    if creator in PLACES_ON_A_LINE:
        assert places == [list(range(count))]
    elif not visuals:
        assert places == [list(range(count))] * 3
    elif visuals == IMAGE:
        after = [list(range(9, count - 2))] * 3
        assert places == [plane + more for plane, more in zip(AN_IMAGE, after)]
    elif visuals == FILM:
        assert places == A_FILM[26 if creator == "qwen3_omni" else 1]


@SIDES
@pytest.mark.parametrize("creator", ["qwen3_vl", "qwen3_omni"])
@pytest.mark.parametrize("visuals", [[], IMAGE, IMAGES], ids=["text", "image", "images"])
def test_the_further_outputs_of_a_tower_are_added_at_the_places_of_its_images(creator, visuals, side, tmp_path, monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, visuals).go()
    at = {0: [], 1: [2, 3, 4, 5], 2: [2, 3, 4, 5, 8, 9]}[len(visuals)]
    assert walk.levels() == [(at, [SEEN + 100 * k + i for i in range(len(at))]) for k in (1, 2)]


@SIDES
def test_the_rows_every_layer_reads_are_those_of_the_text_and_the_pad_row_at_each_place(side, tmp_path, monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, "gemma", IMAGE, True).go()
    assert walk.layer_text() == "<user><i>____</i>say<a>___</a><bot>"
    assert walk.spans == [((2, 6),)], "the image alone is read both ways"


@SIDES
def test_the_text_stands_where_the_container_puts_it(side, tmp_path, monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, "devstral", IMAGE, vlm={"prompt_order": ["image", "text"]}).go()
    assert walk.read() == _numbered("<user>****</i>say<bot>", ())


@SIDES
@pytest.mark.parametrize("declared,shape", [([64, 8], (3, 8)), ([1, 64, 8], (1, 3, 8))])
def test_a_projection_is_handed_the_rows_at_the_rank_its_graph_declares(declared, shape, side, monkeypatch):
    held = Side(side, monkeypatch)
    from importlib import import_module
    brick = import_module("neurobrix.pytorch.core.flow.vlm_placed" if side == "pytorch" else "neurobrix.triton.flow.vlm_placed")
    vectors, places = held.tensor(np.zeros((1, 3, 8), np.float32)), np.zeros((1, 3), np.int64)
    fed = brick._at_declared_rank(graph_of({"x": ("float32", declared), "at": ("int64", [1, 64])}), {"x": vectors, "at": places}, vectors)
    assert tuple(fed["x"].shape) == shape and fed["at"] is places


# -- what a component must give back ---------------------------------------------------------------------------------

def _refused(walk, named, kind=RuntimeError):
    with pytest.raises(kind, match=named):
        walk.flow.execute()


@SIDES
@pytest.mark.parametrize("creator,visuals,sound,key", [
    ("glm", IMAGE, False, "vision_component"), ("qwen3_vl", IMAGE, False, "vision_projection_component"),
    ("qwen3_omni", [], True, "audio_component"), ("gemma", [], True, "audio_component"),
    ("minicpm", [], True, "audio_projection_component"), ("gemma", [], True, "audio_projection_component"),
    ("gemma", [], True, "audio_valid_output"), ("devstral", IMAGE, False, "prompt_order"),
    ("glm", [], False, "image_variable"), ("glm", [], False, "prompt_variable")])
def test_a_fact_the_container_does_not_give_is_refused_by_name(creator, visuals, sound, key, side, tmp_path, monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, visuals, sound, vlm={key: ...})
    _refused(walk, f"flow.vlm.* has no '{key}'|'{key}'", ContractRefusal)


@SIDES
@pytest.mark.parametrize("creator,visuals,sound,component,named", [
    ("glm", IMAGE, False, VISION, "'vision' made 3 vectors for the 4 places of what this request sees"),
    ("gemma", IMAGE, False, PROJ, "'vision_proj' made 3 vectors for the 4 places"),
    ("minicpm", FRAMES, False, PROJ, "made 2 vectors for the 4 places of what this request sees"),
    ("ming", [], True, APROJ, "'audio_proj' made 4 vectors of a sound its tower's settings count 5 for"),
    ("qwen3_omni", [], True, AUDIO, "'audio' made 2 vectors of a sound")])
def test_a_chain_that_gives_another_number_of_vectors_is_refused(creator, visuals, sound, component, named, side, tmp_path,
                                                                 monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, visuals, sound)
    make = walk._vectors
    walk._vectors = lambda name: make(name)[..., :-1, :] if name == component else make(name)
    _refused(walk, named)


@SIDES
@pytest.mark.parametrize("creator,visuals,sound,output,named", [
    ("qwen3_vl", IMAGE, False, "vision.output_2", "asks for 2 levels of the image, and 'vision' made no output 2"),
    ("gemma", [], True, "audio.output_1", "'audio' made no output 1, the mask of its vectors"),
    ("glm", IMAGE, False, "vision.output_0", "'vision' produced no output")])
def test_an_output_a_component_does_not_make_is_refused_by_name(creator, visuals, sound, output, named, side, tmp_path, monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, visuals, sound)
    run = walk.flow._execute_component
    walk.flow._execute_component = lambda *a: (run(*a), walk.resolved.pop(output, None))
    _refused(walk, named)


@SIDES
def test_a_mask_that_keeps_no_vector_of_the_sound_is_refused(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    walk = Walk(side, tmp_path, monkeypatch, "gemma", [], True)
    run = walk.flow._execute_component
    walk.flow._execute_component = lambda *a: (run(*a), walk.resolved.update({"audio.output_1": side.tensor(np.zeros((1, 5), bool))}))
    _refused(walk, "keeps no vector")


# -- the two bricks alone --------------------------------------------------------------------------------------------

def _senses(side):
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow import vlm_placed
    else:
        from neurobrix.triton.flow import vlm_placed
    return vlm_placed


@SIDES
@pytest.mark.parametrize("held", [False, True], ids=["one request", "a server"])
def test_a_component_is_loaded_once_a_sense_and_unloaded_unless_the_next_request_needs_it(held, side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    walk, bricks = Walk(side, tmp_path, monkeypatch, "minicpm", FRAMES), _senses(side)
    walk.flow.ctx.persistent_mode = held
    monkeypatch.setattr(bricks, "release_flow_memory", lambda *a: None)
    bricks.visual_vectors(walk.flow, walk.flow.ctx.pkg.topology["flow"]["vlm"], walk.visuals)
    done = [] if held else [("unload", VISION)]
    assert [c for c in walk.calls if c[0] != "load"] == [("run", VISION)] * 2 + done + [("run", PROJ)] * 2 + [
        ("unload", PROJ)] * (not held)


@SIDES
@pytest.mark.parametrize("second,read", [((4, H), 700), ((1, 4, H), 700), ((3, H), 500), ((4,), 500), (None, 500)])
def test_a_tower_that_returns_its_patches_first_is_read_where_they_are_merged(second, read, side, tmp_path, monkeypatch):
    """Without a projection, sixteen patches then their four merged vectors as output 1: the merged ones are read."""
    side = Side(side, monkeypatch)
    walk, bricks = Walk(side, tmp_path, monkeypatch, "glm", IMAGE), _senses(side)
    walk.flow._execute_component = lambda *a: walk.resolved.update({
        "vision.output_0": side.tensor(np.full((16 if read == 700 else 4, H), 500, F32)),
        "vision.output_1": None if second is None else side.tensor(np.full(second, 700, F32))})
    main = bricks.visual_vectors(walk.flow, walk.flow.ctx.pkg.topology["flow"]["vlm"], walk.visuals).main
    assert tuple(main.shape) == (1, 4, H) and float(np.asarray(main.numpy()).max()) == read


@SIDES
def test_an_input_the_preparation_makes_nothing_for_is_refused(side, tmp_path, monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, "gemma", IMAGE)
    bare = Visual("image", (VisualPass(np.zeros((1, 4, H), F32)),), (VisualGroup((4,)),), walk.visuals[0].facts)
    walk.resolved["global.image"] = bare
    _refused(walk, "asks for 'pixel_position_ids'", ContractRefusal)


def test_the_stand_ins_number_the_senses_apart():
    """The harness itself: two vectors of a request never carry one number."""
    assert SEEN + 100 * 2 <= HEARD


@SIDES
@pytest.mark.parametrize("first,second,read", [
    (4, (4, H), 500), (16, (4, H), 700), (16, (1, 4, H), 700), (16, (3, H), 500), (16, (4,), 500), (16, (1, 1, 4, H), 500), (16, None, 500)])
def test_the_merged_vectors_are_the_second_output_when_the_first_is_another_number(first, second, read, side, monkeypatch):
    side = Side(side, monkeypatch)
    run = side.tensor(np.full((1, first, H), 500, F32)), None if second is None else side.tensor(np.full(second, 700, F32))
    out = _senses(side)._merged(run, 4)
    assert tuple(out.shape) == (1, 4 if read == 700 else first, H) and float(np.asarray(out.numpy()).max()) == read


@SIDES
def test_a_tower_run_several_times_is_read_at_its_first_output(side, monkeypatch):
    """No pass says alone how many of the vectors are its own."""
    side = Side(side, monkeypatch)
    out = _senses(side)._merged((side.tensor(np.zeros((1, 2, H), F32)), side.tensor(np.ones((3, H), F32))), None)
    assert tuple(out.shape) == (1, 2, H)


@SIDES
def test_the_projection_is_handed_the_places_of_the_pass_it_projects(side, tmp_path, monkeypatch):
    side = Side(side, monkeypatch)
    walk, bricks = Walk(side, tmp_path, monkeypatch, "minicpm", FRAMES), _senses(side)
    film, handed = walk.visuals[0], []
    film = film._replace(passes=tuple(one._replace(places=np.array([[1 + k, 5 - k]])) for k, one in enumerate(film.passes)))
    run = walk.flow._execute_component

    def seen(name, *more):
        handed.append((name, np.asarray(walk.resolved[f"{name}.tgt_sizes"].numpy()).tolist()))
        run(name, *more)
    walk.flow._execute_component = seen
    bricks.visual_vectors(walk.flow, walk.flow.ctx.pkg.topology["flow"]["vlm"], [film])
    assert handed == [(name, [place]) for name in (VISION, PROJ) for place in ([1, 5], [2, 4])]
