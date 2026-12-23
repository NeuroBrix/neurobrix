"""A vision-language run's KV cache is priced for the positions its image or video takes in the language model's context,
and a run's own request past the package's max_tokens + margin is never cut to it.

What this test does if the code is wrong: a 9B VLM asked 256 tokens of a picture that takes 294 positions prefilled 424
and was planned 640 (its package's 512 + the 128 margin): the run was refused at its 217th token, 641 positions past the
plan's 640. The bound cell fails when the image's positions are left out of the run's decode bound, or are fewer than
the prompt the flow writes really adds; the price cells fail when the package's bound still cuts a request that needs
more. Both branches; the plan's own read of the picture (`FlowBindings.request_visual`)."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from neurobrix.cli.commands import run
from neurobrix.core.flow.placed_prompt import placed_prompt
from neurobrix.core.module.vision.visual import read_visual
from neurobrix.core.state.price import kv_cache_size, kv_token_bytes
from tests.unit.tokenizer_facts import config
from tests.unit.vlm_container import CREATORS, MARKS, NAMES, MarkTokenizer, front_end

KV = {"kind": "kv", "layers": 40, "kv_heads": 2, "k_dim": 128, "v_dim": 128, "window": 65536}
TOKEN = kv_token_bytes(KV, "bfloat16", 1, lambda _d: 2)
PACKAGE_MAX, MARGIN = 512, 128                       # runtime/defaults.json max_tokens; no prompt_margin declared
CONTEXT, ASKED = 424, 256                            # the language model's prefill; --max-tokens
TEXT = {"type": "autoregressive_text"}
BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


def _picture(root, height, width):
    path = root / "picture.png"
    Image.fromarray(np.full((height, width, 3), 90, np.uint8)).save(path)
    return path


def _plan(branch, root, vlm=True, **asked):
    if branch == "pytorch":
        pytest.importorskip("torch")
    bindings = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings
    flow = {"type": "vlm", "generation": TEXT, "vlm": {"image_variable": "global.image", "vision_component": "vision"}} if vlm else {}
    return bindings({"flow": flow}, root, "m", **asked)


def _written(root, creator, visuals, text):
    """The ids of the prompt the flow writes for `text` with `visuals`."""
    names, parts, template, order = CREATORS[creator]
    member = root / "modules" / "tokenizer" / "tokenizer_config.json"
    member.parent.mkdir(parents=True, exist_ok=True)
    member.write_text(json.dumps(config(boi_token="<i>", eoi_token="</i>")))
    resolved = {}
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=root, topology={}, defaults={
            "prompt_template": template, "lm_config": {f"{n}_token_id": NAMES[n] for n in names}}),
        modules={"tokenizer": MarkTokenizer(MARKS, parts)}, variable_resolver=SimpleNamespace(resolved=resolved, get=lambda name, default=None: resolved.get(name, default)))
    return placed_prompt(ctx, {"prompt_order": order}, text, visuals).ids


@BRANCHES
@pytest.mark.parametrize("size", [(480, 640), (97, 61), (1000, 2000)])
@pytest.mark.parametrize("creator", sorted(CREATORS))
def test_the_plan_counts_at_least_what_the_picture_adds_to_the_prompt(branch, creator, size, tmp_path):
    front_end(tmp_path, creator)
    picture = _picture(tmp_path, *size)
    counted = run.request_visual_positions(_plan(branch, tmp_path, image_path=str(picture)))
    seen = read_visual(tmp_path, "image", str(picture))
    added = len(_written(tmp_path, creator, [seen], "say")) - len(_written(tmp_path, creator, [], "say"))
    added -= creator == "janus"            # its template's line break leaves with the picture's mark: the margin's, as all of it
    assert seen.count <= added <= counted <= added + 8 * sum(len(g.runs) for g in seen.groups) + 16


@BRANCHES
def test_the_cli_counts_the_picture_s_positions_into_the_run_s_bound(branch, tmp_path):
    front_end(tmp_path, "glm")
    picture = _picture(tmp_path, 392, 588)                                # 14 x 21 merged patches
    flow = _plan(branch, tmp_path, image_path=str(picture))
    assert run.request_visual_positions(flow) == 294 + 2, "its places and the two tokens around them"
    prompt = "Describe this picture in detail: " + "é" * 50
    args = SimpleNamespace(max_tokens=ASKED, prompt=prompt, system="sys", input_image=str(picture))
    bound = run.request_decode_bound(args, {}, flow)
    assert bound == ASKED + 296 + len(prompt.encode("utf-8")) + 3
    size = kv_cache_size(KV, TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30, floor_max_tokens=bound)
    assert size["max_cache_len"] >= CONTEXT + ASKED, f"{size['max_cache_len']} positions for {CONTEXT} + {ASKED}"


@BRANCHES
def test_the_picture_is_read_once_and_its_pixels_are_not_kept(branch, tmp_path, monkeypatch):
    from neurobrix.core.module.vision import visual
    reads, own = [], visual.read_visual
    monkeypatch.setattr(visual, "read_visual", lambda *a: reads.append(a) or own(*a))
    front_end(tmp_path, "gemma")
    flow = _plan(branch, tmp_path, image_path=str(_picture(tmp_path, 480, 640)))
    first = flow.request_visual()
    assert flow.request_visual() is first and len(reads) == 1
    assert all(one.pixels.base is not None and one.pixels.strides == (0,) * one.pixels.ndim for one in first.passes)


@BRANCHES
def test_a_video_is_read_at_the_rate_the_request_asks(branch, tmp_path, monkeypatch):
    from neurobrix.core.module.vision import visual
    asked = []

    def read(cache_path, sense, path, fps=None):
        asked.append((sense, path, fps))
        return visual.Visual(sense, (), (), {})
    monkeypatch.setattr(visual, "read_visual", read)
    _plan(branch, tmp_path, video_path="clip.mp4", fps=3.0).request_visual()
    _plan(branch, tmp_path, image_path="cat.png", fps=3.0).request_visual()
    assert asked == [("video", "clip.mp4", 3.0), ("image", "cat.png", None)]


@BRANCHES
def test_a_request_with_no_picture_and_a_model_that_answers_about_none_take_no_position(branch, tmp_path):
    assert run.request_visual_positions(_plan(branch, tmp_path)) == 0
    assert run.request_visual_positions(_plan(branch, tmp_path, vlm=False, image_path="cat.png")) == 0
    assert run.request_visual_positions(None) == 0


@pytest.mark.parametrize("sense", ["input_image", "input_video"])
def test_a_picture_the_plan_cannot_read_leaves_the_run_to_the_package(sense):
    args = SimpleNamespace(max_tokens=ASKED, prompt="x", **{sense: "seen"})
    assert run.request_decode_bound(args, {}, None) is None


def test_a_request_past_the_package_bound_is_not_cut_to_it():
    need = CONTEXT + ASKED                                                # 680 > 512 + 128
    size = kv_cache_size(KV, TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30, floor_max_tokens=need - MARGIN)
    assert size["max_cache_len"] == need
    small = kv_cache_size(KV, TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30, floor_max_tokens=32)
    assert small["max_cache_len"] == PACKAGE_MAX + MARGIN, "a smaller request keeps the package's bound"
    windowed = kv_cache_size(dict(KV, window=600), TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30,
                             floor_max_tokens=need - MARGIN)
    assert windowed["max_cache_len"] == 600, "never beyond the window"


def test_a_run_about_a_video_is_planned_at_its_rate_and_never_by_its_text_alone(tmp_path, monkeypatch):
    from neurobrix.core.module.vision import visual
    from neurobrix.core.runtime import prompt_length
    asked = []
    monkeypatch.setattr(visual, "read_visual", lambda _cache, sense, path, fps=None: asked.append((sense, path, fps))
                        or visual.Visual(sense, (), (visual.VisualGroup((40,)),), {"type": "patch_pos_grid"}))
    monkeypatch.setattr(prompt_length, "run_prompt_tokens", lambda *_a, **_k: 7)
    monkeypatch.setattr("neurobrix.core.runtime.prompt_rows.prompt_rows",
                        lambda _topology, _cache, _graph, asked, seen, _heard: len(asked["global.prompt"]) + seen.count)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"max_tokens": PACKAGE_MAX}))
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"lm": {}}, "flow": {"type": "vlm", "order": ["lm"], "generation": TEXT, "vlm": {
        "lm_component": "lm", "head_component": None, "image_variable": "global.image", "vision_component": "vision"}}}))
    manifest = {"family": "vlm", "model_name": "m", "modules": {"tokenizer": {}}}
    args = {"prompt": "say", "max_tokens": ASKED}
    assert run.request_input_config(SimpleNamespace(**args), manifest, "vlm", tmp_path).seq_len == 7
    film = run.request_input_config(SimpleNamespace(**args, input_video="clip.mp4", fps=3.0), manifest, "vlm", tmp_path)
    assert film.seq_len == len("say") + 40 and film.inputs == {"video"} and film.max_tokens > ASKED + 40
    assert asked == [("video", "clip.mp4", 3.0)]


def test_a_run_reads_its_video_at_its_rate_and_takes_no_image_beside_it(monkeypatch, tmp_path):
    from neurobrix.core.module.vision import input_processor
    monkeypatch.setattr(input_processor, "prepare_video_inputs", lambda topology, name, path, cache, fps=None: {
        "global.image": (topology, name, path, cache, fps)})
    pkg, inputs = SimpleNamespace(topology={"flow": {}}, manifest={"model_name": "m"}), {}
    run._attach_input_video(SimpleNamespace(input_video=None, input_image="cat.png"), pkg, inputs, tmp_path)
    assert inputs == {}
    run._attach_input_video(SimpleNamespace(input_video="clip.mp4", fps=3.0), pkg, inputs, tmp_path)
    assert inputs == {"global.image": ({"flow": {}}, "m", "clip.mp4", tmp_path, 3.0)}
    with pytest.raises(RuntimeError, match="--input-image or --input-video, not both"):
        run._attach_input_video(SimpleNamespace(input_video="clip.mp4", input_image="cat.png"), pkg, {}, tmp_path)
