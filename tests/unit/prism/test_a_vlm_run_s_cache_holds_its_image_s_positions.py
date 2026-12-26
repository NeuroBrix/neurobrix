"""A vision-language run's KV cache is priced for the positions its image or video takes in the language model's context,
and a run's own request past the package's max_tokens + margin is never cut to it.

What this test does if the code is wrong: a 9B VLM asked 256 tokens of a picture that takes 294 positions prefilled 424
and was planned 640 (its package's 512 + the 128 margin): the run was refused at its 217th token, 641 positions past the
plan's 640. The bound cell fails when the image's positions are left out of the run's decode bound, or are fewer than
the prompt the flow writes really adds; the price cells fail when the package's bound still cuts a request that needs
more. Both branches; the plan's own read of the picture (`FlowBindings.request_visuals`)."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from neurobrix import branch_door
from neurobrix.cli.commands import run
from neurobrix.core.flow.placed_prompt import placed_prompt
from neurobrix.core.module.vision.visual import read_visual
from neurobrix.core.state.price import kv_cache_size, kv_estimate_tokens, kv_min_tokens, kv_token_bytes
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


@pytest.mark.parametrize("kind, generation", [("vlm", {}), ("audio_llm", {}), ("dual_ar", {}), ("autoregressive_generation", TEXT)])
def test_the_bound_of_a_run_is_the_rows_its_plan_counted_and_the_tokens_drawn_after_them(kind, generation):
    """A language model that sees names no `generation.type` in its container: it writes words all the same."""
    flow = SimpleNamespace(flow={"type": kind, "generation": generation})
    bound = run.request_decode_bound(SimpleNamespace(max_tokens=ASKED), {"max_tokens": PACKAGE_MAX}, flow, "text", CONTEXT)
    assert bound == CONTEXT + ASKED
    size = kv_cache_size(KV, TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30, floor_max_tokens=bound)
    assert size["max_cache_len"] >= CONTEXT + ASKED, f"{size['max_cache_len']} positions for {CONTEXT} + {ASKED}"
    asks_none = SimpleNamespace(max_tokens=None)
    pkg_defaults = ({"max_tokens": PACKAGE_MAX, "conversation": {"max_tokens": PACKAGE_MAX}}
                    if kind == "audio_llm" else {"max_tokens": PACKAGE_MAX})
    assert run.request_decode_bound(asks_none, pkg_defaults, flow, "text", CONTEXT) == CONTEXT + PACKAGE_MAX
    assert run.request_decode_bound(asks_none, {}, flow, "text", CONTEXT) is None, "nothing bounds what it draws"
    assert run.request_decode_bound(SimpleNamespace(max_tokens=ASKED), {}, flow, "text", None) == ASKED, "its turns come later"


@pytest.mark.parametrize("flow", [None, SimpleNamespace(flow={"type": "encoder_decoder"}), SimpleNamespace(flow={"type": "diffusion"})])
def test_a_flow_that_caches_no_prompt_of_its_own_is_left_to_the_package(flow):
    assert run.request_decode_bound(SimpleNamespace(max_tokens=ASKED), {"max_tokens": 9}, flow, None, CONTEXT) is None


def test_an_open_answer_is_accepted_with_room_for_its_whole_prompt_and_a_token():
    """Without a bound on the answer, a card with room for 64 positions was accepted for a prompt of 424."""
    open_ = (KV, TOKEN, 0, MARGIN, False)
    with pytest.raises(RuntimeError, match=f"KV cache budget too small: {CONTEXT + 1} positions"):
        kv_cache_size(*open_, CONTEXT * TOKEN, prompt_rows=CONTEXT)
    assert kv_cache_size(*open_, (CONTEXT + 1) * TOKEN, prompt_rows=CONTEXT)["max_cache_len"] == CONTEXT + 1
    assert kv_min_tokens(0, MARGIN, False, 5) == 64 and kv_min_tokens(0, MARGIN, False) == 64
    assert kv_estimate_tokens(KV, 0, MARGIN, prompt_rows=CONTEXT) == CONTEXT + 1


@BRANCHES
@pytest.mark.parametrize("served", [None, "_serve_mode", "_serve_requested"])
def test_the_solver_floors_an_open_answer_at_the_rows_its_plan_counted(branch, served, monkeypatch):
    if branch == "pytorch":
        pytest.importorskip("torch")
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver
    s = solver.__new__(solver)
    s._input_config = SimpleNamespace(seq_len=CONTEXT, max_tokens=None, max_context=None)
    s._serve_mode = False
    if served:
        setattr(s, served, True)
    monkeypatch.setattr(s, "_read_defaults", lambda c: {}, raising=False)
    monkeypatch.setattr(s, "_kv_declared", lambda c: ("lm", KV), raising=False)
    monkeypatch.setattr(s, "_kv_dtype", lambda d: "float16", raising=False)
    monkeypatch.setattr(s, "_kv_token_bytes", lambda c, d: TOKEN, raising=False)
    container = SimpleNamespace(topology={}, cache_path=None)
    floor = 64 if served else CONTEXT + 1
    assert s._kv_min_tokens(container) == floor
    assert s._estimate_kv_cache_bytes(container) == floor * TOKEN
    if served != "_serve_mode":
        with pytest.raises(RuntimeError, match=f"budget too small: {floor} positions"):
            s._compute_kv_cache_plan(container, (floor - 1) * TOKEN)


@BRANCHES
def test_the_picture_is_read_once_and_its_pixels_are_not_kept(branch, tmp_path, monkeypatch):
    from neurobrix.core.module.vision import visual
    reads, own = [], visual.read_visual
    monkeypatch.setattr(visual, "read_visual", lambda *a: reads.append(a) or own(*a))
    front_end(tmp_path, "gemma")
    flow = _plan(branch, tmp_path, image_path=str(_picture(tmp_path, 480, 640)))
    first, = flow.request_visuals()
    assert flow.request_visuals()[0] is first and len(reads) == 1
    assert all(one.pixels.base is not None and one.pixels.strides == (0,) * one.pixels.ndim for one in first.passes)


@BRANCHES
def test_a_video_is_read_at_the_rate_the_request_asks(branch, tmp_path, monkeypatch):
    from neurobrix.core.module.vision import visual
    asked = []

    def read(cache_path, sense, path, detail=None, beside_a_video=False):
        asked.append((sense, path, detail))
        return visual.Visual(sense, (), (), {})
    monkeypatch.setattr(visual, "read_visual", read)
    _plan(branch, tmp_path, video_path="clip.mp4", detail={"fps": 3.0}).request_visuals()
    _plan(branch, tmp_path, image_path="cat.png", detail={"image_tokens": 70}).request_visuals()
    assert asked == [("video", "clip.mp4", {"fps": 3.0}), ("image", "cat.png", {"image_tokens": 70})]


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
    monkeypatch.setattr(visual, "read_visual", lambda _cache, sense, path, detail=None, beside_a_video=False: asked.append((sense, path, detail))
                        or visual.Visual(sense, (), (visual.VisualGroup((40,)),), {"type": "patch_pos_grid"}))
    monkeypatch.setattr(prompt_length, "run_prompt_tokens", lambda *_a, **_k: 7)
    monkeypatch.setattr(branch_door.module("prism", "flow_bindings"), "prompt_rows",
                        lambda _topology, _cache, _graph, asked, seen, _heard, _turns: len(asked["global.prompt"]) + sum(one.count for one in seen))
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"max_tokens": PACKAGE_MAX}))
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"lm": {}}, "flow": {"type": "vlm", "order": ["lm"], "generation": TEXT, "vlm": {
        "lm_component": "lm", "head_component": None, "image_variable": "global.image", "vision_component": "vision"}}}))
    manifest = {"family": "vlm", "model_name": "m", "modules": {"tokenizer": {}}}
    args = {"prompt": "say", "max_tokens": ASKED}
    assert run.request_input_config(SimpleNamespace(**args), manifest, "vlm", tmp_path).seq_len == 7
    film = run.request_input_config(SimpleNamespace(**args, input_video="clip.mp4", fps=3.0), manifest, "vlm", tmp_path)
    assert film.seq_len == len("say") + 40 and film.inputs == {"video"} and film.max_tokens > ASKED + 40
    assert asked == [("video", "clip.mp4", {"fps": 3.0})]


def test_a_run_that_listens_is_planned_at_the_rows_of_its_sound(tmp_path, monkeypatch):
    monkeypatch.setattr(branch_door.module("prism", "flow_bindings"), "prompt_rows", lambda _topology, _cache, _graph, asked, _seen, heard, _turns:
                        (len(asked.get("global.prompt", "")) + 30) if heard == ["a.wav"] else None)
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"lm": {}}, "flow": {"type": "audio_llm", "generation": {
        "lm_component": "lm", "head_component": None}}}))
    manifest = {"family": "audio_llm", "model_name": "m", "modules": {"tokenizer": {}}}
    heard = run.request_input_config(SimpleNamespace(prompt="say", audio="a.wav", max_tokens=ASKED), manifest, "audio_llm", tmp_path)
    assert (heard.seq_len, heard.max_tokens) == (33, 33 + ASKED)


def test_a_run_reads_its_video_at_its_rate(monkeypatch, tmp_path):
    from neurobrix.core.module.vision import input_processor
    monkeypatch.setattr(input_processor, "prepare_video_inputs", lambda topology, name, path, cache, detail=None: {
        "global.image": (topology, name, path, cache, detail)})
    pkg, inputs = SimpleNamespace(topology={"flow": {}}, manifest={"model_name": "m"}), {}
    run._attach_input_video(SimpleNamespace(input_video=None, input_image="cat.png"), pkg, inputs, tmp_path)
    assert inputs == {}
    run._attach_input_video(SimpleNamespace(input_video="clip.mp4", fps=3.0, max_sampled_frames=8), pkg, inputs, tmp_path)
    assert inputs == {"global.image": ({"flow": {}}, "m", "clip.mp4", tmp_path, {"fps": 3.0, "max_sampled_frames": 8})}
