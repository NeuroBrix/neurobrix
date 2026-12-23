"""A video whose first image another model draws (contract 2.2 `flow.picture_first`, amendment 52), and the sizes its
creator gives each aspect ratio (hpcaitech/Open-Sora@7ad6a96a: `opensora/utils/inference.py:41-55`,
`opensora/datasets/aspect.py`, `opensora/utils/sampling.py:295-332`, `scripts/diffusion/inference.py:141-214`).

What would turn a cell red: a picture of another size than its row's, a value of the picture's model kept where the
video's container says another, a seed the two do not share, an image given beside a picture to draw, a size the creator
does not have made without a word, the two models on the card together, the video's model left unloaded after a drawing
that failed, an option read by a model whose container has no such block."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime import picture_first as P
from neurobrix.core.runtime.request_options import Model, settle
from neurobrix.serving import first_picture

#: ratio: the creator's video sizes at 256px and 768px, and the picture's (its functions, run)
TABLE = {"2.39:1": ([160, 384], [496, 1184], [496, 1184]), "2:1": ([176, 352], [544, 1072], [544, 1088]),
         "16:9": ([192, 336], [576, 1024], [576, 1024]), "1.85:1": ([192, 336], [560, 1040], [560, 1056]),
         "9:16": ([336, 192], [1024, 576], [1024, 576]), "5:8": ([336, 192], [992, 592], [992, 592]),
         "3:2": ([208, 304], [624, 928], [624, 944]), "4:3": ([224, 288], [656, 880], [672, 880]),
         "1:1": ([256, 256], [768, 768], [768, 768]), "1:2.39": ([384, 160], [1184, 496], [1184, 496]),
         "1:2": ([352, 176], [1072, 544], [1088, 544]), "1:1.85": ([336, 192], [1040, 560], [1056, 560]),
         "8:5": ([192, 336], [592, 992], [592, 992]), "2:3": ([304, 208], [928, 624], [944, 624]),
         "3:4": ([288, 224], [880, 656], [880, 672])}
BLOCK = {"container": "some-painter", "place": 0, "same_as_the_video": ["num_inference_steps", "seed"], "prompt_template": None,
         "guidance_scale": 4.0, "time_shift_type": "linear", "base_shift": 1.0, "max_shift": 3.0, "rounding": "half_up",
         "sizes": {ratio: {"videos": [small, large], "picture": picture} for ratio, (small, large, picture) in TABLE.items()}}
DEFAULTS = {"height": 192, "width": 336, "num_inference_steps": 50, "seed": 42, "guidance_scale": 7.5}


def _topology(**changed):
    return {"flow": {"type": "iterative_process", "picture_first": {**BLOCK, **changed}}}


def _asked(topology=None, defaults=DEFAULTS, **request):
    return P.asked(SimpleNamespace(**request), topology or _topology(), defaults)


@pytest.mark.parametrize("ratio", TABLE)
@pytest.mark.parametrize("large", [False, True])
def test_a_ratio_gives_the_creator_s_sizes(ratio, large):
    own = {**DEFAULTS, "height": 576, "width": 1024} if large else DEFAULTS
    first = _asked(defaults=own, picture_first=True, aspect_ratio=ratio)
    assert first.video == tuple(TABLE[ratio][large]) and first.picture == tuple(TABLE[ratio][2])


def test_a_size_finds_its_row_and_a_shared_one_the_first():
    assert _asked(picture_first=True).picture == (576, 1024)                       # 192x336 is 16:9's, 1.85:1's and 8:5's
    assert _asked(picture_first=True, aspect_ratio="8:5", height=192, width=336).picture == (592, 992)
    assert _asked(picture_first=True, height=1072, width=544).picture == (1088, 544)
    assert _asked(picture_first=True, height=192).video == (192, 336)              # the side left out is the container's


def test_a_ratio_alone_sizes_the_video_and_draws_nothing():
    first = _asked(aspect_ratio="9:16")
    assert first.video == (336, 192) and first.picture is None
    assert _asked(height=480, width=832) is None and _asked(picture_first=None, aspect_ratio=None) is None


@pytest.mark.parametrize("request_, said", [
    ({"picture_first": True, "input_image": "a.png"}, "--input-image"), ({"picture_first": True, "last_image": "a.png"}, "--last-image"),
    ({"picture_first": True, "video": "a.mp4"}, "--video"), ({"aspect_ratio": "21:9"}, "2.39:1, 2:1, 16:9"),
    ({"picture_first": True, "height": 480, "width": 832}, "16:9 192x336, 576x1024"),
    ({"aspect_ratio": "1:1", "height": 256}, "--height 256 --width 336 is not"),
    ({"aspect_ratio": "1:1", "width": 256}, "--height 192 --width 256 is not"),
    ({"picture_first": True, "height": 1, "width": 2}, r"^--height 1 --width 2 is not a size of this model\. Its sizes, height x width: 2\.39:1 160x384"),
    ({"aspect_ratio": "1:1", "height": 192, "width": 336}, r"at --aspect-ratio 1:1\. .*1:1 256x256, 768x768\.$")])
def test_what_cannot_go_together_is_refused_naming_it(request_, said):
    with pytest.raises(P.SizeRefused, match=said):
        _asked(**request_)


@pytest.mark.parametrize("key", BLOCK)
def test_every_word_of_the_block_is_required(key):
    with pytest.raises(ContractRefusal, match=key):
        P.facts_of({"flow": {"picture_first": {name: value for name, value in BLOCK.items() if name != key}}})


@pytest.mark.parametrize("changed, said", [
    ({"place": -1}, "'place' = -1"), ({"same_as_the_video": ["fps"]}, "'fps'"), ({"sizes": {}}, "'sizes' is empty"),
    ({"sizes": {"1:1": {"videos": [[256]], "picture": [768, 768]}}}, r"holds \[256\]"),
    ({"sizes": {"1:1": {"videos": [256], "picture": [768, 768]}}}, "holds 256,"),
    ({"sizes": {"1:1": {"videos": [[256, True]], "picture": [768, 768]}}}, r"holds \[256, True\]"),
    ({"sizes": {"1:1": {"videos": [[256, 256]], "picture": [768, 0]}}}, r"holds \[768, 0\]")])
def test_a_block_the_contract_does_not_know_is_refused(changed, said):
    with pytest.raises(ContractRefusal, match=said):
        P.facts_of(_topology(**changed))


def test_a_container_whose_own_size_is_in_no_row_is_refused():
    with pytest.raises(ContractRefusal, match="100x120"):
        _asked(defaults={**DEFAULTS, "height": 100, "width": 120}, aspect_ratio="1:1")


def test_the_painter_is_asked_the_video_s_prompt_steps_and_seed():
    request = SimpleNamespace(prompt="a wave", steps=None, seed=None, picture_first=True)
    first = P.asked(request, _topology(), DEFAULTS)
    assert P.seed_for_both(request, first.facts, DEFAULTS) == 42
    assert P.drawing_request(first, request, DEFAULTS, 42) == {
        "prompt": "a wave", "steps": 50, "seed": 42, "cfg": 4.0, "height": 576, "width": 1024}
    request.steps, request.seed = 8, 7
    assert P.seed_for_both(request, first.facts, DEFAULTS) == 7
    assert {**P.drawing_request(first, request, DEFAULTS, 7), "prompt": None} == {
        "prompt": None, "steps": 8, "seed": 7, "cfg": 4.0, "height": 576, "width": 1024}


def test_a_container_without_the_block_draws_nothing_and_says_so():
    assert P.facts_of({"flow": {"type": "iterative_process"}}) is None
    with pytest.raises(ContractRefusal, match="has no 'topology.json flow.picture_first'"):
        _asked({"flow": {"type": "iterative_process"}}, aspect_ratio="1:1")


def test_a_ratio_alone_goes_with_an_image():
    assert _asked(aspect_ratio="1:1", input_image="a.png", video=None).video == (256, 256)


def test_a_seed_left_to_chance_is_drawn_once_for_both_and_only_when_shared():
    request, chance = SimpleNamespace(seed=None), {**DEFAULTS, "seed": None}
    assert isinstance(P.seed_for_both(request, P.facts_of(_topology()), chance), int)
    alone = P.facts_of(_topology(same_as_the_video=[]))
    assert P.seed_for_both(request, alone, chance) is None
    first = P.asked(SimpleNamespace(picture_first=True), _topology(same_as_the_video=[]), DEFAULTS)
    assert set(P.drawing_request(first, SimpleNamespace(prompt="a", steps=9), DEFAULTS, 5)) == {"prompt", "cfg", "height", "width"}
    without = {name: value for name, value in DEFAULTS.items() if name != "num_inference_steps"}
    assert "steps" not in P.drawing_request(first, SimpleNamespace(prompt="a"), without, 5)
    shared = P.asked(SimpleNamespace(picture_first=True), _topology(), DEFAULTS)
    assert "seed" not in P.drawing_request(shared, SimpleNamespace(prompt="a"), DEFAULTS, None)


@dataclasses.dataclass(frozen=True)
class _Package:
    defaults: dict
    modules: dict


SCHEDULER = {"family": "flow_euler", "time_shift_type": "exponential", "base_shift": 0.5, "max_shift": 1.15,
             "base_image_seq_len": 256, "max_image_seq_len": 4096, "dynamic_shift_length": {"family": "total"}}


def _package():
    return _Package({"prompt_template": "{prompt}, a painting", "guidance_scale": 3.5,
                     "output_processing": {"rounding": "nearest_even", "normalize": True}},
                    {"scheduler": {"type": "scheduler", "config": SCHEDULER}, "tokenizer": {"type": "tokenizer"}})


def test_the_painter_s_package_carries_the_video_s_words_and_keeps_its_own():
    own = _package()
    told = P.told_for_the_video(own, P.facts_of(_topology()))
    assert told.defaults == {"prompt_template": None, "guidance_scale": 3.5, "output_processing": {"rounding": "half_up", "normalize": True}}
    assert told.modules["scheduler"]["config"] == {**SCHEDULER, "time_shift_type": "linear", "base_shift": 1.0, "max_shift": 3.0}
    assert told.modules["scheduler"]["type"] == "scheduler" and told.modules["tokenizer"] == own.modules["tokenizer"]
    assert own == _package()                                                      # the package read is not written in


@pytest.mark.parametrize("ratio", TABLE)
def test_the_painter_s_schedule_is_the_video_creator_s(ratio):
    """`get_schedule(steps, image_seq_len, num_frames=1)` of the creator, over each picture of its table."""
    from neurobrix.core.module.scheduler.flow import flow_euler
    config = P.told_for_the_video(_package(), P.facts_of(_topology())).modules["scheduler"]["config"]
    height, width = TABLE[ratio][2]
    tokens = (height // 16) * (width // 16)
    t = np.linspace(1, 0, 51)
    alpha = (3 - 1) / (4096 - 256) * tokens + 1 - (3 - 1) / (4096 - 256) * 256
    shift = flow_euler.dynamic_shift(config, "a test", tokens, None)
    np.testing.assert_allclose(flow_euler.shifted(t, shift), alpha * t / (1 + (alpha - 1) * t), rtol=1e-12)


def _model(tmp_path, topology, guidance="none"):
    (tmp_path / "components/dit").mkdir(parents=True, exist_ok=True)
    (tmp_path / "components/dit/profile.json").write_text(json.dumps({"config": {
        "guidance_mode": guidance, "cfg_formula": "uncond_plus_scale_diff"}}))
    topology["flow"]["loop"] = {"components": ["dit"]}
    return Model("some-video", "video", tmp_path, topology, DEFAULTS)


def test_a_model_without_the_block_ignores_both_options(tmp_path):
    plain = _model(tmp_path, {"flow": {"type": "iterative_process"}})
    settled = settle(plain, {"prompt": "a", "picture_first": True, "aspect_ratio": "1:1"})
    assert set(settled.unread) == {"picture_first", "aspect_ratio"} and settled.mode == "t2v"
    assert "--picture-first, --aspect-ratio are not read by some-video" in settled.said


def test_a_picture_to_draw_makes_a_video_from_an_image(tmp_path):
    settled = settle(_model(tmp_path, _topology()), {"prompt": "a", "picture_first": True, "aspect_ratio": "1:1"})
    assert settled.unread == () and settled.mode == "i2v"
    assert settle(_model(tmp_path, _topology()), {"prompt": "a", "aspect_ratio": "1:1"}).mode == "t2v"


@pytest.fixture
def painter(monkeypatch, tmp_path):
    """The picture's engine replaced by one that writes down what it is asked; `log` holds every load, unload and drawing."""
    log = []

    class Painter:
        fails = False

        def __init__(self, name, hardware_id, **options):
            retold = options.pop("retold")
            log.append(("made", name, hardware_id, options, retold(_package()).defaults["output_processing"]["rounding"]))

        def load(self):
            log.append("painter loaded")

        def unload(self):
            log.append("painter unloaded")

        def generate_steps(self, **told):
            log.append(("asked", told))
            yield
            if Painter.fails:
                raise RuntimeError("no room to draw")
            return {"outputs": Image.new("RGB", (told["width"], told["height"]), (9, 8, 7))}

        def save_output(self, outputs, path):
            outputs.save(path)

    monkeypatch.setattr("neurobrix.serving.engine.InferenceEngine", Painter)
    monkeypatch.setattr("neurobrix.cli.utils.find_model", lambda name: tmp_path / name)
    monkeypatch.setattr("neurobrix.core.paths.branch_cache", lambda *a, **k: tmp_path / "work")
    return SimpleNamespace(log=log, Painter=Painter, work=tmp_path / "work" / "first_pictures")


def _run(**request):
    args = SimpleNamespace(**{"prompt": "a wave", "steps": 8, "seed": None, "accept_slow": True, "hardware": "v100-16g", **request})
    first = P.asked(args, _topology(), DEFAULTS)
    return args, first_picture.FirstPictureRun(first, args, DEFAULTS)


def test_a_run_holds_a_blank_picture_until_it_draws(painter):
    args, run = _run(picture_first=True, aspect_ratio="1:2")
    assert args.seed == 42 and run.request.seed == 42 and run.request.accept_slow and run.request.hardware == "v100-16g"
    assert Image.open(run.path).size == (544, 1088) and Image.open(run.path).getpixel((0, 0)) == (0, 0, 0)
    assert painter.log == []
    run.draw("v100-16g", "triton")
    assert Image.open(run.path).getpixel((0, 0)) == (9, 8, 7)
    assert painter.log == [
        ("made", "some-painter", "v100-16g", {"mode": "triton", "accept_slow": True, "plan_at_the_request": True}, "half_up"),
        "painter loaded", ("asked", {"prompt": "a wave", "steps": 8, "seed": 42, "cfg": 4.0, "height": 1088, "width": 544}),
        "painter unloaded"]
    with run:
        pass
    assert not Path(run.path).exists() and list(painter.work.iterdir()) == []


def test_a_drawing_that_fails_gives_the_card_back(painter):
    painter.Painter.fails = True
    _, run = _run(picture_first=True)
    with pytest.raises(RuntimeError, match="no room to draw"):
        run.draw("v100-16g", "compiled")
    assert painter.log[-1] == "painter unloaded"


def test_a_run_that_consents_to_nothing_says_so_to_the_painter(painter, caplog):
    first = P.asked(SimpleNamespace(picture_first=True), _topology(), DEFAULTS)
    run = first_picture.FirstPictureRun(first, SimpleNamespace(prompt="a"), DEFAULTS)
    assert run.request.accept_slow is False and run.request.ssd_stream_budget_mb == 0
    with caplog.at_level("INFO"), run as held:
        assert held is run
        run.draw("v100-16g", "triton")
    assert "some-painter draws the image the video starts on (1024x576)" in caplog.text


def test_a_painter_removed_since_the_plan_is_refused_before_its_engine_is_made(painter, monkeypatch):
    _, run = _run(picture_first=True)

    def absent(name):
        raise FileNotFoundError(name)
    monkeypatch.setattr("neurobrix.cli.utils.find_model", absent)
    with pytest.raises(FileNotFoundError, match="neurobrix import <org>/some-painter"):
        run.draw("v100-16g", "triton")
    assert painter.log == []


def test_a_shadow_run_draws_nothing(painter, monkeypatch):
    monkeypatch.setattr("neurobrix.kernels.census.active", lambda: True)
    _, run = _run(picture_first=True)
    run.draw("v100-16g", "triton")
    assert painter.log == [] and Path(run.path).exists()


def test_a_painter_that_is_not_installed_is_refused_with_its_command(monkeypatch):
    def absent(name):
        raise FileNotFoundError(name)
    monkeypatch.setattr("neurobrix.cli.utils.find_model", absent)
    with pytest.raises(FileNotFoundError, match="neurobrix import <org>/some-painter"):
        _run(picture_first=True)


def test_the_memory_said_is_the_larger_of_the_two(painter):
    _, run = _run(picture_first=True)
    run.planned = {"execution_plan": SimpleNamespace(total_memory_mb=900.0)}
    assert run.said(SimpleNamespace(total_memory_mb=400.0)).endswith("the request needs 900 MB")
    assert run.said(SimpleNamespace(total_memory_mb=1400.0)).endswith("the request needs 1400 MB")
