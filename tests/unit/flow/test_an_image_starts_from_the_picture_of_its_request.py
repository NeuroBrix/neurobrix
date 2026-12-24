"""An image model that starts from a picture (contract 2.2 `config.picture_start`, amendment 53), as its creator does
(black-forest-labs/flux@802fb471 `demo_st.py:171-205`, `src/flux/util.py:261`): the size of the output, the pixels its
encoder is given, the step the run starts at, and what comes out at the two ends of the strength, in both branches.

What would turn a cell red: the picture resampled when no size is asked or cut when one is, another pixel taken than
torch's nearest, the first step rounded, a strength of 0 refused or run for a step, a strength of 1 that keeps
something of the picture, a strength of 0 let through for a model that does not start from a picture."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.picture_start import picture_start, zero_is_a_strength
from neurobrix.core.module.vision import image_dsp
from neurobrix.core.module.vision.input_processor import conditioning_image_size, prepare_image_inputs
from neurobrix.core.runtime.render_checkpoint import asked_of

pytest.importorskip("torch")
from tests.unit.flow.denoising_loop import BRANCHES, FLOW, PLAIN, Loop, numbers, put_under_the_triton_flows, tensor  # noqa: E402
from tests.unit.run_draws import Stream, unarmed  # noqa: E402,F401

START = {"condition_component": "vae_encoder", "first_step": "floor_of_steps_left", "mix": "flow_interpolation",
         "size_without_request": {"multiple": 16, "cut": "top_left"}}
FIT = {"exif_transpose": False, "crop": "none", "resample": "nearest"}
VAE = {"scaling_factor": 0.5, "shift_factor": 0.25, "latent_channels": 4, "vae_scale_factor": 8, "latents_mean": None,
       "latents_std": None, "scaling_applied_by": "engine"}
DEFAULTS = {"size_policy": "multiple", "size_multiple": 16, "height": 64, "width": 64, "strength": 0.8}


def _container(root, start=START):
    topology = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}},
                "components": {"vae_encoder": {"condition_image_fit": FIT}, "transformer": {}}}
    for name, member in (("manifest.json", {"family": "image", "model_name": "some-image"}), ("topology.json", topology),
                         ("runtime/defaults.json", DEFAULTS), ("components/vae_encoder/profile.json", {"config": VAE}),
                         ("components/transformer/profile.json", {"config": {**PLAIN, "latent_packing": None, **({"picture_start": start} if start else {})}})):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(member), encoding="utf-8")
    return root, topology


@pytest.fixture
def picture(tmp_path):
    """(path, pixels) of a picture of 37 x 50."""
    from PIL import Image
    pixels = np.random.default_rng(5).integers(0, 256, (37, 50, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "given.png")
    return str(tmp_path / "given.png"), pixels


def _expected(pixels):
    return (pixels.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]


def test_without_a_size_the_picture_keeps_its_own_cut_at_its_top_left(tmp_path, picture):
    root, topology = _container(tmp_path / "m")
    path, pixels = picture
    assert conditioning_image_size(root, path, None, None) == (32, 48)
    given = prepare_image_inputs(topology, "some-image", path, root)
    assert (given["global.height"], given["global.width"]) == (32, 48)
    np.testing.assert_array_equal(given["global.image"], _expected(pixels[:32, :48]))


def test_the_command_line_hands_the_size_it_resolved_and_says_none_was_asked(tmp_path, picture):
    root, topology = _container(tmp_path / "m")
    path, pixels = picture
    given = prepare_image_inputs(topology, "some-image", path, root, height=32, width=48, size_asked=False)
    np.testing.assert_array_equal(given["global.image"], _expected(pixels[:32, :48]))


@pytest.mark.parametrize("asked, made", [((64, 96), (64, 96)), ((16, None), (16, 48)), ((None, 32), (32, 32))])
def test_with_a_size_the_whole_picture_is_fitted_to_it(tmp_path, picture, asked, made):
    torch = pytest.importorskip("torch")
    root, topology = _container(tmp_path / "m")
    path, pixels = picture
    given = prepare_image_inputs(topology, "some-image", path, root, height=asked[0], width=asked[1])
    whole = torch.nn.functional.interpolate(torch.from_numpy(_expected(pixels)), made).numpy()
    np.testing.assert_array_equal(given["global.image"], whole)


def test_a_size_that_is_no_multiple_and_a_picture_too_small_are_refused(tmp_path, picture):
    from PIL import Image
    root, _ = _container(tmp_path / "m")
    with pytest.raises(RuntimeError, match="not a multiple of size_multiple = 16"):
        conditioning_image_size(root, picture[0], 40, 48)
    Image.new("RGB", (15, 40)).save(tmp_path / "thin.png")
    with pytest.raises(ValueError, match="the picture is 15 x 40"):
        conditioning_image_size(root, str(tmp_path / "thin.png"), None, None)
    assert conditioning_image_size(root, str(tmp_path / "thin.png"), None, 16) == (32, 16)


def test_the_nearest_pixel_is_torch_s_at_every_size():
    torch = pytest.importorskip("torch")
    for given in range(16, 2100, 61):
        line = torch.arange(given, dtype=torch.float32)[None, None]
        for made in range(16, 2060, 48):
            np.testing.assert_array_equal(image_dsp._nearest(given, made),
                                          torch.nn.functional.interpolate(line, made)[0, 0].numpy().astype(int))


def test_the_nearest_resample_is_of_the_whole_image():
    with pytest.raises(RuntimeError, match="nearest"):
        image_dsp._check_fit({**FIT, "crop": "center"})


@pytest.mark.parametrize("steps, strength, first", [(50, 0.8, 9), (50, 0.0, 50), (50, 1.0, 0), (4, 0.3, 2), (28, 0.75, 7)])
def test_the_first_step_is_the_creator_s(tmp_path, steps, strength, first):
    root, topology = _container(tmp_path)
    assert picture_start(root, topology, "some-image").first_step(steps, strength) == first


@pytest.mark.parametrize("key", list(START))
def test_a_block_that_lacks_a_key_or_says_another_word_is_refused(tmp_path, key):
    root, topology = _container(tmp_path / "less", {k: v for k, v in START.items() if k != key})
    with pytest.raises(ContractRefusal, match=key):
        picture_start(root, topology, "some-image")
    if key in ("first_step", "mix"):
        root, topology = _container(tmp_path / "other", {**START, key: "another"})
        with pytest.raises(ContractRefusal, match=key):
            picture_start(root, topology, "some-image")


@pytest.mark.parametrize("size", [{"multiple": 16}, {"cut": "top_left"}, {"multiple": 16, "cut": "center"}])
def test_a_size_block_that_says_too_little_is_refused(tmp_path, size):
    root, topology = _container(tmp_path, {**START, "size_without_request": size})
    with pytest.raises(ContractRefusal, match="cut|multiple"):
        picture_start(root, topology, "some-image")


def test_a_strength_of_zero_is_asked_of_a_model_that_starts_from_a_picture_only(tmp_path):
    from neurobrix.serving.openai_api import errors
    from neurobrix.serving.openai_api.media_params import check_strength
    for start, admitted in ((START, True), (None, False)):
        root, topology = _container(tmp_path / str(admitted), start)
        assert zero_is_a_strength(root, topology, "some-image") is admitted
        door = SimpleNamespace(daemon=SimpleNamespace(_engine=SimpleNamespace(package=SimpleNamespace(
            cache_path=root, topology=topology, manifest={"model_name": "some-image"}))))
        asked = {"strength": 0}
        if admitted:
            check_strength(door, asked)
            assert asked["strength"] == 0.0
        else:
            with pytest.raises(errors.ApiError, match=r"\(0.0, 1.0\]"):
                check_strength(door, asked)
        for wrong in (-0.1, 1.1, "0.5", True):
            with pytest.raises(errors.ApiError, match="strength"):
                check_strength(door, {"strength": wrong})


@pytest.fixture(params=BRANCHES)
def branch(request, monkeypatch, unarmed):  # noqa: F811
    put_under_the_triton_flows(monkeypatch)
    Stream(request.param).arm(0)
    return request.param


NOISE = np.random.default_rng(1).standard_normal((1, 4, 2, 2)).astype(np.float32)
LATENT = np.random.default_rng(2).standard_normal((1, 4, 2, 2)).astype(np.float32)


def _run(branch, root, *, strength=None, image=True, steps=10):
    _container(root)
    asked = {"global.mode": "img2img", "vae_encoder.output_0": tensor(branch, LATENT)} if image else {}
    if strength is not None:
        asked["global.strength"] = strength
    loop = Loop(branch, root, lambda name, latents, t: latents * 0.5, start=tensor(branch, NOISE),
                profile={**PLAIN, "out_channels": 4, "picture_start": START}, scheduler={**FLOW, "shift": 1.0}, steps=steps, resolved=asked,
                defaults={"strength": 0.8})
    return numbers(loop.run()), len(loop.calls)


def test_at_strength_zero_no_step_runs_and_the_latents_are_the_picture_s(branch, tmp_path):
    made, steps = _run(branch, tmp_path, strength=0.0)
    assert steps == 0
    np.testing.assert_allclose(made, (LATENT - 0.25) * 0.5, rtol=1e-6)


def test_at_strength_one_the_output_is_that_of_the_text_alone(branch, tmp_path):
    started, steps = _run(branch, tmp_path / "picture", strength=1.0)
    alone, all_steps = _run(branch, tmp_path / "text", image=False)
    assert steps == all_steps == 10
    np.testing.assert_array_equal(started, alone)


def test_a_request_that_gives_no_strength_takes_the_container_s(branch, tmp_path):
    made, steps = _run(branch, tmp_path / "none", steps=50)
    asked, _ = _run(branch, tmp_path / "asked", strength=0.8, steps=50)
    assert steps == 41                              # int(0.2 * 50) is 9 in double precision
    np.testing.assert_array_equal(made, asked)


def test_a_cut_render_is_known_by_what_its_request_gives():
    def said(**asked):
        return asked_of(SimpleNamespace(get=lambda key, default=None: asked.get(key.partition(".")[2], default)), np.asarray)
    assert said(prompt="a fox", seed=1) == {"global.prompt": "a fox", "global.seed": 1}
    assert said(prompt=["a", "fox"], negative_prompt=None) == {}
    first = said(prompt="a fox", strength=0.8, seed=1, image=np.zeros((1, 3, 2, 2)))
    assert first == said(prompt="a fox", strength=0.8, seed=1, image=np.zeros((1, 3, 2, 2)))
    for other in (said(prompt="a cat", strength=0.8, seed=1, image=np.zeros((1, 3, 2, 2))),
                  said(prompt="a fox", strength=0.7, seed=1, image=np.zeros((1, 3, 2, 2))),
                  said(prompt="a fox", strength=0.8, seed=1, image=np.ones((1, 3, 2, 2))), said(prompt="a fox", seed=1)):
        assert other != first


@pytest.mark.parametrize("name,engine", [("pytorch", "compiled"), ("triton", "triton")])
def test_each_branch_knows_its_cut_render_by_the_request_and_by_itself(name, engine, monkeypatch):
    from neurobrix.core.runtime import render_checkpoint
    if name == "triton":
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler
    else:
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
    import torch
    monkeypatch.setattr(render_checkpoint.RenderCheckpoint, "from_env", staticmethod(lambda **told: told))
    handler, picture = object.__new__(Handler), np.ones((1, 3, 2, 2), np.float32)
    handler._progress_label = lambda: "m"
    told = []
    for image in (picture, torch.from_numpy(picture)):
        asked = {"global.prompt": "a fox", "global.image": image}
        handler.ctx = SimpleNamespace(variable_resolver=SimpleNamespace(get=lambda key, default=None: asked.get(key, default)))
        told.append(handler._open_checkpoint(8))
    assert told[0] == told[1] == {"model": "m", "num_steps": 8, "extra": {"engine": engine, **asked_of(
        SimpleNamespace(get=lambda key, default=None: {"global.prompt": "a fox", "global.image": picture}.get(key)), np.asarray)}}
