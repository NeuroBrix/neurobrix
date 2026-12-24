"""The view a CLIP image encoder reads of the request's image: resized to the container's `size` whatever the image's
proportions, by the function its creator resizes with, every setting refused by its name when the container is silent.
The plan prices the encoder at the size the run hands it."""
import json

import numpy as np
import pytest
from PIL import Image

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision.visual import clip_view_np

MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
BLOCK = {"type": "clip_centercrop", "exif_transpose": False, "size": {"height": 12, "width": 20}, "do_resize": True,
         "resample": 3, "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": True, "image_mean": MEAN,
         "image_std": STD}


@pytest.fixture()
def photo(tmp_path):
    pixels = np.random.default_rng(5).integers(0, 256, (40, 90, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "p.png")
    return str(tmp_path / "p.png")


def _container(tmp_path, **changed):
    block = {k: v for k, v in {**BLOCK, **changed}.items() if v is not None}
    (tmp_path / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps(block))
    return tmp_path


@pytest.mark.parametrize("filt", [2, 3])
def test_the_whole_image_is_resized_to_the_declared_size(tmp_path, photo, filt):
    view = clip_view_np(_container(tmp_path, resample=filt), photo)
    pixels = np.asarray(Image.open(photo).resize((20, 12), filt))
    want = ((pixels.astype(np.float64) / 255).astype(np.float32) - np.float32(MEAN)) / np.float32(STD)
    assert view.shape == (1, 3, 12, 20) and view.dtype == np.float32
    np.testing.assert_allclose(view[0], want.transpose(2, 0, 1), rtol=0, atol=3e-7)


def test_the_arithmetic_is_the_containers(tmp_path, photo):
    raw = np.asarray(Image.open(photo).resize((20, 12), 3)).transpose(2, 0, 1)
    assert np.array_equal(clip_view_np(_container(tmp_path, do_rescale=False, do_normalize=False), photo)[0], raw)
    halved = clip_view_np(_container(tmp_path, rescale_factor=0.5, do_normalize=False), photo)[0]
    assert np.array_equal(halved, raw * np.float32(0.5))


def test_an_image_its_creator_does_not_resize_has_the_declared_size(tmp_path, photo):
    with pytest.raises(ContractRefusal, match="20x12, the request's is 90x40"):
        clip_view_np(_container(tmp_path, do_resize=False), photo)
    assert clip_view_np(_container(tmp_path, do_resize=False, size={"height": 40, "width": 90}), photo).shape[2:] == (40, 90)


@pytest.mark.parametrize("turned", [True, False])
def test_the_view_is_turned_when_its_creator_turns_the_photo(tmp_path, turned):
    pixels = np.zeros((8, 8, 3), np.uint8)
    pixels[4:] = 255                                            # stored lying: the dark half on top
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(pixels).save(tmp_path / "l.png", exif=exif)
    view = clip_view_np(_container(tmp_path, exif_transpose=turned, size={"height": 8, "width": 8}), str(tmp_path / "l.png"))
    assert (view[0, 0, 0, 0] == view[0, 0, 0, -1]) != turned


@pytest.mark.parametrize("key", [k for k in BLOCK])
def test_a_silent_container_is_refused_by_the_settings_name(tmp_path, photo, key):
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        clip_view_np(_container(tmp_path, **{key: None}), photo)


def test_a_size_that_is_no_height_and_width_is_refused(tmp_path, photo):
    with pytest.raises(ContractRefusal, match="size has no 'height'"):
        clip_view_np(_container(tmp_path, size={"shortest_edge": 224}), photo)
    with pytest.raises(ContractRefusal, match="outside its closed set"):
        clip_view_np(_container(tmp_path, type="fixed_square_vlm"), photo)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_prices_the_encoder_at_the_size_the_run_hands_it(tmp_path, photo, branch):
    from importlib import import_module
    bindings = object.__new__(import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings)
    bindings.cache_path, bindings.flow = _container(tmp_path), {}
    bindings.topology = {"connections": [{"from": "global.pixel_values", "to": "image_encoder.pixels"}]}
    assert bindings.pixel_view("image_encoder") == {"pixels": clip_view_np(tmp_path, photo).shape}
    assert bindings.pixel_view("vae") is None


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("flow, images", [({}, 1), ({"vlm": {"vision_component": "image_encoder"}}, None)])
def test_an_image_encoder_is_planned_for_the_one_image_it_reads(tmp_path, branch, flow, images):
    """Wan2.1-I2V's encoder is built at a batch of three and runs one image, that guidance repeats afterwards."""
    from importlib import import_module
    prism = f"neurobrix.{branch}.prism"
    topology = {"connections": [{"from": "global.pixel_values", "to": "image_encoder.pixels"}],
                "components": {"image_encoder": {}}, "flow": {}}
    held = import_module(f"{prism}.flow_bindings").FlowBindings(topology, _container(tmp_path), "a model")
    held.flow = flow
    held.pixel_view = lambda comp: {"pixels": (1, 3, 224, 224)}
    held._received = held._own_rows = lambda *a: {}
    dag = {"component_name": "image_encoder", "ops": {}, "execution_order": [],
           "symbolic_context": {"symbols": {"s0": {"name": "batch", "trace_value": 3, "source": "input::pixels::dim_0"}}},
           "tensors": {"input::pixels": {"input_name": "pixels", "is_input": True, "dtype": "float32", "shape": [
               {"type": "symbol", "symbol_id": "s0", "trace_value": 3}, 3, 224, 224]}}}
    asked = import_module(f"{prism}.profiler").InputConfig(height=480, width=832, batch_size=2)
    assert held.overrides(dag, asked).get("s0") == images


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_upscaler_is_planned_at_the_size_of_its_image(tmp_path, branch):
    """An upscaler's network is fed `global.pixel_values` too: it was taken for a CLIP image encoder, priced at 224x224
    whatever the image, then refused at every plan. The image here is neither square nor 224."""
    from importlib import import_module
    prism = f"neurobrix.{branch}.prism"
    topology = {"connections": [{"from": "global.pixel_values", "to": "upscaler.pixels"}], "components": {"upscaler": {}}, "flow": {}}
    held = import_module(f"{prism}.flow_bindings").FlowBindings(topology, _container(tmp_path, type="upscaler_image"), "a model")
    symbols = {f"s{i}": {"name": name, "trace_value": built} for i, (name, built) in enumerate(
        {"batch": 1, "height": 64, "width": 64}.items())}
    dag = {"component_name": "upscaler", "ops": {}, "execution_order": [], "symbolic_context": {"symbols": symbols},
           "tensors": {"input::pixels": {"input_name": "pixels", "is_input": True, "dtype": "float32", "shape": [
               {"type": "symbol", "symbol_id": "s0", "trace_value": 1}, 3, {"type": "symbol", "symbol_id": "s1", "trace_value": 64},
               {"type": "symbol", "symbol_id": "s2", "trace_value": 64}]}}}
    held._graphs["upscaler"] = dag
    profiler = import_module(f"{prism}.profiler")
    asked = profiler.InputConfig(height=400, width=640, vae_scale=1)
    assert held.pixel_view("upscaler") is None
    bound = profiler.ActivationProfiler(dag).build_symbol_map(asked, placement_floor=False)
    bound.update(held.overrides(dag, asked))
    assert (bound["s1"], bound["s2"]) == (400, 640)
