"""A camera stores a photo lying on its side and writes how to turn it. Whether a model's creator turns it is a fact of
the container (`exif_transpose`): every door that opens a photo reads it, and the size a run is planned at follows.

What this would do if the code were wrong: a door that ignored the fact would hand its model a lying photo, or plan
a width where the model reads a height; a door that assumed one answer would pass with the key removed."""
import json

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import image_dsp, input_processor
from neurobrix.core.module.vision.photo import photo_size, read_photo

FIT = {"crop": "none", "resample": "bicubic"}
UPSCALER = {"type": "upscaler_image", "do_rescale": False, "do_pad": False, "border_pad": 0, "patches": None}


@pytest.fixture
def lying(tmp_path):
    """A photo 6 wide and 4 high whose camera says: turn a quarter clockwise. Its left half is black."""
    from PIL import Image
    pixels = np.zeros((4, 6, 3), np.uint8)
    pixels[:, 3:] = 255
    img, exif = Image.fromarray(pixels), Image.Exif()
    exif[0x0112] = 6
    img.save(tmp_path / "lying.png", exif=exif)
    return tmp_path / "lying.png"


def _container(root, processor, components=None):
    (root / "modules" / "processor").mkdir(parents=True)
    (root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps(processor))
    (root / "topology.json").write_text(json.dumps({"components": components or {}}))
    return root


@pytest.mark.parametrize("turned, size", [(True, (6, 4)), (False, (4, 6))])
def test_the_size_is_the_photo_s_as_it_is_read(lying, turned, size):
    img = read_photo(lying, turned)
    assert (img.height, img.width) == photo_size(lying, turned) == size
    top, left = np.asarray(img)[0], np.asarray(img)[:, 0]
    assert (top == 0).all() if turned else (left == 0).all()


def test_a_photo_no_camera_turned_reads_the_same_either_way(tmp_path):
    from PIL import Image
    Image.fromarray(np.arange(72, dtype=np.uint8).reshape(4, 6, 3)).save(tmp_path / "plain.png")
    one, other = (np.asarray(read_photo(tmp_path / "plain.png", turned)) for turned in (True, False))
    assert (one == other).all() and photo_size(tmp_path / "plain.png", True) == (4, 6)


def test_the_transparent_part_of_a_photo_shows_the_colour_its_creator_lays_under(tmp_path):
    from PIL import Image
    pixels = np.zeros((1, 3, 4), np.uint8)
    pixels[0] = [(10, 20, 30, 0), (10, 20, 30, 255), (0, 0, 0, 128)]
    Image.fromarray(pixels, "RGBA").save(tmp_path / "glass.png")
    got = np.asarray(read_photo(tmp_path / "glass.png", False, (255, 255, 255)))[0].tolist()
    assert got == [[255] * 3, [10, 20, 30], [127] * 3]


@pytest.mark.parametrize("turned", [True, False])
def test_an_upscaler_reads_it_and_plans_it_as_its_creator_does(lying, tmp_path, turned):
    root = _container(tmp_path / "c", {**UPSCALER, "exif_transpose": turned})
    pixels, _ = input_processor.load_upscale_image(str(lying), root)
    size = (6, 4) if turned else (4, 6)
    assert pixels.shape[2:] == size == input_processor.input_photo_size(root, str(lying))
    from types import SimpleNamespace
    from neurobrix.cli.commands import run
    (root / "manifest.json").write_text('{"family": "upscaler"}')
    assert run._request_image_hw(SimpleNamespace(input_image=str(lying)), root) == size


@pytest.mark.parametrize("turned", [True, False])
def test_a_conditioning_photo_is_turned_before_it_is_fitted_and_measured(lying, tmp_path, turned):
    fitted = image_dsp.i2v_vae_condition_np(str(lying), 4, 4, fit={**FIT, "exif_transpose": turned})[0, :, 0]
    top_is_dark, left_is_dark = fitted[:, 0].mean() < -0.9, fitted[:, :, 0].mean() < -0.9
    assert (top_is_dark, left_is_dark) == (turned, not turned)
    root = _container(tmp_path / "c", {}, {"vae_encoder": {"condition_image_fit": {**FIT, "exif_transpose": turned}}})
    asked = []
    from neurobrix.core.runtime import size_policy
    was, size_policy.resolve_size = size_policy.resolve_size, lambda d, image_hw, h, w, where: asked.append(image_hw) or image_hw
    try:
        input_processor.conditioning_image_size(root, str(lying), None, None)
    finally:
        size_policy.resolve_size = was
    assert asked == [(6, 4) if turned else (4, 6)]


@pytest.mark.parametrize("turned", [True, False])
def test_the_view_of_an_image_encoder_is_turned(lying, turned):
    clip = {"size": 4, "crop_size": 4, "image_mean": [0, 0, 0], "image_std": [1, 1, 1], "exif_transpose": turned}
    view = image_dsp.clip_centercrop_np(str(lying), clip)[0]
    assert (view[:, 0].mean() < view[:, -1].mean() - 0.5) == turned


def test_a_container_that_does_not_say_is_refused_by_name(lying, tmp_path):
    root = _container(tmp_path / "c", dict(UPSCALER))
    for read in (lambda: input_processor.load_upscale_image(str(lying), root),
                 lambda: input_processor.input_photo_size(root, str(lying)),
                 lambda: image_dsp.clip_centercrop_np(str(lying), {"size": 4})):
        with pytest.raises(ContractRefusal, match="exif_transpose"):
            read()
    with pytest.raises(RuntimeError, match="exif_transpose"):
        image_dsp.i2v_vae_condition_np(str(lying), 4, 4, fit=dict(FIT))
