"""The conditioning image is fitted to the size the container's size policy resolves, as its vae_encoder declares the
fit, and that size rides with the inputs (global.height / global.width) for the executor - through the one door every
caller takes (`input_processor.prepare_image_inputs`: cli run, the daemon, the plan's VLM pricing). It replaces B4's
test (18a3b1bcb), whose last case kept the image's own size when the container declared none: that is now refused.

The five rulings of 23/11 11:13, each on a container built here (runtime/defaults.json + the vae encoder's
topology.json components.<c>.condition_image_fit, contract 2.6):
  Wan2.1-I2V-14B-480P  from_image 399360 / 16, bicubic, no crop
  Wan2.2-I2V-A14B      from_image 921600 / 16, bicubic, no crop
  CogVideoX-5b-I2V     default 480x720, lanczos, no crop
  Allegro-TI2V         default 720x1280, centre crop THEN antialiased linear
  Wan2.1-VACE-1.3B     default 480x832, the resample its container declares (lanczos or bicubic, both run here)

What would turn it red: the clip at the image's own size or at the request's raw size instead of the resolved one,
the resolved size not handed on (the executor then generates at another), the resample not the declared PIL filter,
Allegro's crop skipped or done after the resample, or a container with no size_policy / no fit accepted."""
import json

import numpy as np
import pytest

from neurobrix.core.module.vision.input_processor import prepare_image_inputs

LINEAR = {"exif_transpose": True, "crop": "center", "resample": "linear", "antialias": True, "align_corners": True}
RULINGS = {
    "Wan2.1-I2V-14B-480P": ({"size_policy": "from_image", "max_area": 399360, "size_multiple": 16},
                            {"exif_transpose": True, "crop": "none", "resample": "bicubic"}),
    "Wan2.2-I2V-A14B": ({"size_policy": "from_image", "max_area": 921600, "size_multiple": 16},
                        {"exif_transpose": True, "crop": "none", "resample": "bicubic"}),
    "CogVideoX-5b-I2V": ({"size_policy": "default", "height": 480, "width": 720},
                          {"exif_transpose": True, "crop": "none", "resample": "lanczos"}),
    "Allegro-TI2V": ({"size_policy": "default", "height": 720, "width": 1280}, LINEAR),
    "Wan2.1-VACE-1.3B": ({"size_policy": "default", "height": 480, "width": 832},
                         {"exif_transpose": True, "crop": "none", "resample": "lanczos"}),
}


def _png(tmp_path, h, w, name="img.png"):
    from PIL import Image
    a = np.random.default_rng(h * 7 + w).integers(0, 256, (h, w, 3), dtype=np.uint8)
    p = tmp_path / name
    Image.fromarray(a).save(p)
    return str(p), a


def _container(tmp_path, name, defaults, fit):
    """A container cache: manifest (a video model), runtime/defaults.json, the vae encoder's fit in topology.json."""
    root = tmp_path / "cache"
    (root / "runtime").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"family": "video", "model_name": name}))
    if defaults is not None:
        (root / "runtime" / "defaults.json").write_text(json.dumps(defaults))
    vae = {} if fit is None else {"condition_image_fit": fit}
    topology = {"flow": {"type": "iterative_process"}, "components": {"vae_encoder": vae, "transformer": {}}}
    (root / "topology.json").write_text(json.dumps(topology))
    return root, topology, name


def _fit(container, image, height=None, width=None):
    root, topology, name = container
    return prepare_image_inputs(topology, name, image, root, height=height, width=width)


@pytest.mark.parametrize("name,image_hw,want", [
    ("Wan2.1-I2V-14B-480P", (448, 448), (624, 624)), ("Wan2.1-I2V-14B-480P", (480, 832), (480, 832)),
    ("Wan2.2-I2V-A14B", (448, 448), (960, 960)), ("CogVideoX-5b-I2V", (512, 512), (480, 720)),
    ("Allegro-TI2V", (448, 448), (720, 1280)), ("Wan2.1-VACE-1.3B", (512, 512), (480, 832)),
])
def test_each_ruling_fits_the_image_to_its_resolved_size_and_hands_it_on(tmp_path, name, image_hw, want):
    box = _container(tmp_path, name, *RULINGS[name])
    image, _ = _png(tmp_path, *image_hw)
    ins = _fit(box, image)
    assert ins["global.image"].shape == (1, 3, 1) + want
    assert (ins["global.height"], ins["global.width"]) == want


@pytest.mark.parametrize("name", ["Wan2.1-I2V-14B-480P", "CogVideoX-5b-I2V", "Wan2.1-VACE-1.3B"])
def test_a_stretch_is_the_declared_pil_filter_at_the_resolved_size(tmp_path, name):
    from PIL import Image
    defaults, fit = RULINGS[name]
    box = _container(tmp_path, name, defaults, fit)
    image, a = _png(tmp_path, 448, 448)
    ins = _fit(box, image)
    h, w = ins["global.height"], ins["global.width"]
    filt = {"lanczos": Image.LANCZOS, "bicubic": Image.BICUBIC}[fit["resample"]]
    want = np.asarray(Image.fromarray(a).resize((w, h), filt), dtype=np.float32) / 127.5 - 1.0
    np.testing.assert_array_equal(ins["global.image"][0, :, 0], want.transpose(2, 0, 1))


@pytest.mark.parametrize("resample", ["lanczos", "bicubic"])
def test_vace_takes_the_resample_its_container_declares(tmp_path, resample):
    from PIL import Image
    box = _container(tmp_path, "Wan2.1-VACE-1.3B", RULINGS["Wan2.1-VACE-1.3B"][0],
                           {"exif_transpose": True, "crop": "none", "resample": resample})
    image, a = _png(tmp_path, 300, 500)
    got = _fit(box, image)["global.image"][0, :, 0]
    want = np.asarray(Image.fromarray(a).resize((832, 480), getattr(Image, resample.upper())), dtype=np.float32)
    np.testing.assert_array_equal(got, (want / 127.5 - 1.0).transpose(2, 0, 1))


def test_allegro_crops_to_the_target_aspect_then_resamples(tmp_path):
    """The centre window of a 448 square at 16:9 (252 rows from row 98), saved as its own image and only resampled,
    gives the same clip: the crop came first."""
    from PIL import Image
    box = _container(tmp_path, "Allegro-TI2V", *RULINGS["Allegro-TI2V"])
    image, a = _png(tmp_path, 448, 448)
    window = tmp_path / "window.png"
    Image.fromarray(a[98:98 + 252]).save(window)
    from neurobrix.core.module.vision import image_dsp
    want = image_dsp.i2v_vae_condition_np(str(window), height=720, width=1280, fit={**LINEAR, "crop": "none"})
    np.testing.assert_array_equal(_fit(box, image)["global.image"], want)


def test_the_request_size_is_fitted_when_it_is_a_multiple(tmp_path):
    box = _container(tmp_path, "Wan2.2-I2V-A14B", *RULINGS["Wan2.2-I2V-A14B"])
    image, _ = _png(tmp_path, 448, 448)
    ins = _fit(box, image, height=480, width=832)
    assert ins["global.image"].shape == (1, 3, 1, 480, 832) and (ins["global.height"], ins["global.width"]) == (480, 832)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the requested width 830 is not a multiple of size_multiple = 16"):
        _fit(box, image, height=480, width=830)


@pytest.mark.parametrize("defaults", [None, {"num_frames": 49}, {"height": 480, "width": 720}])
def test_a_container_without_a_size_policy_is_refused_not_given_the_images_size(tmp_path, defaults):
    box = _container(tmp_path, "M", defaults, {"exif_transpose": True, "crop": "none", "resample": "lanczos"})
    image, _ = _png(tmp_path, 512, 512)
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: size_policy is not declared in .*runtime/defaults.json"):
        _fit(box, image)


def test_a_container_without_a_fit_is_refused_by_name(tmp_path):
    box = _container(tmp_path, "M", RULINGS["CogVideoX-5b-I2V"][0], None)
    image, _ = _png(tmp_path, 512, 512)
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: M declares condition_image_fit on no component \(topology.json components"):
        _fit(box, image)


def test_the_last_image_of_a_video_is_fitted_alike_alone_or_with_the_first(tmp_path):
    root, topology, name = _container(tmp_path, "CogVideoX-5b-I2V", *RULINGS["CogVideoX-5b-I2V"])
    first, _ = _png(tmp_path, 300, 500, "first.png")
    last, _ = _png(tmp_path, 448, 448, "last.png")
    alone = prepare_image_inputs(topology, name, None, root, last_image_path=last)
    both = prepare_image_inputs(topology, name, first, root, last_image_path=last)
    assert "global.image" not in alone and "global.last_image" not in _fit((root, topology, name), first)
    np.testing.assert_array_equal(alone["global.last_image"], _fit((root, topology, name), last)["global.image"])
    np.testing.assert_array_equal(both["global.last_image"], alone["global.last_image"])
    np.testing.assert_array_equal(both["global.image"], _fit((root, topology, name), first)["global.image"])
    assert (alone["global.height"], alone["global.width"]) == (both["global.height"], both["global.width"]) == (480, 720)
