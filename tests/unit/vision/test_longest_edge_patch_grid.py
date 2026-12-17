"""Unit tests for longest_edge_patch_grid 2-D NCHW + image_sizes DSP brick (#3493)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from neurobrix.core.module.vision.image_dsp import longest_edge_patch_grid_np
from neurobrix.core.module.vision.input_processor import ImageInputProcessor, prepare_image_inputs


def _base_prep() -> dict:
    return {
        "type": "longest_edge_patch_grid",
        "size": {"longest_edge": 1540},
        "patch_size": 14,
        "merge_size": 2,
        "do_rescale": True,
        "rescale_factor": 1.0 / 255.0,
        "do_normalize": True,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "resample": 3,
    }


def test_aspect_ratio_and_patch_merge_snapping(tmp_path):
    p = tmp_path / "wide.png"
    Image.new("RGB", (3080, 1000), color=(128, 64, 32)).save(p)
    out = longest_edge_patch_grid_np(str(p), _base_prep())
    pv = out["pixel_values"]
    sz = out["image_sizes"]
    assert pv.dtype == np.float32 and pv.ndim == 4 and pv.shape[0] == 1 and pv.shape[1] == 3
    assert sz.dtype == np.int64 and sz.shape == (1, 2)
    h, w = int(sz[0, 0]), int(sz[0, 1])
    assert (pv.shape[2], pv.shape[3]) == (h, w)
    # Must snap to multiples of patch_size * merge_size = 28 and never exceed longest_edge = 1540
    assert h % 28 == 0 and w % 28 == 0
    assert w == 1540 and h <= 1540
    assert 490 <= h <= 532  # aspect 1000/3080 * 1540 = 500 -> ceil to multiple of 28 = 504


def test_small_image_snaps_up_to_unit_multiple_without_upscaling_to_longest_edge(tmp_path):
    p = tmp_path / "small.png"
    Image.new("RGB", (150, 100), color=(255, 0, 0)).save(p)
    out = longest_edge_patch_grid_np(str(p), _base_prep())
    h, w = int(out["image_sizes"][0, 0]), int(out["image_sizes"][0, 1])
    assert (h, w) == (112, 168)  # ceil(100/28)*28=112, ceil(150/28)*28=168
    assert out["pixel_values"].shape == (1, 3, 112, 168)


@pytest.mark.parametrize("missing_key", ["size", "patch_size", "rescale_factor", "image_mean"])
def test_zero_fallback_on_missing_required_keys(tmp_path, missing_key):
    p = tmp_path / "img.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(p)
    prep = _base_prep()
    prep.pop(missing_key)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        longest_edge_patch_grid_np(str(p), prep)


def test_input_processor_and_prepare_image_inputs_propagate_spatial_merge_size(tmp_path):
    p = tmp_path / "sq.png"
    Image.new("RGB", (200, 200), color=(0, 255, 0)).save(p)
    prep = _base_prep()
    prep.pop("merge_size")
    topo = {
        "flow": {
            "vlm": {
                "input": {"preprocessing": "longest_edge_patch_grid"},
                "spatial_merge_size": 2,
                "preprocessing": prep,
            }
        }
    }
    res = prepare_image_inputs(topo, None, str(p), tmp_path)
    assert "global.pixel_values" in res and "global.image_sizes" in res
    h, w = int(res["global.image_sizes"][0, 0]), int(res["global.image_sizes"][0, 1])
    assert (h, w) == (224, 224)  # ceil(200/28)*28 = 224
    assert res["global.pixel_values"].shape == (1, 3, 224, 224)
    assert "longest_edge_patch_grid" in ImageInputProcessor.SUPPORTED


_CFG = {
    "type": "longest_edge_patch_grid",
    "size": {"longest_edge": 1540},
    "patch_size": 14,
    "merge_size": 2,
    "do_rescale": True,
    "rescale_factor": 1.0 / 255.0,
    "do_normalize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "resample": 3,
}


def _make_img(path, w: int, h: int) -> None:
    from PIL import Image
    Image.new("RGB", (w, h), (120, 80, 40)).save(path)


def test_explicit_zero_merge_size_refused(tmp_path):
    img = tmp_path / "sq.png"
    _make_img(img, 56, 56)
    cfg = {**_CFG, "merge_size": 0}
    with pytest.raises(RuntimeError, match="merge_size"):
        longest_edge_patch_grid_np(str(img), cfg)


def test_longest_edge_smaller_than_alignment_unit_refused(tmp_path):
    img = tmp_path / "tiny.png"
    _make_img(img, 27, 27)
    cfg = {**_CFG, "size": {"longest_edge": 27}}
    with pytest.raises(RuntimeError, match="smaller than patch_size"):
        longest_edge_patch_grid_np(str(img), cfg)


def test_resample_box_supported_and_invalid_refused(tmp_path):
    img = tmp_path / "r.png"
    _make_img(img, 60, 60)
    out = longest_edge_patch_grid_np(str(img), {**_CFG, "resample": 4})
    assert out["pixel_values"].shape == (1, 3, 84, 84)
    with pytest.raises(RuntimeError, match="unsupported resample"):
        longest_edge_patch_grid_np(str(img), {**_CFG, "resample": 999})


def test_non_finite_pixels_refused(tmp_path):
    img = tmp_path / "nf.png"
    _make_img(img, 56, 56)
    cfg = {**_CFG, "image_std": [0.0, 1.0, 1.0]}
    with pytest.raises(RuntimeError, match="non-finite"):
        longest_edge_patch_grid_np(str(img), cfg)


def test_is_longest_edge_vlm_precedence():
    from neurobrix.triton.flow.vlm_longest_edge import is_longest_edge_vlm
    assert not is_longest_edge_vlm({"preprocessing": {"type": "qwen2_vl"}, "input": {"preprocessing": "longest_edge_patch_grid"}})
    assert is_longest_edge_vlm({"preprocessing": {"type": "longest_edge_patch_grid"}, "input": {"preprocessing": "other"}})
