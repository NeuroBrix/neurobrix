"""The conditioning image of a video model, fitted and padded as its container declares (a reference written out in
torch)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from neurobrix.core.module.vision.image_dsp import i2v_vae_condition_np


@pytest.fixture(scope="module")
def synthetic_png(tmp_path_factory):
    from PIL import Image
    rng = np.random.default_rng(23)
    arr = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    p = tmp_path_factory.mktemp("img") / "synthetic.png"
    Image.fromarray(arr).save(p)
    return str(p)


def _reference_i2v(image_path, height, width, pad_nf):
    """Verbatim port of the former inline block (global.image)."""
    from PIL import Image as _PILImage
    _img = _PILImage.open(image_path).convert("RGB")
    _h = int(height) if height else _img.height
    _w = int(width) if width else _img.width
    if (_img.width, _img.height) != (_w, _h):
        _img = _img.resize((_w, _h), _PILImage.LANCZOS)
    _arr = np.asarray(_img, dtype="float32") / 127.5 - 1.0
    out = (torch.from_numpy(_arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2))
    if pad_nf > 1 and out.shape[2] == 1:
        _zeros = torch.zeros(out.shape[0], out.shape[1], pad_nf - 1,
                             out.shape[3], out.shape[4], dtype=out.dtype)
        out = torch.cat([out, _zeros], dim=2)
    return out


#: the fit the former inline block performed, now declared by a container (`condition_image_fit`: a LANCZOS stretch)
STRETCH = {"exif_transpose": False, "crop": "none", "resample": "lanczos"}


@pytest.mark.parametrize("h,w", [(480, 640), (256, 384), (128, 160)])
def test_i2v_single_frame_bit_identical(synthetic_png, h, w):
    got = torch.from_numpy(i2v_vae_condition_np(
        synthetic_png, height=h, width=w, fit=STRETCH))
    ref = _reference_i2v(synthetic_png, h, w, 0)
    assert got.shape == ref.shape and got.dtype == ref.dtype == torch.float32
    assert torch.equal(got, ref.contiguous())


def test_i2v_without_a_size_is_refused_not_the_images_own(synthetic_png):
    """The image's own size is not the run's (the size policy's, resolved by the caller)."""
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: i2v_vae_condition needs the run's height and width"):
        i2v_vae_condition_np(synthetic_png, fit=STRETCH)


def test_i2v_temporal_pad_bit_identical(synthetic_png):
    got = torch.from_numpy(i2v_vae_condition_np(
        synthetic_png, height=128, width=128,
        pad_to_num_frames=13, fit=STRETCH))
    ref = _reference_i2v(synthetic_png, 128, 128, 13)
    assert got.shape == ref.shape == (1, 3, 13, 128, 128)
    assert torch.equal(got, ref.contiguous())
    assert torch.count_nonzero(got[:, :, 1:]) == 0  # padded frames zero


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        i2v_vae_condition_np("/nonexistent.png", 8, 8, fit=STRETCH)
