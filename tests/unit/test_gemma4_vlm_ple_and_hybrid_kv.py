"""Unit tests for patch-position VLM preprocessing, hybrid KV dims, and Triton zero3 non-block budget."""
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from neurobrix.core.module.vision.image_dsp import patch_pos_grid_np
from neurobrix.core.module.vision.input_processor import is_conditioning_image
from neurobrix.triton.strategies.zero3 import Zero3Strategy


def test_patch_pos_grid_np_shapes_and_coords():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "img.png"
        Image.fromarray(np.full((448, 448, 3), 128, dtype=np.uint8)).save(p)
        cfg = {
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "max_soft_tokens": 280,
            "rescale_factor": 1.0 / 255.0,
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": False,
            "resample": 3,
        }
        out = patch_pos_grid_np(str(p), cfg)
        pv = out["pixel_values"]
        pos = out["pixel_position_ids"]
        assert pv.ndim == 3 and pv.shape[0] == 1 and pv.shape[2] == 16 * 16 * 3
        assert pos.shape == (1, pv.shape[1], 2)
        assert pos.dtype == np.int64
        assert pv.shape[1] % 9 == 0
        assert float(pv.min()) >= 0.0 and float(pv.max()) <= 1.0


def test_is_conditioning_image_recognizes_image_processor_type():
    vlm_cfg = {"flow": {"vlm": {"preprocessing": {"image_processor_type": "Gemma4ImageProcessor"}}}}
    assert is_conditioning_image(vlm_cfg, Path("/tmp")) is False


def test_triton_zero3_resident_blocks_counts_extra_on_card_bytes():
    class _FakeTensor:
        def __init__(self, nbytes, kind="cpu"):
            self._nbytes = nbytes
            self.device = type("D", (), {"kind": kind})()

        def nbytes(self):
            return self._nbytes

    real_blocks = {
        0: {"weight_tensor_ids": ["b0"]},
        1: {"weight_tensor_ids": ["b1"]},
        2: {"weight_tensor_ids": ["b2"]},
    }
    cpu_originals = {
        "b0": _FakeTensor(100),
        "b1": _FakeTensor(100),
        "b2": _FakeTensor(100),
    }
    res, spent = Zero3Strategy._resident_blocks(None, real_blocks, cpu_originals, budget=250, extra_on_card=120)
    assert res == {0}
    assert spent == 220
