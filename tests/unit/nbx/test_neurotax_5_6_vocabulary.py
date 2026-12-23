"""The names NeuroTax 5.4 to 5.6 add: the dense-Swin stems adjust1..5 and swin1..5; the two matrices of an adapter
beside a linear, and a picture classifier; the networks that prepare a picture or find, restore and parse its faces.
Each is a fixed point; both copies are the one pinned file."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

CANONICAL_SHA256 = "f6a7e9fbb27145d69987dc281306fd7652acd4285199f811ec340d29e42286b9"

EXPECTED = {
    "adjust1": "adjust_conv1",
    "adjust2": "adjust_conv2",
    "adjust3": "adjust_conv3",
    "adjust4": "adjust_conv4",
    "adjust5": "adjust_conv5",
    "swin1": "swin_block1",
    "swin2": "swin_block2",
    "swin3": "swin_block3",
    "swin4": "swin_block4",
    "swin5": "swin_block5",
    "lora_A": "adapter_down",
    "lora_B": "adapter_up",
    "cls_token": "cls_embed",
    "time_emb_proj": "time_proj",
    "refinenet1": "fusion_block1",
    "fnet": "feature_encoder",
    "stylegan_decoder": "style_decoder",
    "landmarkhead": "landmark_head",
}


def _check_module(mod):
    assert mod.NEUROTAX_VERSION == "5.6"
    for vendor, canon in EXPECTED.items():
        key = f"block.0.{vendor}.weight"
        got = mod.normalize_tensor_name_strict(key)
        assert got == f"block.0.{canon}.weight", (vendor, got)
        assert mod.normalize_tensor_name_strict(got) == got, (vendor, got)
    assert mod.normalize_tensor_name_strict("vit.encoder.weight").startswith("model.")


def test_triton_neurotax_5_6_vocabulary_and_sha256_pin():
    from neurobrix.triton import neurotax as tr_nt
    _check_module(tr_nt)
    raw = Path(tr_nt.__file__).read_bytes()
    assert b"\xe2\x80\x94" not in raw
    assert hashlib.sha256(raw).hexdigest() == CANONICAL_SHA256


def test_pytorch_neurotax_5_6_vocabulary_and_twin_bytes():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    from neurobrix.pytorch import neurotax as pt_nt
    from neurobrix.triton import neurotax as tr_nt
    _check_module(pt_nt)
    pt_bytes = Path(pt_nt.__file__).read_bytes()
    tr_bytes = Path(tr_nt.__file__).read_bytes()
    assert pt_bytes == tr_bytes
    assert hashlib.sha256(pt_bytes).hexdigest() == CANONICAL_SHA256
