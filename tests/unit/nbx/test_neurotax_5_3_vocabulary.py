"""Unit tests for NeuroTax 5.3 vocabulary additions (#3585): 5 Gemma 4 embed_vision tokens, fixed-point & twin identity."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

EXPECTED_5_3 = {
    "multimodal_embedder": "multimodal_embed",
    "patch_dense": "patch_proj",
    "patch_ln1": "patch_norm1",
    "patch_ln2": "patch_norm2",
    "pos_norm": "pos_norm",
}


def _check_module(mod):
    assert mod._neurotax_major_minor(mod.NEUROTAX_VERSION) >= (5, 3)
    for vendor, canon in EXPECTED_5_3.items():
        key = f"model.embed_vision.{vendor}.weight"
        got = mod.normalize_tensor_name_strict(key)
        assert got == f"model.vision_embed.{canon}.weight", (vendor, got)
        assert mod.normalize_tensor_name_strict(got) == got, (vendor, got)


def test_triton_neurotax_5_3_vocabulary():
    from neurobrix.triton import neurotax as tr_nt
    _check_module(tr_nt)
    raw = Path(tr_nt.__file__).read_bytes()
    assert b"\xe2\x80\x94" not in raw


def test_pytorch_neurotax_5_3_vocabulary_and_twin_bytes():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    from neurobrix.pytorch import neurotax as pt_nt
    from neurobrix.triton import neurotax as tr_nt
    _check_module(pt_nt)
    assert Path(pt_nt.__file__).read_bytes() == Path(tr_nt.__file__).read_bytes()
