"""Unit tests for NeuroTax 5.3 vocabulary additions (#3585): 5 Gemma 4 embed_vision tokens, fixed-point, sha256 pin & twin identity."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

CANONICAL_SHA256 = "ec8f830d70c10f66d3a3396df572d182e36050b1c8a7fc701869b61a001be438"

EXPECTED_5_3 = {
    "multimodal_embedder": "multimodal_embed",
    "patch_dense": "patch_proj",
    "patch_ln1": "patch_norm1",
    "patch_ln2": "patch_norm2",
    "pos_norm": "pos_norm",
}


def _check_module(mod):
    assert mod.NEUROTAX_VERSION == "5.3"
    for vendor, canon in EXPECTED_5_3.items():
        key = f"model.embed_vision.{vendor}.weight"
        got = mod.normalize_tensor_name_strict(key)
        assert got == f"model.vision_embed.{canon}.weight", (vendor, got)
        assert mod.normalize_tensor_name_strict(got) == got, (vendor, got)


def test_triton_neurotax_5_3_vocabulary_and_sha256_pin():
    from neurobrix.triton import neurotax as tr_nt
    _check_module(tr_nt)
    raw = Path(tr_nt.__file__).read_bytes()
    assert b"\xe2\x80\x94" not in raw
    assert hashlib.sha256(raw).hexdigest() == CANONICAL_SHA256


def test_pytorch_neurotax_5_3_vocabulary_and_twin_bytes():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    from neurobrix.pytorch import neurotax as pt_nt
    from neurobrix.triton import neurotax as tr_nt
    _check_module(pt_nt)
    pt_bytes = Path(pt_nt.__file__).read_bytes()
    tr_bytes = Path(tr_nt.__file__).read_bytes()
    assert pt_bytes == tr_bytes
    assert hashlib.sha256(pt_bytes).hexdigest() == CANONICAL_SHA256
