"""Unit tests for NeuroTax 5.2 vocabulary additions (#3566): fixed-point & twin identity."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


EXPECTED_5_2 = {
    "embedding_projection": "embed_proj",
    "layer_scalar": "layer_scale",
    "per_expert_scale": "expert_scale",
    "patch_embedder": "patch_embed",
    "input_proj": "proj_in",
    "position_embedding_table": "pos_embed",
    "std_bias": "std_bias",
    "std_scale": "std_scale",
    "embed_tokens_per_layer": "per_layer_embed",
    "per_layer_input_gate": "per_layer_gate",
    "per_layer_projection": "per_layer_proj",
    "post_per_layer_input_norm": "per_layer_norm",
    "ffw_layer_1": "ffn_1",
    "input_max": "input_max",
    "input_min": "input_min",
    "output_max": "output_max",
    "output_min": "output_min",
}


def _check_module(mod):
    assert mod.NEUROTAX_VERSION == "5.2"
    for vendor, canon in EXPECTED_5_2.items():
        key = f"model.layers.0.{vendor}.weight"
        got = mod.normalize_tensor_name_strict(key)
        assert got == f"model.block.0.{canon}.weight", (vendor, got)
        # Fixed point: parser never rewrites its own output
        assert mod.normalize_tensor_name_strict(got) == got, (vendor, got)


def test_triton_neurotax_5_2_vocabulary():
    from neurobrix.triton import neurotax as tr_nt
    _check_module(tr_nt)


def test_pytorch_neurotax_5_2_vocabulary_and_twin_bytes():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    from neurobrix.pytorch import neurotax as pt_nt
    from neurobrix.triton import neurotax as tr_nt
    _check_module(pt_nt)
    assert Path(pt_nt.__file__).read_bytes() == Path(tr_nt.__file__).read_bytes()
