"""Unit tests for NeuroTax 5.2 vocabulary additions (#3566): 37 tokens, fixed-point & twin identity."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


EXPECTED_5_2 = {
    "language_model": "language_model",
    "embed_vision": "vision_embed",
    "embed_audio": "audio_embed",
    "embedding_projection": "embed_proj",
    "patch_embedder": "patch_embed",
    "input_proj": "proj_in",
    "input_proj_linear": "proj_in",
    "output_proj": "out",
    "position_embedding_table": "pos_embed_table",
    "std_bias": "std_bias",
    "std_scale": "std_scale",
    "layer_scalar": "layer_scale",
    "per_expert_scale": "expert_scale",
    "per_dim_scale": "dim_scale",
    "embed_tokens_per_layer": "ple_token_embed",
    "per_layer_input_gate": "ple_gate",
    "per_layer_model_projection": "ple_model_proj",
    "per_layer_projection": "ple_proj",
    "per_layer_projection_norm": "ple_proj_norm",
    "post_per_layer_input_norm": "ple_post_norm",
    "pre_layer_norm": "pre_norm",
    "post_layer_norm": "post_norm",
    "norm_pre_attn": "attn_pre_norm",
    "norm_post_attn": "attn_post_norm",
    "post": "post",
    "relative_k_proj": "rel_k_proj",
    "subsample_conv_projection": "subsample_conv",
    "conv_norm": "conv_norm",
    "depthwise_conv1d": "dw_conv1d",
    "lconv1d": "lconv1d",
    "linear_start": "proj_in",
    "linear_end": "out",
    "ffw_layer_1": "ffw_layer_1",
    "ffw_layer_2": "ffw_layer_2",
    "input_max": "in_clip_max",
    "input_min": "in_clip_min",
    "output_max": "out_clip_max",
    "output_min": "out_clip_min",
}


def _check_module(mod):
    assert mod._neurotax_major_minor(mod.NEUROTAX_VERSION) >= (5, 2)
    for vendor, canon in EXPECTED_5_2.items():
        key = f"model.layers.0.{vendor}.weight"
        got = mod.normalize_tensor_name_strict(key)
        assert got == f"model.block.0.{canon}.weight", (vendor, got)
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
