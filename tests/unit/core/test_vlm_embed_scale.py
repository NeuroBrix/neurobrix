"""Unit tests for container-driven VLM embed_scale resolution (no Torch, no nbxtensor)."""
import base64
import math
import struct

from neurobrix.core.flow.shared_steps import resolve_vlm_embed_scale


def _bf16_b64(val: float) -> str:
    raw_f32 = struct.pack("<f", val)
    return base64.b64encode(raw_f32[2:4]).decode("ascii")


def test_unconsumed_bf16_inline_scale_decoded_without_ple():
    lm_tensors = {
        "param::token_embed.embed_scale": {
            "shape": [],
            "dtype": "bfloat16",
            "consumer_op_uids": [],
            "constant_inline": "k0I=",
        }
    }
    assert resolve_vlm_embed_scale(
        lm_tensors,
        "param::token_embed.embed_scale",
        default_when_present=math.sqrt(5376.0),
        fallback_if_missing=1.0,
    ) == 73.5

    lm_tensors_26b = {
        "param::token_embed.embed_scale": {
            "shape": [],
            "dtype": "bfloat16",
            "consumer_op_uids": [],
            "constant_inline": "VEI=",
        }
    }
    assert resolve_vlm_embed_scale(
        lm_tensors_26b,
        "param::token_embed.embed_scale",
        default_when_present=math.sqrt(2816.0),
        fallback_if_missing=1.0,
    ) == 53.0


def test_consumed_in_graph_returns_one_no_double_scaling():
    lm_tensors = {
        "param::token_embed.embed_scale": {
            "shape": [],
            "dtype": "bfloat16",
            "consumer_op_uids": ["aten.mul::0"],
            "constant_inline": _bf16_b64(64.0),
        }
    }
    assert resolve_vlm_embed_scale(lm_tensors, "param::token_embed.embed_scale", 64.0, 1.0) == 1.0


def test_missing_param_uses_fallback():
    assert resolve_vlm_embed_scale({}, "param::token_embed.embed_scale", 50.0, 1.0) == 1.0
    assert resolve_vlm_embed_scale({}, "param::token_embed.embed_scale", 50.0, 50.0) == 50.0
