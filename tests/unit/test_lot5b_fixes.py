"""Unit tests for Lot 5B engine fixes: hybrid per-layer KV dims, indexed_bmm MoE fusion,
and CPU-safe Triton range census."""
from __future__ import annotations

import torch

from neurobrix.core.flow.decoder_kv import decoder_self_attention_plan
from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe, unfused_routers
from neurobrix.pytorch.kernels.ops.fusion_store_torch import (
    FUSED_OP_NAMES,
    fused_indexed_bmm,
    resolve_fused_op,
)


def test_decoder_self_attention_plan_per_layer_dims():
    dag = {
        "input_tensor_ids": ["input::input_ids", "input::position_ids"],
        "execution_order": ["aten.scaled_dot_product_attention::0", "aten.scaled_dot_product_attention::1"],
        "ops": {
            "aten.scaled_dot_product_attention::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["input::input_ids", "input::input_ids", "input::input_ids"],
                "input_shapes": [[1, 16, 42, 256], [1, 8, 42, 256], [1, 8, 42, 256]],
                "attributes": {"is_causal": True},
            },
            "aten.scaled_dot_product_attention::1": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["input::input_ids", "input::input_ids", "input::input_ids"],
                "input_shapes": [[1, 16, 42, 512], [1, 8, 42, 512], [1, 8, 42, 512]],
                "attributes": {"is_causal": True},
            },
        },
        "tensors": {},
    }
    plan = decoder_self_attention_plan(dag)
    assert plan is not None
    assert plan["head_dim"] == 512
    assert plan["v_head_dim"] == 512
    assert plan["layer_k_dims"] == [256, 512]
    assert plan["layer_v_dims"] == [256, 512]


def test_indexed_bmm_fusion_rewrites_and_covers_router():
    dag = {
        "execution_order": [
            "aten.topk::0",
            "aten.view::0",
            "aten.clamp::0",
            "aten.index::1",
            "aten.bmm::4",
        ],
        "tensors": {
            "logits": {"shape": [16, 128], "dtype": "bfloat16"},
            "topk_v": {"shape": [16, 8], "dtype": "bfloat16"},
            "topk_i": {"shape": [16, 8], "dtype": "int64"},
            "flat_i": {"shape": [128], "dtype": "int64"},
            "clamped_i": {"shape": [128], "dtype": "int64", "consumer_op_uids": ["aten.index::1"]},
            "param::block.0.expert.ffn_gate_up": {
                "shape": [128, 32, 16],
                "dtype": "bfloat16",
                "consumer_op_uids": ["aten.index::1"],
            },
            "gathered_w": {"shape": [128, 32, 16], "dtype": "bfloat16"},
            "x_in": {"shape": [128, 16, 1], "dtype": "bfloat16"},
            "bmm_out": {"shape": [128, 32, 1], "dtype": "bfloat16"},
        },
        "ops": {
            "aten.topk::0": {
                "op_uid": "aten.topk::0",
                "op_type": "aten::topk",
                "input_tensor_ids": ["logits"],
                "output_tensor_ids": ["topk_v", "topk_i"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "logits"}, {"type": "scalar", "value": 8}, {"type": "scalar", "value": -1}, {"type": "scalar", "value": True}, {"type": "scalar", "value": True}]},
            },
            "aten.view::0": {
                "op_uid": "aten.view::0",
                "op_type": "aten::view",
                "input_tensor_ids": ["topk_i"],
                "output_tensor_ids": ["flat_i"],
                "attributes": {},
            },
            "aten.clamp::0": {
                "op_uid": "aten.clamp::0",
                "op_type": "aten::clamp",
                "input_tensor_ids": ["flat_i"],
                "output_tensor_ids": ["clamped_i"],
                "attributes": {},
            },
            "aten.index::1": {
                "op_uid": "aten.index::1",
                "op_type": "aten::index",
                "input_tensor_ids": ["param::block.0.expert.ffn_gate_up", "clamped_i"],
                "output_tensor_ids": ["gathered_w"],
                "input_shapes": [[128, 32, 16], [128]],
                "input_dtypes": ["bfloat16", "int64"],
                "attributes": {},
            },
            "aten.bmm::4": {
                "op_uid": "aten.bmm::4",
                "op_type": "aten::bmm",
                "input_tensor_ids": ["gathered_w", "x_in"],
                "output_tensor_ids": ["bmm_out"],
                "input_shapes": [[128, 32, 16], [128, 16, 1]],
                "output_shapes": [[128, 32, 1]],
                "input_dtypes": ["bfloat16", "bfloat16"],
                "output_dtypes": ["bfloat16"],
                "attributes": {},
            },
        },
    }
    from neurobrix.pytorch.neurotax import moe_tokens
    out = detect_and_fuse_moe(dag, family="llm", declared=True, tokens=moe_tokens())
    assert "aten.index::1" not in out["ops"]
    assert "aten.index::1" not in out["execution_order"]
    assert out["ops"]["aten.bmm::4"]["op_type"] == "custom::indexed_bmm"
    assert out["ops"]["aten.bmm::4"]["input_tensor_ids"] == [
        "param::block.0.expert.ffn_gate_up",
        "clamped_i",
        "x_in",
    ]
    assert unfused_routers(out) == []


def test_fused_indexed_bmm_torch_matches_reference():
    assert "custom::indexed_bmm" in FUSED_OP_NAMES
    fn = resolve_fused_op("custom::indexed_bmm", {})
    assert fn is fused_indexed_bmm

    torch.manual_seed(0)
    w = torch.randn(16, 32, 24, dtype=torch.float32)
    idx = torch.randint(0, 16, (40,), dtype=torch.int64)
    x = torch.randn(40, 24, 1, dtype=torch.float32)
    ref = torch.bmm(w[idx], x)
    got = fused_indexed_bmm(w, idx, x)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Exercise multi-chunk path (m*k*4 > 64MB/chunk -> multiple chunks)
    w_big = torch.randn(4, 1024, 2048, dtype=torch.float32)
    idx_big = torch.tensor([0, 2, 1, 3, 2, 0, 1, 3, 0, 1], dtype=torch.int64)
    x_big = torch.randn(10, 2048, 1, dtype=torch.float32)
    ref_big = torch.bmm(w_big[idx_big], x_big)
    got_big = fused_indexed_bmm(w_big, idx_big, x_big)
    assert torch.allclose(got_big, ref_big, atol=1e-4, rtol=1e-4)
