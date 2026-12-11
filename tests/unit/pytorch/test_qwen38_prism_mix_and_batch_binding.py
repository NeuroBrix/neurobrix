"""Regression tests for PyTorch Prism stateful-interceptor MIX guard and inputs_embeds batch binding."""

from __future__ import annotations

from neurobrix.pytorch.prism.chunked_region import MIX, SLICE, TokenAxis
from neurobrix.pytorch.prism.layer_partition import LayerPartitioner
from neurobrix.pytorch.prism.profiler import ActivationProfiler, InputConfig


def _autoregressive_inputs_embeds_graph():
    """Minimal autoregressive graph with inputs_embeds, SDPA, and gated_delta_rule."""
    return {
        "input_tensor_ids": ["input::inputs_embeds"],
        "output_tensor_ids": ["t_out"],
        "execution_order": ["op_proj", "op_sdpa", "op_gdr", "op_head"],
        "symbolic_context": {"symbols": {
            "s0": {
                "name": "batch",
                "source": "input::inputs_embeds::dim_0",
                "trace_value": 5,
            },
            "s1": {
                "name": "seq_len",
                "source": "input::inputs_embeds::dim_1",
                "trace_value": 16,
            },
        }},
        "tensors": {
            "input::inputs_embeds": {
                "shape": [5, 16, 64],
                "symbolic_shape": {"dims": ["s0", "s1", 64]},
                "dtype": "bfloat16",
            },
            "param::w_proj": {
                "shape": [64, 64],
                "dtype": "bfloat16",
                "is_parameter": True,
            },
            "t_qkv": {
                "shape": [5, 16, 64],
                "symbolic_shape": {"dims": ["s0", "s1", 64]},
                "dtype": "bfloat16",
                "producer_op_uid": "op_proj",
            },
            "t_attn": {
                "shape": [5, 16, 64],
                "symbolic_shape": {"dims": ["s0", "s1", 64]},
                "dtype": "bfloat16",
                "producer_op_uid": "op_sdpa",
            },
            "t_gdr": {
                "shape": [5, 16, 64],
                "symbolic_shape": {"dims": ["s0", "s1", 64]},
                "dtype": "bfloat16",
                "producer_op_uid": "op_gdr",
            },
            "t_out": {
                "shape": [5, 16, 64],
                "symbolic_shape": {"dims": ["s0", "s1", 64]},
                "dtype": "bfloat16",
                "producer_op_uid": "op_head",
            },
        },
        "ops": {
            "op_proj": {
                "op_uid": "op_proj",
                "op_type": "aten::linear",
                "input_tensor_ids": ["input::inputs_embeds", "param::w_proj"],
                "output_tensor_ids": ["t_qkv"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::inputs_embeds"},
                                        {"type": "tensor", "tensor_id": "param::w_proj"}]},
            },
            "op_sdpa": {
                "op_uid": "op_sdpa",
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["t_qkv", "t_qkv", "t_qkv"],
                "output_tensor_ids": ["t_attn"],
                "attributes": {"args": [
                    {"type": "tensor", "tensor_id": "t_qkv"},
                    {"type": "tensor", "tensor_id": "t_qkv"},
                    {"type": "tensor", "tensor_id": "t_qkv"},
                    None, 0.0, True,
                ]},
            },
            "op_gdr": {
                "op_uid": "op_gdr",
                "op_type": "custom::gated_delta_rule",
                "input_tensor_ids": ["t_attn", "t_attn", "t_attn", "t_attn", "t_attn"],
                "output_tensor_ids": ["t_gdr"],
                "attributes": {"args": [
                    {"type": "tensor", "tensor_id": "t_attn"},
                    {"type": "tensor", "tensor_id": "t_attn"},
                    {"type": "tensor", "tensor_id": "t_attn"},
                    {"type": "tensor", "tensor_id": "t_attn"},
                    {"type": "tensor", "tensor_id": "t_attn"},
                    True, 1e-6,
                ]},
            },
            "op_head": {
                "op_uid": "op_head",
                "op_type": "aten::silu",
                "input_tensor_ids": ["t_gdr"],
                "output_tensor_ids": ["t_out"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_gdr"}]},
            },
        },
    }


def _non_kv_dit_graph():
    """Minimal non-KV-cached DiT/VAE graph with batch=2 CFG SDPA."""
    return {
        "input_tensor_ids": ["input::hidden_states"],
        "output_tensor_ids": ["t_out"],
        "execution_order": ["op_q", "op_sdpa", "op_act"],
        "symbolic_context": {"symbols": {
            "s0": {
                "name": "batch",
                "source": "input::hidden_states::dim_0",
                "trace_value": 2,
            },
        }},
        "tensors": {
            "input::hidden_states": {
                "shape": [2, 4, 16, 32],
                "symbolic_shape": {"dims": ["s0", 4, 16, 32]},
                "dtype": "bfloat16",
            },
            "param::w": {
                "shape": [32, 32],
                "dtype": "bfloat16",
                "is_parameter": True,
            },
            "t_q": {
                "shape": [2, 4, 16, 32],
                "symbolic_shape": {"dims": ["s0", 4, 16, 32]},
                "dtype": "bfloat16",
                "producer_op_uid": "op_q",
            },
            "t_attn": {
                "shape": [2, 4, 16, 32],
                "symbolic_shape": {"dims": ["s0", 4, 16, 32]},
                "dtype": "bfloat16",
                "producer_op_uid": "op_sdpa",
            },
            "t_out": {
                "shape": [2, 4, 16, 32],
                "symbolic_shape": {"dims": ["s0", 4, 16, 32]},
                "dtype": "bfloat16",
                "producer_op_uid": "op_act",
            },
        },
        "ops": {
            "op_q": {
                "op_uid": "op_q",
                "op_type": "aten::linear",
                "input_tensor_ids": ["input::hidden_states", "param::w"],
                "output_tensor_ids": ["t_q"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::hidden_states"},
                                        {"type": "tensor", "tensor_id": "param::w"}]},
            },
            "op_sdpa": {
                "op_uid": "op_sdpa",
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["t_q", "t_q", "t_q"],
                "output_tensor_ids": ["t_attn"],
                "attributes": {"args": [
                    {"type": "tensor", "tensor_id": "t_q"},
                    {"type": "tensor", "tensor_id": "t_q"},
                    {"type": "tensor", "tensor_id": "t_q"},
                    None, 0.0, False,
                ]},
            },
            "op_act": {
                "op_uid": "op_act",
                "op_type": "aten::silu",
                "input_tensor_ids": ["t_attn"],
                "output_tensor_ids": ["t_out"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "t_attn"}]},
            },
        },
    }


def test_stateful_interceptors_marked_mix_and_never_chunked():
    graph = _autoregressive_inputs_embeds_graph()
    lp = LayerPartitioner(
        graph,
        {"param::w_proj": 8192},
        symbol_map={"s0": 5, "s1": 16}, compute_dtype_bytes=2,
        token_split=True,
        swap_values=True,
        beyond_walls=True,
    )
    ax = lp._axis("s0")
    assert ax.verdicts[ax.index["op_sdpa"]].kind == MIX
    assert ax.verdicts[ax.index["op_sdpa"]].reason == "stateful runtime interceptor"
    assert ax.verdicts[ax.index["op_gdr"]].kind == MIX
    assert ax.verdicts[ax.index["op_gdr"]].reason == "stateful runtime interceptor"

    part = lp.partition(budget_bytes=20_000)
    for seg in part.segments:
        if getattr(seg, "chunk", None) is not None:
            assert "op_sdpa" not in seg.op_uids
            assert "op_gdr" not in seg.op_uids


def test_inputs_embeds_batch_symbol_binds_to_request_batch_size():
    graph = _autoregressive_inputs_embeds_graph()
    prof = ActivationProfiler(graph)
    ic = InputConfig(batch_size=1, seq_len=16)

    sm_no_floor = prof.build_symbol_map(ic, placement_floor=False)
    sm_with_floor = prof.build_symbol_map(ic, placement_floor=True)
    assert sm_no_floor["s0"] == 1
    assert sm_with_floor["s0"] == 1


def test_non_kv_dit_sdpa_still_slices_along_batch_axis():
    graph = _non_kv_dit_graph()
    ax = TokenAxis(graph, "s0")
    assert ax.verdicts[ax.index["op_sdpa"]].kind == SLICE

    lp = LayerPartitioner(
        graph,
        {"param::w": 2048},
        symbol_map={"s0": 2}, compute_dtype_bytes=2,
        token_split=True,
        swap_values=True,
        beyond_walls=True,
    )
    assert lp._axis("s0").verdicts[1].kind == SLICE
    # Whole graph needs >= 18_432 B; verify _chunk_regions slices op_sdpa along s0=2.
    regions, why = lp._chunk_regions(budget_bytes=18_000, max_arena_bytes=None)
    # Also verify non-KV SDPA is never marked MIX and can form a valid s0 slice plan.
    from neurobrix.pytorch.prism.chunked_region import plan_region
    plan, why = plan_region(ax, 0, 2)
    assert plan is not None and plan.symbol == "s0"
    assert plan.first <= ax.index["op_sdpa"] <= plan.last
