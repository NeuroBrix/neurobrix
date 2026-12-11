"""Zero-Torch unit tests for Triton Prism stateful-interceptor MIX guard."""
from __future__ import annotations

import sys

from neurobrix.triton.prism.chunked_region import MIX, TokenAxis, _SDPA
from neurobrix.triton.prism.layer_partition import LayerPartitioner


def _make_graph(middle_op_type: str = "aten::scaled_dot_product_attention", middle_uid: str = "op_mid"):
    return {
        "input_tensor_ids": ["t_in"],
        "output_tensor_ids": ["t_out"],
        "execution_order": ["op_pre", middle_uid, "op_post"],
        "tensors": {
            "t_in": {"shape": [1, "S", 64], "dtype": "float16"},
            "t_h1": {"shape": [1, "S", 64], "dtype": "float16", "producer_op_uid": "op_pre"},
            "t_h2": {"shape": [1, "S", 64], "dtype": "float16", "producer_op_uid": middle_uid},
            "t_out": {"shape": [1, "S", 64], "dtype": "float16", "producer_op_uid": "op_post"},
        },
        "ops": {
            "op_pre": {
                "op_type": "aten::silu",
                "input_tensor_ids": ["t_in"],
                "output_tensor_ids": ["t_h1"],
                "attributes": {},
            },
            middle_uid: {
                "op_type": middle_op_type,
                "input_tensor_ids": ["t_h1"],
                "output_tensor_ids": ["t_h2"],
                "attributes": {},
            },
            "op_post": {
                "op_type": "aten::silu",
                "input_tensor_ids": ["t_h2"],
                "output_tensor_ids": ["t_out"],
                "attributes": {},
            },
        },
    }


def test_token_axis_marks_intercepted_op_types_and_uids_as_mix():
    assert "torch" not in sys.modules
    g_sdpa = _make_graph("aten::scaled_dot_product_attention", "op_sdpa")
    ax = TokenAxis(g_sdpa, "S", intercepted_op_types=_SDPA)
    assert ax.verdicts[1].kind == MIX
    assert ax.verdicts[1].reason == "stateful runtime interceptor"

    g_rec = _make_graph("aten::silu", "op_gdr_0")
    ax_rec = TokenAxis(g_rec, "S", intercepted_op_uids={"op_gdr_0"})
    assert ax_rec.verdicts[1].kind == MIX
    assert ax_rec.verdicts[1].reason == "stateful runtime interceptor"


def test_layer_partitioner_never_encloses_intercepted_ops_in_chunked_piece():
    g_sdpa = _make_graph("aten::scaled_dot_product_attention", "op_sdpa")
    lp = LayerPartitioner(
        g_sdpa,
        symbol_map={"S": 1024},
        compute_dtype_bytes=2,
        token_split=True, beyond_walls=True,
        intercepted_op_types=_SDPA,
    )
    ax = lp._axis("S", 1)
    assert ax.verdicts[1].kind == MIX
    assert ax.verdicts[1].reason == "stateful runtime interceptor"
    # No chunked stretch may contain index 1 (op_sdpa)
    regions, _ = lp._chunk_regions(1024, 1 << 20)
    for r in (regions or ()):
        assert not (r.first <= 1 <= r.last), f"intercepted op enclosed in region {r}"

    g_rec = _make_graph("aten::silu", "op_gdr_0")
    lp_rec = LayerPartitioner(
        g_rec,
        symbol_map={"S": 1024},
        compute_dtype_bytes=2,
        token_split=True, beyond_walls=True,
        intercepted_op_uids={"op_gdr_0"},
    )
    ax_rec = lp_rec._axis("S", 1)
    assert ax_rec.verdicts[1].kind == MIX
    assert ax_rec.verdicts[1].reason == "stateful runtime interceptor"
    regions_rec, _ = lp_rec._chunk_regions(1024, 1 << 20)
    for r in (regions_rec or ()):
        assert not (r.first <= 1 <= r.last), f"intercepted op enclosed in region {r}"
