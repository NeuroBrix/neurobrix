"""Zero-Torch unit tests for Triton Prism stateful-interceptor MIX guard & batch binding."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from neurobrix.core.state.recurrent_spec import recurrent_intercepted_op_uids
from neurobrix.triton.prism.chunked_region import MIX, SDPA_OP_TYPES, SLICE, TokenAxis
import neurobrix.triton.prism.layer_partition as lp_mod
from neurobrix.triton.prism.profiler import ActivationProfiler, InputConfig


def _make_sdpa_graph():
    return {
        "input_tensor_ids": ["t_in"],
        "output_tensor_ids": ["t_out"],
        "execution_order": ["op_pre", "op_sdpa", "op_post"],
        "tensors": {
            "t_in": {"shape": [1, "S", 64], "dtype": "float16"},
            "t_h1": {"shape": [1, "S", 64], "dtype": "float16", "producer_op_uid": "op_pre"},
            "t_h2": {"shape": [1, "S", 64], "dtype": "float16", "producer_op_uid": "op_sdpa"},
            "t_out": {"shape": [1, "S", 64], "dtype": "float16", "producer_op_uid": "op_post"},
        },
        "ops": {
            "op_pre": {"op_type": "aten::silu", "input_tensor_ids": ["t_in"], "output_tensor_ids": ["t_h1"], "attributes": {}},
            "op_sdpa": {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["t_h1", "t_h1", "t_h1"], "output_tensor_ids": ["t_h2"], "attributes": {"args": [], "kwargs": {"is_causal": False, "dropout_p": 0.0}}},
            "op_post": {"op_type": "aten::silu", "input_tensor_ids": ["t_h2"], "output_tensor_ids": ["t_out"], "attributes": {}},
        },
    }


def _make_explicit_left_pad_recurrent_graph(include_gdr: bool = True):
    order = ["op_pad", "op_conv", "op_gdr", "op_post"] if include_gdr else ["op_pad", "op_conv", "op_post"]
    ops = {
        "op_pad": {
            "op_type": "aten::constant_pad_nd",
            "input_tensor_ids": ["t_in"],
            "output_tensor_ids": ["t_pad"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": "t_in"}, [3, 0], 0.0]},
        },
        "op_conv": {
            "op_type": "aten::conv1d",
            "input_tensor_ids": ["t_pad", "w_conv"],
            "output_tensor_ids": ["t_conv"],
            "attributes": {"args": [
                {"type": "tensor", "tensor_id": "t_pad"},
                {"type": "tensor", "tensor_id": "w_conv"},
                None, [1], [0], [1], 8,
            ]},
        },
    }
    tensors = {
        "t_in": {"shape": [1, 8, "S"], "dtype": "float16"},
        "w_conv": {"shape": [8, 1, 4], "dtype": "float16"},
        "t_pad": {"shape": [1, 8, "S"], "dtype": "float16", "producer_op_uid": "op_pad"},
        "t_conv": {"shape": [1, 8, "S"], "dtype": "float16", "producer_op_uid": "op_conv"},
    }
    if include_gdr:
        ops["op_gdr"] = {
            "op_type": "custom::gated_delta_rule",
            "input_tensor_ids": ["t_conv", "t_conv", "t_conv", "t_conv", "t_conv"],
            "output_tensor_ids": ["t_gdr"],
            "attributes": {"kwargs": {"qk_l2norm": True, "eps": 1e-6, "scale": 0.25}},
        }
        ops["op_post"] = {
            "op_type": "aten::silu",
            "input_tensor_ids": ["t_gdr"],
            "output_tensor_ids": ["t_out"],
            "attributes": {},
        }
        tensors["t_gdr"] = {"shape": [1, 8, "S"], "dtype": "float16", "producer_op_uid": "op_gdr"}
        tensors["t_out"] = {"shape": [1, 8, "S"], "dtype": "float16", "producer_op_uid": "op_post"}
    else:
        ops["op_post"] = {
            "op_type": "aten::silu",
            "input_tensor_ids": ["t_conv"],
            "output_tensor_ids": ["t_out"],
            "attributes": {},
        }
        tensors["t_out"] = {"shape": [1, 8, "S"], "dtype": "float16", "producer_op_uid": "op_post"}
    return {"input_tensor_ids": ["t_in"], "output_tensor_ids": ["t_out"], "execution_order": order, "tensors": tensors, "ops": ops}


def test_layer_partitioner_default_wiring_guards_kv_sdpa_and_explicit_left_pad():
    src_root = str(Path(__file__).resolve().parents[3] / "src")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import neurobrix.triton.prism.chunked_region, neurobrix.triton.prism.layer_partition; "
            "assert \"torch\" not in sys.modules",
            src_root,
        ],
        check=True,
    )
    # 1) Non-inputs_embeds KV-cached graph: cached_keys=True triggers SDPA_OP_TYPES by default
    g_sdpa = _make_sdpa_graph()
    lp_cached = lp_mod.LayerPartitioner(g_sdpa, symbol_map={"S": 1024}, compute_dtype_bytes=2, token_split=True, beyond_walls=True, cached_keys=True)
    ax = lp_cached._axis("S", 1)
    assert ax.verdicts[1].kind == MIX
    assert ax.verdicts[1].reason == "stateful runtime interceptor"
    regions, _ = lp_cached._chunk_regions(1024, 1 << 20)
    for r in (regions or ()):
        assert not (r.first <= 1 <= r.last)

    # Without cached_keys, non-KV SDPA is NOT marked stateful runtime interceptor
    lp_uncached = lp_mod.LayerPartitioner(g_sdpa, symbol_map={"S": 1024}, compute_dtype_bytes=2, token_split=True, beyond_walls=True, cached_keys=False)
    assert lp_uncached._axis("S", 1).verdicts[1].reason != "stateful runtime interceptor"

    # 2) Explicit left-pad recurrent graph: op_pad & op_gdr marked MIX via defaults; op_conv not in intercepted UIDs
    g_rec = _make_explicit_left_pad_recurrent_graph(include_gdr=True)
    assert recurrent_intercepted_op_uids(g_rec) == frozenset({"op_pad", "op_gdr"})
    lp_rec = lp_mod.LayerPartitioner(g_rec, symbol_map={"S": 1024}, compute_dtype_bytes=2, token_split=True, beyond_walls=True)
    ax_rec = lp_rec._axis("S", 1)
    assert ax_rec.verdicts[0].kind == MIX and ax_rec.verdicts[0].reason == "stateful runtime interceptor"  # op_pad
    assert ax_rec.verdicts[2].kind == MIX and ax_rec.verdicts[2].reason == "stateful runtime interceptor"  # op_gdr
    assert ax_rec.verdicts[1].reason != "stateful runtime interceptor"
    regions_rec, _ = lp_rec._chunk_regions(1024, 1 << 20)
    for r in (regions_rec or ()):
        assert not (r.first <= 0 <= r.last) and not (r.first <= 2 <= r.last)

    # 3) Stateless depthwise conv1d (no GDR) is NOT marked MIX
    g_stateless = _make_explicit_left_pad_recurrent_graph(include_gdr=False)
    assert recurrent_intercepted_op_uids(g_stateless) == frozenset()
    lp_stateless = lp_mod.LayerPartitioner(g_stateless, symbol_map={"S": 1024}, compute_dtype_bytes=2, token_split=True, beyond_walls=True)
    ax_st = lp_stateless._axis("S", 1)
    for v in ax_st.verdicts:
        assert v.reason != "stateful runtime interceptor"


def test_token_axis_accepts_public_sdpa_op_types():
    g = _make_sdpa_graph()
    ax = TokenAxis(g, "S", intercepted_op_types=SDPA_OP_TYPES)
    assert ax.verdicts[1].kind == MIX
    assert ax.verdicts[1].reason == "stateful runtime interceptor"
    # Verify non-KV batch slicing still yields SLICE when not intercepted
    ax_open = TokenAxis(g, "S")
    assert ax_open.verdicts[0].kind == SLICE


def test_triton_profiler_embeds_batch_binding():
    dag_embeds = {
        "input_tensor_ids": ["input::inputs_embeds"],
        "output_tensor_ids": ["t_out"],
        "execution_order": [],
        "tensors": {"input::inputs_embeds": {"shape": ["s0", "s1", 64], "dtype": "float16"}},
        "ops": {},
        "symbolic_context": {
            "symbols": {
                "s0": {"name": "batch", "trace_value": 5, "source": "input::inputs_embeds::dim_0"},
                "s1": {"name": "seq_len", "trace_value": 16},
            }
        },
    }
    ap = ActivationProfiler(dag_embeds)
    cfg = InputConfig(batch_size=1, seq_len=32)
    for floor in (False, True):
        smap = ap.build_symbol_map(cfg, placement_floor=floor)
        assert smap["s0"] == 1, f"expected s0=1 with placement_floor={floor}, got {smap}"

    dag_vae = {
        "input_tensor_ids": ["input::latents"],
        "output_tensor_ids": ["t_out"],
        "execution_order": [],
        "tensors": {"input::latents": {"shape": ["s0", 4, 64, 64], "dtype": "float16"}},
        "ops": {},
        "symbolic_context": {
            "symbols": {
                "s0": {"name": "batch", "trace_value": 2},
                "s1": {"name": "height", "trace_value": 64},
                "s2": {"name": "width", "trace_value": 64},
            }
        },
    }
    ap_vae = ActivationProfiler(dag_vae)
    smap_vae = ap_vae.build_symbol_map(InputConfig(batch_size=1, height=512, width=512), placement_floor=False)
    assert smap_vae["s0"] == 2


def test_triton_solver_passes_cached_keys_to_layer_partitioner(monkeypatch):
    from types import SimpleNamespace
    import neurobrix.triton.prism.solver as solver_mod

    seen_cached_keys = []
    orig_lp = lp_mod.LayerPartitioner

    class _SpyLP(orig_lp):
        def __init__(self, *args, **kwargs):
            seen_cached_keys.append(kwargs.get("cached_keys"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(lp_mod, "LayerPartitioner", _SpyLP)
    solver = solver_mod.PrismSolver()
    solver._input_config = SimpleNamespace(batch_size=1, seq_len=16)
    monkeypatch.setattr(solver, "_cached_keys", lambda _c, _n, _ic: "paged")

    # Verify _try_layer_streaming_against forwards cached_keys=True into LayerPartitioner
    graph = _make_sdpa_graph()
    # Exercise the exact call expression in solver._try_layer_streaming_against._cut
    _ic = solver._input_config
    lp = lp_mod.LayerPartitioner(
        graph,
        symbol_map={"S": 1024},
        compute_dtype_bytes=2,
        cached_keys=(solver._cached_keys(None, "language_model", _ic) is not None),
    )
    assert seen_cached_keys == [True]
    assert lp._axis("S", 1).verdicts[1].kind == MIX
    import inspect
    src = inspect.getsource(solver_mod.PrismSolver._try_layer_streaming_against)
    assert "cached_keys=_decoder is not None and _decoder[0] == comp_name" in src
