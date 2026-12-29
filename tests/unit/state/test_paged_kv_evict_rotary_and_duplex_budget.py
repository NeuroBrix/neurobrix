"""Tests for rotary_spec extraction, multi-cut RoPE KV eviction parity, and Prism duplex budget.

Covers card #4094:
1. core/state/rotary_spec.py (real MiniCPM-o-4_5 + synthetic half/interleaved/partial + refusals + KeyRotation parity)
2. Multi-cut RoPE KV eviction (PyTorch + Triton + dense float32->dtype oracle, host_spill 3 regimes,
   kv_quant none/int8/fp8/int4_asymmetric with single-sign rows, fixed pool data_ptr(), decode attention parity,
   heterogeneous layer widths, wrapper _position_offset + KVBranch sync, invalid bounds)
3. Prism duplex simultaneous state budget (all 7 components, window modes off/basic/context + half_duplex,
   StateUndeclared / ContractRefusal, FlowBindings for all 4 *_stream components, PrismSolver PyTorch + Triton).
"""
from __future__ import annotations

import base64
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.state.price import (
    StateUndeclared,
    duplex_request_breakdown,
    duplex_session_state_bytes,
    duplex_stream_shapes,
    duplex_window_tokens,
    kv_declarations,
    kv_token_bytes,
)
from neurobrix.core.state.rotary_spec import (
    RotarySpec,
    detect_rotary_layout,
    extract_inv_freq_f32,
    normalize_rotary_layout,
    read_rotary_spec,
)

MINICPM_NBX = Path("/mnt/ai_datasets/c4010_v02/multimodal/MiniCPM-o-4_5/model.nbx")
REQUIRES_TORCH = pytest.mark.skipif(torch is None, reason="torch not installed")

_ITEMSIZE_MAP = {
    "float32": 4, "torch.float32": 4,
    "float16": 2, "torch.float16": 2,
    "bfloat16": 2, "torch.bfloat16": 2,
    "float8_e4m3fn": 1, "int8": 1, "uint8": 1,
    "int32": 4, "int64": 8,
}


def _itemsize(dt: str) -> int:
    key = str(dt).strip().lower()
    if key not in _ITEMSIZE_MAP:
        raise ValueError(f"Unknown dtype {dt!r}")
    return _ITEMSIZE_MAP[key]


def _load_minicpm():
    if not MINICPM_NBX.exists():
        pytest.skip(f"Real container not mounted: {MINICPM_NBX}")
    from neurobrix.nbx import NBXContainer
    c = NBXContainer.load(str(MINICPM_NBX))
    cache = Path(c.cache_path)
    topo = json.loads((cache / "topology.json").read_text(encoding="utf-8"))

    def graph_fn(name: str) -> Dict[str, Any]:
        return json.loads((cache / "components" / name / "graph.json").read_text(encoding="utf-8"))

    return c, cache, topo, graph_fn


# ---------------------------------------------------------------------------
# Synthetic DAG & duplex topology builders (always runnable without containers)
# ---------------------------------------------------------------------------

def _inline_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _synthetic_half_graph(inv_freq: Optional[np.ndarray] = None) -> Dict[str, Any]:
    tensors: Dict[str, Any] = {}
    if inv_freq is not None:
        tensors["t_inv"] = {
            "name": "model.rotary_embed.inv_freq",
            "dtype": "float32",
            "constant_inline": _inline_f32(inv_freq),
        }
    ops = {
        "op_sin": {"op_type": "aten::sin", "input_tensor_ids": ["t_ang"], "output_tensor_ids": ["t_sin"]},
        "op_hi": {
            "op_type": "aten::slice",
            "input_tensor_ids": ["t_k"],
            "output_tensor_ids": ["t_k_hi"],
            "attributes": {"dim": -1, "start": 8, "end": 16, "step": 1},
        },
        "op_lo": {
            "op_type": "aten::slice",
            "input_tensor_ids": ["t_k"],
            "output_tensor_ids": ["t_k_lo"],
            "attributes": {"dim": -1, "start": 0, "end": 8, "step": 1},
        },
        "op_neg": {"op_type": "aten::neg", "input_tensor_ids": ["t_k_hi"], "output_tensor_ids": ["t_neg_hi"]},
        "op_cat": {"op_type": "aten::cat", "input_tensor_ids": ["t_neg_hi", "t_k_lo"], "output_tensor_ids": ["t_rot"]},
        "op_mul": {"op_type": "aten::mul", "input_tensor_ids": ["t_rot", "t_sin"], "output_tensor_ids": ["t_out"]},
    }
    return {"tensors": tensors, "ops": ops}


def _synthetic_interleaved_slice_graph(inv_freq: Optional[np.ndarray] = None) -> Dict[str, Any]:
    tensors: Dict[str, Any] = {}
    if inv_freq is not None:
        tensors["t_inv"] = {
            "weight_name": "rotary.inv_freq",
            "dtype": "float32",
            "constant_inline": _inline_f32(inv_freq),
        }
    ops = {
        "op_sin": {"op_type": "aten::sin", "input_tensor_ids": ["t_ang"], "output_tensor_ids": ["t_sin"]},
        "op_odd": {
            "op_type": "aten::slice",
            "input_tensor_ids": ["t_k"],
            "output_tensor_ids": ["t_odd"],
            "attributes": {"dim": -1, "start": 1, "end": 16, "step": 2},
        },
        "op_even": {
            "op_type": "aten::slice",
            "input_tensor_ids": ["t_k"],
            "output_tensor_ids": ["t_even"],
            "attributes": {"dim": -1, "start": 0, "end": 16, "step": 2},
        },
        "op_neg": {"op_type": "aten::neg", "input_tensor_ids": ["t_odd"], "output_tensor_ids": ["t_neg_odd"]},
        "op_stack": {"op_type": "aten::stack", "input_tensor_ids": ["t_neg_odd", "t_even"], "output_tensor_ids": ["t_stk"]},
        "op_flat": {"op_type": "aten::flatten", "input_tensor_ids": ["t_stk"], "output_tensor_ids": ["t_rot"]},
        "op_mul": {"op_type": "aten::mul", "input_tensor_ids": ["t_rot", "t_sin"], "output_tensor_ids": ["t_out"]},
    }
    return {"tensors": tensors, "ops": ops}


def _synthetic_interleaved_view_select_graph(inv_freq: Optional[np.ndarray] = None) -> Dict[str, Any]:
    tensors: Dict[str, Any] = {}
    if inv_freq is not None:
        tensors["inv_freq"] = {
            "name": "inv_freq",
            "dtype": "float32",
            "constant_inline": _inline_f32(inv_freq),
        }
    ops = {
        "op_sin": {"op_type": "aten::sin", "input_tensor_ids": ["t_ang"], "output_tensor_ids": ["t_sin"]},
        "op_view": {
            "op_type": "aten::view",
            "input_tensor_ids": ["t_k"],
            "output_tensor_ids": ["t_pairs"],
            "attributes": {"shape": [1, 4, 8, 2]},
        },
        "op_odd": {
            "op_type": "aten::select",
            "input_tensor_ids": ["t_pairs"],
            "output_tensor_ids": ["t_odd"],
            "attributes": {"dim": -1, "index": 1},
        },
        "op_even": {
            "op_type": "aten::select",
            "input_tensor_ids": ["t_pairs"],
            "output_tensor_ids": ["t_even"],
            "attributes": {"dim": -1, "index": 0},
        },
        "op_neg": {"op_type": "aten::neg", "input_tensor_ids": ["t_odd"], "output_tensor_ids": ["t_neg_odd"]},
        "op_stack": {"op_type": "aten::stack", "input_tensor_ids": ["t_neg_odd", "t_even"], "output_tensor_ids": ["t_stk"]},
        "op_reshape": {"op_type": "aten::reshape", "input_tensor_ids": ["t_stk"], "output_tensor_ids": ["t_rot"]},
        "op_mul": {"op_type": "aten::mul", "input_tensor_ids": ["t_rot", "t_sin"], "output_tensor_ids": ["t_out"]},
    }
    return {"tensors": tensors, "ops": ops}


def _make_duplex_fixture(tmp_path: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Build a self-contained synthetic duplex topology and 4 *_stream graphs matching the contract."""
    topology: Dict[str, Any] = {
        "schema_version": 2,
        "state": {
            "llm.model": [
                {
                    "kind": "kv",
                    "layers": 36,
                    "kv_heads": 8,
                    "k_dim": 128,
                    "v_dim": 128,
                    "dtype": "bfloat16",
                    "window": 40960,
                }
            ],
            "tts.model": [
                {
                    "kind": "kv",
                    "layers": 20,
                    "kv_heads": 12,
                    "k_dim": 64,
                    "v_dim": 64,
                    "dtype": "bfloat16",
                    "window": 4096,
                }
            ],
        },
        "components": {
            "llm.model": {},
            "tts.model": {},
            "apm_stream": {},
            "flow_encoder_stream": {},
            "flow_dit_stream": {},
            "hift_stream": {},
        },
        "flow": {
            "type": "vlm",
            "generation": {"lm_component": "llm.model", "head_component": None},
            "components": {"decoder": "llm.model"},
            "speech": {
                "components": {"backbone": "tts.model"},
                "vocoder": {
                    "mel_bins": 80,
                    "up_rate": 2,
                    "inference_cfg_rate": 0.7,
                    "sample_rate": 24000,
                    "pre_lookahead_len": 3,
                },
            },
            "duplex": {
                "components": {
                    "audio_encoder": "apm_stream",
                    "flow_encoder": "flow_encoder_stream",
                    "flow_decoder": "flow_dit_stream",
                    "vocoder": "hift_stream",
                },
                "tokens": {
                    "unit_start": 1001,
                    "unit_end": 1002,
                    "listen": 1003,
                    "speak": 1004,
                    "tts_bos": 1005,
                    "chunk_eos": 1006,
                    "chunk_tts_eos": 1007,
                    "turn_eos": 1008,
                    "tts_pad": 1009,
                },
                "forbidden_token_ids": [7, 8],
                "system_prompt": {
                    "before": "<sys>",
                    "text": "Streaming Omni Conversation.",
                    "before_voice": "<a_start>",
                    "after_voice": "<a_end>",
                    "after": "</sys>",
                },
                "hearing": {
                    "unit_ms": 1000,
                    "first_unit_ms": 1035,
                    "extra_frames": 2,
                    "log_floor": -10.0,
                    "log_floor_below_seconds": 5,
                    "dynamic_range": 8.0,
                    "slide_at_seconds": 30,
                    "slide_seconds": 10,
                    "max_positions": 1500,
                },
                "drawing": {
                    "mode": "sampling",
                    "temperature": 0.7,
                    "top_k": 100,
                    "top_p": 0.8,
                    "repetition_penalty": 1.05,
                    "repetition_window": 512,
                    "listen_scale": 1.0,
                    "listen_top_k": None,
                    "scaled_token_id": 1010,
                    "force_listen_count": 0,
                    "max_tokens_per_unit": 20,
                    "end_of_unit": "explicit",
                },
                "voice": {
                    "temperature": 0.8,
                    "repetition_penalty": 1.05,
                    "repetition_window": 16,
                    "max_new_tokens": 26,
                    "min_new_tokens": 26,
                    "chunk_tokens": 25,
                    "flush_min_tokens": 8,
                    "silence_prefix": [4218, 4218, 4218],
                    "pcm16": True,
                    "min_seconds": 1.0,
                },
                "vocoder_cache": {
                    "mel_frames": 8,
                    "samples_per_frame": 480,
                    "attention_tail_frames": 100,
                    "crossfade": "hamming",
                    "noise_frames": 30000,
                },
                "n_timesteps": 10,
                "window": {
                    "mode": "off",
                    "high_tokens": 4000,
                    "low_tokens": 3000,
                    "max_units": 60,
                    "previous_max_tokens": 512,
                    "previous_marker": "\n\nprevious: ",
                },
                "half_duplex": {
                    "text_chunk_tokens": 64,
                    "audio_chunk_tokens": 25,
                    "extra_frames": 0,
                    "max_tokens": 256,
                    "length_penalty": 1.0,
                    "repetition_penalty": 1.02,
                    "repetition_window": 128,
                    "forbidden_token_ids": [2, 3],
                    "window": {
                        "high_tokens": 2048,
                        "low_tokens": 1024,
                    },
                },
            },
        },
    }

    def _mk_graph(inputs: Dict[str, Tuple[List[Any], str]], torch_dtype: str = "float32") -> Dict[str, Any]:
        tensors = {}
        symbols = {}
        for idx, (name, (shape, dt)) in enumerate(inputs.items()):
            tensors[f"in_{idx}"] = {"input_name": name, "shape": shape, "dtype": dt}
            for dim_idx, dim in enumerate(shape):
                if isinstance(dim, str) and dim not in symbols:
                    symbols[dim] = {
                        "name": dim,
                        "trace_value": 1,
                        "source": f"input::{name}::dim_{dim_idx}",
                    }
        return {"tensors": tensors, "ops": {}, "symbolic_context": {"symbols": symbols}, "torch_dtype": torch_dtype}

    graphs: Dict[str, Dict[str, Any]] = {
        "apm_stream": _mk_graph({
            "input_features": (["sym_b", 80, "sym_t"], "bfloat16"),
            "frame_index": (["sym_b", "sym_s"], "int64"),
            "position_ids": (["sym_b", "sym_s"], "int64"),
            "key_cache": ([24, "sym_b", 16, "sym_pos", 64], "bfloat16"),
            "value_cache": ([24, "sym_b", 16, "sym_pos", 64], "bfloat16"),
        }, torch_dtype="bfloat16"),
        "flow_encoder_stream": _mk_graph({
            "token": (["sym_b", "sym_tok"], "int64"),
            "token_mask": (["sym_b", "sym_tok"], "float32"),
            "embedding": (["sym_b", 192], "float32"),
            "cnn_cache": (["sym_b", 512, 6], "float32"),
            "att_cache": ([10, "sym_b", 8, "sym_att", 128], "float32"),
        }),
        "flow_dit_stream": _mk_graph({
            "x": (["sym_b", 80, "sym_m"], "float32"),
            "mu": (["sym_b", 80, "sym_m"], "float32"),
            "cond": (["sym_b", 80, "sym_m"], "float32"),
            "spks": (["sym_b", 80], "float32"),
            "t": (["sym_b"], "float32"),
            "cnn_cache": ([16, "sym_b", 1024, 2], "float32"),
            "att_cache": ([16, "sym_b", 8, "sym_att", 128], "float32"),
        }),
        "hift_stream": _mk_graph({
            "speech_feat": (["sym_b", 80, "sym_mel"], "float32"),
            "cache_source": (["sym_b", 1, "sym_src"], "float32"),
        }),
    }

    if tmp_path is not None:
        (tmp_path / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
        for comp, g in graphs.items():
            cdir = tmp_path / "components" / comp
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "graph.json").write_text(json.dumps(g), encoding="utf-8")

    return topology, graphs


# ===========================================================================
# 1. rotary_spec.py tests (pure numpy, runs in both nbx_t214 and nbx_notorch)
# ===========================================================================

def test_rotary_spec_real_minicpm_llm_and_tts():
    _, cache, topo, graph_fn = _load_minicpm()
    decls = kv_declarations(topo)
    assert "llm.model" in decls and "tts.model" in decls

    for comp, expected_len in (("llm.model", 64), ("tts.model", 32)):
        comp_dir = cache / "components" / comp
        g = graph_fn(comp)
        lm_cfg_path = comp_dir / "lm_config.json"
        lm_cfg = json.loads(lm_cfg_path.read_text(encoding="utf-8")) if lm_cfg_path.is_file() else None
        spec = read_rotary_spec(
            g,
            constants_dir=comp_dir,
            lm_config=lm_cfg,
            kv_entry=decls[comp],
            where=comp,
        )
        assert spec.layout == "half"
        assert spec.inv_freq.dtype == np.float32
        assert spec.inv_freq.shape == (expected_len,)
        assert spec.leading is False
        assert np.all(np.isfinite(spec.inv_freq)) and np.all(spec.inv_freq > 0.0)
        assert np.all(np.diff(spec.inv_freq) < 0.0)
        if lm_cfg and lm_cfg.get("rope_theta") and spec.source.startswith("config:"):
            theta = float(lm_cfg["rope_theta"])
            d = int(decls[comp]["k_dim"])
            expected = (1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))).astype(np.float32)
            np.testing.assert_allclose(spec.inv_freq, expected, rtol=1e-6, atol=1e-7)
        else:
            assert spec.source.startswith(("constants:", "graph:"))


def test_rotary_spec_synthetic_interleaved_and_half():
    inv = (1.0 / (10000.0 ** (np.arange(0, 16, 2, dtype=np.float64) / 16.0))).astype(np.float32)

    g_slice = _synthetic_interleaved_slice_graph(inv)
    spec_slice = read_rotary_spec(g_slice, head_dim=16, where="syn_slice")
    assert spec_slice.layout == "interleaved"
    assert spec_slice.nbxtensor_layout() == "interleaved"
    assert spec_slice.leading is False
    np.testing.assert_array_equal(spec_slice.inv_freq, inv)

    g_select = _synthetic_interleaved_view_select_graph(inv)
    spec_select = read_rotary_spec(g_select, head_dim=16, where="syn_select")
    assert spec_select.layout == "interleaved"
    np.testing.assert_array_equal(spec_select.inv_freq, inv)

    g_half_no_const = _synthetic_half_graph(inv_freq=None)
    spec_half = read_rotary_spec(
        g_half_no_const,
        lm_config={"rope_theta": 10000.0, "head_dim": 16},
        where="syn_half",
    )
    assert spec_half.layout == "half"
    assert spec_half.nbxtensor_layout() == "halves"
    assert spec_half.source == "config:rope_theta=10000.0"
    np.testing.assert_allclose(spec_half.inv_freq, inv, rtol=0.0, atol=1e-7)

    assert normalize_rotary_layout("halves") == "half"
    assert normalize_rotary_layout("INTERLEAVED") == "interleaved"
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        normalize_rotary_layout("unknown_layout")


def test_rotary_spec_partial_rotary_leading():
    inv = (1.0 / (10000.0 ** (np.arange(0, 8, 2, dtype=np.float64) / 8.0))).astype(np.float32)
    g = _synthetic_half_graph(inv)
    spec = read_rotary_spec(g, head_dim=16, where="partial_rope")
    assert spec.leading is True
    assert spec.inv_freq.shape == (4,)
    spec.check(16)

    strict = RotarySpec(inv_freq=inv, layout="half", leading=False)
    with pytest.raises(ValueError, match="leading"):
        strict.check(16)

    rng = np.random.default_rng(7)
    keys = rng.standard_normal((1, 2, 5, 16)).astype(np.float32)
    turned = spec.turn(keys, -3)
    np.testing.assert_array_equal(turned[..., 8:], keys[..., 8:])
    assert not np.allclose(turned[..., :8], keys[..., :8])


def test_rotary_spec_contract_refusals():
    g_half = _synthetic_half_graph(inv_freq=None)
    with pytest.raises(ContractRefusal, match="rope_theta"):
        read_rotary_spec(g_half, lm_config={"head_dim": 16}, where="no_theta")

    with pytest.raises(ContractRefusal, match="head_dim"):
        read_rotary_spec(g_half, lm_config={"rope_theta": 10000.0, "head_dim": 15}, where="odd_dim")

    with pytest.raises(ContractRefusal, match="head_dim"):
        read_rotary_spec(g_half, lm_config={"rope_theta": 10000.0}, where="missing_dim")

    with pytest.raises(ContractRefusal, match="could not detect rotary layout"):
        detect_rotary_layout({"ops": {}, "tensors": {}}, where="empty_graph")

    # Conflicting layouts in one graph
    g_conflict = _synthetic_half_graph()
    g_inter = _synthetic_interleaved_slice_graph()
    merged_ops = dict(g_conflict["ops"])
    for k, v in g_inter["ops"].items():
        merged_ops[f"i_{k}"] = {
            **v,
            "input_tensor_ids": [f"i_{x}" for x in v["input_tensor_ids"]],
            "output_tensor_ids": [f"i_{x}" for x in v["output_tensor_ids"]],
        }
    with pytest.raises(ContractRefusal, match="conflicting rotary layouts"):
        detect_rotary_layout({"ops": merged_ops, "tensors": {}}, where="conflict")


@pytest.mark.parametrize("layout", ["half", "interleaved"])
@pytest.mark.parametrize("shift", [-7, -1, 0, 1, 5])
@pytest.mark.parametrize("leading", [False, True])
def test_rotary_spec_turn_matches_nbxtensor_key_rotation(layout, shift, leading):
    from nbxtensor.memory.paged_kv import KeyRotation

    head_dim = 16
    n_freq = 4 if leading else 8
    inv = (1.0 / (500000.0 ** (np.arange(0, 2 * n_freq, 2, dtype=np.float64) / float(2 * n_freq)))).astype(np.float32)
    spec = RotarySpec(inv_freq=inv, layout=layout, leading=leading)
    kr = KeyRotation(inv, spec.nbxtensor_layout(), leading=leading)

    rng = np.random.default_rng(123 + abs(shift))
    keys = rng.standard_normal((1, 3, 6, head_dim)).astype(np.float32)
    out_spec = spec.turn(keys, shift)
    out_kr = kr.turn(keys, shift)
    np.testing.assert_allclose(out_spec, out_kr, rtol=0.0, atol=1e-6)


# ===========================================================================
# 2. Multi-cut RoPE eviction & parity (PyTorch + Triton + dense oracle)
# ===========================================================================

def _dense_evict_ref(
    k_np: np.ndarray,
    v_np: np.ndarray,
    start: int,
    count: int,
    spec: Optional[RotarySpec],
    storage_dtype: np.dtype,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dense float32->dtype reference for evict(start, count, rotary=spec)."""
    k_keep = k_np[:, :, :start, :].copy()
    v_keep = v_np[:, :, :start, :].copy()
    k_tail = k_np[:, :, start + count:, :].copy()
    v_tail = v_np[:, :, start + count:, :].copy()
    if spec is not None and k_tail.shape[2] > 0:
        k_tail = spec.turn(k_tail.astype(np.float32), -count).astype(storage_dtype)
    return np.concatenate([k_keep, k_tail], axis=2), np.concatenate([v_keep, v_tail], axis=2)


def _dense_attention_f32(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """Reference GQA attention in float32: q [B, H, 1, D], k [B, H_kv, S, D], v [B, H_kv, S, Dv]."""
    b, h, t, d = q.shape
    h_kv = k.shape[1]
    rep = h // h_kv
    k_exp = np.repeat(k.astype(np.float32), rep, axis=1)
    v_exp = np.repeat(v.astype(np.float32), rep, axis=1)
    scores = np.matmul(q.astype(np.float32), np.swapaxes(k_exp, -1, -2)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v_exp)


def _make_rotary_spec(head_dim: int, layout: str = "half", theta: float = 10000.0, leading: bool = False) -> RotarySpec:
    rot_dim = head_dim // 2 if leading else head_dim
    inv = (1.0 / (theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / float(rot_dim)))).astype(np.float32)
    return RotarySpec(inv_freq=inv, layout=layout, leading=leading)


@REQUIRES_TORCH
@pytest.mark.parametrize("layout", ["half", "interleaved"])
@pytest.mark.parametrize("dtype_str", ["float32", "float16"])
def test_pytorch_paged_kv_three_cuts_parity_fixed_ptrs_and_decode(layout, dtype_str):
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    layers, h_q, h_kv, head_dim, page_tokens = 2, 4, 2, 16, 4
    init_len = 20
    np_dt = np.float32 if dtype_str == "float32" else np.float16
    th_dt = torch.float32 if dtype_str == "float32" else torch.float16

    cfg = KVCacheConfig(layers, h_kv, head_dim, head_dim, max_cache_len=32, dtype=dtype_str, page_tokens=page_tokens)
    cache = PagedKVCache(cfg, page_tokens=page_tokens, async_release=False)
    cache.place(torch.device("cpu"))

    rng = np.random.default_rng(42 if layout == "half" else 99)
    ref_k = [rng.standard_normal((1, h_kv, init_len, head_dim)).astype(np_dt) for _ in range(layers)]
    ref_v = [rng.standard_normal((1, h_kv, init_len, head_dim)).astype(np_dt) for _ in range(layers)]
    for li in range(layers):
        cache.update(li, torch.from_numpy(ref_k[li]), torch.from_numpy(ref_v[li]))

    spec = _make_rotary_spec(head_dim, layout=layout)
    k_ptrs_before = {li: cache.k_pools[li].data_ptr() for li in range(layers)}
    v_ptrs_before = {li: cache.v_pools[li].data_ptr() for li in range(layers)}

    # 3 successive cuts: page boundary, mid-page unaligned, mid-page straddling boundary
    cuts = [(4, 4), (5, 3), (2, 5)]
    atol = 1e-5 if dtype_str == "float32" else 2e-3
    for start, count in cuts:
        before_k = [cache.get_cache(li)[0].clone() for li in range(layers)]
        before_v = [cache.get_cache(li)[1].clone() for li in range(layers)]
        cache.evict(start, count, rotary=spec)
        for li in range(layers):
            ref_k[li], ref_v[li] = _dense_evict_ref(ref_k[li], ref_v[li], start, count, spec, np_dt)
            got_k, got_v = cache.get_cache(li)
            assert got_k.shape[2] == ref_k[li].shape[2] == cache.get_seq_len()
            # [0, start) untouched bit-for-bit
            assert torch.equal(got_k[:, :, :start, :], before_k[li][:, :, :start, :])
            assert torch.equal(got_v[:, :, :start, :], before_v[li][:, :, :start, :])
            # [start, new_len) matches dense float32->dtype reference
            np.testing.assert_allclose(got_k.numpy(), ref_k[li], rtol=0.0, atol=atol)
            assert torch.equal(got_v, torch.from_numpy(ref_v[li]))
            # Fixed pool addresses preserved
            assert cache.k_pools[li].data_ptr() == k_ptrs_before[li]
            assert cache.v_pools[li].data_ptr() == v_ptrs_before[li]

    # Decode attention step after 3 cuts matches dense attention over rotated K/V
    scale = 1.0 / math.sqrt(head_dim)
    for li in range(layers):
        q = rng.standard_normal((1, h_q, 1, head_dim)).astype(np_dt)
        k_new = rng.standard_normal((1, h_kv, 1, head_dim)).astype(np_dt)
        v_new = rng.standard_normal((1, h_kv, 1, head_dim)).astype(np_dt)
        out = cache.decode(li, torch.from_numpy(q), torch.from_numpy(k_new), torch.from_numpy(v_new), scale)
        full_k = np.concatenate([ref_k[li], k_new], axis=2)
        full_v = np.concatenate([ref_v[li], v_new], axis=2)
        expected = _dense_attention_f32(q, full_k, full_v, scale)
        np.testing.assert_allclose(out.float().numpy(), expected, rtol=0.0, atol=1e-4 if dtype_str == "float32" else 5e-3)


@REQUIRES_TORCH
def test_pytorch_paged_kv_heterogeneous_layer_widths_and_per_layer_none():
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    cfg = KVCacheConfig(2, 2, 64, 64, max_cache_len=24, dtype="float32", page_tokens=4)
    cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    cache.place(torch.device("cpu"))

    rng = np.random.default_rng(17)
    k0 = rng.standard_normal((1, 2, 12, 64)).astype(np.float32)
    v0 = rng.standard_normal((1, 2, 12, 64)).astype(np.float32)
    k1 = rng.standard_normal((1, 2, 12, 32)).astype(np.float32)
    v1 = rng.standard_normal((1, 2, 12, 32)).astype(np.float32)
    cache.update(0, torch.from_numpy(k0), torch.from_numpy(v0))
    cache.update(1, torch.from_numpy(k1), torch.from_numpy(v1))

    spec0 = _make_rotary_spec(64, layout="half")
    spec1 = _make_rotary_spec(32, layout="interleaved")

    # First cut: per-layer [spec0, None] (layer 0 rotated, layer 1 unrotated)
    cache.evict(3, 4, rotary=[spec0, None])
    k0, v0 = _dense_evict_ref(k0, v0, 3, 4, spec0, np.float32)
    k1, v1 = _dense_evict_ref(k1, v1, 3, 4, None, np.float32)
    got_k0, got_v0 = cache.get_cache(0)
    got_k1, got_v1 = cache.get_cache(1)
    np.testing.assert_allclose(got_k0.numpy(), k0, rtol=0.0, atol=1e-5)
    assert torch.equal(got_v0, torch.from_numpy(v0))
    assert torch.equal(got_k1, torch.from_numpy(k1))
    assert torch.equal(got_v1, torch.from_numpy(v1))

    # Second cut: per-layer [spec0, spec1] (each layer rotated with its own width and layout)
    cache.evict(2, 3, rotary=[spec0, spec1])
    k0, v0 = _dense_evict_ref(k0, v0, 2, 3, spec0, np.float32)
    k1, v1 = _dense_evict_ref(k1, v1, 2, 3, spec1, np.float32)
    got_k0, _ = cache.get_cache(0)
    got_k1, _ = cache.get_cache(1)
    np.testing.assert_allclose(got_k0.numpy(), k0, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(got_k1.numpy(), k1, rtol=0.0, atol=1e-5)


@REQUIRES_TORCH
def test_pytorch_paged_kv_host_spill_three_regimes():
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    from neurobrix.pytorch.kv_host_tier import HostSpill

    layers, h_q, h_kv, head_dim, page_tokens = 2, 4, 2, 16, 4
    cfg = KVCacheConfig(layers, h_kv, head_dim, head_dim, max_cache_len=40, dtype="float32", page_tokens=page_tokens)
    cache = PagedKVCache(cfg, page_tokens=page_tokens, async_release=False)
    cache.card_pages = 2  # 8 tokens on card; older pages spill to HostSpill
    cache.host_spill = HostSpill(layers, h_kv, head_dim, head_dim, budget_bytes=2 * 1024 * 1024, dtype="float32")
    cache.place(torch.device("cpu"))

    rng = np.random.default_rng(314)
    total_prefill = 24
    ref_k = [rng.standard_normal((1, h_kv, total_prefill, head_dim)).astype(np.float32) for _ in range(layers)]
    ref_v = [rng.standard_normal((1, h_kv, total_prefill, head_dim)).astype(np.float32) for _ in range(layers)]
    # Prefill in 4-token chunks so spill engages cleanly
    for off in range(0, total_prefill, page_tokens):
        for li in range(layers):
            cache.update(
                li,
                torch.from_numpy(ref_k[li][:, :, off:off + page_tokens, :]),
                torch.from_numpy(ref_v[li][:, :, off:off + page_tokens, :]),
            )
    assert cache.get_seq_len() == 24
    assert cache.spilled == 16

    spec = _make_rotary_spec(head_dim, layout="half")
    scale = 1.0 / math.sqrt(head_dim)

    def _check_spill_and_card(expected_spilled: int, start: int):
        assert cache.spilled == expected_spilled
        for li in range(layers):
            # Reconstruct full [spilled, card] via decode oracle check AND direct read
            sp_k = cache.host_spill._read(li, 0, cache.spilled)[0][None, ...] if cache.spilled > 0 else np.zeros((1, h_kv, 0, head_dim), dtype=np.float32)
            sp_v = cache.host_spill._read(li, 0, cache.spilled)[1][None, ...] if cache.spilled > 0 else np.zeros((1, h_kv, 0, head_dim), dtype=np.float32)
            card_len = cache.get_seq_len() - cache.spilled
            card_k, card_v = cache._read(li, card_len, torch.float32)
            full_k = np.concatenate([sp_k, card_k.numpy()], axis=2)
            full_v = np.concatenate([sp_v, card_v.numpy()], axis=2)
            np.testing.assert_allclose(full_k[:, :, :start, :], ref_k[li][:, :, :start, :], rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(full_k, ref_k[li], rtol=0.0, atol=1e-5)
            np.testing.assert_allclose(full_v, ref_v[li], rtol=0.0, atol=1e-6)

    # Regime 1: entirely inside spill (end=6 <= spilled=16)
    cache.evict(2, 4, rotary=spec)
    for li in range(layers):
        ref_k[li], ref_v[li] = _dense_evict_ref(ref_k[li], ref_v[li], 2, 4, spec, np.float32)
    _check_spill_and_card(expected_spilled=12, start=2)

    # Regime 2: straddling spill/card (start=10 < spilled=12 < end=14)
    cache.evict(10, 4, rotary=spec)
    for li in range(layers):
        ref_k[li], ref_v[li] = _dense_evict_ref(ref_k[li], ref_v[li], 10, 4, spec, np.float32)
    _check_spill_and_card(expected_spilled=10, start=10)

    # Regime 3: entirely on card (start=11 >= spilled=10)
    cache.evict(11, 2, rotary=spec)
    for li in range(layers):
        ref_k[li], ref_v[li] = _dense_evict_ref(ref_k[li], ref_v[li], 11, 2, spec, np.float32)
    _check_spill_and_card(expected_spilled=10, start=11)

    # Decode step across both spilled and card tokens matches dense attention
    for li in range(layers):
        q = rng.standard_normal((1, h_q, 1, head_dim)).astype(np.float32)
        kn = rng.standard_normal((1, h_kv, 1, head_dim)).astype(np.float32)
        vn = rng.standard_normal((1, h_kv, 1, head_dim)).astype(np.float32)
        out = cache.decode(li, torch.from_numpy(q), torch.from_numpy(kn), torch.from_numpy(vn), scale)
        fk = np.concatenate([ref_k[li], kn], axis=2)
        fv = np.concatenate([ref_v[li], vn], axis=2)
        expected = _dense_attention_f32(q, fk, fv, scale)
        np.testing.assert_allclose(out.float().numpy(), expected, rtol=0.0, atol=1e-4)


@REQUIRES_TORCH
@pytest.mark.parametrize("kv_quant", ["none", "int8", "fp8", "int4_asymmetric"])
def test_pytorch_paged_kv_quant_and_single_sign_rows(kv_quant):
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    head_dim = 16
    cfg = KVCacheConfig(
        1, 2, head_dim, head_dim, max_cache_len=24, dtype="float16", page_tokens=4, kv_quant=kv_quant,
    )
    cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    cache.place(torch.device("cpu"))

    rng = np.random.default_rng(77)
    # Build 12 positions: rows 0..3 all-positive, rows 4..7 all-negative, rows 8..11 mixed
    k_pos = rng.uniform(1.0, 4.0, size=(1, 2, 4, head_dim)).astype(np.float16)
    k_neg = rng.uniform(-4.0, -1.0, size=(1, 2, 4, head_dim)).astype(np.float16)
    k_mix = rng.standard_normal((1, 2, 4, head_dim)).astype(np.float16)
    k_init = np.concatenate([k_pos, k_neg, k_mix], axis=2)
    v_init = np.concatenate([
        rng.uniform(0.5, 3.0, size=(1, 2, 4, head_dim)).astype(np.float16),
        rng.uniform(-3.0, -0.5, size=(1, 2, 4, head_dim)).astype(np.float16),
        rng.standard_normal((1, 2, 4, head_dim)).astype(np.float16),
    ], axis=2)

    cache.update(0, torch.from_numpy(k_init), torch.from_numpy(v_init))

    def _assert_quant_error(got_t: torch.Tensor, ref_arr: np.ndarray):
        got = got_t.float().numpy()
        ref = ref_arr.astype(np.float32)
        if kv_quant == "none":
            np.testing.assert_allclose(got, ref.astype(np.float16).astype(np.float32), rtol=0.0, atol=1e-3)
        elif kv_quant == "int4_asymmetric":
            # 0.0 stays in range so zero point is one of the 16 codes (all-pos -> [0, hi], all-neg -> [lo, 0])
            lo = np.minimum(ref.min(axis=-1, keepdims=True), 0.0)
            hi = np.maximum(ref.max(axis=-1, keepdims=True), 0.0)
            step = np.maximum((hi - lo) / 15.0, 1e-8)
            err = np.abs(got - ref)
            assert np.all(err <= 0.5 * step + 2e-3), f"max excess: {(err - 0.5 * step).max()}"
        elif kv_quant == "int8":
            step = np.maximum(np.max(np.abs(ref), axis=-1, keepdims=True) / 127.0, 1e-6)
            err = np.abs(got - ref)
            assert np.all(err <= 0.5 * step + 2e-3), f"max excess: {(err - 0.5 * step).max()}"
        elif kv_quant == "fp8":
            # E4M3 relative step is at most 1/16 of magnitude (half-step <= 1/32 + 1e-2)
            tol = 0.08 * np.abs(ref) + 2e-2
            assert np.all(np.abs(got - ref) <= tol)

    # 1. Prefill check (including all-positive and all-negative single-sign rows)
    got_k, got_v = cache.get_cache(0)
    _assert_quant_error(got_k, k_init)
    _assert_quant_error(got_v, v_init)

    # 2. Decode check with all-positive single-sign row
    q_dec = rng.standard_normal((1, 2, 1, head_dim)).astype(np.float16)
    k_dec = rng.uniform(2.0, 5.0, size=(1, 2, 1, head_dim)).astype(np.float16)
    v_dec = rng.uniform(-5.0, -2.0, size=(1, 2, 1, head_dim)).astype(np.float16)
    cache.decode(0, torch.from_numpy(q_dec), torch.from_numpy(k_dec), torch.from_numpy(v_dec), 1.0 / math.sqrt(head_dim))
    k_full = np.concatenate([k_init, k_dec], axis=2)
    v_full = np.concatenate([v_init, v_dec], axis=2)
    got_k, got_v = cache.get_cache(0)
    _assert_quant_error(got_k, k_full)
    _assert_quant_error(got_v, v_full)

    # 3. Eviction with RoPE on quantized cache (starting mid-page across single-sign rows)
    spec = _make_rotary_spec(head_dim, layout="half")
    # Snapshot pre-eviction dequantized K to form exact expected post-evict K
    pre_k = got_k.float().numpy()
    cache.evict(2, 3, rotary=spec)
    exp_k_f32, _ = _dense_evict_ref(pre_k, v_full.astype(np.float32), 2, 3, spec, np.float32)
    exp_v = np.concatenate([v_full[:, :, :2, :], v_full[:, :, 5:, :]], axis=2)
    got_k2, got_v2 = cache.get_cache(0)
    assert got_k2.shape[2] == 10
    _assert_quant_error(got_k2, exp_k_f32)
    _assert_quant_error(got_v2, exp_v)


@REQUIRES_TORCH
def test_pytorch_paged_kv_evict_invalid_bounds():
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    cfg = KVCacheConfig(2, 2, 8, 8, max_cache_len=16, dtype="float32", page_tokens=4)
    cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    cache.place(torch.device("cpu"))
    for li in range(2):
        cache.update(li, torch.randn(1, 2, 8, 8), torch.randn(1, 2, 8, 8))

    for bad_start, bad_count in [(-1, 2), (0, 0), (0, -3), (5, 4), (8, 1)]:
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            cache.evict(bad_start, bad_count)

    with pytest.raises(ValueError, match="rotations for 2 layers"):
        cache.evict(0, 2, rotary=[_make_rotary_spec(8)])


@REQUIRES_TORCH
def test_pytorch_wrapper_evict_span_offset_and_branch_sync():
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig

    cfg = KVCacheConfig(1, 2, 8, 8, max_cache_len=24, dtype="float32", page_tokens=4)
    wrapper = KVCacheAttentionWrapper(cfg, num_heads=2)
    wrapper.cache.place(torch.device("cpu"))
    k = torch.randn(1, 2, 10, 8)
    v = torch.randn(1, 2, 10, 8)
    wrapper.cache.update(0, k, v)
    wrapper.update_position_offset()

    b_main = wrapper.branch_state()
    wrapper.use_branch(b_main)
    spec = _make_rotary_spec(8, layout="half")
    wrapper.evict_span(2, 4, rotary=spec)

    assert wrapper.cache.get_seq_len() == 6
    assert wrapper._position_offset == 6
    assert b_main.position_offset == 6
    assert wrapper.branch_state().position_offset == 6

    # Switch to a second branch and back: main branch keeps evicted offset
    b_other = wrapper.new_branch()
    wrapper.use_branch(b_other)
    assert wrapper._position_offset == 0
    wrapper.use_branch(b_main)
    assert wrapper._position_offset == 6
    assert wrapper.cache.get_seq_len() == 6


def test_triton_interceptor_evict_span_offset_branch_sync_and_key_rotation():
    """Runs in BOTH nbx_t214 and nbx_notorch (pure CPU, zero Torch)."""
    from nbxtensor.memory.paged_kv import KeyRotation
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor, _to_key_rotation

    class _CpuPagedStub:
        def __init__(self, k_np: np.ndarray, v_np: np.ndarray):
            self.k = k_np.copy()
            self.v = v_np.copy()
            self.num_kv_heads = int(k_np.shape[1])
            self.last_rotary = None

        def get_cache_len(self) -> int:
            return int(self.k.shape[2])

        def clone_empty(self):
            return _CpuPagedStub(self.k[:, :, :0, :], self.v[:, :, :0, :])

        def evict(self, start: int, count: int, rotary=None) -> None:
            if start < 0 or count <= 0 or start + count > self.get_cache_len():
                raise RuntimeError("ZERO FALLBACK: invalid evict bounds")
            self.last_rotary = rotary
            tail_k = self.k[:, :, start + count:, :]
            if rotary is not None:
                rot = rotary[0] if isinstance(rotary, list) else rotary
                if rot is not None:
                    tail_k = rot.turn(tail_k, -count)
            self.k = np.concatenate([self.k[:, :, :start, :], tail_k], axis=2)
            self.v = np.concatenate([self.v[:, :, :start, :], self.v[:, :, start + count:, :]], axis=2)

    rng = np.random.default_rng(55)
    k0 = rng.standard_normal((1, 2, 12, 16)).astype(np.float32)
    v0 = rng.standard_normal((1, 2, 12, 16)).astype(np.float32)
    stub = _CpuPagedStub(k0, v0)
    interceptor = TritonAttentionInterceptor(stub, num_heads=2)
    interceptor.update_position_offset()

    b_main = interceptor.branch_state()
    interceptor.use_branch(b_main)

    spec_half = _make_rotary_spec(16, layout="half")
    interceptor.evict_span(3, 4, rotary=spec_half)
    assert isinstance(stub.last_rotary, KeyRotation)
    assert stub.last_rotary.layout == "halves"
    assert interceptor._position_offset == 8
    assert b_main.position_offset == 8
    assert interceptor.branch_state().position_offset == 8

    exp_k, exp_v = _dense_evict_ref(k0, v0, 3, 4, spec_half, np.float32)
    np.testing.assert_allclose(stub.k, exp_k, rtol=0.0, atol=1e-6)
    np.testing.assert_array_equal(stub.v, exp_v)

    # Also test per-layer list [RotarySpec, None] conversion
    converted = _to_key_rotation([_make_rotary_spec(16, layout="interleaved"), None])
    assert isinstance(converted, list) and len(converted) == 2
    assert isinstance(converted[0], KeyRotation) and converted[0].layout == "interleaved"
    assert converted[1] is None

    # Branch switching preserves evicted offset
    b_other = interceptor.new_branch()
    interceptor.use_branch(b_other)
    assert interceptor._position_offset == 0
    interceptor.use_branch(b_main)
    assert interceptor._position_offset == 8


def test_triton_real_paged_kv_three_cuts_and_spill():
    """Real nbxtensor.memory.paged_kv.PagedKVCache eviction test (runs whenever an accelerator is visible)."""
    from nbxtensor import DType, Tensor
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.memory.host_spill import HostSpill
    from nbxtensor.memory.paged_kv import KeyRotation, PagedKVCache
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor

    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator visible (CUDA_VISIBLE_DEVICES empty)")

    layers, h_kv, head_dim, page_tokens = 2, 2, 16, 4
    hs = HostSpill(layers, h_kv, head_dim, head_dim, 2 * 1024 * 1024, dtype=DType.float32)
    cache = PagedKVCache(
        layers, h_kv, head_dim, head_dim, max_cache_len=32, dtype=DType.float32,
        page_tokens=page_tokens, async_release=False, card_pages=4, host_spill=hs, kv_quant="none",
    )
    interceptor = TritonAttentionInterceptor(cache, num_heads=4)
    rng = np.random.default_rng(101)
    ref_k = [rng.standard_normal((1, h_kv, 16, head_dim)).astype(np.float32) for _ in range(layers)]
    ref_v = [rng.standard_normal((1, h_kv, 16, head_dim)).astype(np.float32) for _ in range(layers)]
    for li in range(layers):
        cache.prefill(li, Tensor.from_numpy(ref_k[li]), Tensor.from_numpy(ref_v[li]))
    interceptor.update_position_offset()
    b_main = interceptor.branch_state()
    interceptor.use_branch(b_main)

    ptrs_before = {li: cache.k_pools[li].data_ptr() for li in range(layers)}
    spec = _make_rotary_spec(head_dim, layout="half")
    for start, count in ((4, 4), (3, 3), (1, 2)):
        interceptor.evict_span(start, count, rotary=spec)
        for li in range(layers):
            ref_k[li], ref_v[li] = _dense_evict_ref(ref_k[li], ref_v[li], start, count, spec, np.float32)
            assert cache.k_pools[li].data_ptr() == ptrs_before[li]
    assert cache.get_cache_len() == 7
    assert interceptor._position_offset == 7
    assert b_main.position_offset == 7


# ===========================================================================
# 3. Prism duplex simultaneous state budget (core + Triton + PyTorch)
# ===========================================================================

def _verify_seven_component_formulas(topo: Dict[str, Any], graph_fn, bd: Dict[str, Any], *, ref_mel_frames: int = 0, n_timesteps: Optional[int] = None):
    from neurobrix.core.config.duplex_contract import read_duplex_contract

    duplex = read_duplex_contract(topo)
    decls = kv_declarations(topo)
    llm_entry = decls["llm.model"]
    tts_entry = decls["tts.model"]
    shapes = duplex_stream_shapes(topo, graph_fn, ref_mel_frames=ref_mel_frames)

    expected_llm = bd["llm_window_tokens"] * kv_token_bytes(llm_entry, llm_entry["dtype"], 1, _itemsize, "none")
    expected_tts = int(tts_entry["window"]) * kv_token_bytes(tts_entry, tts_entry["dtype"], 1, _itemsize, "none")

    def _nbytes(shape, dt):
        p = 1
        for d in shape:
            p *= int(d)
        return p * _itemsize(dt)

    ae = duplex.components.audio_encoder
    fe = duplex.components.flow_encoder
    fd = duplex.components.flow_decoder
    voc = duplex.components.vocoder

    assert shapes[ae]["key_cache"][3] == int(duplex.hearing.max_positions)
    att_time = max(int(ref_mel_frames), 0) + int(duplex.vocoder_cache.attention_tail_frames)
    assert shapes[fe]["att_cache"][3] == att_time
    assert shapes[fd]["att_cache"][3] == att_time

    def _in_dt(comp, name):
        g = graph_fn(comp)
        for t in (g.get("tensors") or {}).values():
            if isinstance(t, dict) and t.get("input_name") == name:
                return str(t.get("dtype") or g.get("torch_dtype"))
        raise AssertionError(f"missing {name} in {comp}")

    expected_ae = _nbytes(shapes[ae]["key_cache"], _in_dt(ae, "key_cache")) + _nbytes(shapes[ae]["value_cache"], _in_dt(ae, "value_cache"))
    expected_fe = 2 * (_nbytes(shapes[fe]["cnn_cache"], _in_dt(fe, "cnn_cache")) + _nbytes(shapes[fe]["att_cache"], _in_dt(fe, "att_cache")))
    steps = int(duplex.n_timesteps if n_timesteps is None else n_timesteps)
    expected_fd = 2 * steps * (_nbytes(shapes[fd]["cnn_cache"], _in_dt(fd, "cnn_cache")) + _nbytes(shapes[fd]["att_cache"], _in_dt(fd, "att_cache")))
    expected_noise = int(duplex.mel_bins) * int(duplex.vocoder_cache.noise_frames) * 4
    expected_crossfade = 2 * int(duplex.vocoder_cache.mel_frames) * int(duplex.vocoder_cache.samples_per_frame)
    assert int(duplex.vocoder_cache.crossfade_samples) == expected_crossfade
    expected_voc = (
        2 * (_nbytes(shapes[voc]["cache_source"], _in_dt(voc, "cache_source")) + int(duplex.mel_bins) * int(duplex.vocoder_cache.mel_frames) * 4)
        + expected_crossfade * 4
    )

    assert bd["llm_kv_bytes"] == expected_llm
    assert bd["tts_kv_bytes"] == expected_tts
    assert bd["audio_encoder_kv_bytes"] == expected_ae
    assert bd["flow_encoder_cache_bytes"] == expected_fe
    assert bd["flow_decoder_cache_bytes"] == expected_fd
    assert bd["noise_table_bytes"] == expected_noise
    assert bd["vocoder_buffer_bytes"] == expected_voc
    expected_non_primary = expected_tts + expected_ae + expected_fe + expected_fd + expected_noise + expected_voc
    assert bd["non_primary_kv_bytes"] == expected_non_primary
    assert bd["total_bytes"] == expected_llm + expected_non_primary


def test_duplex_budget_synthetic_all_seven_components_and_scaling():
    topo, graphs = _make_duplex_fixture()
    gfn = lambda n: graphs[n]
    decls = kv_declarations(topo)
    assert set(decls.keys()) == {"llm.model", "tts.model"}

    bd0 = duplex_session_state_bytes(topo, gfn, _itemsize)
    _verify_seven_component_formulas(topo, gfn, bd0)

    # Verify ref_mel_frames shifts att_time = r + attention_tail_frames
    bd_ref = duplex_session_state_bytes(topo, gfn, _itemsize, ref_mel_frames=50)
    _verify_seven_component_formulas(topo, gfn, bd_ref, ref_mel_frames=50)
    assert bd_ref["flow_encoder_cache_bytes"] > bd0["flow_encoder_cache_bytes"]
    assert bd_ref["flow_decoder_cache_bytes"] > bd0["flow_decoder_cache_bytes"]

    # Verify n_timesteps scales flow_decoder_cache_bytes linearly (2 * n_timesteps)
    bd_half_steps = duplex_session_state_bytes(topo, gfn, _itemsize, n_timesteps=5)
    _verify_seven_component_formulas(topo, gfn, bd_half_steps, n_timesteps=5)
    assert bd0["flow_decoder_cache_bytes"] == 2 * bd_half_steps["flow_decoder_cache_bytes"]


def test_duplex_budget_real_minicpm_all_seven_components():
    _, _, topo, gfn = _load_minicpm()
    decls = kv_declarations(topo)
    assert "llm.model" in decls and "tts.model" in decls
    bd = duplex_session_state_bytes(topo, gfn, _itemsize)
    _verify_seven_component_formulas(topo, gfn, bd)
    assert bd["tts_kv_bytes"] > 0
    assert bd["audio_encoder_kv_bytes"] > 0
    assert bd["flow_encoder_cache_bytes"] > 0
    assert bd["flow_decoder_cache_bytes"] > 0
    assert bd["noise_table_bytes"] > 0
    assert bd["vocoder_buffer_bytes"] > 0


def test_duplex_window_modes_and_half_duplex():
    from neurobrix.core.config.duplex_contract import read_duplex_contract

    topo, graphs = _make_duplex_fixture()
    gfn = lambda n: graphs[n]
    duplex = read_duplex_contract(topo)
    llm_entry = kv_declarations(topo)["llm.model"]

    assert duplex_window_tokens(duplex, llm_entry, window_mode="off") == 40960
    assert duplex_window_tokens(duplex, llm_entry, window_mode="off", max_context=8192) == 8192
    assert duplex_window_tokens(duplex, llm_entry, window_mode="basic", prompt_margin=10) == 4000 + 20 + 10
    assert duplex_window_tokens(duplex, llm_entry, window_mode="context", prompt_margin=4) == 60 * (20 + 4) + 512
    assert duplex_window_tokens(duplex, llm_entry, half_duplex=True) == 2048 + 64
    assert duplex_window_tokens(duplex, llm_entry, half_duplex=True, prompt_margin=120) == 2048 + 120

    bd_off = duplex_session_state_bytes(topo, gfn, _itemsize, window_mode="off")
    bd_basic = duplex_session_state_bytes(topo, gfn, _itemsize, window_mode="basic")
    bd_ctx = duplex_session_state_bytes(topo, gfn, _itemsize, window_mode="context")
    bd_half = duplex_session_state_bytes(topo, gfn, _itemsize, half_duplex=True)

    assert bd_basic["llm_window_tokens"] < bd_off["llm_window_tokens"]
    assert bd_ctx["llm_window_tokens"] < bd_off["llm_window_tokens"]
    assert bd_half["llm_window_tokens"] < bd_off["llm_window_tokens"]
    assert bd_basic["non_primary_kv_bytes"] == bd_off["non_primary_kv_bytes"]

    with pytest.raises(ValueError, match="unsupported duplex window mode"):
        duplex_window_tokens(duplex, llm_entry, window_mode="bogus")

    no_win_entry = dict(llm_entry, window=0)
    with pytest.raises(StateUndeclared, match="window mode is 'off'"):
        duplex_window_tokens(duplex, no_win_entry, window_mode="off", max_context=None)


def test_duplex_budget_refusals_missing_tts_and_stream_inputs():
    topo, graphs = _make_duplex_fixture()
    gfn = lambda n: graphs[n]

    # Removing state["tts.model"] raises StateUndeclared
    topo_no_tts = copy.deepcopy(topo)
    del topo_no_tts["state"]["tts.model"]
    with pytest.raises(StateUndeclared, match="tts.model"):
        duplex_session_state_bytes(topo_no_tts, gfn, _itemsize)

    # Removing any required *_stream input raises ContractRefusal
    required_checks = [
        ("apm_stream", "key_cache"),
        ("flow_encoder_stream", "att_cache"),
        ("flow_encoder_stream", "cnn_cache"),
        ("flow_dit_stream", "att_cache"),
        ("flow_dit_stream", "cnn_cache"),
        ("hift_stream", "cache_source"),
    ]
    for comp, input_name in required_checks:
        broken_graphs = copy.deepcopy(graphs)
        broken_graphs[comp]["tensors"] = {
            k: v for k, v in broken_graphs[comp]["tensors"].items()
            if v.get("input_name") != input_name
        }
        with pytest.raises(ContractRefusal, match=input_name):
            duplex_session_state_bytes(topo, lambda n, bg=broken_graphs: bg[n], _itemsize)


def _check_flow_bindings_branch(flow_bindings_cls, tmp_path: Path):
    topo, graphs = _make_duplex_fixture(tmp_path)
    fb = flow_bindings_cls(topo, tmp_path)
    ic = SimpleNamespace(resolved={"global.duplex": True})

    expected_keys = {
        "apm_stream": {"sym_b": 1, "sym_t": 107, "sym_s": 54, "sym_pos": 1500},
        "flow_encoder_stream": {"sym_b": 1, "sym_tok": 28, "sym_att": 100},
        "flow_dit_stream": {"sym_b": 2, "sym_m": 50, "sym_att": 100},
        "hift_stream": {"sym_b": 1, "sym_mel": 58, "sym_src": 3840},
    }
    for comp, want in expected_keys.items():
        got = fb._duplex_stream_bindings(comp, graphs[comp], ic)
        for sym, val in want.items():
            assert got.get(sym) == val, f"{comp}: expected {sym}={val}, got {got}"


def test_flow_bindings_duplex_stream_triton(tmp_path):
    from neurobrix.triton.prism.flow_bindings import FlowBindings as TritonFlowBindings
    _check_flow_bindings_branch(TritonFlowBindings, tmp_path)


@REQUIRES_TORCH
def test_flow_bindings_duplex_stream_pytorch(tmp_path):
    from neurobrix.pytorch.prism.flow_bindings import FlowBindings as PyTorchFlowBindings
    _check_flow_bindings_branch(PyTorchFlowBindings, tmp_path)


def _check_prism_solver_duplex(solver_cls, tmp_path: Path):
    topo, graphs = _make_duplex_fixture(tmp_path)

    class _FakeContainer:
        cache_path = str(tmp_path)
        name = "synthetic_duplex"

        def load_topology(self):
            return topo

        def load_graph(self, comp: str):
            return graphs[comp]

    from neurobrix.core.state.price import prompt_margin_of
    container = _FakeContainer()
    defaults = {"max_tokens": 256}
    pm = prompt_margin_of(container, defaults)
    bd_off = duplex_session_state_bytes(topo, lambda n: graphs[n], _itemsize, llm_dtype="bfloat16", window_mode="off", prompt_margin=pm)
    bd_basic = duplex_session_state_bytes(topo, lambda n: graphs[n], _itemsize, llm_dtype="bfloat16", window_mode="basic", prompt_margin=pm)
    non_primary = int(bd_off["non_primary_kv_bytes"])
    assert non_primary > 0

    def _make_solver(resolved: Dict[str, Any]):
        s = solver_cls()
        s._mode = "triton"
        s._input_config = SimpleNamespace(
            resolved=resolved,
            max_context=None,
            kv_quant="none",
            decode_tokens=None,
            seq_len=0,
        )
        s._serve_mode = True
        s._serve_requested = True
        s._flow_topology = lambda _c: topo
        s._read_defaults = lambda _c: defaults
        s._run_dtype = lambda _comp: "bfloat16"
        return s

    s_plain = _make_solver({})
    s_duplex_off = _make_solver({"global.duplex": True})
    s_duplex_basic = _make_solver({"global.duplex": True, "global.duplex_window": "basic"})

    # 1. _estimate_kv_cache_bytes and _kv_min_bytes increase by exact non_primary_kv_bytes
    assert s_duplex_off._estimate_kv_cache_bytes(container) - s_plain._estimate_kv_cache_bytes(container) == non_primary
    assert s_duplex_off._kv_min_bytes(container) - s_plain._kv_min_bytes(container) == non_primary

    # 2. _compute_kv_cache_plan reserves duplex_state_bytes and caps max_cache_len under "basic"
    huge_vram = 24 * 1024 * 1024 * 1024
    plan_plain = s_plain._compute_kv_cache_plan(container, huge_vram)
    plan_off = s_duplex_off._compute_kv_cache_plan(container, huge_vram)
    plan_basic = s_duplex_basic._compute_kv_cache_plan(container, huge_vram)

    assert plan_plain is not None and plan_off is not None and plan_basic is not None
    assert plan_plain.duplex_state_bytes == 0
    assert plan_off.duplex_state_bytes == non_primary
    assert plan_basic.duplex_state_bytes == non_primary
    assert plan_off.memory_bytes == plan_plain.memory_bytes + non_primary
    assert plan_basic.max_cache_len <= bd_basic["llm_window_tokens"]
    assert plan_basic.max_cache_len < plan_off.max_cache_len
    assert plan_basic.max_context == bd_basic["llm_window_tokens"]


def test_prism_solver_duplex_budget_triton(tmp_path):
    from neurobrix.triton.prism.solver import PrismSolver as TritonPrismSolver
    _check_prism_solver_duplex(TritonPrismSolver, tmp_path)


@REQUIRES_TORCH
def test_prism_solver_duplex_budget_pytorch(tmp_path):
    from neurobrix.pytorch.prism.solver import PrismSolver as PyTorchPrismSolver
    _check_prism_solver_duplex(PyTorchPrismSolver, tmp_path)
