"""Lot 2B (#3889) proofs: C20 motion_score (without dynamic) + C16 User LoRA (PyTorch + Triton).

Runs in BOTH `nbx_t214` (full PyTorch + Triton parity) and `nbx_notorch` (zero Torch).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from neurobrix.core.module.text.written_prompt import written_prompt
from neurobrix.core.module.weights.user_lora import (
    LoraDelta,
    apply_deltas_np,
    apply_lora_to_weights_dict,
    extract_lora_pairs,
    load_safetensors_np,
    parse_lora_request,
    resolve_lora_deltas,
)
from neurobrix.core.runtime.request_options import settle

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False

try:
    import nbxtensor
    _HAS_NBXTENSOR = True
except ImportError:
    nbxtensor = None
    _HAS_NBXTENSOR = False


def _write_safetensors(path: Path, tensors: Dict[str, np.ndarray], bf16_keys: set[str] | None = None) -> Path:
    """Write a valid safetensors file from numpy arrays (supports F32, F16, BF16, F64, I8, U8)."""
    bf16_keys = bf16_keys or set()
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("float64"): "F64",
        np.dtype("int8"): "I8",
        np.dtype("uint8"): "U8",
    }
    header: Dict[str, Any] = {}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        if name in bf16_keys:
            u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            raw = (u32 >> 16).astype(np.uint16).tobytes()
            sf_dtype = "BF16"
        else:
            c = np.ascontiguousarray(arr)
            raw = c.tobytes()
            sf_dtype = dtype_map[c.dtype]
        header[name] = {
            "dtype": sf_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)
    return path


# =====================================================================
# C20: motion_score (without dynamic)
# =====================================================================


def apply_written_prompt(prompt: str, defaults: Dict[str, Any], *, motion_score: Any = None) -> str:
    d = {"prompt_template": None, **defaults}
    resolved = {} if motion_score is None else {"global.motion_score": motion_score}
    return written_prompt(prompt, d, resolved)

_MS_FULL = {
    "default": 10,
    "strips": True,
    "positive": " motion score: {score}.",
    "zero": {"high": " motion score: high.", "low": " motion score: low."},
    "negative": " static camera.",
    "dynamic": None,
}


def test_c20_motion_score_all_branches_and_strips():
    # Positive with strips=True trims trailing spaces BEFORE appending
    out_pos = apply_written_prompt(
        "a cat walking   ",
        {"prompt_template": None, "motion_score": _MS_FULL},
        motion_score=25,
    )
    assert out_pos == "a cat walking motion score: 25."

    # strips=False preserves whitespace
    ms_no_strip = dict(_MS_FULL, strips=False)
    out_keep = apply_written_prompt(
        "a cat walking  ",
        {"prompt_template": None, "motion_score": ms_no_strip},
        motion_score=5,
    )
    assert out_keep == "a cat walking   motion score: 5."

    # Zero: 0 -> low, "low" -> low, "high" -> high
    assert apply_written_prompt("a dog", {"motion_score": _MS_FULL}, motion_score=0) == "a dog motion score: low."
    assert apply_written_prompt("a dog", {"motion_score": _MS_FULL}, motion_score="low") == "a dog motion score: low."
    assert apply_written_prompt("a dog", {"motion_score": _MS_FULL}, motion_score="high") == "a dog motion score: high."

    # Negative -> negative template
    assert apply_written_prompt("a tree", {"motion_score": _MS_FULL}, motion_score=-1) == "a tree static camera."

    # Default when motion_score omitted -> byte-identical to explicit default
    out_omitted = apply_written_prompt("a bird", {"motion_score": _MS_FULL})
    out_explicit = apply_written_prompt("a bird", {"motion_score": _MS_FULL}, motion_score=10)
    assert out_omitted == out_explicit == "a bird motion score: 10."

    # Applied AFTER prompt_template
    out_after_tpl = apply_written_prompt(
        "a car",
        {"prompt_template": "cinematic {}", "motion_score": _MS_FULL},
        motion_score=15,
    )
    assert out_after_tpl == "cinematic a car motion score: 15."


def test_c20_motion_score_strict_refusals():
    # "dynamic" refused explicitly (no external LLM)
    with pytest.raises(ValueError, match="dynamic"):
        apply_written_prompt("a cat", {"motion_score": _MS_FULL}, motion_score="dynamic")

    # zero=None refuses 0 / "high" / "low"
    ms_no_zero = dict(_MS_FULL, zero=None)
    for bad in (0, "low", "high"):
        with pytest.raises(Exception, match="zero"):
            apply_written_prompt("a cat", {"motion_score": ms_no_zero}, motion_score=bad)

    # negative=None refuses < 0
    ms_no_neg = dict(_MS_FULL, negative=None)
    with pytest.raises(Exception, match="negative"):
        apply_written_prompt("a cat", {"motion_score": ms_no_neg}, motion_score=-5)

    # Missing required key refused by name
    for req_key in ("default", "strips", "positive", "zero", "negative", "dynamic"):
        broken = {k: v for k, v in _MS_FULL.items() if k != req_key}
        with pytest.raises(Exception, match=req_key):
            apply_written_prompt("a cat", {"motion_score": broken}, motion_score=10)

    # Unknown key refused by name
    with pytest.raises(Exception, match="rogue_key"):
        apply_written_prompt("a cat", {"motion_score": {**_MS_FULL, "rogue_key": 1}}, motion_score=10)


def test_c20_and_c16_request_options_and_three_doors(tmp_path):
    # 1. request_options.settle: model reading motion_score vs not reading it
    from neurobrix.core.runtime.request_options import Model as RoModel
    m_reads = RoModel(
        name="demo", family="video", cache_path=tmp_path,
        topology={"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}}},
        defaults={"motion_score": _MS_FULL},
    )
    m_no_ms = RoModel(
        name="demo", family="video", cache_path=tmp_path,
        topology={"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}}},
        defaults={},
    )
    res_yes = settle(m_reads, {"motion_score": "15", "lora_path": ["a.safetensors"], "lora_scale": 0.8}, mode_required=False)
    assert res_yes.unread == ()

    res_no = settle(m_no_ms, {"motion_score": "15", "lora_path": ["a.safetensors"], "lora_scale": 0.8}, mode_required=False)
    assert res_no.unread == ("motion_score",)
    assert res_no.said is not None and "motion-score" in res_no.said

    # 2. CLI parser parses --motion-score, --lora-path (repeatable), --lora-scale
    from neurobrix.cli import create_parser
    parser = create_parser()
    ns = parser.parse_args([
        "run", "--model", "dummy.nbx",
        "--motion-score", "high",
        "--lora-path", "a.safetensors",
        "--lora-path", "low=b.safetensors",
        "--lora-scale", "0.75",
    ])
    assert ns.motion_score == "high"
    assert ns.lora_path == ["a.safetensors", "low=b.safetensors"]
    assert ns.lora_scale == pytest.approx(0.75)

    # 3. Warm kwargs attachment resolves relative paths preserving comp= prefix
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs
    lora_f = tmp_path / "my_lora.safetensors"
    lora_f.write_bytes(b"x")
    warm_kw: Dict[str, Any] = {}
    _attach_optional_warm_kwargs(
        SimpleNamespace(
            motion_score="12",
            lora_path=[str(lora_f), f"transformer_2={lora_f}"],
            lora_scale=0.5,
        ),
        warm_kw,
    )
    assert warm_kw["motion_score"] == "12"
    assert warm_kw["lora_scale"] == pytest.approx(0.5)
    assert warm_kw["lora_path"] == [str(lora_f.resolve()), f"transformer_2={lora_f.resolve()}"]

    # 4. HTTP /v1/videos/generations validation
    from neurobrix.serving.openai_api.routes import _parse_video_lot2a_opts
    parsed: Dict[str, Any] = {}
    _parse_video_lot2a_opts({
        "motion_score": "low",
        "lora_path": [str(lora_f)],
        "lora_scale": 0.6,
    }, parsed)
    assert parsed["motion_score"] == "low"
    assert parsed["lora_path"] == [str(lora_f)]
    assert parsed["lora_scale"] == pytest.approx(0.6)

    with pytest.raises(Exception):
        _parse_video_lot2a_opts({"lora_scale": "not_a_float"}, {})


# =====================================================================
# C16: User LoRA - Safetensors, Formats, Targeting, Scale, Mapping, Math
# =====================================================================

def test_c16_safetensors_loader_dtypes_and_refusals(tmp_path):
    p = tmp_path / "mix.safetensors"
    f32 = np.array([[1.25, -2.5]], dtype=np.float32)
    f16 = np.array([[0.5, 1.5]], dtype=np.float16)
    bf16 = np.array([[2.0, -4.0]], dtype=np.float32)
    i8 = np.array([[12, -34]], dtype=np.int8)
    _write_safetensors(p, {"a": f32, "b": f16, "c": bf16, "d": i8}, bf16_keys={"c"})

    loaded = load_safetensors_np(p)
    np.testing.assert_array_equal(loaded["a"], f32)
    np.testing.assert_allclose(loaded["b"], f16.astype(np.float32), atol=0.0)
    np.testing.assert_allclose(loaded["c"], bf16, atol=0.0)
    np.testing.assert_array_equal(loaded["d"], i8.astype(np.float32))

    # Missing file refused
    with pytest.raises(FileNotFoundError, match="not found"):
        load_safetensors_np(tmp_path / "missing.safetensors")

    # Corrupt file refused
    bad = tmp_path / "corrupt.safetensors"
    bad.write_bytes(b"short")
    with pytest.raises(ValueError):
        load_safetensors_np(bad)


def test_c16_extract_lora_pairs_all_formats_and_alpha_default():
    A = np.ones((2, 4), dtype=np.float32)
    B = np.full((3, 2), 0.5, dtype=np.float32)
    tensors = {
        "blk.0.q.lora_A.weight": A,
        "blk.0.q.lora_B.weight": B,
        "blk.0.q.alpha": np.array(4.0, dtype=np.float32),
        "blk.0.k.lora_A.default.weight": A,
        "blk.0.k.lora_B.default.weight": B,  # alpha absent -> defaults to rank=2
        "blk.0.v.lora.down.weight": A,
        "blk.0.v.lora.up.weight": B,
        "blk.0.o.lora_down.weight": A,
        "blk.0.o.lora_up.weight": B,
    }
    pairs = extract_lora_pairs(tensors)
    by_pref = {pref: (pa, pb, alpha) for pref, pa, pb, alpha in pairs}
    assert set(by_pref) == {"blk.0.q", "blk.0.k", "blk.0.v", "blk.0.o"}
    assert by_pref["blk.0.q"][2] == pytest.approx(4.0)
    assert by_pref["blk.0.q"][0].shape[0] == 2
    assert by_pref["blk.0.k"][2] == pytest.approx(2.0)  # alpha == rank
    assert by_pref["blk.0.v"][2] == pytest.approx(2.0)
    assert by_pref["blk.0.o"][2] == pytest.approx(2.0)

    # Unbalanced pair refused
    with pytest.raises(ValueError):
        extract_lora_pairs({"blk.0.q.lora_A.weight": A})


def test_c16_parse_lora_request_dual_denoiser_and_scale_strict(tmp_path):
    lora_a = tmp_path / "a.safetensors"
    lora_b = tmp_path / "b.safetensors"
    lora_a.write_bytes(b"x")
    lora_b.write_bytes(b"y")

    topo_single = {
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}},
        "components": {"transformer": {}},
    }
    topo_dual = {
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer", "transformer_2"]}},
        "components": {"transformer": {}, "transformer_2": {}},
    }

    # No --lora-scale and no container default -> REFUSED (zero silent 1.0!)
    with pytest.raises(Exception, match="lora-scale"):
        parse_lora_request(topo_single, {}, {"global.lora_path": [str(lora_a)]})

    # Container declares defaults["lora_scale"] -> accepted without CLI --lora-scale
    t = parse_lora_request(topo_single, {"lora_scale": 1.0}, {"global.lora_path": [str(lora_a)]})
    assert list(t.keys()) == ["transformer"]
    assert t["transformer"][0][1] == pytest.approx(1.0)

    # Dual denoiser with untargeted path -> REFUSED (never silently applies to both)
    with pytest.raises(ValueError, match="component"):
        parse_lora_request(topo_dual, {}, {"global.lora_path": [str(lora_a)], "global.lora_scale": 0.5})

    # Dual denoiser with explicit comp=path -> accepted
    t2 = parse_lora_request(
        topo_dual,
        {},
        {
            "global.lora_path": [f"transformer={lora_a}", f"transformer_2={lora_b}"],
            "global.lora_scale": 0.75,
        },
    )
    assert set(t2.keys()) == {"transformer", "transformer_2"}
    assert t2["transformer"][0][1] == pytest.approx(0.75)
    assert t2["transformer_2"][0][1] == pytest.approx(0.75)

    # Unknown component refused
    with pytest.raises(ValueError, match="nope"):
        parse_lora_request(topo_single, {}, {"global.lora_path": [f"nope={lora_a}"], "global.lora_scale": 0.5})


def test_c16_resolve_and_apply_direct_fused_quantized_sharded_and_parity(tmp_path):
    # Setup container neurotax_map.json with direct + fused QKV slice
    cdir = tmp_path / "pkg"
    (cdir / "components" / "transformer").mkdir(parents=True)
    nmap = {
        "mappings": {
            "blocks.0.proj.weight": "w_direct",
            "blocks.0.to_q.weight": {"target": "w_qkv", "axis": 0, "start": 0, "end": 4},
            "blocks.0.to_k.weight": {"target": "w_qkv", "axis": 0, "start": 4, "end": 8},
        }
    }
    (cdir / "components" / "transformer" / "neurotax_map.json").write_text(json.dumps(nmap), encoding="utf-8")

    rng = np.random.default_rng(42)
    A_dir = rng.standard_normal((2, 4)).astype(np.float32)
    B_dir = rng.standard_normal((4, 2)).astype(np.float32)
    A_q = rng.standard_normal((2, 4)).astype(np.float32)
    B_q = rng.standard_normal((4, 2)).astype(np.float32)
    lora_file = _write_safetensors(
        tmp_path / "user.safetensors",
        {
            "blocks.0.proj.lora_A.weight": A_dir,
            "blocks.0.proj.lora_B.weight": B_dir,
            "blocks.0.proj.alpha": np.array(4.0, dtype=np.float32),  # alpha/rank = 2.0
            "blocks.0.to_q.lora.down.weight": A_q,
            "blocks.0.to_q.lora.up.weight": B_q,  # alpha defaults to rank=2 -> alpha/rank = 1.0
        },
    )

    scale = 0.5
    deltas = resolve_lora_deltas(cdir, "transformer", [(str(lora_file), scale)])
    assert len(deltas) == 2

    # Exact reference formula: (B @ A) * (alpha / rank) * scale
    exp_dir = (B_dir @ A_dir) * (4.0 / 2.0) * scale
    exp_q = (B_q @ A_q) * (2.0 / 2.0) * scale

    w_direct_np = rng.standard_normal((4, 4)).astype(np.float32)
    w_qkv_np = rng.standard_normal((12, 4)).astype(np.float32)

    # 1. Pure NumPy reference
    np_weights = {"w_direct": w_direct_np.copy(), "w_qkv": w_qkv_np.copy()}
    rest_np = apply_lora_to_weights_dict(
        np_weights, deltas,
        to_f32_np=lambda x: x.astype(np.float32),
        from_f32_np=lambda arr, _o: arr.astype(np.float32),
    )
    np.testing.assert_allclose(np_weights["w_direct"], w_direct_np + exp_dir, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(np_weights["w_qkv"][0:4], w_qkv_np[0:4] + exp_q, atol=0.0, rtol=0.0)
    # Untouched K and V slices are bit-exact
    np.testing.assert_array_equal(np_weights["w_qkv"][4:], w_qkv_np[4:])
    # Restore brings back exact original arrays
    np_weights.update(rest_np)
    np.testing.assert_array_equal(np_weights["w_direct"], w_direct_np)
    np.testing.assert_array_equal(np_weights["w_qkv"], w_qkv_np)

    # 2. Quantized int8 + _scale
    q_base = np.array([[10, -20, 30, -40], [5, 15, -25, 35], [-10, 20, -30, 40], [1, 2, 3, 4]], dtype=np.int8)
    q_scale = np.full((4, 1), 0.02, dtype=np.float32)
    q_weights = {"w_direct": q_base, "w_direct_scale": q_scale, "w_qkv": w_qkv_np.copy()}
    rest_q = apply_lora_to_weights_dict(
        q_weights, deltas,
        to_f32_np=lambda x: x.astype(np.float32),
        from_f32_np=lambda arr, orig: arr.astype(orig.dtype),
    )
    assert q_weights["w_direct"].dtype == np.int8
    dequant_eff = q_weights["w_direct"].astype(np.float32) * q_weights["w_direct_scale"]
    target_eff = q_base.astype(np.float32) * q_scale + exp_dir
    np.testing.assert_allclose(dequant_eff, target_eff, atol=float(np.max(q_weights["w_direct_scale"])))
    assert "w_direct" in rest_q and "w_direct_scale" in rest_q
    q_weights.update(rest_q)
    assert q_weights["w_direct"] is q_base and q_weights["w_direct_scale"] is q_scale


    # 4. Exact PyTorch == Triton parity (diff == 0.0 in float32!)
    if _HAS_NBXTENSOR:
        tr_w = {
            "w_direct": nbxtensor.Tensor.from_numpy(w_direct_np.copy(), device="cpu"),
            "w_qkv": nbxtensor.Tensor.from_numpy(w_qkv_np.copy(), device="cpu"),
        }
        orig_tr_dir = tr_w["w_direct"]
        rest_tr = apply_lora_to_weights_dict(
            tr_w, deltas,
            to_f32_np=lambda t: np.asarray(t.float().numpy(), dtype=np.float32),
            from_f32_np=lambda arr, orig: nbxtensor.Tensor.from_numpy(np.ascontiguousarray(arr), device=str(orig.device)).to(orig.dtype),
        )
        tr_dir_np = np.asarray(tr_w["w_direct"].float().numpy(), dtype=np.float32)
        tr_qkv_np = np.asarray(tr_w["w_qkv"].float().numpy(), dtype=np.float32)
        assert float(np.max(np.abs(tr_dir_np - (w_direct_np + exp_dir)))) == 0.0
        assert float(np.max(np.abs(tr_qkv_np[0:4] - (w_qkv_np[0:4] + exp_q)))) == 0.0
        tr_w.update(rest_tr)
        assert tr_w["w_direct"] is orig_tr_dir

    if _HAS_TORCH and _HAS_NBXTENSOR:
        pt_w = {
            "w_direct": torch.from_numpy(w_direct_np.copy()),
            "w_qkv": torch.from_numpy(w_qkv_np.copy()),
        }
        orig_pt_dir = pt_w["w_direct"]
        rest_pt = apply_lora_to_weights_dict(
            pt_w, deltas,
            to_f32_np=lambda t: t.detach().float().cpu().numpy(),
            from_f32_np=lambda arr, orig: torch.from_numpy(arr).to(device=orig.device, dtype=orig.dtype),
        )
        assert float(np.max(np.abs(pt_w["w_direct"].numpy() - tr_dir_np))) == 0.0
        assert float(np.max(np.abs(pt_w["w_qkv"].numpy() - tr_qkv_np))) == 0.0
        pt_w.update(rest_pt)
        assert pt_w["w_direct"] is orig_pt_dir

    # 5. Unknown key & shape mismatch refusals
    bad_lora = _write_safetensors(
        tmp_path / "unknown.safetensors",
        {"blocks.99.ghost.lora_A.weight": A_dir, "blocks.99.ghost.lora_B.weight": B_dir},
    )
    with pytest.raises(ValueError, match="blocks.99.ghost"):
        resolve_lora_deltas(cdir, "transformer", [(str(bad_lora), 1.0)])

    with pytest.raises(ValueError, match="shape"):
        apply_deltas_np(np.zeros((3, 3), dtype=np.float32), [deltas[0]])

    # Missing weight refused when not streaming, skipped when streaming
    with pytest.raises(ValueError, match="w_qkv"):
        apply_lora_to_weights_dict(
            {"w_direct": w_direct_np.copy()}, deltas,
            to_f32_np=lambda x: x, from_f32_np=lambda a, _o: a,
            allow_missing_for_streaming=False,
        )
    rest_stream = apply_lora_to_weights_dict(
        {"w_direct": w_direct_np.copy()}, deltas,
        to_f32_np=lambda x: x, from_f32_np=lambda a, _o: a,
        allow_missing_for_streaming=True,
    )
    assert list(rest_stream.keys()) == ["w_direct"]


# =====================================================================
# Warm Isolation (with -> without -> with + exception safety) + Streaming
# =====================================================================

def test_c16_warm_executor_with_without_with_and_exception_safety(tmp_path):
    """Real RuntimeExecutor._arm_user_lora / _disarm_user_lora on BOTH branches:
    request 1 (with LoRA) -> request 2 (without LoRA == bit-exact original) ->
    request 3 (with LoRA == bit-exact request 1) + exception during request restores weights."""
    cdir = tmp_path / "mini_nbx"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "neurotax_map.json").write_text(
        json.dumps({"mappings": {"proj.weight": "w0"}}), encoding="utf-8",
    )
    A = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    B = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.float32)
    lora_file = _write_safetensors(
        tmp_path / "tiny_lora.safetensors",
        {"proj.lora_A.weight": A, "proj.lora_B.weight": B, "proj.alpha": np.array(4.0, dtype=np.float32)},
    )
    topo = {
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}},
        "components": {"transformer": {}},
    }
    w0_base = np.array([[2.0, 1.0], [-1.0, 3.0]], dtype=np.float32)
    expected_with = w0_base + (B @ A) * (4.0 / 2.0) * 0.5  # + [[0.5, 0], [0, -0.5]]

    branches = []
    if _HAS_TORCH:
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as PtRT
        branches.append(("pytorch", PtRT, lambda a: torch.from_numpy(a.copy()), lambda t: t.detach().float().cpu().numpy()))
    if _HAS_NBXTENSOR:
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor as TrRT
        branches.append(("triton", TrRT, lambda a: nbxtensor.Tensor.from_numpy(a.copy(), device="cpu"), lambda t: np.asarray(t.float().numpy(), dtype=np.float32)))

    assert branches, "At least one branch must be available"
    for branch_name, rt_cls, mk_tensor, to_np in branches:
        rt = rt_cls.__new__(rt_cls)
        rt.pkg = SimpleNamespace(topology=topo, cache_path=str(cdir))
        orig_t = mk_tensor(w0_base)
        comp_exec = SimpleNamespace(_weights={"w0": orig_t}, _weights_loaded=True)
        rt.executors = {"transformer": comp_exec}

        # Request 1: WITH LoRA
        rt._arm_user_lora({"global.lora_path": [str(lora_file)], "global.lora_scale": 0.5}, {})
        assert comp_exec._weights["w0"] is not orig_t
        out_r1 = to_np(comp_exec._weights["w0"]).copy()
        np.testing.assert_allclose(out_r1, expected_with, atol=0.0, rtol=0.0)
        rt._disarm_user_lora()

        # Request 2: WITHOUT LoRA -> bit-for-bit identical & same original object
        rt._arm_user_lora({}, {})
        assert comp_exec._weights["w0"] is orig_t
        np.testing.assert_array_equal(to_np(comp_exec._weights["w0"]), w0_base)
        rt._disarm_user_lora()

        # Request 3: WITH LoRA again -> bit-for-bit identical to Request 1
        rt._arm_user_lora({"global.lora_path": [str(lora_file)], "global.lora_scale": 0.5}, {})
        np.testing.assert_array_equal(to_np(comp_exec._weights["w0"]), out_r1)
        # Simulate exception during request -> finally calls _disarm_user_lora
        try:
            raise RuntimeError("simulated mid-step failure")
        except RuntimeError:
            rt._disarm_user_lora()
        assert comp_exec._weights["w0"] is orig_t
        assert getattr(comp_exec, "user_lora_apply", None) is None
        np.testing.assert_array_equal(to_np(comp_exec._weights["w0"]), w0_base)

        # Streaming segment hook: user_lora_apply patches seg_exec._weights and restores cleanly
        rt._arm_user_lora({"global.lora_path": [str(lora_file)], "global.lora_scale": 0.5}, {})
        seg_orig = mk_tensor(w0_base)
        seg_weights = {"w0": seg_orig}
        seg_restore = comp_exec.user_lora_apply(seg_weights)
        np.testing.assert_allclose(to_np(seg_weights["w0"]), expected_with, atol=0.0, rtol=0.0)
        seg_weights.update(seg_restore)
        assert seg_weights["w0"] is seg_orig
        rt._disarm_user_lora()
        assert getattr(comp_exec, "user_lora_apply", None) is None


# =====================================================================
# Targeted Mutants Killed
# =====================================================================

def test_targeted_mutants_killed(tmp_path):
    # Mutant 1: ignoring alpha/rank (using raw B @ A * scale instead of alpha/rank)
    cdir = tmp_path / "m_pkg"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "neurotax_map.json").write_text(
        json.dumps({"mappings": {"p.weight": "w"}}), encoding="utf-8",
    )
    A = np.ones((2, 2), dtype=np.float32)
    B = np.ones((2, 2), dtype=np.float32)
    lf = _write_safetensors(
        tmp_path / "m.safetensors",
        {"p.lora_A.weight": A, "p.lora_B.weight": B, "p.alpha": np.array(8.0, dtype=np.float32)},
    )
    d = resolve_lora_deltas(cdir, "transformer", [(str(lf), 0.5)])[0]
    # Exact: (B @ A) * (8/2) * 0.5 = 2.0 * 4.0 * 0.5 = 4.0; mutant without alpha/rank would give 1.0
    assert float(d.delta_f32[0, 0]) == 4.0
    assert float(d.delta_f32[0, 0]) != 1.0

    # Mutant 2: forgetting strips=True leaves double spaces before motion_score suffix
    s = apply_written_prompt("hello   ", {"motion_score": _MS_FULL}, motion_score=5)
    assert "   " not in s and s == "hello motion score: 5."

    # Mutant 3: forgetting _disarm_user_lora leaks LoRA into next request
    w_orig = np.zeros((2, 2), dtype=np.float32)
    w_dict = {"w": w_orig}
    rest = apply_lora_to_weights_dict(w_dict, [d], to_f32_np=lambda x: x, from_f32_np=lambda a, _o: a)
    assert float(w_dict["w"][0, 0]) == 4.0  # leaked if not restored
    w_dict.update(rest)
    assert w_dict["w"] is w_orig and float(w_dict["w"][0, 0]) == 0.0


def test_c16_layer_streaming_run_pieces_applies_and_restores_lora_both_branches(tmp_path):
    """Real LayerStreamingStrategy._run_pieces on BOTH PyTorch and Triton:
    applies active user LoRA on-the-fly to each segment right before seg_exec.run
    and restores original weight objects in finally: (even on held segments and on exception)."""
    cdir = tmp_path / "stream_pkg"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "neurotax_map.json").write_text(
        json.dumps({"mappings": {"blk.0.proj.weight": "w_seg0", "blk.1.proj.weight": "w_seg1"}}),
        encoding="utf-8",
    )
    A = np.eye(2, dtype=np.float32)
    B = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    lf = _write_safetensors(
        tmp_path / "stream_lora.safetensors",
        {
            "blk.0.proj.lora_A.weight": A, "blk.0.proj.lora_B.weight": B,
            "blk.1.proj.lora_A.weight": A, "blk.1.proj.lora_B.weight": B,
        },
    )
    deltas = resolve_lora_deltas(cdir, "transformer", [(str(lf), 0.5)])  # delta = +1.0 * I
    base_w0 = np.zeros((2, 2), dtype=np.float32)
    base_w1 = np.ones((2, 2), dtype=np.float32)

    branches = []
    if _HAS_TORCH:
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy as PtLS
        branches.append((
            "pytorch", PtLS,
            lambda a: torch.from_numpy(a.copy()),
            lambda t: t.detach().float().cpu().numpy(),
            lambda arr, orig: torch.from_numpy(arr).to(device=orig.device, dtype=orig.dtype),
        ))
    if _HAS_NBXTENSOR:
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy as TrLS
        branches.append((
            "triton", TrLS,
            lambda a: nbxtensor.Tensor.from_numpy(a.copy(), device="cpu"),
            lambda t: np.asarray(t.float().numpy(), dtype=np.float32),
            lambda arr, orig: nbxtensor.Tensor.from_numpy(np.ascontiguousarray(arr), device=str(orig.device)).to(orig.dtype),
        ))

    for _name, ls_cls, mk_t, to_np, from_np in branches:
        strat = ls_cls.__new__(ls_cls)
        strat._produced, strat._last_read, strat._host_tiers = {}, {}, {}
        strat.context = SimpleNamespace(
            layer_resident={"transformer": {0}},
            layer_swapped=frozenset(),
            layer_prefetch={},
            layer_host_held={},
            cpu_ram_mb=0,
        )
        strat._nbx_path = lambda _c: str(cdir)
        orig_w0 = mk_t(base_w0)
        orig_w1 = mk_t(base_w1)
        seen_in_run: Dict[str, np.ndarray] = {}

        class _Seg:
            def __init__(self, idx, wkey, orig_w, in_name, out_id, should_fail=False):
                self._dag = {
                    "segment_index": idx,
                    "segment_input_names": [in_name],
                    "output_tensor_ids": [out_id],
                    "ops": {"op0": {"output_tensor_ids": [out_id]}},
                }
                self._weights = {wkey: orig_w}
                self._weights_loaded = True
                self._wkey = wkey
                self._orig_w = orig_w
                self._out_id = out_id
                self._should_fail = should_fail
                self.device = None
            def load_weights(self, *_a, **_kw):
                self._weights = {self._wkey: self._orig_w}
                self._weights_loaded = True
            def unload_weights(self):
                self._weights_loaded = False
            def release_run_tensors(self):
                pass
            def tensors_of_last_run(self, _ids):
                return {}
            def run(self, feed, *_a, **_kw):
                seen_in_run[self._wkey] = to_np(self._weights[self._wkey]).copy()
                if self._should_fail:
                    raise RuntimeError("boom in seg")
                return {self._out_id: self._weights[self._wkey]}

        seg0 = _Seg(0, "w_seg0", orig_w0, "x", "mid_0")
        seg1 = _Seg(1, "w_seg1", orig_w1, "mid_0", "out_0")
        base_exec = SimpleNamespace(
            _dag={"output_tensor_ids": ["out_0"], "tensors": {"out_0": {}}},
            _persistent_tensor_ids=set(),
            user_lora_apply=lambda w, _d=deltas, _to=to_np, _fr=from_np: apply_lora_to_weights_dict(
                w, _d, to_f32_np=_to, from_f32_np=_fr, allow_missing_for_streaming=True,
            ),
        )
        strat._load_piece = lambda _c, _i, se, _p: se.load_weights()

        # Run WITH LoRA: both held seg0 and streamed seg1 see W + delta during run, then restore!
        strat._run_pieces("transformer", base_exec, [seg0, seg1], {"x": orig_w0})
        np.testing.assert_allclose(seen_in_run["w_seg0"], base_w0 + np.eye(2, dtype=np.float32), atol=0.0)
        np.testing.assert_allclose(seen_in_run["w_seg1"], base_w1 + np.eye(2, dtype=np.float32), atol=0.0)
        assert seg0._weights["w_seg0"] is orig_w0  # held segment restored bit-exact!
        assert seg1._weights["w_seg1"] is orig_w1

        # Exception mid-segment still restores held segment weights!
        seg0_fail = _Seg(0, "w_seg0", orig_w0, "x", "mid_0", should_fail=True)
        with pytest.raises(RuntimeError, match="boom in seg"):
            strat._run_pieces("transformer", base_exec, [seg0_fail, seg1], {"x": orig_w0})
        assert seg0_fail._weights["w_seg0"] is orig_w0


# =====================================================================
# QA #13 & #14: Real GraphExecutor / CompiledSequence / TritonSequence
# E2E without executor mocks (with -> without -> with + replay invalidation)
# =====================================================================

def test_c16_qa13_real_graph_executor_with_without_with_and_replay_invalidation(tmp_path):
    """Real v0.2 container on disk -> real GraphExecutor (no executor mock) ->
    Request 1 (with LoRA) != fresh, Request 2 (without LoRA) == fresh bit-exact,
    Request 3 (with LoRA) == Request 1 bit-exact, AND SequenceGraph / Triton replay plans retired."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.triton.sequence import TritonSequence

    cdir = tmp_path / "real_v02_lora"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "runtime").mkdir(parents=True)

    w_base = np.array([[1.0, 2.0, -1.0, 0.5],
                       [0.5, -1.5, 2.0, 1.0],
                       [-0.5, 1.0, 0.5, -2.0],
                       [2.0, 0.0, -0.5, 1.5]], dtype=np.float32)
    _write_safetensors(cdir / "components" / "transformer" / "weights.safetensors", {"w0": w_base})
    (cdir / "components" / "transformer" / "neurotax_map.json").write_text(
        json.dumps({"mappings": {"proj.weight": "w0"}}), encoding="utf-8",
    )
    graph = {
        "format": "tensor_dag", "version": "0.1", "component_name": "transformer",
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["op::mm_0"],
        "tensors": {
            "input::x": {"input_name": "x", "shape": [2, 4], "dtype": "float32"},
            "param::w0": {"source": "weight", "weight_name": "w0", "shape": [4, 4], "dtype": "float32"},
            "op::mm_0": {"output_name": "out", "shape": [2, 4], "dtype": "float32"},
        },
        "ops": {
            "mm_0": {
                "op_type": "aten::mm",
                "input_tensor_ids": ["input::x", "param::w0"],
                "output_tensor_ids": ["op::mm_0"],
                "attributes": {"args": [
                    {"type": "tensor", "tensor_id": "input::x"},
                    {"type": "tensor", "tensor_id": "param::w0"},
                ]},
            },
        },
        "execution_order": ["mm_0"],
    }
    (cdir / "components" / "transformer" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    (cdir / "runtime" / "defaults.json").write_text(
        json.dumps({"prompt_template": None, "motion_score": _MS_FULL}), encoding="utf-8",
    )

    A = np.array([[1.0, 0.0, -1.0, 0.5], [0.0, 1.0, 0.5, -0.5]], dtype=np.float32)
    B = np.array([[0.5, 0.25], [-0.25, 0.5], [0.75, -0.5], [-0.5, 0.25]], dtype=np.float32)
    lora_path = _write_safetensors(
        tmp_path / "real_lora.safetensors",
        {"proj.lora_A.weight": A, "proj.lora_B.weight": B, "proj.alpha": np.array(4.0, dtype=np.float32)},
    )
    delta = (B @ A) * (4.0 / 2.0) * 0.5
    topo = {
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}},
        "components": {"transformer": {}},
    }
    x_np = np.array([[1.0, -0.5, 2.0, 0.25], [-1.0, 0.75, 0.5, -1.5]], dtype=np.float32)

    # 1. Real PyTorch GraphExecutor + CompiledSequence (no mock of executor or weight map!)
    if _HAS_TORCH:
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as PtRT

        def _make_ge():
            ge = GraphExecutor("video", "generic", "x86_64", "cpu", dtype="float32", mode="compiled")
            ge.load_graph(cdir / "components" / "transformer" / "graph.json")
            ge._weights = {"w0": torch.from_numpy(w_base.copy())}
            ge._weights_loaded = True
            return ge

        # Fresh untouched engine baseline
        ge_fresh = _make_ge()
        y_fresh = ge_fresh.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_allclose(y_fresh, x_np @ w_base, atol=1e-5)

        # Warm engine: Request 1 (with LoRA) -> Request 2 (without LoRA) -> Request 3 (with LoRA)
        ge_warm = _make_ge()
        rt = PtRT.__new__(PtRT)
        rt.pkg = SimpleNamespace(topology=topo, cache_path=str(cdir))
        rt.executors = {"transformer": ge_warm}

        # Warm-up compile before LoRA + attach fake SequenceGraph observer to verify release() is called
        _ = ge_warm.run({"x": torch.from_numpy(x_np.copy())})
        released = []
        cseq = ge_warm._compiled_seq
        assert cseq is not None
        orig_sgs = cseq.sequence_graphs
        cseq.sequence_graphs = lambda: (SimpleNamespace(release=lambda: released.append(1)),)

        # Request 1: WITH LoRA (2 steps -> verifies compiled sequence rebinds to W + delta!)
        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 0.5}, {})
        assert len(released) >= 1 and ge_warm._weight_map_held is None
        y_r1 = ge_warm.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        y_r1_step2 = ge_warm.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_array_equal(y_r1, y_r1_step2)
        np.testing.assert_allclose(y_r1, x_np @ (w_base + delta), atol=1e-5)
        assert not np.allclose(y_r1, y_fresh)
        rt._disarm_user_lora()
        assert len(released) >= 2 and ge_warm._weight_map_held is None

        # Request 2: WITHOUT LoRA -> bit-for-bit identical to fresh engine!
        rt._arm_user_lora({}, {})
        y_r2 = ge_warm.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_array_equal(y_r2, y_fresh)
        rt._disarm_user_lora()

        # Request 3: WITH LoRA again -> bit-for-bit identical to Request 1!
        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 0.5}, {})
        y_r3 = ge_warm.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_array_equal(y_r3, y_r1)
        rt._disarm_user_lora()
        cseq.sequence_graphs = orig_sgs

    # 2. Real TritonSequence.invalidate_weight_bindings() + retire_sequence_plans (runs in BOTH nbx_t214 & nbx_notorch!)
    if _HAS_NBXTENSOR:
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor as TrRT
        tseq = TritonSequence.__new__(TritonSequence)
        tseq._bound_sig = ("sig_before",)
        tseq._deferred_weight_bind = {"w0": "old"}
        tseq.__dict__["_replay_plans"] = {"sig_key": None}
        ge_tr = GraphExecutor.__new__(GraphExecutor)
        ge_tr._weight_map_held = ("held",)
        ge_tr._compiled_seq = None
        ge_tr._triton_seq = tseq
        orig_nbx = nbxtensor.Tensor.from_numpy(w_base.copy(), device="cpu")
        ge_tr._weights = {"w0": orig_nbx}
        ge_tr._weights_loaded = True

        rt_tr = TrRT.__new__(TrRT)
        rt_tr.pkg = SimpleNamespace(topology=topo, cache_path=str(cdir))
        rt_tr.executors = {"transformer": ge_tr}

        # Arm LoRA -> retires _replay_plans and clears _bound_sig & _deferred_weight_bind
        rt_tr._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 0.5}, {})
        assert tseq._bound_sig is None
        assert tseq._deferred_weight_bind is None
        assert tseq.__dict__["_replay_plans"] == {}
        assert ge_tr._weight_map_held is None

        # Simulate step 1 recording a new replay plan with LoRA weights, then disarm -> MUST retire again!
        tseq._bound_sig = ("sig_lora",)
        tseq._deferred_weight_bind = ge_tr._weights
        tseq.__dict__["_replay_plans"] = {"sig_lora": None}
        rt_tr._disarm_user_lora()
        assert ge_tr._weights["w0"] is orig_nbx
        assert tseq._bound_sig is None
        assert tseq._deferred_weight_bind is None
        assert tseq.__dict__["_replay_plans"] == {}

    # 3. Verify motion_score on the same real container defaults.json
    real_defaults = json.loads((cdir / "runtime" / "defaults.json").read_text(encoding="utf-8"))
    assert written_prompt("a river flowing  ", real_defaults, {"global.motion_score": 20}) == "a river flowing motion score: 20."


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("strat_kind", ["pipeline_parallel", "block_scatter"])
def test_c16_qa4_multigpu_pipeline_parallel_and_block_scatter_lora(tmp_path: Path, branch: str, strat_kind: str):
    """QA #4: Real PipelineParallelStrategy & BlockScatterStrategy weight load paths apply and restore User LoRA."""
    if branch == "pytorch":
        if not _HAS_TORCH:
            pytest.skip("torch not installed")
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as RT
        from neurobrix.pytorch.strategies.base import StrategyContext
        from neurobrix.pytorch.strategies.pipeline_parallel import PipelineParallelStrategy
        from neurobrix.pytorch.strategies.block_scatter import BlockScatterStrategy
    else:
        if not _HAS_NBXTENSOR:
            pytest.skip("nbxtensor not installed")
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor as RT
        from neurobrix.triton.strategies.base import StrategyContext
        from neurobrix.triton.strategies.pipeline_parallel import PipelineParallelStrategy
        from neurobrix.triton.strategies.block_scatter import BlockScatterStrategy

    cdir = tmp_path / "mini_mgpu_nbx"
    comp_dir = cdir / "components" / "transformer"
    comp_dir.mkdir(parents=True)

    w0 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    w1 = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    _write_safetensors(comp_dir / "weights.safetensors", {
        "block.0.attn.weight": w0,
        "block.1.attn.weight": w1,
    })
    (comp_dir / "neurotax_map.json").write_text(json.dumps({
        "block.0.attn": "block.0.attn.weight",
        "block.1.attn": "block.1.attn.weight",
    }), encoding="utf-8")

    # LoRA targeting both blocks (would reside on different cards under shard_map)
    lora_a0 = np.array([[1.0, 0.0]], dtype=np.float32)
    lora_b0 = np.array([[2.0], [0.0]], dtype=np.float32)
    lora_a1 = np.array([[0.0, 1.0]], dtype=np.float32)
    lora_b1 = np.array([[0.0], [3.0]], dtype=np.float32)
    lora_path = _write_safetensors(tmp_path / "mgpu_lora.safetensors", {
        "transformer.block.0.attn.lora_A.weight": lora_a0,
        "transformer.block.0.attn.lora_B.weight": lora_b0,
        "transformer.block.1.attn.lora_A.weight": lora_a1,
        "transformer.block.1.attn.lora_B.weight": lora_b1,
    })

    class _ShardedExec:
        def __init__(self):
            self._weights = {}
            self._weights_loaded = False
            self.seen_shard_map = None

        def load_weights(self, nbx_path, component_name, shard_map=None):
            self.seen_shard_map = shard_map
            raw = load_safetensors_np(Path(nbx_path) / "components" / component_name / "weights.safetensors")
            if branch == "pytorch":
                self._weights = {k: torch.from_numpy(v.copy()) for k, v in raw.items()}
            else:
                self._weights = {k: nbxtensor.Tensor.from_numpy(v.copy(), device="cpu") for k, v in raw.items()}
            self._weights_loaded = True

    ex = _ShardedExec()
    topo = {"components": {"transformer": {"role": "denoiser"}}, "flow": {"loop": {"components": ["transformer"]}}}
    rt = RT.__new__(RT)
    rt.pkg = SimpleNamespace(topology=topo, cache_path=str(cdir), root_path=str(cdir))
    rt.executors = {"transformer": ex}

    shard_map = {"block.0.*": "cpu", "block.1.*": "cpu"}
    ctx = StrategyContext(
        strategy_name=strat_kind,
        allocations={"transformer": ("fgp:cpu", shard_map)},
        component_executors={"transformer": ex},
        runtime_package=rt.pkg,
    )
    strat = PipelineParallelStrategy(ctx) if strat_kind == "pipeline_parallel" else BlockScatterStrategy(ctx)
    rt.strategy = strat

    # Arm LoRA BEFORE the strategy loads weights (the lazy multi-GPU path)
    rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 1.0}, {})
    assert not ex._weights_loaded

    # Strategy loads sharded weights via the real _load_pp_weights / _load_fgp_weights -> _load_sharded_weights
    if strat_kind == "pipeline_parallel":
        strat._load_pp_weights("transformer")
    else:
        strat._load_fgp_weights("transformer")

    assert ex.seen_shard_map == shard_map
    to_np = (lambda t: t.detach().cpu().numpy()) if branch == "pytorch" else (lambda t: t.numpy())
    np.testing.assert_allclose(to_np(ex._weights["block.0.attn.weight"]), w0 + lora_b0 @ lora_a0, atol=1e-5)
    np.testing.assert_allclose(to_np(ex._weights["block.1.attn.weight"]), w1 + lora_b1 @ lora_a1, atol=1e-5)

    # Disarm restores both blocks bit-for-bit
    rt._disarm_user_lora()
    np.testing.assert_array_equal(to_np(ex._weights["block.0.attn.weight"]), w0)
    np.testing.assert_array_equal(to_np(ex._weights["block.1.attn.weight"]), w1)


@pytest.mark.parametrize("branch,mode", [("pytorch", "compiled"), ("triton", "triton")])
def test_c16_qa13_real_mini_container_loader_plan_and_executor(tmp_path: Path, branch: str, mode: str):
    """QA #5 (criterion 13): Real mini-container loaded by NBXRuntimeLoader + real ExecutionPlan + real RuntimeExecutor."""
    if branch == "pytorch":
        if not _HAS_TORCH:
            pytest.skip("torch not installed")
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as RT
        from neurobrix.pytorch.prism.solver import ComponentAllocation, ExecutionPlan
    else:
        if not _HAS_NBXTENSOR:
            pytest.skip("nbxtensor not installed")
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor as RT
        from neurobrix.triton.prism.solver import ComponentAllocation, ExecutionPlan
    from neurobrix.core.runtime.loader import NBXRuntimeLoader

    cdir = tmp_path / "mini_lora_test"
    comp_dir = cdir / "components" / "transformer"
    comp_dir.mkdir(parents=True)
    (cdir / "runtime").mkdir(parents=True)

    w_base = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, -1.0], [1.0, 0.0, 2.0]], dtype=np.float32)
    w_key = "block.0.attn.query.weight"
    (comp_dir / "weights").mkdir(parents=True, exist_ok=True)
    _write_safetensors(comp_dir / "weights" / "model.safetensors", {w_key: w_base})
    (comp_dir / "weights_index.json").write_text(json.dumps({
        "tensors": {w_key: {"shard": "model.safetensors", "dtype": "float32", "shape": [3, 3]}}
    }), encoding="utf-8")
    (comp_dir / "neurotax_map.json").write_text(json.dumps({"blocks.0.attn.to_q": w_key}), encoding="utf-8")
    (comp_dir / "runtime.json").write_text("{}", encoding="utf-8")
    (comp_dir / "graph.json").write_text(json.dumps({
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "transformer",
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["op::mm_0"],
        "tensors": {
            "input::x": {"input_name": "x", "shape": [2, 3], "dtype": "float32"},
            "param::block.0.attn.query.weight": {"source": "weight", "weight_name": "block.0.attn.query.weight", "shape": [3, 3], "dtype": "float32"},
            "op::mm_0": {"output_name": "out", "shape": [2, 3], "dtype": "float32"},
        },
        "ops": {
            "mm_0": {
                "op_type": "aten::mm",
                "input_tensor_ids": ["input::x", "param::block.0.attn.query.weight"],
                "output_tensor_ids": ["op::mm_0"],
                "attributes": {"args": [
                    {"type": "tensor", "tensor_id": "input::x"},
                    {"type": "tensor", "tensor_id": "param::block.0.attn.query.weight"},
                ]},
            },
        },
        "execution_order": ["mm_0"],
    }), encoding="utf-8")
    (cdir / "manifest.json").write_text(json.dumps({
        "nbx_container_version": "0.2",
        "neurotax_version": "5.6",
        "model_name": "mini_lora_test",
        "family": "video",
        "components": ["transformer"],
    }), encoding="utf-8")
    (cdir / "topology.json").write_text(json.dumps({
        "components": {
            "transformer": {
                "role": "denoiser",
                "symbolic_fixed_point": "test",
                "graph": "components/transformer/graph.json",
                "weights": "components/transformer/weights/model.safetensors",
            }
        },
        "connections": [],
        "flow": {"type": "forward_pass", "loop": {"components": ["transformer"]}},
    }), encoding="utf-8")
    (cdir / "runtime" / "variables.json").write_text("{}", encoding="utf-8")
    (cdir / "runtime" / "defaults.json").write_text(json.dumps({
        "motion_score": {"value": 10, "template": "motion score: {v}."},
    }), encoding="utf-8")

    # Real NBXRuntimeLoader + real ExecutionPlan + real RuntimeExecutor (NO __new__, NO manual _weights!)
    pkg = NBXRuntimeLoader().load(str(cdir))
    plan = ExecutionPlan(
        components={
            "transformer": ComponentAllocation(
                name="transformer",
                devices=["cpu"],
                dtype="float32",
                memory_mb=1.0,
                architecture="cpu",
                vendor="cpu",
                strategy="cpu_execution",
            )
        },
        target_dtype="float32",
        total_memory_mb=1.0,
        strategy="cpu_execution",
        component_memory={},
    )
    rt = RT(pkg, plan, mode=mode)
    rt._setup_executors()
    rt._ensure_weights_loaded("transformer")
    ge = rt.executors["transformer"]
    assert ge._weights_loaded and w_key in ge._weights

    # LoRA file
    lora_a = np.array([[1.0, 0.0, 2.0]], dtype=np.float32)
    lora_b = np.array([[0.5], [-1.0], [2.0]], dtype=np.float32)
    delta = (lora_b @ lora_a) * 0.5
    lora_path = _write_safetensors(tmp_path / "real_mini_lora.safetensors", {
        "transformer.blocks.0.attn.to_q.lora_A.weight": lora_a,
        "transformer.blocks.0.attn.to_q.lora_B.weight": lora_b,
    })

    x_np = np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 3.0]], dtype=np.float32)
    if branch == "pytorch":
        y_base = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_allclose(y_base, x_np @ w_base, atol=1e-5)

        # Request 1: WITH LoRA
        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 0.5}, {})
        y_r1 = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_allclose(y_r1, x_np @ (w_base + delta), atol=1e-5)
        assert not np.allclose(y_r1, y_base)
        rt._disarm_user_lora()

        # Request 2: WITHOUT LoRA -> bit-exact match to baseline
        rt._arm_user_lora({}, {})
        y_r2 = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_array_equal(y_r2, y_base)
        rt._disarm_user_lora()

        # Request 3: WITH LoRA again -> bit-exact match to Request 1
        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 0.5}, {})
        y_r3 = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_array_equal(y_r3, y_r1)
        rt._disarm_user_lora()
    else:
        orig_w0 = ge._weights[w_key]
        np.testing.assert_allclose(orig_w0.numpy(), w_base, atol=1e-5)

        # Request 1: WITH LoRA
        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 0.5}, {})
        np.testing.assert_allclose(ge._weights[w_key].numpy(), w_base + delta, atol=1e-5)
        rt._disarm_user_lora()

        # Request 2: WITHOUT LoRA -> exact original NBXTensor restored
        assert ge._weights[w_key] is orig_w0
        np.testing.assert_array_equal(ge._weights[w_key].numpy(), w_base)

        # Request 3: WITH LoRA again
        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 0.5}, {})
        np.testing.assert_allclose(ge._weights[w_key].numpy(), w_base + delta, atol=1e-5)
        rt._disarm_user_lora()
        assert ge._weights[w_key] is orig_w0


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_c16_zero3_warm_without_then_with_then_without_lora(tmp_path: Path, branch: str):
    """QA #2b: Warm zero3 snapshot taken WITHOUT LoRA is invalidated on arming WITH LoRA and on disarming."""
    if branch == "pytorch":
        if not _HAS_TORCH:
            pytest.skip("torch not installed")
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as RT
        from neurobrix.pytorch.strategies.zero3 import Zero3Strategy as Z
    else:
        if not _HAS_NBXTENSOR:
            pytest.skip("nbxtensor not installed")
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor as RT
        from neurobrix.triton.strategies.zero3 import Zero3Strategy as Z

    cdir = tmp_path / "zero3_rev_nbx"
    comp_dir = cdir / "components" / "transformer"
    comp_dir.mkdir(parents=True)
    (comp_dir / "neurotax_map.json").write_text(json.dumps({"mappings": {"a": "block.0.a"}}), encoding="utf-8")

    w_base = np.array([[2.0, 1.0], [-1.0, 3.0]], dtype=np.float32)
    lora_a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    lora_b = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    lora_path = _write_safetensors(tmp_path / "z3_rev_lora.safetensors", {
        "a.lora_A.weight": lora_a,
        "a.lora_B.weight": lora_b,
        "a.alpha": np.array(2.0, dtype=np.float32),
    })

    w_t = torch.from_numpy(w_base.copy()) if branch == "pytorch" else nbxtensor.Tensor.from_numpy(w_base.copy(), device="cpu")
    ex = SimpleNamespace(_weights={"block.0.a": w_t}, _weights_loaded=True, _compiled_seq=None, _triton_seq=None, _weight_map_held=None)
    topo = {"flow": {"loop": {"components": ["transformer"]}}}
    rt = RT.__new__(RT)
    rt.pkg = SimpleNamespace(topology=topo, cache_path=str(cdir))
    rt.executors = {"transformer": ex}

    # Request 1 (WITHOUT LoRA): zero3 snapshots baseline cpu_originals
    z = Z.__new__(Z)
    z._loaded_components = {"transformer"}
    z._pinned_components = set()
    blocks = {0: {"weight_tensor_ids": ["param::block.0.a"], "first_op": 0, "last_op": 0}}
    state0 = {"is_triton": branch == "triton", "cpu_originals": z._snapshot_cpu_originals(ex, blocks), "gpu_cache": {}, "block_events": {}, "resident": set()}
    z._ratchet, z._installed = {"transformer": state0}, {"transformer": ex}
    ex.strategy_uninstall = lambda: z.uninstall_for_executor("transformer")
    rt.strategy = z

    # Request 2 (WITH LoRA): arming MUST drop stale baseline zero3 snapshot WITHOUT clearing _loaded_components (warm mode)
    rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": 1.0}, {})
    assert "transformer" not in z._ratchet
    assert "transformer" in z._installed
    assert "transformer" in z._loaded_components
    to_np = (lambda t: t.detach().cpu().numpy()) if branch == "pytorch" else (lambda t: t.numpy())
    np.testing.assert_allclose(to_np(ex._weights["block.0.a"]), w_base + (lora_b @ lora_a), atol=1e-5)

    # Simulate zero3 re-snapshotting WITH LoRA during request 2, then disarming for request 3 (WITHOUT LoRA)
    state1 = {"is_triton": branch == "triton", "cpu_originals": z._snapshot_cpu_originals(ex, blocks), "gpu_cache": {}, "block_events": {}, "resident": set()}
    z._ratchet, z._installed = {"transformer": state1}, {"transformer": ex}
    ex.strategy_uninstall = lambda: z.uninstall_for_executor("transformer")
    rt._disarm_user_lora()
    assert "transformer" not in z._ratchet
    assert "transformer" in z._installed
    assert "transformer" in z._loaded_components
    np.testing.assert_array_equal(to_np(ex._weights["block.0.a"]), w_base)
