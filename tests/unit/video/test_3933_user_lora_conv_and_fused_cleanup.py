"""Tests for #3933: User LoRA on convolutions (Conv1d/Conv2d/Conv3d, PEFT/diffusers parity)
and removal of the dead `fused` block in `user_lora.py`.

Runs cleanly in both `nbx_t214` (PyTorch + PEFT + nbxtensor) and `nbx_notorch` (zero Torch).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.module.weights.user_lora import (
    LoraDelta,
    _load_neurotax_map,
    apply_lora_to_weights_dict,
    compute_lora_delta_np,
    extract_lora_pairs,
    resolve_lora_deltas,
)

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    _HAS_TORCH = False

try:
    import peft
    _HAS_PEFT = True
except ImportError:
    peft = None
    _HAS_PEFT = False

try:
    import nbxtensor
    _HAS_NBXTENSOR = True
except ImportError:
    nbxtensor = None
    _HAS_NBXTENSOR = False


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> Path:
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    dt_map = {np.dtype("float32"): "F32", np.dtype("float16"): "F16"}
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr)
        raw = a.tobytes()
        header[name] = {"dtype": dt_map[a.dtype], "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))
    return path


def test_dead_fused_block_removed(tmp_path: Path):
    """Point 3: `fused` block is never written by Forge and has been removed from `user_lora.py`."""
    assert LoraDelta._fields == ("target_key", "delta_f32")

    cdir = tmp_path / "pkg"
    (cdir / "components" / "transformer").mkdir(parents=True)
    nmap = {
        "mappings": {
            "blocks.0.proj.weight": "w_direct",
            "blocks.0.to_q.weight": {"target": "w_qkv", "axis": 0, "start": 0, "end": 4},
        },
        "fused": {
            "blocks.0.to_k.weight": {"target": "w_qkv", "axis": 0, "start": 4, "end": 8},
        },
    }
    (cdir / "components" / "transformer" / "neurotax_map.json").write_text(json.dumps(nmap), encoding="utf-8")

    fwd = _load_neurotax_map(cdir, "transformer")
    assert fwd == {"blocks.0.proj.weight": "w_direct"}

    rng = np.random.default_rng(7)
    lora_fused = _write_safetensors(
        tmp_path / "fused_only.safetensors",
        {
            "blocks.0.to_k.lora_A.weight": rng.standard_normal((2, 4)).astype(np.float32),
            "blocks.0.to_k.lora_B.weight": rng.standard_normal((4, 2)).astype(np.float32),
        },
    )
    with pytest.raises(ValueError, match="blocks.0.to_k"):
        resolve_lora_deltas(cdir, "transformer", [(lora_fused, 1.0)])


@pytest.mark.parametrize(
    "fmt_a,fmt_b",
    [
        (".lora_A.default.weight", ".lora_B.default.weight"),
        (".lora_A.weight", ".lora_B.weight"),
        (".lora.down.weight", ".lora.up.weight"),
        (".lora_down.weight", ".lora_up.weight"),
        (".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"),
    ],
)
def test_conv_lora_all_key_formats_and_squeezed_b(tmp_path: Path, fmt_a: str, fmt_b: str):
    """Point 1: All PEFT/diffusers key formats and squeezed 2D B on Conv1d/2d/3d compute exact deltas."""
    rng = np.random.default_rng(123)
    cdir = tmp_path / "pkg"
    (cdir / "components" / "unet").mkdir(parents=True)
    nmap = {
        "mappings": {
            "conv1d.weight": "w_c1",
            "conv2d.weight": "w_c2",
            "conv3d.weight": "w_c3",
            "conv2d_sq.weight": "w_c2_sq",
        }
    }
    (cdir / "components" / "unet" / "neurotax_map.json").write_text(json.dumps(nmap), encoding="utf-8")

    a1 = rng.standard_normal((3, 4, 5)).astype(np.float32)
    b1 = rng.standard_normal((6, 3, 1)).astype(np.float32)
    a2 = rng.standard_normal((4, 5, 3, 3)).astype(np.float32)
    b2 = rng.standard_normal((8, 4, 1, 1)).astype(np.float32)
    a3 = rng.standard_normal((2, 3, 2, 3, 3)).astype(np.float32)
    b3 = rng.standard_normal((5, 2, 1, 1, 1)).astype(np.float32)
    b2_sq = b2.reshape(8, 4)

    lora_file = _write_safetensors(
        tmp_path / "conv_formats.safetensors",
        {
            f"unet.conv1d{fmt_a}": a1,
            f"unet.conv1d{fmt_b}": b1,
            "unet.conv1d.alpha": np.array(6.0, dtype=np.float32),
            f"unet.conv2d{fmt_a}": a2,
            f"unet.conv2d{fmt_b}": b2,
            "unet.conv2d.alpha": np.array(2.0, dtype=np.float32),
            f"unet.conv3d{fmt_a}": a3,
            f"unet.conv3d{fmt_b}": b3,
            f"unet.conv2d_sq{fmt_a}": a2,
            f"unet.conv2d_sq{fmt_b}": b2_sq,
            "unet.conv2d_sq.alpha": np.array(2.0, dtype=np.float32),
        },
    )
    deltas = {d.target_key: d.delta_f32 for d in resolve_lora_deltas(cdir, "unet", [(lora_file, 0.5)])}
    assert set(deltas) == {"w_c1", "w_c2", "w_c3", "w_c2_sq"}
    assert deltas["w_c1"].shape == (6, 4, 5)
    assert deltas["w_c2"].shape == (8, 5, 3, 3)
    assert deltas["w_c3"].shape == (5, 3, 2, 3, 3)
    np.testing.assert_array_equal(deltas["w_c2_sq"], deltas["w_c2"])

    # Exact formula check against diffusers LoRACompatibleConv._fuse_lora: mm(B.flatten(1), A.flatten(1)).reshape(W.shape)
    exp_c2 = (b2.reshape(8, 4) @ a2.reshape(4, -1)).reshape(8, 5, 3, 3) * np.float32((2.0 / 4.0) * 0.5)
    np.testing.assert_allclose(deltas["w_c2"], exp_c2, atol=0.0, rtol=0.0)


def test_conv_lora_refusals_and_atomic_rollback(tmp_path: Path):
    """Invalid conv LoRA shapes are refused explicitly and leave weights untouched on partial failure."""
    rng = np.random.default_rng(9)
    # 1. Non-1x1 B kernel on Conv2d refused
    with pytest.raises(ValueError, match="incompatible LoRA shapes"):
        extract_lora_pairs({
            "c.lora_A.weight": rng.standard_normal((4, 8, 3, 3)).astype(np.float32),
            "c.lora_B.weight": rng.standard_normal((12, 4, 3, 3)).astype(np.float32),
        })
    # 2. groups > 1 rank mismatch (B.shape[1] != A.shape[0]) refused (matches PEFT)
    with pytest.raises(ValueError, match="incompatible LoRA shapes"):
        extract_lora_pairs({
            "c.lora_A.weight": rng.standard_normal((4, 8, 3, 3)).astype(np.float32),
            "c.lora_B.weight": rng.standard_normal((12, 2, 1, 1)).astype(np.float32),
        })
    # 3. Invalid ndim (1D, 6D) and mismatched ndim (4D vs 3D) refused
    for a_shape, b_shape in [((4,), (4,)), ((2, 3, 1, 1, 1, 1), (4, 2, 1, 1, 1, 1)), ((4, 8, 3, 3), (12, 4, 1))]:
        with pytest.raises(ValueError, match="incompatible LoRA shapes"):
            extract_lora_pairs({
                "c.lora_A.weight": np.zeros(a_shape, dtype=np.float32),
                "c.lora_B.weight": np.zeros(b_shape, dtype=np.float32),
            })
    # 4. Atomic rollback: first conv weight valid, second conv weight kernel-size mismatch -> first stays untouched
    w1_orig = rng.standard_normal((6, 4, 3, 3)).astype(np.float32)
    w2_orig = rng.standard_normal((6, 4, 5, 5)).astype(np.float32)
    weights = {"w1": w1_orig.copy(), "w2": w2_orig.copy()}
    d1 = LoraDelta("w1", rng.standard_normal((6, 4, 3, 3)).astype(np.float32))
    d2_bad = LoraDelta("w2", rng.standard_normal((6, 4, 3, 3)).astype(np.float32))
    with pytest.raises(ValueError, match="shape"):
        apply_lora_to_weights_dict(
            weights, [d1, d2_bad],
            to_f32_np=lambda x: x.astype(np.float32),
            from_f32_np=lambda arr, _o: arr.astype(np.float32),
        )
    np.testing.assert_array_equal(weights["w1"], w1_orig)
    np.testing.assert_array_equal(weights["w2"], w2_orig)


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_PEFT), reason="requires torch and peft")
def test_conv_lora_exact_parity_against_peft_all_conv_dims(tmp_path: Path):
    """Point 1 oracle: real PEFT LoraConfig on Conv1d, Conv2d (1x1 & 3x3), Conv3d (2x3x3), and Linear."""
    torch.manual_seed(2026)

    class TinyConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv1d(4, 6, kernel_size=3, padding=1, bias=False)
            self.c2_1x1 = nn.Conv2d(4, 6, kernel_size=1, bias=False)
            self.c2_3x3 = nn.Conv2d(6, 8, kernel_size=3, padding=1, bias=False)
            self.c3 = nn.Conv3d(4, 6, kernel_size=(2, 3, 3), padding=(0, 1, 1), bias=False)
            self.fc = nn.Linear(8, 5, bias=False)

    base = TinyConvNet()
    base_weights = {k: v.detach().float().numpy().copy() for k, v in base.state_dict().items()}

    import copy
    cfg = peft.LoraConfig(r=3, lora_alpha=9, target_modules=["c1", "c2_1x1", "c2_3x3", "c3", "fc"])
    pm = peft.get_peft_model(copy.deepcopy(base), cfg)
    for name, param in pm.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.25)

    st_tensors: dict[str, np.ndarray] = {}
    for k, v in pm.state_dict().items():
        if ".lora_A." in k or ".lora_B." in k:
            st_tensors[k] = v.detach().float().cpu().numpy()
            if ".lora_A." in k:
                base_k = k.split(".lora_A.")[0]
                st_tensors[f"{base_k}.alpha"] = np.array(9.0, dtype=np.float32)
    lora_file = _write_safetensors(tmp_path / "peft_conv_lora.safetensors", st_tensors)

    cdir = tmp_path / "pkg"
    (cdir / "components" / "unet").mkdir(parents=True)
    nmap = {"mappings": {k: f"ntx.{k}" for k in base_weights}}
    (cdir / "components" / "unet" / "neurotax_map.json").write_text(json.dumps(nmap), encoding="utf-8")

    deltas = resolve_lora_deltas(cdir, "unet", [(lora_file, 1.0)])
    nbx_w = {f"ntx.{k}": v.copy() for k, v in base_weights.items()}
    apply_lora_to_weights_dict(
        nbx_w, deltas,
        to_f32_np=lambda x: x,
        from_f32_np=lambda arr, _o: arr,
    )

    merged = pm.merge_and_unload()
    for k, ref_param in merged.state_dict().items():
        ref_np = ref_param.detach().float().cpu().numpy()
        got_np = nbx_w[f"ntx.{k}"]
        assert got_np.shape == ref_np.shape
        np.testing.assert_allclose(got_np, ref_np, atol=1e-6, rtol=1e-6)
        assert not np.allclose(got_np, base_weights[k]), f"LoRA delta was zero for {k}"

    x2d = torch.randn(2, 4, 5, 5)
    with torch.no_grad():
        y_peft = merged.fc(merged.c2_3x3(merged.c2_1x1(x2d)).mean(dim=(2, 3)))
        y_nbx = torch.nn.functional.linear(
            torch.nn.functional.conv2d(
                torch.nn.functional.conv2d(x2d, torch.from_numpy(nbx_w["ntx.c2_1x1.weight"])),
                torch.from_numpy(nbx_w["ntx.c2_3x3.weight"]),
                padding=1,
            ).mean(dim=(2, 3)),
            torch.from_numpy(nbx_w["ntx.fc.weight"]),
        )
    np.testing.assert_allclose(y_nbx.numpy(), y_peft.numpy(), atol=1e-5, rtol=1e-5)


def test_conv2d_lora_warm_e2e_with_without_with_both_branches(tmp_path: Path):
    """Point 1 E2E: Real GraphExecutor (PyTorch CompiledSequence & TritonSequence) on a Conv2d graph,
    warm sequence: with LoRA -> without LoRA -> with LoRA, verified against PEFT/NumPy oracle."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    rng = np.random.default_rng(3933)
    w_conv = rng.standard_normal((6, 4, 3, 3)).astype(np.float32) * 0.2
    A = rng.standard_normal((2, 4, 3, 3)).astype(np.float32) * 0.3
    B = rng.standard_normal((6, 2, 1, 1)).astype(np.float32) * 0.3
    alpha = 4.0
    lora_scale = 0.5
    delta = compute_lora_delta_np(A, B, alpha, lora_scale)
    x_np = rng.standard_normal((1, 4, 5, 5)).astype(np.float32)

    cdir = tmp_path / "pkg"
    (cdir / "components" / "unet").mkdir(parents=True)
    (cdir / "components" / "unet" / "neurotax_map.json").write_text(
        json.dumps({"mappings": {"conv_in.weight": "w_conv"}}), encoding="utf-8",
    )
    graph = {
        "format": "tensor_dag",
        "version": "0.1", "component_name": "unet",
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["op::conv_0"],
        "tensors": {
            "input::x": {"input_name": "x", "shape": [1, 4, 5, 5], "dtype": "float32"},
            "param::w_conv": {"source": "weight", "weight_name": "w_conv", "shape": [6, 4, 3, 3], "dtype": "float32"},
            "op::conv_0": {"output_name": "out", "shape": [1, 6, 5, 5], "dtype": "float32"},
        },
        "ops": {
            "conv_0": {
                "op_type": "aten::convolution",
                "input_tensor_ids": ["input::x", "param::w_conv"],
                "output_tensor_ids": ["op::conv_0"],
                "attributes": {"args": [
                    {"type": "tensor", "tensor_id": "input::x"},
                    {"type": "tensor", "tensor_id": "param::w_conv"},
                    {"type": "scalar", "value": None},
                    {"type": "list", "value": [1, 1]},
                    {"type": "list", "value": [1, 1]},
                    {"type": "list", "value": [1, 1]},
                    {"type": "scalar", "value": False},
                    {"type": "list", "value": [0, 0]},
                    {"type": "scalar", "value": 1},
                ]},
            },
        },
        "execution_order": ["conv_0"],
    }
    (cdir / "components" / "unet" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    lora_path = _write_safetensors(
        tmp_path / "conv_lora.safetensors",
        {
            "base_model.model.conv_in.lora_A.default.weight": A,
            "base_model.model.conv_in.lora_B.default.weight": B,
            "base_model.model.conv_in.alpha": np.array(alpha, dtype=np.float32),
        },
    )
    topo = {
        "flow": {"type": "iterative_process", "loop": {"components": ["unet"]}},
        "components": {"unet": {}},
    }

    if _HAS_TORCH:
        from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as PtRT

        ge = GraphExecutor("video", "generic", "x86_64", "cpu", dtype="float32", mode="compiled")
        ge.load_graph(cdir / "components" / "unet" / "graph.json")
        ge._weights = {"w_conv": torch.from_numpy(w_conv.copy())}
        ge._weights_loaded = True

        rt = PtRT.__new__(PtRT)
        rt.pkg = SimpleNamespace(topology=topo, cache_path=str(cdir))
        rt.executors = {"unet": ge}

        y_base = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        y_ref_lora = torch.nn.functional.conv2d(
            torch.from_numpy(x_np), torch.from_numpy(w_conv + delta), padding=1
        ).numpy()

        if _HAS_PEFT:
            m = nn.Conv2d(4, 6, kernel_size=3, padding=1, bias=False)
            m.weight.data.copy_(torch.from_numpy(w_conv))
            wrap = nn.Module()
            wrap.conv_in = m
            pm = peft.get_peft_model(wrap, peft.LoraConfig(r=2, lora_alpha=alpha * lora_scale, target_modules=["conv_in"]))
            pm.base_model.model.conv_in.lora_A["default"].weight.data.copy_(torch.from_numpy(A))
            pm.base_model.model.conv_in.lora_B["default"].weight.data.copy_(torch.from_numpy(B))
            y_peft = pm.merge_and_unload().conv_in(torch.from_numpy(x_np)).detach().numpy()
            np.testing.assert_allclose(y_ref_lora, y_peft, atol=1e-6, rtol=1e-6)

        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": lora_scale}, {})
        y_r1 = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_allclose(y_r1, y_ref_lora, atol=1e-5, rtol=1e-5)
        assert not np.allclose(y_r1, y_base)
        rt._disarm_user_lora()

        rt._arm_user_lora({}, {})
        y_r2 = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_array_equal(y_r2, y_base)
        rt._disarm_user_lora()

        rt._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": lora_scale}, {})
        y_r3 = ge.run({"x": torch.from_numpy(x_np.copy())})["out"].detach().numpy().copy()
        np.testing.assert_array_equal(y_r3, y_r1)
        rt._disarm_user_lora()

    if _HAS_NBXTENSOR:
        from neurobrix.triton.core.runtime.executor import RuntimeExecutor as TrRT
        from neurobrix.triton.sequence import TritonSequence

        tseq = TritonSequence.__new__(TritonSequence)
        tseq._bound_sig = ("sig_init",)
        tseq._deferred_weight_bind = {"w_conv": "old"}
        tseq.__dict__["_replay_plans"] = {"sig_init": None}
        ge_tr = GraphExecutor.__new__(GraphExecutor)
        ge_tr._weight_map_held = ("held",)
        ge_tr._compiled_seq = None
        ge_tr._triton_seq = tseq
        orig_nbx = nbxtensor.Tensor.from_numpy(w_conv.copy(), device="cpu")
        ge_tr._weights = {"w_conv": orig_nbx}
        ge_tr._weights_loaded = True

        rt_tr = TrRT.__new__(TrRT)
        rt_tr.pkg = SimpleNamespace(topology=topo, cache_path=str(cdir))
        rt_tr.executors = {"unet": ge_tr}

        rt_tr._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": lora_scale}, {})
        assert tseq._bound_sig is None and tseq.__dict__["_replay_plans"] == {}
        w_r1 = np.asarray(ge_tr._weights["w_conv"].float().numpy(), dtype=np.float32)
        np.testing.assert_allclose(w_r1, w_conv + delta, atol=0.0, rtol=0.0)
        rt_tr._disarm_user_lora()

        assert ge_tr._weights["w_conv"] is orig_nbx
        rt_tr._arm_user_lora({}, {})
        assert ge_tr._weights["w_conv"] is orig_nbx
        rt_tr._disarm_user_lora()

        rt_tr._arm_user_lora({"global.lora_path": [str(lora_path)], "global.lora_scale": lora_scale}, {})
        w_r3 = np.asarray(ge_tr._weights["w_conv"].float().numpy(), dtype=np.float32)
        np.testing.assert_array_equal(w_r3, w_r1)
        rt_tr._disarm_user_lora()
        assert ge_tr._weights["w_conv"] is orig_nbx
