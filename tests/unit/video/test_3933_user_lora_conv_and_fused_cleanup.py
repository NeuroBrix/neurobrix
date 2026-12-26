"""Tests for #3933: User LoRA on convolutions (Conv1d/Conv2d/Conv3d, PEFT/diffusers parity)
and removal of the dead `fused` block in `user_lora.py`.

Runs cleanly in both `nbx_t214` (PyTorch + PEFT + nbxtensor) and `nbx_notorch` (zero Torch).
"""
from __future__ import annotations

import json
import re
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
    extract_lora_base_names,
    extract_lora_pairs_detailed,
    lora_backup_weight_bytes,
    resolve_lora_deltas,
    resolve_lora_target_keys,
    scale_sizes_for_lora,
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
    """Point 3: `fused` block is never written in container maps and has been removed from `user_lora.py`."""
    assert LoraDelta._fields == ("target_key", "delta_f32", "dora_magnitude_f32")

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
        extract_lora_pairs_detailed({
            "c.lora_A.weight": rng.standard_normal((4, 8, 3, 3)).astype(np.float32),
            "c.lora_B.weight": rng.standard_normal((12, 4, 3, 3)).astype(np.float32),
        })
    # 2. groups > 1 rank mismatch (B.shape[1] != A.shape[0]) refused (matches PEFT)
    with pytest.raises(ValueError, match="incompatible LoRA shapes"):
        extract_lora_pairs_detailed({
            "c.lora_A.weight": rng.standard_normal((4, 8, 3, 3)).astype(np.float32),
            "c.lora_B.weight": rng.standard_normal((12, 2, 1, 1)).astype(np.float32),
        })
    # 3. Invalid ndim (1D, 6D) and mismatched ndim (4D vs 3D) refused
    for a_shape, b_shape in [((4,), (4,)), ((2, 3, 1, 1, 1, 1), (4, 2, 1, 1, 1, 1)), ((4, 8, 3, 3), (12, 4, 1))]:
        with pytest.raises(ValueError, match="incompatible LoRA shapes"):
            extract_lora_pairs_detailed({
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



# ---------------------------------------------------------------------------
# Point 2: Prism accounting for user LoRA original-weight backup copies
# ---------------------------------------------------------------------------

def _make_prism_lora_container(tmp_path: Path):
    """Build a minimal real NBX container with a Conv2d + Linear denoiser graph for Prism planning."""
    cdir = tmp_path / "mini-lora-conv-prism"
    comp_dir = cdir / "components" / "unet"
    (comp_dir / "weights").mkdir(parents=True)
    (cdir / "runtime").mkdir(parents=True)

    # Substantial weights so backup bytes are clearly measurable in MB too (16 MiB total: 8 MiB conv + 8 MiB linear)
    # Conv2d weight: [256, 128, 8, 8] fp32 = 256*128*64*4 = 8,388,608 bytes (8 MiB)
    # Linear weight: [1024, 2048] fp32     = 1024*2048*4  = 8,388,608 bytes (8 MiB)
    # Untargeted norm weight: [256] fp32   = 1024 bytes
    conv_bytes = 256 * 128 * 8 * 8 * 4
    lin_bytes = 1024 * 2048 * 4
    norm_bytes = 256 * 4

    manifest = {
        "nbx_container_version": "0.2",
        "model_name": "mini-lora-conv-prism",
        "family": "image",
        "components": {"unet": {"type": "neural", "dtype": "float32"}},
    }
    topology = {
        "components": {"unet": {"dtype": "float32"}},
        "flow": {"type": "diffusion", "loop": {"components": ["unet"]}},
    }
    defaults = {"height": 64, "width": 64, "batch_size": 1, "num_inference_steps": 1, "lora_scale": 1.0}
    graph = {
        "inputs": ["x"],
        "outputs": ["y2"],
        "tensors": {
            "x": {"shape": [1, 128, 16, 16], "dtype": "float32", "is_parameter": False},
            "w_conv": {"shape": [256, 128, 8, 8], "dtype": "float32", "is_parameter": True, "weight_name": "w_conv"},
            "w_lin": {"shape": [1024, 2048], "dtype": "float32", "is_parameter": True, "weight_name": "w_lin"},
            "w_norm": {"shape": [256], "dtype": "float32", "is_parameter": True, "weight_name": "w_norm"},
            "t_conv": {"shape": [1, 256, 9, 9], "dtype": "float32", "is_parameter": False},
            "y": {"shape": [1, 1024], "dtype": "float32", "is_parameter": False},
            "y2": {"shape": [1, 1024], "dtype": "float32", "is_parameter": False},
        },
        "ops": {
            "op_conv": {
                "op_type": "aten.convolution.default",
                "input_tensor_ids": ["x", "w_conv"],
                "output_tensor_ids": ["t_conv"],
                "attributes": {"stride": [1, 1], "padding": [0, 0], "dilation": [1, 1], "transposed": False, "output_padding": [0, 0], "groups": 1},
            },
            "op_lin": {
                "op_type": "aten.linear.default",
                "input_tensor_ids": ["t_conv", "w_lin"],
                "output_tensor_ids": ["y"],
                "attributes": {},
            },
            "op_norm": {
                "op_type": "aten.mul.Tensor",
                "input_tensor_ids": ["y", "w_norm"],
                "output_tensor_ids": ["y2"],
                "attributes": {},
            },
        },
        "execution_order": ["op_conv", "op_lin", "op_norm"],
    }
    weights_index = {
        "format": "nbx-weights-index",
        "shards": {"shard_000.safetensors": {"size_bytes": conv_bytes + lin_bytes + norm_bytes}},
        "tensors": {
            "w_conv": {"shard": "shard_000.safetensors", "shape": [256, 128, 8, 8], "dtype": "float32", "size_bytes": conv_bytes},
            "w_lin": {"shard": "shard_000.safetensors", "shape": [1024, 2048], "dtype": "float32", "size_bytes": lin_bytes},
            "w_norm": {"shard": "shard_000.safetensors", "shape": [256], "dtype": "float32", "size_bytes": norm_bytes},
        },
    }
    neurotax_map = {
        "mappings": {
            "conv_in.weight": "w_conv",
            "proj_out.weight": "w_lin",
            "norm.weight": "w_norm",
        }
    }

    (cdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (cdir / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (cdir / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    (comp_dir / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(json.dumps(weights_index), encoding="utf-8")
    (comp_dir / "neurotax_map.json").write_text(json.dumps(neurotax_map), encoding="utf-8")
    (comp_dir / "profile.json").write_text(json.dumps({"config": {"creator_dtype": "float32"}}), encoding="utf-8")
    _sh_hdr = json.dumps({
        "w_conv": {"dtype": "F32", "shape": [256, 128, 8, 8], "data_offsets": [0, conv_bytes]},
        "w_lin": {"dtype": "F32", "shape": [1024, 2048], "data_offsets": [conv_bytes, conv_bytes + lin_bytes]},
        "w_norm": {"dtype": "F32", "shape": [256], "data_offsets": [conv_bytes + lin_bytes, conv_bytes + lin_bytes + norm_bytes]},
    }).encode("utf-8")
    (comp_dir / "weights" / "shard_000.safetensors").write_bytes(struct.pack("<Q", len(_sh_hdr)) + _sh_hdr)

    # LoRA touching ONLY conv_in (8 MiB), NOT proj_out or norm
    lora_conv = tmp_path / "lora_conv.safetensors"
    _write_safetensors(lora_conv, {
        "unet.conv_in.lora_A.weight": np.zeros((4, 128, 8, 8), dtype=np.float32),
        "unet.conv_in.lora_B.weight": np.zeros((256, 4, 1, 1), dtype=np.float32),
    })
    # Second LoRA touching BOTH conv_in (duplicate!) and proj_out (8 MiB)
    lora_both = tmp_path / "lora_both.safetensors"
    _write_safetensors(lora_both, {
        "unet.conv_in.lora.down.weight": np.zeros((4, 128, 8, 8), dtype=np.float32),
        "unet.conv_in.lora.up.weight": np.zeros((256, 4, 1, 1), dtype=np.float32),
        "unet.proj_out.lora_A.weight": np.zeros((4, 2048), dtype=np.float32),
        "unet.proj_out.lora_B.weight": np.zeros((1024, 4), dtype=np.float32),
    })
    return cdir, lora_conv, lora_both, conv_bytes, lin_bytes, norm_bytes


class TestPrismUserLoraBackupAccounting:
    """Point 2: Prism counts the original-weight backup copy kept alongside fused LoRA weights."""

    def test_header_only_target_resolution_deduplicates_and_validates(self, tmp_path):
        from neurobrix.core.module.weights.user_lora import (
            lora_backup_weight_bytes,
            read_safetensors_header,
            resolve_lora_targets_for_plan,
        )

        cdir, lora_conv, lora_both, conv_bytes, lin_bytes, norm_bytes = _make_prism_lora_container(tmp_path)
        topo = json.loads((cdir / "topology.json").read_text(encoding="utf-8"))

        hdr = read_safetensors_header(lora_conv)
        assert "unet.conv_in.lora_A.weight" in hdr

        # Single LoRA touching conv_in only
        targets1 = resolve_lora_targets_for_plan(cdir, topo, str(lora_conv))
        assert targets1 == {"unet": {"w_conv"}}

        # Two LoRAs overlapping on conv_in -> deduplicated (still 1 backup copy per weight)
        targets2 = resolve_lora_targets_for_plan(cdir, topo, [str(lora_conv), str(lora_both)])
        assert targets2 == {"unet": {"w_conv", "w_lin"}}

        entries = [
            ("w_conv", conv_bytes, [256, 128, 8, 8], "F32"),
            ("w_lin", lin_bytes, [1024, 2048], "F32"),
            ("w_norm", norm_bytes, [256], "F32"),
            ("w_lin_scale", 4096, [1024, 1], "F32"),
        ]
        # Dense fp16 (dtype_mult=0.5) for conv only
        assert lora_backup_weight_bytes(entries, {"w_conv"}, 0.5) == int(conv_bytes * 0.5)
        # Pre-quantized int8+scale: both w_lin and w_lin_scale counted
        assert lora_backup_weight_bytes(entries, {"w_lin"}, 1.0) == lin_bytes + 4096
        # Runtime quantized via held_quant: uses held_quant[name] directly (no double-counting _scale)
        assert lora_backup_weight_bytes(entries, {"w_lin"}, 1.0, held_quant={"w_lin": 2_200_000}) == 2_200_000

        # Error branches
        bad_short = tmp_path / "short.safetensors"
        bad_short.write_bytes(b"123")
        with pytest.raises(ValueError, match="too short"):
            read_safetensors_header(bad_short)

        bad_corrupt = tmp_path / "corrupt.safetensors"
        bad_corrupt.write_bytes(struct.pack("<Q", 999999) + b"{}")
        with pytest.raises(ValueError, match="corrupt"):
            read_safetensors_header(bad_corrupt)

        bad_incomplete = tmp_path / "incomplete.safetensors"
        _write_safetensors(bad_incomplete, {"unet.conv_in.lora_A.weight": np.zeros((4, 128, 8, 8), dtype=np.float32)})
        with pytest.raises(ValueError, match="incomplete LoRA pair"):
            resolve_lora_targets_for_plan(cdir, topo, str(bad_incomplete))

    @pytest.mark.parametrize("branch", ["pytorch", "triton"])
    def test_prism_compute_memory_adds_exact_lora_backup_bytes_both_branches(self, tmp_path, branch):
        """Both PyTorch and Triton PrismSolver count lora_backup_bytes in weight_bytes and total_bytes."""
        if branch == "pytorch" and not _HAS_TORCH:
            pytest.skip("pytorch branch requires torch")
        from neurobrix.nbx.container import NBXContainer

        cdir, lora_conv, lora_both, conv_bytes, lin_bytes, _norm_bytes = _make_prism_lora_container(tmp_path)
        container = NBXContainer.load(str(cdir))

        if branch == "pytorch":
            from neurobrix.pytorch.prism.loader import load_profile
            from neurobrix.pytorch.prism.profiler import InputConfig
            from neurobrix.pytorch.prism.solver import PrismSolver
        else:
            from neurobrix.triton.prism.loader import load_profile
            from neurobrix.triton.prism.profiler import InputConfig
            from neurobrix.triton.prism.solver import PrismSolver

        profile = load_profile("a10-24g")
        solver = PrismSolver()
        solver._mode = "compiled" if branch == "pytorch" else "triton"
        ic_none = InputConfig(batch_size=1, height=64, width=64, lora_path=None)
        ic_conv = InputConfig(batch_size=1, height=64, width=64, lora_path=str(lora_conv))
        ic_both = InputConfig(batch_size=1, height=64, width=64, lora_path=[str(lora_conv), str(lora_both)])

        comps = container.get_neural_components()
        dtypes = {"unet": "float32"}

        mem_none = solver._compute_memory(container, comps, ic_none, profile=profile, component_dtypes=dtypes)["unet"]
        mem_conv = solver._compute_memory(container, comps, ic_conv, profile=profile, component_dtypes=dtypes)["unet"]
        mem_both = solver._compute_memory(container, comps, ic_both, profile=profile, component_dtypes=dtypes)["unet"]

        assert mem_none.lora_backup_bytes == 0
        assert mem_conv.lora_backup_bytes == conv_bytes
        assert mem_conv.weight_bytes == mem_none.weight_bytes + conv_bytes
        assert mem_conv.total_bytes >= mem_none.total_bytes + conv_bytes

        # Overlapping LoRAs deduplicated: conv_bytes + lin_bytes (not 2*conv_bytes + lin_bytes)
        assert mem_both.lora_backup_bytes == conv_bytes + lin_bytes
        assert mem_both.weight_bytes == mem_none.weight_bytes + conv_bytes + lin_bytes
        assert mem_both.total_bytes >= mem_none.total_bytes + conv_bytes + lin_bytes

        # Verify held_peak_bytes includes lora_backup_bytes (kills held_peak_bytes mutant in both branches)
        if branch == "triton":
            assert mem_none.held_peak_bytes is not None
            assert mem_conv.held_peak_bytes == mem_none.held_peak_bytes + conv_bytes
            assert mem_both.held_peak_bytes == mem_none.held_peak_bytes + conv_bytes + lin_bytes
        else:
            from neurobrix.pytorch.prism.profiler import ActivationProfiler
            orig_fn = ActivationProfiler.estimate_peak_memory
            def _profile_with_held(self_prof, *args, **kwargs):
                res = orig_fn(self_prof, *args, **kwargs)
                res.held_peak_bytes = 4 * 1024 * 1024
                return res
            ActivationProfiler.estimate_peak_memory = _profile_with_held
            try:
                m_hp_none = solver._compute_memory(container, comps, ic_none, profile=profile, component_dtypes=dtypes)["unet"]
                m_hp_conv = solver._compute_memory(container, comps, ic_conv, profile=profile, component_dtypes=dtypes)["unet"]
            finally:
                ActivationProfiler.estimate_peak_memory = orig_fn
            assert m_hp_none.held_peak_bytes is not None
            assert m_hp_conv.held_peak_bytes == m_hp_none.held_peak_bytes + conv_bytes

        # Verify fp16 execution scales backup bytes by dtype_mult=0.5 (F32 stored -> fp16 held)
        dtypes_fp16 = {"unet": "float16"}
        mem_none_16 = solver._compute_memory(container, comps, ic_none, profile=profile, component_dtypes=dtypes_fp16)["unet"]
        mem_conv_16 = solver._compute_memory(container, comps, ic_conv, profile=profile, component_dtypes=dtypes_fp16)["unet"]
        assert mem_conv_16.lora_backup_bytes == conv_bytes // 2
        assert mem_conv_16.weight_bytes == mem_none_16.weight_bytes + (conv_bytes // 2)

    def test_triton_memory_cache_distinguishes_lora_and_restores_target_keys(self, tmp_path):
        """Triton plan_cache does not alias LoRA vs non-LoRA and restores _lora_target_keys on cache hit."""
        from neurobrix.nbx.container import NBXContainer
        from neurobrix.triton.prism.loader import load_profile
        from neurobrix.triton.prism.plan_cache import clear_solve_caches, init_solve_caches
        from neurobrix.triton.prism.profiler import InputConfig
        from neurobrix.triton.prism.solver import PrismSolver

        cdir, lora_conv, _lora_both, conv_bytes, _lin_bytes, _norm_bytes = _make_prism_lora_container(tmp_path)
        container = NBXContainer.load(str(cdir))
        profile = load_profile("a10-24g")
        solver = PrismSolver()
        solver._mode = "triton"
        init_solve_caches(solver)
        try:
            comps = container.get_neural_components()
            dtypes = {"unet": "float32"}
            m0 = solver._compute_memory(container, comps, InputConfig(batch_size=1, height=64, width=64), profile, dtypes)["unet"]
            assert m0.lora_backup_bytes == 0
            assert solver._lora_target_keys == {}

            ic_lora = InputConfig(batch_size=1, height=64, width=64, lora_path=str(lora_conv))
            m1 = solver._compute_memory(container, comps, ic_lora, profile, dtypes)["unet"]
            assert m1.lora_backup_bytes == conv_bytes
            assert solver._lora_target_keys == {"unet": {"w_conv"}}

            # Wipe _lora_target_keys and re-query cached ic_lora -> must restore _lora_target_keys
            solver._lora_target_keys = {}
            m2 = solver._compute_memory(container, comps, ic_lora, profile, dtypes)["unet"]
            assert m2.lora_backup_bytes == conv_bytes
            assert solver._lora_target_keys == {"unet": {"w_conv"}}
        finally:
            clear_solve_caches(solver)

    @pytest.mark.parametrize("branch", ["pytorch", "triton"])
    def test_plan_weight_bytes_at_least_measured_live_peak_with_lora(self, tmp_path, branch):
        """Card criterion: Prism planned weight bytes >= measured live tensor bytes (originals + fused) during LoRA run."""
        if branch == "pytorch" and not _HAS_TORCH:
            pytest.skip("pytorch branch requires torch")
        from neurobrix.core.module.weights.user_lora import apply_lora_to_weights_dict, resolve_lora_deltas
        from neurobrix.nbx.container import NBXContainer

        cdir, lora_conv, _lora_both, conv_bytes, lin_bytes, norm_bytes = _make_prism_lora_container(tmp_path)
        container = NBXContainer.load(str(cdir))

        if branch == "pytorch":
            from neurobrix.pytorch.prism.loader import load_profile
            from neurobrix.pytorch.prism.profiler import InputConfig
            from neurobrix.pytorch.prism.solver import PrismSolver
        else:
            from neurobrix.triton.prism.loader import load_profile
            from neurobrix.triton.prism.profiler import InputConfig
            from neurobrix.triton.prism.solver import PrismSolver

        profile = load_profile("a10-24g")
        solver = PrismSolver()
        solver._mode = "compiled" if branch == "pytorch" else "triton"
        comps = container.get_neural_components()
        planned = solver._compute_memory(
            container, comps,
            InputConfig(batch_size=1, height=64, width=64, lora_path=str(lora_conv)),
            profile=profile, component_dtypes={"unet": "float32"},
        )["unet"]

        # Actually materialize live weights and apply LoRA via the real runtime path, measuring live tensor bytes
        deltas = resolve_lora_deltas(cdir, "unet", [(lora_conv, 1.0)])
        if branch == "pytorch":
            weights = {
                "w_conv": torch.zeros((256, 128, 8, 8), dtype=torch.float32),
                "w_lin": torch.zeros((1024, 2048), dtype=torch.float32),
                "w_norm": torch.zeros((256,), dtype=torch.float32),
            }
            restores = apply_lora_to_weights_dict(
                weights, deltas,
                to_f32_np=lambda t: t.detach().float().cpu().numpy(),
                from_f32_np=lambda arr, orig: torch.from_numpy(arr).to(device=orig.device, dtype=orig.dtype),
            )
            seen = {}
            for t in list(weights.values()) + list(restores.values()):
                seen[id(t)] = t.numel() * t.element_size()
            measured_live_bytes = sum(seen.values())
        else:
            import nbxtensor
            weights = {
                "w_conv": nbxtensor.Tensor.from_numpy(np.zeros((256, 128, 8, 8), dtype=np.float32), device="cpu"),
                "w_lin": nbxtensor.Tensor.from_numpy(np.zeros((1024, 2048), dtype=np.float32), device="cpu"),
                "w_norm": nbxtensor.Tensor.from_numpy(np.zeros((256,), dtype=np.float32), device="cpu"),
            }
            restores = apply_lora_to_weights_dict(
                weights, deltas,
                to_f32_np=lambda t: np.asarray(t.float().numpy(), dtype=np.float32),
                from_f32_np=lambda arr, orig: nbxtensor.Tensor.from_numpy(arr.astype(np.float32, copy=False), device="cpu"),
            )
            seen = {}
            for t in list(weights.values()) + list(restores.values()):
                seen[id(t)] = int(np.prod(t.shape)) * 4
            measured_live_bytes = sum(seen.values())

        expected_live = conv_bytes + lin_bytes + norm_bytes + conv_bytes
        assert measured_live_bytes == expected_live
        assert planned.weight_bytes >= measured_live_bytes
        assert planned.total_bytes >= measured_live_bytes

    def test_serving_request_plan_triggers_replan_when_lora_changes(self, tmp_path):
        """Serving request_plan.input_config_of replans when a request introduces or changes lora_path."""
        from neurobrix.pytorch.prism.profiler import InputConfig
        from neurobrix.serving.request_plan import input_config_of

        cdir, lora_conv, _lora_both, *_ = _make_prism_lora_container(tmp_path)
        topo = json.loads((cdir / "topology.json").read_text(encoding="utf-8"))
        defaults = json.loads((cdir / "runtime" / "defaults.json").read_text(encoding="utf-8"))

        planned = InputConfig(batch_size=1, height=64, width=64, guidance_passes=None, num_frames=None, told_frames=None, lora_path=None)
        # Same request without LoRA -> no replan
        assert input_config_of({}, planned, defaults, topo, cdir, decode_session=False) is None
        # Request with LoRA -> triggers replan carrying lora_path
        replanned = input_config_of({"lora_path": str(lora_conv)}, planned, defaults, topo, cdir, decode_session=False)
        assert replanned is not None
        assert replanned.lora_path == str(lora_conv)
        # Decode session with LoRA -> triggers replan too
        replanned_dec = input_config_of({"lora_path": str(lora_conv)}, planned, defaults, topo, cdir, decode_session=True)
        assert replanned_dec is not None
        assert replanned_dec.lora_path == str(lora_conv)

    @pytest.mark.parametrize("branch", ["pytorch", "triton"])
    def test_prism_solve_changes_placement_when_lora_backup_exceeds_gpu_budget(self, tmp_path, branch, monkeypatch):
        """Full PrismSolver.solve(): a GPU that fits the base model on single_gpu must not place it on single_gpu
        when LoRA backup weights push total demand over the card's usable memory."""
        if branch == "pytorch" and not _HAS_TORCH:
            pytest.skip("pytorch branch requires torch")
        import copy
        from neurobrix.nbx.container import NBXContainer

        cdir, lora_conv, _lora_both, conv_bytes, _lin_bytes, _norm_bytes = _make_prism_lora_container(tmp_path)
        container = NBXContainer.load(str(cdir))

        if branch == "pytorch":
            from neurobrix.pytorch.prism import solver as S
            from neurobrix.pytorch.prism.loader import load_profile
            from neurobrix.pytorch.prism.memory_budget import DeviceReading
            from neurobrix.pytorch.prism.profiler import InputConfig
            from neurobrix.pytorch.prism.solver import PrismSolver
        else:
            from neurobrix.triton.prism import solver as S
            from neurobrix.triton.prism.loader import load_profile
            from neurobrix.triton.prism.memory_budget import DeviceReading
            from neurobrix.triton.prism.profiler import InputConfig
            from neurobrix.triton.prism.solver import PrismSolver

        profile = copy.deepcopy(load_profile("c4140-4xv100-16GB-nvlink"))
        profile.devices = profile.devices[:1]
        if getattr(profile.devices[0], "runtime_context_mb", None) is None:
            profile.devices[0].runtime_context_mb = 300.0
        mode = "compiled" if branch == "pytorch" else "triton"
        ic_none = InputConfig(batch_size=1, height=64, width=64, lora_path=None)
        ic_lora = InputConfig(batch_size=1, height=64, width=64, lora_path=str(lora_conv))

        active_mem = [float(profile.devices[0].memory_mb)]
        monkeypatch.setattr(S, "read_device_sharing", lambda _i: DeviceReading(kind="device", capacity_mb=active_mem[0], free_mb=active_mem[0]))

        # Baseline full solve on spacious GPU: both fit on single_gpu, plan_lora counts lora_backup_bytes
        plan_spacious_none = PrismSolver().solve(container, profile, ic_none, mode=mode)
        plan_spacious_lora = PrismSolver().solve(container, profile, ic_lora, mode=mode)
        assert plan_spacious_none.strategy == "single_gpu"
        assert plan_spacious_lora.strategy == "single_gpu"
        assert plan_spacious_lora.component_memory["unet"].lora_backup_bytes == conv_bytes
        assert (
            plan_spacious_lora.component_memory["unet"].weight_bytes
            == plan_spacious_none.component_memory["unet"].weight_bytes + conv_bytes
        )
        assert plan_spacious_lora.total_memory_mb > plan_spacious_none.total_memory_mb

        # Tight GPU budget: fits without LoRA, but NOT with +8 MiB LoRA backup.
        # Derive the exact card budget from _effective_capacity_mb so the card sits strictly between base and base+backup.
        from neurobrix.core.config.container_contract import ContractRefusal

        base_mb = plan_spacious_none.component_memory["unet"].total_mb
        backup_mb = conv_bytes / (1024 * 1024)
        probe_solver = PrismSolver()
        probe_solver._mode = mode
        probe_solver._container_for_cuts = container
        probe_devs = probe_solver._prepare_devices(profile)
        eff_spacious = probe_solver._effective_capacity_mb(probe_devs[0])
        context_reserve_mb = float(profile.devices[0].memory_mb) - eff_spacious
        target_eff = base_mb + backup_mb * 0.4
        tight_mb = int(context_reserve_mb + target_eff)
        tight_profile = copy.deepcopy(profile)
        tight_profile.devices[0].memory_mb = tight_mb
        active_mem[0] = float(tight_mb)
        eff_tight = probe_solver._effective_capacity_mb(probe_solver._prepare_devices(tight_profile)[0])
        tight_mb += int(round(target_eff - eff_tight))
        tight_profile.devices[0].memory_mb = tight_mb
        active_mem[0] = float(tight_mb)

        plan_tight_none = PrismSolver().solve(container, tight_profile, ic_none, mode=mode)
        assert plan_tight_none.strategy == "single_gpu"

        refused = False
        plan_tight_lora = None
        try:
            plan_tight_lora = PrismSolver().solve(container, tight_profile, ic_lora, mode=mode)
        except (RuntimeError, ValueError, ContractRefusal):
            refused = True
        if not refused:
            assert plan_tight_lora is not None
            assert plan_tight_lora.strategy != "single_gpu", (
                f"LoRA backup ({backup_mb:.1f} MiB) exceeded tight card ({tight_mb} MiB) "
                f"but Prism still chose single_gpu"
            )


# =============================================================================
# 4. Mutant killer for scale_sizes_for_lora + Diffusers metadata / Kohya / Legacy
# =============================================================================


def test_scale_sizes_for_lora_doubles_targeted_keys_and_scales_only():
    """scale_sizes_for_lora must double LoRA-targeted keys (and their _scale) while keeping others single."""
    sizes_by_comp = {
        "unet": {
            "w_conv": 1000,
            "w_lin": 2000,
            "w_lin_scale": 64,
            "w_norm": 500,
        },
        "vae": {"w_vae": 4000},
    }
    scaled = scale_sizes_for_lora(
        sizes_by_comp,
        wmult={"unet": 0.5},
        lora_keys_by_comp={"unet": {"w_conv", "w_lin"}},
    )
    assert scaled["unet"]["w_conv"] == 1000       # int(1000 * 0.5) * 2
    assert scaled["unet"]["w_lin"] == 2000        # int(2000 * 0.5) * 2
    assert scaled["unet"]["w_lin_scale"] == 64    # int(64 * 0.5) * 2
    assert scaled["unet"]["w_norm"] == 250        # int(500 * 0.5) * 1
    assert scaled["vae"]["w_vae"] == 4000         # untouched component

    scaled_no_mult = scale_sizes_for_lora(
        sizes_by_comp,
        wmult={},
        lora_keys_by_comp={"unet": {"w_conv"}},
    )
    assert scaled_no_mult["unet"]["w_conv"] == 2000
    assert scaled_no_mult["unet"]["w_lin"] == 2000


class TestDiffusersMetadataKohyaAndLegacyParity:
    """Parity against real diffusers UNet2DConditionModel: save_lora_adapter metadata (alpha != rank,
    alpha_pattern, rank_pattern, use_rslora, prefixed metadata), Kohya format, and legacy diffusers format."""

    @staticmethod
    def _tiny_unet():
        diffusers = pytest.importorskip("diffusers")
        torch_mod = pytest.importorskip("torch")
        torch_mod.manual_seed(7)
        return diffusers.UNet2DConditionModel(
            sample_size=8,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(16, 32),
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=16,
            norm_num_groups=4,
            attention_head_dim=8,
        ).eval()

    @pytest.mark.parametrize(
        "r,lora_alpha,use_rslora,alpha_pattern,rank_pattern",
        [
            (4, 4, False, {}, {}),
            (4, 8, False, {}, {}),
            (8, 2, False, {}, {}),
            (4, 8, True, {}, {}),
            (4, 8, False, {"conv1": 16, "^conv_in": 2}, {"conv1": 2}),
        ],
    )
    def test_diffusers_save_lora_adapter_metadata_exact_parity_vs_fuse_lora(
        self, tmp_path, r, lora_alpha, use_rslora, alpha_pattern, rank_pattern
    ):
        """LoRA saved by diffusers save_lora_adapter (alpha in __metadata__['lora_adapter_metadata']) must match fuse_lora."""
        peft_mod = pytest.importorskip("peft")
        torch_mod = pytest.importorskip("torch")

        unet = self._tiny_unet()
        base_sd = {k: v.detach().clone().float().numpy() for k, v in unet.state_dict().items()}
        cfg = peft_mod.LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            alpha_pattern=alpha_pattern,
            rank_pattern=rank_pattern,
            target_modules=["conv_in", "conv1", "conv2", "to_q", "to_k", "to_v", "to_out.0"],
        )
        unet.add_adapter(cfg, adapter_name="default")
        torch_mod.manual_seed(123)
        for name, param in unet.named_parameters():
            if "lora_B" in name or "lora_A" in name:
                with torch_mod.no_grad():
                    param.copy_(torch_mod.randn_like(param) * 0.2)

        lora_dir = tmp_path / f"lora_r{r}_a{lora_alpha}_rs{int(use_rslora)}"
        unet.save_lora_adapter(str(lora_dir))
        lora_file = lora_dir / "pytorch_lora_weights.safetensors"
        assert lora_file.is_file()

        lora_scale = 0.75
        unet.fuse_lora(lora_scale=lora_scale)
        unet.unload_lora()
        ref_sd = {k: v.detach().clone().float().numpy() for k, v in unet.state_dict().items()}

        cdir = tmp_path / f"c_r{r}_a{lora_alpha}_rs{int(use_rslora)}"
        (cdir / "components" / "unet").mkdir(parents=True)
        forward = {k: f"nbx.{k}" for k in base_sd if k.endswith(".weight")}
        (cdir / "components" / "unet" / "neurotax_map.json").write_text(json.dumps(forward), encoding="utf-8")

        deltas = resolve_lora_deltas(cdir, "unet", [(lora_file, lora_scale)])
        assert len(deltas) > 0
        assert any(d.delta_f32.ndim == 4 for d in deltas)
        assert any(d.delta_f32.ndim == 2 for d in deltas)

        nbx_weights = {f"nbx.{k}": v.copy() for k, v in base_sd.items() if k.endswith(".weight")}
        restores = apply_lora_to_weights_dict(
            nbx_weights, deltas, to_f32_np=lambda a: a.astype(np.float32), from_f32_np=lambda a, _o: a
        )
        max_err = 0.0
        max_effect = 0.0
        for k, nbx_k in forward.items():
            err = float(np.max(np.abs(nbx_weights[nbx_k] - ref_sd[k])))
            eff = float(np.max(np.abs(ref_sd[k] - base_sd[k])))
            max_err = max(max_err, err)
            max_effect = max(max_effect, eff)
        assert max_effect > 0.05, "LoRA must have non-trivial effect"
        assert max_err < 1e-5, f"Mismatch vs diffusers fuse_lora: max_err={max_err} (effect={max_effect})"
        nbx_weights.update(restores)
        for k, nbx_k in forward.items():
            np.testing.assert_array_equal(nbx_weights[nbx_k], base_sd[k])

    def test_prefixed_lora_adapter_metadata_unet_and_transformer(self, tmp_path):
        """Prefixed metadata as written by diffusers save_lora_weights (unet.lora_alpha, unet.alpha_pattern, unet.use_rslora)."""
        rng = np.random.default_rng(5)
        A = rng.standard_normal((4, 8, 3, 3)).astype(np.float32) * 0.2
        B = rng.standard_normal((16, 4, 1, 1)).astype(np.float32) * 0.2
        lora_path = tmp_path / "prefixed_meta.safetensors"
        meta_json = json.dumps({
            "unet.r": 4,
            "unet.lora_alpha": 12,
            "unet.use_rslora": True,
            "unet.alpha_pattern": {"conv1": 16},
            "unet.rank_pattern": {},
        })
        tensors = {
            "unet.down_blocks.0.resnets.0.conv1.lora_A.weight": A,
            "unet.down_blocks.0.resnets.0.conv1.lora_B.weight": B,
            "unet.down_blocks.0.resnets.0.conv2.lora_A.weight": A,
            "unet.down_blocks.0.resnets.0.conv2.lora_B.weight": B,
        }
        hdr = {"__metadata__": {"lora_adapter_metadata": meta_json}}
        body = bytearray()
        for k, arr in tensors.items():
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            hdr[k] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(raw)]}
            body.extend(raw)
        hb = json.dumps(hdr).encode("utf-8")
        lora_path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))

        cdir = tmp_path / "c_pref"
        (cdir / "components" / "unet").mkdir(parents=True)
        forward = {
            "down_blocks.0.resnets.0.conv1.weight": "nbx.conv1",
            "down_blocks.0.resnets.0.conv2.weight": "nbx.conv2",
        }
        (cdir / "components" / "unet" / "neurotax_map.json").write_text(json.dumps(forward), encoding="utf-8")

        deltas = {d.target_key: d.delta_f32 for d in resolve_lora_deltas(cdir, "unet", [(lora_path, 0.5)])}
        expected_conv1 = compute_lora_delta_np(A, B, alpha=16.0, lora_scale=0.5, use_rslora=True)
        expected_conv2 = compute_lora_delta_np(A, B, alpha=12.0, lora_scale=0.5, use_rslora=True)
        np.testing.assert_allclose(deltas["nbx.conv1"], expected_conv1, atol=1e-6)
        np.testing.assert_allclose(deltas["nbx.conv2"], expected_conv2, atol=1e-6)

    def test_kohya_format_conv_and_linear_parity_and_prism_header(self, tmp_path):
        """Kohya format (lora_unet_down_blocks_0_resnets_0_conv1.lora_down.weight + .alpha, to_q, to_out_0)
        must match diffusers conversion + fuse_lora and resolve cleanly in Prism header-only pricing."""
        diffusers_conv = pytest.importorskip("diffusers.loaders.lora_conversion_utils")
        torch_mod = pytest.importorskip("torch")

        unet = self._tiny_unet()
        base_sd = {k: v.detach().clone().float().numpy() for k, v in unet.state_dict().items()}
        rng = np.random.default_rng(42)

        conv_key = "down_blocks.0.resnets.0.conv1"
        to_q_key = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q"
        to_out_key = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0"
        c_out, c_in, kh, kw = base_sd[f"{conv_key}.weight"].shape
        q_out, q_in = base_sd[f"{to_q_key}.weight"].shape
        o_out, o_in = base_sd[f"{to_out_key}.weight"].shape

        r = 4
        kohya_np = {
            "lora_unet_down_blocks_0_resnets_0_conv1.lora_down.weight": rng.standard_normal((r, c_in, kh, kw)).astype(np.float32) * 0.2,
            "lora_unet_down_blocks_0_resnets_0_conv1.lora_up.weight": rng.standard_normal((c_out, r, 1, 1)).astype(np.float32) * 0.2,
            "lora_unet_down_blocks_0_resnets_0_conv1.alpha": np.array(8.0, dtype=np.float32),
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight": rng.standard_normal((r, q_in)).astype(np.float32) * 0.2,
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight": rng.standard_normal((q_out, r)).astype(np.float32) * 0.2,
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.alpha": np.array(6.0, dtype=np.float32),
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0.lora_down.weight": rng.standard_normal((r, o_in)).astype(np.float32) * 0.2,
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0.lora_up.weight": rng.standard_normal((o_out, r)).astype(np.float32) * 0.2,
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0.alpha": np.array(2.0, dtype=np.float32),
        }
        lora_path = tmp_path / "kohya.safetensors"
        _write_safetensors(lora_path, kohya_np)

        from diffusers.utils.state_dict_utils import convert_unet_state_dict_to_peft
        diffusers_sd, network_alphas = diffusers_conv._convert_non_diffusers_lora_to_diffusers(
            {k: torch_mod.from_numpy(v.copy()) for k, v in kohya_np.items()}
        )
        network_alphas = convert_unet_state_dict_to_peft(
            {k.replace(".down.weight.alpha", ".down.alpha"): v for k, v in network_alphas.items()}
        )
        network_alphas = {k.replace(".lora_A.alpha", ".alpha"): v for k, v in network_alphas.items()}
        unet.load_lora_adapter(diffusers_sd, network_alphas=network_alphas, prefix="unet")
        unet.fuse_lora(lora_scale=0.5)
        unet.unload_lora()
        ref_sd = {k: v.detach().clone().float().numpy() for k, v in unet.state_dict().items()}

        cdir = tmp_path / "c_kohya"
        (cdir / "components" / "unet").mkdir(parents=True)
        forward = {k: f"nbx.{k}" for k in base_sd if k.endswith(".weight")}
        (cdir / "components" / "unet" / "neurotax_map.json").write_text(json.dumps(forward), encoding="utf-8")

        target_keys = resolve_lora_target_keys(cdir, "unet", [lora_path])
        assert target_keys == {f"nbx.{conv_key}.weight", f"nbx.{to_q_key}.weight", f"nbx.{to_out_key}.weight"}

        deltas = resolve_lora_deltas(cdir, "unet", [(lora_path, 0.5)])
        nbx_weights = {f"nbx.{k}": v.copy() for k, v in base_sd.items() if k.endswith(".weight")}
        apply_lora_to_weights_dict(
            nbx_weights, deltas, to_f32_np=lambda a: a.astype(np.float32), from_f32_np=lambda a, _o: a
        )
        for k in (f"{conv_key}.weight", f"{to_q_key}.weight", f"{to_out_key}.weight"):
            np.testing.assert_allclose(nbx_weights[f"nbx.{k}"], ref_sd[k], atol=1e-5)

        cdir_amb = tmp_path / "c_amb"
        (cdir_amb / "components" / "unet").mkdir(parents=True)
        (cdir_amb / "components" / "unet" / "neurotax_map.json").write_text(
            json.dumps({"a.b_c.weight": "nbx.1", "a_b.c.weight": "nbx.2"}), encoding="utf-8"
        )
        amb_lora = tmp_path / "amb.safetensors"
        _write_safetensors(amb_lora, {
            "lora_unet_a_b_c.lora_down.weight": np.ones((2, 4), dtype=np.float32),
            "lora_unet_a_b_c.lora_up.weight": np.ones((4, 2), dtype=np.float32),
        })
        with pytest.raises(ValueError, match="ambiguous Kohya LoRA key"):
            resolve_lora_target_keys(cdir_amb, "unet", [amb_lora])

    def test_legacy_diffusers_processor_lora_format_parity_and_prism(self, tmp_path):
        """Legacy diffusers format (attn1.processor.to_q_lora.down.weight, to_out_lora.down.weight) matches diffusers."""
        torch_mod = pytest.importorskip("torch")
        sd_utils = pytest.importorskip("diffusers.utils.state_dict_utils")

        rng = np.random.default_rng(19)
        Aq = rng.standard_normal((4, 16)).astype(np.float32) * 0.2
        Bq = rng.standard_normal((16, 4)).astype(np.float32) * 0.2
        Ao = rng.standard_normal((4, 16)).astype(np.float32) * 0.2
        Bo = rng.standard_normal((16, 4)).astype(np.float32) * 0.2

        legacy_np = {
            "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.processor.to_q_lora.down.weight": Aq,
            "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.processor.to_q_lora.up.weight": Bq,
            "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.processor.to_out_lora.down.weight": Ao,
            "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.processor.to_out_lora.up.weight": Bo,
        }
        peft_sd = sd_utils.convert_unet_state_dict_to_peft({k: torch_mod.from_numpy(v) for k, v in legacy_np.items()})
        assert "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_A.weight" in peft_sd
        assert "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0.lora_A.weight" in peft_sd

        lora_path = tmp_path / "legacy_diffusers.safetensors"
        _write_safetensors(lora_path, legacy_np)

        cdir = tmp_path / "c_legacy"
        (cdir / "components" / "unet").mkdir(parents=True)
        forward = {
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight": "nbx.attn1.to_q",
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0.weight": "nbx.attn1.to_out.0",
        }
        (cdir / "components" / "unet" / "neurotax_map.json").write_text(json.dumps(forward), encoding="utf-8")

        assert resolve_lora_target_keys(cdir, "unet", [lora_path]) == {"nbx.attn1.to_q", "nbx.attn1.to_out.0"}
        deltas = {d.target_key: d.delta_f32 for d in resolve_lora_deltas(cdir, "unet", [(lora_path, 0.5)])}
        np.testing.assert_allclose(deltas["nbx.attn1.to_q"], compute_lora_delta_np(Aq, Bq, 4.0, 0.5), atol=1e-6)
        np.testing.assert_allclose(deltas["nbx.attn1.to_out.0"], compute_lora_delta_np(Ao, Bo, 4.0, 0.5), atol=1e-6)


# =============================================================================
# 7. Arbitration pass: strict unknown keys, dora_scale warning, DoRA, lora_B.bias
# =============================================================================


def test_unknown_lora_keys_refused_by_name_runtime_and_prism(tmp_path: Path):
    """Every unrecognized LoRA tensor key (including .diff / .diff_b) is refused by name at runtime and Prism planning."""
    rng = np.random.default_rng(71)
    a = rng.standard_normal((2, 4)).astype(np.float32)
    b = rng.standard_normal((4, 2)).astype(np.float32)

    for bad_key in (
        "blocks.0.attn.to_q.diff",
        "blocks.0.attn.to_q.diff_b",
        "blocks.0.attn.to_q.mystery_param",
    ):
        sd = {
            "blocks.0.attn.to_q.lora_A.weight": a,
            "blocks.0.attn.to_q.lora_B.weight": b,
            bad_key: np.zeros((4,), dtype=np.float32),
        }
        with pytest.raises(ValueError, match=re.escape(bad_key)):
            extract_lora_pairs_detailed(sd)

        safe_name = bad_key.replace(".", "_")
        lora_path = tmp_path / f"bad_{safe_name}.safetensors"
        _write_safetensors(lora_path, sd)
        cdir = tmp_path / f"c_{safe_name}"
        (cdir / "components" / "unet").mkdir(parents=True)
        (cdir / "components" / "unet" / "neurotax_map.json").write_text(
            json.dumps({"blocks.0.attn.to_q.weight": "nbx.q.w"}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match=re.escape(bad_key)):
            resolve_lora_target_keys(cdir, "unet", [lora_path])

    # Orphan bias / dora magnitude / alpha keys refused in both runtime and header reader
    for orphan_key, orphan_shape in (
        ("orphan.layer.lora_B.bias", (4,)),
        ("orphan.layer.lora_magnitude_vector", (4,)),
        ("orphan.layer.alpha", ()),
    ):
        sd = {
            "blocks.0.attn.to_q.lora_A.weight": a,
            "blocks.0.attn.to_q.lora_B.weight": b,
            orphan_key: np.ones(orphan_shape, dtype=np.float32),
        }
        with pytest.raises(ValueError, match="orphan"):
            extract_lora_pairs_detailed(sd)
        hdr = {k: {"shape": list(v.shape), "dtype": "F32", "data_offsets": [0, 0]} for k, v in sd.items()}
        with pytest.raises(ValueError, match="orphan"):
            extract_lora_base_names(hdr)


def test_dora_scale_key_warns_and_is_stripped_runtime_and_prism(tmp_path: Path):
    """Only exception to unknown-key refusal: .dora_scale emits a UserWarning and is stripped (diffusers parity)."""
    rng = np.random.default_rng(73)
    a = rng.standard_normal((2, 4)).astype(np.float32)
    b = rng.standard_normal((4, 2)).astype(np.float32)
    sd = {
        "blocks.0.attn.to_q.lora_down.weight": a,
        "blocks.0.attn.to_q.lora_up.weight": b,
        "blocks.0.attn.to_q.dora_scale": np.ones((4,), dtype=np.float32),
    }
    with pytest.warns(UserWarning, match="dora_scale"):
        pairs = extract_lora_pairs_detailed(sd)
    assert len(pairs) == 1 and pairs[0].base == "blocks.0.attn.to_q"

    lora_path = tmp_path / "with_dora_scale.safetensors"
    _write_safetensors(lora_path, sd)
    cdir = tmp_path / "c_dora_scale"
    (cdir / "components" / "unet").mkdir(parents=True)
    (cdir / "components" / "unet" / "neurotax_map.json").write_text(
        json.dumps({"blocks.0.attn.to_q.weight": "nbx.q.w"}), encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="dora_scale"):
        assert resolve_lora_target_keys(cdir, "unet", [lora_path]) == {"nbx.q.w"}


def test_dora_and_lora_bias_parity_against_diffusers_unet_and_both_branches(tmp_path: Path):
    """Exact parity with diffusers save_lora_adapter + fuse_lora for DoRA (Linear+Conv2d) and lora_bias=True (Linear+Conv2d), plus warm PyTorch and Triton."""
    torch_mod = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    peft = pytest.importorskip("peft")

    def make_unet():
        torch_mod.manual_seed(0)
        return diffusers.UNet2DConditionModel(
            sample_size=8, in_channels=4, out_channels=4,
            block_out_channels=(32, 64), layers_per_block=1,
            cross_attention_dim=16, attention_head_dim=8, norm_num_groups=8,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        ).eval()

    # 1. DoRA (Linear to_q + Conv2d conv1) at scale=1.0 and scale=0.5
    dora_dir = tmp_path / "dora"
    dora_dir.mkdir()
    m = make_unet()
    m.add_adapter(peft.LoraConfig(r=4, lora_alpha=8, target_modules=["conv1", "to_q"], use_dora=True))
    for n, param in m.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            torch_mod.nn.init.normal_(param, std=0.05)
        elif "lora_magnitude_vector" in n:
            param.data.mul_(1.15)
    m.save_lora_adapter(dora_dir, weight_name="dora.safetensors")

    base_sd = {k: v.detach().numpy().copy() for k, v in make_unet().state_dict().items()}
    cdir = tmp_path / "c_dora"
    (cdir / "components" / "unet").mkdir(parents=True)
    (cdir / "components" / "unet" / "neurotax_map.json").write_text(
        json.dumps({k: k for k in base_sd}), encoding="utf-8"
    )
    for scale in (1.0, 0.5):
        ref_m = make_unet()
        ref_m.load_lora_adapter(str(dora_dir), weight_name="dora.safetensors", prefix=None)
        ref_m.fuse_lora(lora_scale=scale)
        ref_sd = {
            k.replace(".base_layer", ""): v.detach().numpy()
            for k, v in ref_m.state_dict().items()
            if "lora_" not in k and k.replace(".base_layer", "") in base_sd
        }
        deltas = resolve_lora_deltas(cdir, "unet", [(dora_dir / "dora.safetensors", scale)])
        assert any(d.dora_magnitude_f32 is not None for d in deltas)
        # PyTorch branch warm with -> without -> with
        pt_w = {k: torch_mod.from_numpy(v.copy()) for k, v in base_sd.items()}
        restores = apply_lora_to_weights_dict(
            pt_w, deltas,
            to_f32_np=lambda t: t.detach().cpu().to(torch_mod.float32).numpy(),
            from_f32_np=lambda a, orig: torch_mod.from_numpy(np.ascontiguousarray(a)).to(dtype=orig.dtype),
        )
        max_err = max(float(np.max(np.abs(pt_w[k].numpy() - ref_sd[k]))) for k in ref_sd)
        assert max_err < 1e-6, f"DoRA PyTorch max_err={max_err} at scale={scale}"
        pt_w.update(restores)
        assert max(float(np.max(np.abs(pt_w[k].numpy() - base_sd[k]))) for k in base_sd) == 0.0

    # Triton (nbxtensor) branch warm DoRA with -> without -> with
    if _HAS_NBXTENSOR:
        deltas_1 = resolve_lora_deltas(cdir, "unet", [(dora_dir / "dora.safetensors", 1.0)])
        ref_m1 = make_unet()
        ref_m1.load_lora_adapter(str(dora_dir), weight_name="dora.safetensors", prefix=None)
        ref_m1.fuse_lora(lora_scale=1.0)
        ref_sd1 = {
            k.replace(".base_layer", ""): v.detach().numpy()
            for k, v in ref_m1.state_dict().items()
            if "lora_" not in k and k.replace(".base_layer", "") in base_sd
        }
        tr_w = {k: nbxtensor.Tensor.from_numpy(v.copy(), device="cpu") for k, v in base_sd.items()}
        restores_tr = apply_lora_to_weights_dict(
            tr_w, deltas_1,
            to_f32_np=lambda t: np.asarray(t.numpy(), dtype=np.float32),
            from_f32_np=lambda a, orig: nbxtensor.Tensor.from_numpy(np.ascontiguousarray(a), device="cpu"),
        )
        max_err_tr = max(float(np.max(np.abs(np.asarray(tr_w[k].numpy()) - ref_sd1[k]))) for k in ref_sd1)
        assert max_err_tr < 1e-6, f"DoRA Triton max_err={max_err_tr}"
        tr_w.update(restores_tr)
        assert max(float(np.max(np.abs(np.asarray(tr_w[k].numpy()) - base_sd[k]))) for k in base_sd) == 0.0

    # 2. lora_bias=True on Conv2d (conv1) + Linear with bias (to_out.0) at scale=1.0 and scale=0.5
    bias_dir = tmp_path / "bias"
    bias_dir.mkdir()
    mb = make_unet()
    mb.add_adapter(peft.LoraConfig(r=4, lora_alpha=8, target_modules=["conv1", "to_out.0"], lora_bias=True))
    for n, param in mb.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            torch_mod.nn.init.normal_(param, std=0.05)
    mb.save_lora_adapter(bias_dir, weight_name="bias.safetensors")

    for scale in (1.0, 0.5):
        ref_mb = make_unet()
        ref_mb.load_lora_adapter(str(bias_dir), weight_name="bias.safetensors", prefix=None)
        ref_mb.fuse_lora(lora_scale=scale)
        ref_sdb = {
            k.replace(".base_layer", ""): v.detach().numpy()
            for k, v in ref_mb.state_dict().items()
            if "lora_" not in k and k.replace(".base_layer", "") in base_sd
        }
        deltas_b = resolve_lora_deltas(cdir, "unet", [(bias_dir / "bias.safetensors", scale)])
        bias_targets = {d.target_key for d in deltas_b if d.target_key.endswith(".bias")}
        assert bias_targets, "expected bias deltas for conv1 and to_out.0"
        pt_wb = {k: torch_mod.from_numpy(v.copy()) for k, v in base_sd.items()}
        restores_b = apply_lora_to_weights_dict(
            pt_wb, deltas_b,
            to_f32_np=lambda t: t.detach().cpu().to(torch_mod.float32).numpy(),
            from_f32_np=lambda a, orig: torch_mod.from_numpy(np.ascontiguousarray(a)).to(dtype=orig.dtype),
        )
        max_err_b = max(float(np.max(np.abs(pt_wb[k].numpy() - ref_sdb[k]))) for k in ref_sdb)
        assert max_err_b < 1e-6, f"lora_bias PyTorch max_err={max_err_b} at scale={scale}"
        pt_wb.update(restores_b)
        assert max(float(np.max(np.abs(pt_wb[k].numpy() - base_sd[k]))) for k in base_sd) == 0.0

    # 3. Prism accounts for the kept backup copy of bias tensors in addition to weight tensors
    target_keys = resolve_lora_target_keys(cdir, "unet", [bias_dir / "bias.safetensors"])
    bias_keys = {k for k in target_keys if k.endswith(".bias")}
    weight_keys = {k for k in target_keys if k.endswith(".weight")}
    assert bias_keys and weight_keys
    entries = [(k, int(v.nbytes), list(v.shape), str(v.dtype)) for k, v in base_sd.items()]
    with_bias_bytes = lora_backup_weight_bytes(entries, target_keys, dtype_mult=1.0)
    weight_only_bytes = lora_backup_weight_bytes(entries, weight_keys, dtype_mult=1.0)
    expected_bias_bytes = sum(int(base_sd[k].nbytes) for k in bias_keys)
    assert with_bias_bytes == weight_only_bytes + expected_bias_bytes
    scaled = scale_sizes_for_lora(
        {"unet": {k: int(v.nbytes) for k, v in base_sd.items()}},
        {"unet": 1.0},
        {"unet": target_keys},
    )
    for bk in bias_keys:
        assert scaled["unet"][bk] == 2 * int(base_sd[bk].nbytes)


def test_dora_conv1d_conv3d_and_bias_missing_refusal(tmp_path: Path):
    """DoRA works on Conv1d and Conv3d (1, out, 1, ...) and lora_B.bias on a biasless layer is refused by name."""
    rng = np.random.default_rng(79)
    for name, w_shape, mag_shape in (
        ("conv1d", (8, 4, 3), (1, 8, 1)),
        ("conv3d", (6, 4, 3, 3, 3), (1, 6, 1, 1, 1)),
    ):
        w = rng.standard_normal(w_shape).astype(np.float32)
        a = rng.standard_normal((2,) + w_shape[1:]).astype(np.float32) * 0.1
        b = rng.standard_normal((w_shape[0], 2) + (1,) * (len(w_shape) - 2)).astype(np.float32) * 0.1
        mag = np.abs(rng.standard_normal(mag_shape).astype(np.float32)) + 0.5
        lora_path = tmp_path / f"{name}_dora.safetensors"
        _write_safetensors(lora_path, {
            f"{name}.lora_A.weight": a,
            f"{name}.lora_B.weight": b,
            f"{name}.lora_magnitude_vector": mag,
        })
        cdir = tmp_path / f"c_{name}"
        (cdir / "components" / "net").mkdir(parents=True)
        (cdir / "components" / "net" / "neurotax_map.json").write_text(
            json.dumps({f"{name}.weight": f"nbx.{name}.w"}), encoding="utf-8"
        )
        deltas = resolve_lora_deltas(cdir, "net", [(lora_path, 1.0)])
        weights = {f"nbx.{name}.w": w.copy()}
        apply_lora_to_weights_dict(weights, deltas, to_f32_np=lambda x: x, from_f32_np=lambda x, _: x)
        eff = w + compute_lora_delta_np(a, b, 2.0, 1.0)
        wnorm = np.linalg.norm(eff.reshape(w_shape[0], -1), axis=1).astype(np.float32)
        expected = (mag.reshape(w_shape[0]) / wnorm).reshape((w_shape[0],) + (1,) * (eff.ndim - 1)) * eff
        np.testing.assert_allclose(weights[f"nbx.{name}.w"], expected, atol=1e-6)

    # Bias LoRA targeting a layer with no bias in neurotax_map.json is refused explicitly
    lora_nobias = tmp_path / "nobias.safetensors"
    _write_safetensors(lora_nobias, {
        "proj.lora_A.weight": rng.standard_normal((2, 4)).astype(np.float32),
        "proj.lora_B.weight": rng.standard_normal((4, 2)).astype(np.float32),
        "proj.lora_B.bias": rng.standard_normal((4,)).astype(np.float32),
    })
    cdir_nb = tmp_path / "c_nobias"
    (cdir_nb / "components" / "net").mkdir(parents=True)
    (cdir_nb / "components" / "net" / "neurotax_map.json").write_text(
        json.dumps({"proj.weight": "nbx.proj.w"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="proj"):
        resolve_lora_deltas(cdir_nb, "net", [(lora_nobias, 1.0)])
    with pytest.raises(ValueError, match="proj"):
        resolve_lora_target_keys(cdir_nb, "net", [lora_nobias])
