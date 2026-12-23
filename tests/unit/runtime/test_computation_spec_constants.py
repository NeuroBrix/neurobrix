"""Unit tests for computation_spec constant_key / constant_inline / legacy traced_data resolution.

Covers traced_buffer and interpolate_learned_pos_embed on both PyTorch (compiled) and Triton
(zero-Torch) branches, batched StoredConstants reads, RL11 traced_data compatibility,
ZERO FALLBACK refusals, and plan_inputs_extract isolation.
"""
from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.nbx.plan_inputs_extract import planned_graph


def _available_modes() -> tuple[str, ...]:
    """Select branches whose package directory/distribution is present in this environment.
    Selected branches then import normally so any broken install fails rather than skips."""
    modes = []
    if sys.modules.get("nbxtensor") is not None or importlib.util.find_spec("nbxtensor") is not None:
        modes.append("triton")
    if "torch" not in sys.modules or sys.modules["torch"] is not None:
        if importlib.util.find_spec("neurobrix.pytorch") is not None and importlib.util.find_spec("torch") is not None:
            modes.append("compiled")
    assert modes, "At least one engine branch (triton or compiled) must be available"
    return tuple(modes)


MODES = _available_modes()


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a minimal valid safetensors file using stdlib + numpy only (zero torch)."""
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("float64"): "F64",
    }
    header = {}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        header[name] = {
            "dtype": dtype_map[c_arr.dtype],
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in chunks:
            f.write(chunk)


def _to_numpy(val) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return val
    if hasattr(val, "to_numpy"):
        return val.to_numpy()
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _make_executor(
    mode: str,
    graph_dir: Path,
    runtime_h: int = 32,
    runtime_w: int = 32,
    monkeypatch=None,
    triton_interp_calls: list | None = None,
) -> GraphExecutor:
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode = mode
    ex.device = "cpu"
    ex.dtype = "float32"
    ex._dag = {"torch_dtype": "float32"}
    ex._weights = {}
    ex._graph_dir = str(graph_dir)
    ex._cache_path = None
    ex._component_name = "transformer"
    ex._runtime_height = runtime_h
    ex._runtime_width = runtime_w
    ex._component_handler = SimpleNamespace(get_latent_scale=lambda: 8)
    ex._computable_specs = {}
    if mode == "compiled":
        import torch
        ex._placement_torch_dtype = lambda: torch.float32
    else:
        import nbxtensor  # noqa: F401 - fail loudly if selected triton branch cannot import nbxtensor
        if monkeypatch is not None:
            gt = importlib.import_module("neurobrix.triton.core.runtime.graph_executor_triton")
            monkeypatch.setattr(gt, "array_to_engine", lambda _ex, arr, **kw: np.asarray(arr, dtype=np.float32))

            def _stub_interp(_ex, built, bg, rg, dim, rseq):
                if triton_interp_calls is not None:
                    triton_interp_calls.append((np.array(built, copy=True), bg, rg, dim, rseq))
                return np.broadcast_to(built[:, :1, :], (1, rseq, dim)).copy()

            monkeypatch.setattr(gt, "interpolate_pos_embed", _stub_interp)
    return ex


def _reader_module(mode: str):
    if mode == "triton":
        return importlib.import_module("nbxtensor.io")
    return importlib.import_module("neurobrix.pytorch.core.io.constants_file")


@pytest.mark.parametrize("mode", MODES)
def test_stored_buffer_constant_key_batched_single_read(tmp_path: Path, monkeypatch, mode: str):
    a1 = np.arange(24, dtype=np.float32).reshape(1, 6, 4) * 0.25
    a2 = np.linspace(-1.0, 1.0, 20, dtype=np.float32).reshape(1, 5, 4)
    _write_safetensors(tmp_path / "constants.safetensors", {"k_buf1": a1, "k_buf2": a2})

    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {
        "pos_embed_a": {
            "method": "traced_buffer",
            "constant_key": "k_buf1",
            "dtype": "float32",
            "traced_shape": [1, 6, 4],
            "shape": [1, 6, 4],
        },
        "pos_embed_b": {
            "method": "traced_buffer",
            "constant_key": "k_buf2",
            "dtype": "float32",
            "traced_shape": [1, 5, 4],
            "shape": [1, 5, 4],
        },
    }

    reader_mod = _reader_module(mode)
    calls = []
    real_read = reader_mod.read_stored_constants

    def counted_read(path, keys=None):
        calls.append((Path(path), sorted(keys) if keys is not None else None))
        return real_read(path, keys)

    monkeypatch.setattr(reader_mod, "read_stored_constants", counted_read)
    if mode == "triton":
        gt = importlib.import_module("neurobrix.triton.core.runtime.graph_executor_triton")
        monkeypatch.setattr(gt, "read_stored_constants", counted_read)

    ex._compute_computable_buffers()

    assert len(calls) == 1, f"expected 1 batched read_stored_constants call, got {len(calls)}"
    assert calls[0][1] == ["k_buf1", "k_buf2"]
    np.testing.assert_allclose(_to_numpy(ex._weights["pos_embed_a"]), a1, rtol=0, atol=0)
    np.testing.assert_allclose(_to_numpy(ex._weights["pos_embed_b"]), a2, rtol=0, atol=0)


@pytest.mark.parametrize("mode", MODES)
def test_stored_buffer_constant_inline_no_file_open(tmp_path: Path, monkeypatch, mode: str):
    arr = np.array([[[1.5, -2.0, 3.25, 0.5], [4.0, 5.0, -6.5, 7.0]]], dtype=np.float32)  # 32 bytes <= 64B
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {
        "small_buf": {
            "method": "traced_buffer",
            "constant_inline": base64.b64encode(arr.tobytes()).decode("ascii"),
            "dtype": "float32",
            "traced_shape": [1, 2, 4],
            "shape": [1, 2, 4],
        },
    }
    ex._compute_computable_buffers()
    np.testing.assert_allclose(_to_numpy(ex._weights["small_buf"]), arr, rtol=0, atol=0)


@pytest.mark.parametrize("mode", MODES)
def test_stored_buffer_legacy_data_rl11(tmp_path: Path, monkeypatch, mode: str):
    from neurobrix.core.config.container_contract import ContractRefusal
    arr = np.arange(12, dtype=np.float32).reshape(1, 3, 4) + 1.0
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {
        "legacy_buf": {
            "method": "traced_buffer",
            "traced_data": base64.b64encode(arr.tobytes()).decode("ascii"),
            "shape": [1, 3, 4],
            "dtype": "float32",
        },
    }
    with pytest.raises(ContractRefusal, match="traced_data"):
        ex._compute_computable_buffers()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("encoding", ["constant_key", "constant_inline"])
@pytest.mark.parametrize("runtime_size", [(32, 32), (64, 64), (16, 64)])
def test_interpolate_learned_pos_embed_all_encodings(
    tmp_path: Path, monkeypatch, mode: str, encoding: str, runtime_size: tuple[int, int]
):
    # vae_scale=8, patch_size=2 -> 32x32 gives 2x2 grid (seq=4), 64x64 gives 4x4 (seq=16),
    # 16x64 gives 1x4 (same seq=4 as 2x2 but different spatial axes: must interpolate!)
    built = (np.arange(16, dtype=np.float32).reshape(1, 4, 4) + 1.0) * 0.5  # 64 bytes
    spec = {
        "method": "interpolate_learned_pos_embed",
        "params": {"traced_grid_h": 2, "traced_grid_w": 2, "embed_dim": 4, "patch_size": 2},
        "traced_shape": [1, 4, 4],
        "shape": [1, 4, 4],
        "dtype": "float32",
    }
    if encoding == "constant_key":
        _write_safetensors(tmp_path / "constants.safetensors", {"k_pos": built})
        spec["constant_key"] = "k_pos"
    elif encoding == "constant_inline":
        spec["constant_inline"] = base64.b64encode(built.tobytes()).decode("ascii")
    else:
        spec["traced_data"] = base64.b64encode(built.tobytes()).decode("ascii")

    interp_calls: list = []
    ex = _make_executor(
        mode, tmp_path, runtime_h=runtime_size[0], runtime_w=runtime_size[1],
        monkeypatch=monkeypatch, triton_interp_calls=interp_calls,
    )
    ex._computable_specs = {"pos_embed.pos_embed": spec}
    ex._compute_computable_buffers()

    out = _to_numpy(ex._weights["pos_embed.pos_embed"])
    rt_h, rt_w = runtime_size[0] // 16, runtime_size[1] // 16
    if (rt_h, rt_w) == (2, 2):
        assert out.shape == (1, 4, 4)
        np.testing.assert_allclose(out, built, rtol=0, atol=0)
        assert not interp_calls
    elif mode == "compiled":
        import torch
        import torch.nn.functional as F
        ref_2d = torch.from_numpy(built).reshape(1, 2, 2, 4).permute(0, 3, 1, 2)
        ref = F.interpolate(ref_2d, size=(rt_h, rt_w), mode="bilinear", align_corners=False)
        ref = ref.permute(0, 2, 3, 1).reshape(1, rt_h * rt_w, 4).numpy()
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6)
    else:
        assert len(interp_calls) == 1
        passed_built, bg, rg, dim, rseq = interp_calls[0]
        np.testing.assert_allclose(passed_built, built, rtol=0, atol=0)
        assert bg == (2, 2)
        assert rg == (rt_h, rt_w)
        assert dim == 4 and rseq == rt_h * rt_w


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("encoding", ["constant_key", "constant_inline"])
def test_interpolate_preserves_all_zero_keyed_and_inline_constants(
    tmp_path: Path, monkeypatch, mode: str, encoding: str
):
    zeros = np.zeros((1, 4, 4), dtype=np.float32)
    spec = {
        "method": "interpolate_learned_pos_embed",
        "params": {"traced_grid_h": 2, "traced_grid_w": 2, "embed_dim": 4, "patch_size": 2},
        "traced_shape": [1, 4, 4],
        "shape": [1, 4, 4],
        "dtype": "float32",
    }
    if encoding == "constant_key":
        _write_safetensors(tmp_path / "constants.safetensors", {"k_zero": zeros})
        spec["constant_key"] = "k_zero"
    else:
        spec["constant_inline"] = base64.b64encode(zeros.tobytes()).decode("ascii")

    ex = _make_executor(mode, tmp_path, runtime_h=32, runtime_w=32, monkeypatch=monkeypatch)
    ex._computable_specs = {"pos_embed.pos_embed": spec}
    ex._compute_computable_buffers()
    np.testing.assert_array_equal(_to_numpy(ex._weights["pos_embed.pos_embed"]), zeros)


@pytest.mark.parametrize("mode", MODES)
def test_zero_fallback_missing_file_never_falls_back_to_the_old_field(tmp_path: Path, monkeypatch, mode: str):
    arr = np.ones((1, 2, 4), dtype=np.float32)
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {
        "buf": {
            "method": "traced_buffer",
            "constant_key": "k_missing_file",
            "traced_data": base64.b64encode(arr.tobytes()).decode("ascii"),
            "shape": [1, 2, 4],
            "dtype": "float32",
        },
    }
    with pytest.raises(FileNotFoundError, match="ZERO FALLBACK"):
        ex._compute_computable_buffers()


@pytest.mark.parametrize("mode", MODES)
def test_zero_fallback_missing_key_never_falls_back_to_the_old_field(tmp_path: Path, monkeypatch, mode: str):
    arr = np.ones((1, 2, 4), dtype=np.float32)
    _write_safetensors(tmp_path / "constants.safetensors", {"other_key": arr})
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {
        "buf": {
            "method": "traced_buffer",
            "constant_key": "k_absent",
            "traced_data": base64.b64encode(arr.tobytes()).decode("ascii"),
            "shape": [1, 2, 4],
            "dtype": "float32",
        },
    }
    with pytest.raises(KeyError, match="k_absent"):
        ex._compute_computable_buffers()


@pytest.mark.parametrize("mode", MODES)
def test_zero_fallback_invalid_key_shape_scalar_inline_and_missing_payload(tmp_path: Path, monkeypatch, mode: str):
    arr = np.ones((1, 2, 4), dtype=np.float32)
    vec1 = np.ones((1,), dtype=np.float32)
    _write_safetensors(tmp_path / "constants.safetensors", {"k_bad_shape": arr, "k_vec1": vec1})

    from neurobrix.core.config.container_contract import ContractRefusal
    # Empty constant_key
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {"b": {"method": "traced_buffer", "constant_key": "", "shape": [1, 2, 4], "dtype": "float32"}}
    with pytest.raises(ContractRefusal, match="ZERO FALLBACK"):
        ex._compute_computable_buffers()

    # Shape mismatch vs declared shape
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {"b": {"method": "traced_buffer", "constant_key": "k_bad_shape", "shape": [1, 4, 4], "dtype": "float32"}}
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        ex._compute_computable_buffers()

    # Explicit empty scalar shape [] must not be treated as absent when stored tensor is [1]
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {"b": {"method": "traced_buffer", "constant_key": "k_vec1", "shape": [], "dtype": "float32"}}
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        ex._compute_computable_buffers()

    # Wrong byte length for constant_inline
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {
        "b": {
            "method": "traced_buffer",
            "constant_inline": base64.b64encode(b"\x00\x00\x00\x00").decode("ascii"),
            "dtype": "float32",
            "shape": [1, 2, 4],
        }
    }
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        ex._compute_computable_buffers()

    # Missing all three payload fields
    ex = _make_executor(mode, tmp_path, monkeypatch=monkeypatch)
    ex._computable_specs = {"b": {"method": "traced_buffer", "traced_shape": [1, 2, 4]}}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        ex._compute_computable_buffers()

    # interpolate_learned_pos_embed missing payload and weight
    ex = _make_executor(mode, tmp_path, runtime_h=64, runtime_w=64, monkeypatch=monkeypatch)
    ex._computable_specs = {
        "pos": {
            "method": "interpolate_learned_pos_embed",
            "params": {"traced_grid_h": 2, "traced_grid_w": 2, "embed_dim": 4, "patch_size": 2},
        }
    }
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        ex._compute_computable_buffers()


def test_planned_graph_excludes_computation_spec_and_computable_buffers():
    graph = {
        "format": "tensor_dag",
        "version": "3.0",
        "component_name": "transformer",
        "torch_dtype": "float16",
        "input_tensor_ids": [],
        "output_tensor_ids": [],
        "execution_order": [],
        "ops": {},
        "computable_buffers": {"pos_embed": {"method": "traced_buffer", "constant_key": "k1"}},
        "tensors": {
            "t0": {
                "tensor_id": "t0",
                "shape": [1, 4, 4],
                "dtype": "float32",
                "is_computable": True,
                "weight_name": "pos_embed",
                "computation_spec": {
                    "method": "traced_buffer",
                    "constant_key": "k1",
                    "constant_inline": "AAAA",
                    "traced_data": "BBBB",
                },
            }
        },
    }
    out = planned_graph(graph)
    assert "computable_buffers" not in out
    assert "computation_spec" not in out["tensors"]["t0"]
    assert out["tensors"]["t0"]["is_computable"] is True
