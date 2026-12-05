"""Drift and unit tests for R34 PR4 common helpers (core/ and nbx/).

Verifies that every helper relocated out of ``nbxtensor`` into ``neurobrix.core``
or ``neurobrix.nbx`` matches the library's semantics and schemas across edge cases,
without importing ``torch`` or ``nbxtensor`` in the engine modules themselves.
"""
from __future__ import annotations

import ast
import ctypes
import json
import struct
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]


def _write_safetensors(path: Path, tensors: dict) -> None:
    """Write a valid safetensors file from {name: (dtype_code, shape, raw_bytes)}."""
    header = {}
    offset = 0
    chunks = []
    for name, (dt, shape, data) in tensors.items():
        end = offset + len(data)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, end]}
        chunks.append(data)
        offset = end
    hbytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for c in chunks:
            f.write(c)


def test_moved_modules_import_no_torch_and_no_nbxtensor():
    modules = [
        REPO / "src/neurobrix/core/host_memory.py",
        REPO / "src/neurobrix/core/runtime/io_rate.py",
        REPO / "src/neurobrix/core/runtime/pci.py",
        REPO / "src/neurobrix/core/runtime/device_visibility.py",
        REPO / "src/neurobrix/nbx/safetensors_scan.py",
    ]
    for p in modules:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    assert not a.name.startswith(("torch", "nbxtensor")), f"{p}: {a.name}"
            elif isinstance(n, ast.ImportFrom) and n.module:
                assert not n.module.startswith(("torch", "nbxtensor")), f"{p}: {n.module}"


def test_numel_math_prod_matches_library_in_layer_partition_and_work():
    from nbxtensor.shape import numel as lib_numel
    from neurobrix.pytorch.prism.layer_partition import tensor_bytes
    from neurobrix.pytorch.prism.work import op_flops

    for shape in ([], [0], [1], [2, 3, 4], [1, 16, 64, 64]):
        import math
        assert math.prod(int(d) for d in shape) == lib_numel(shape)
    assert tensor_bytes({"shape": [], "dtype": "float32"}) == 4
    assert tensor_bytes({"shape": [0, 8], "dtype": "float16"}) == 0
    assert op_flops("aten::conv2d", [[1, 3, 8, 8], [16, 3, 3, 3]], [[1, 16, 8, 8]], {}) == 2 * (1 * 16 * 8 * 8) * (3 * 3 * 3)
    assert op_flops("aten::scaled_dot_product_attention", [[2, 4, 8, 16], [2, 4, 8, 16], [2, 4, 8, 16]], [[2, 4, 8, 16]], {}) == 4 * (2 * 4) * 8 * 8 * 16


def test_accelerator_index_matches_nbxtensor_across_edge_cases():
    from nbxtensor.backend.device_names import accelerator_index as lib_idx
    from neurobrix.core.device_utils import accelerator_index as eng_idx
    from neurobrix.pytorch.strategies import value_parking as pt_vp
    from neurobrix.triton.strategies import value_parking as tr_vp

    cases = [
        None, "", "cpu", "cpu:0", "cuda", "cuda:0", "cuda:1", "cuda:12", "cuda:abc",
        "hip", "hip:0", "hip:3", "mps", "mps:0", "xpu:0", "tt:1", "musa:0", "npu:2",
        "fgp:cuda:0,cuda:1", "zero3:cuda:0", "unknown:0",
    ]
    for dev in cases:
        assert eng_idx(dev) == lib_idx(dev), f"drift on {dev!r}"
    assert pt_vp.to_device({"x": 1}, "cuda:0") == {"x": 1}
    assert tr_vp.to_device({"x": 1}, "cpu") == {"x": 1}

    class _TorchTensorDouble:
        def __init__(self):
            self.device = "cpu"
            self.is_cuda = False
            self.moved = []

        def to(self, target):
            self.moved.append(target)
            return ("pt_moved", target)

    class _TritonTensorDouble:
        def __init__(self):
            self.is_cuda = False
            self.moved = []

        def to_cuda(self, index):
            self.moved.append(index)
            return ("tr_moved", index)

    pt_tensor = _TorchTensorDouble()
    assert pt_vp.to_device(pt_tensor, "cpu") is pt_tensor and pt_tensor.moved == []
    assert pt_vp.to_device(pt_tensor, "cuda:2") == ("pt_moved", "cuda:2")
    assert pt_tensor.moved == ["cuda:2"]

    tr_tensor = _TritonTensorDouble()
    assert tr_vp.to_device(tr_tensor, "cpu") is tr_tensor and tr_tensor.moved == []
    assert tr_vp.to_device(tr_tensor, "cuda:2") == ("tr_moved", 2)
    assert tr_vp.to_device(tr_tensor, "hip:3") == ("tr_moved", 3)
    assert tr_tensor.moved == [2, 3]


def test_memory_class_gb_matches_nbxtensor_device_facts_memory_gb():
    from nbxtensor.backend.device_facts import memory_gb as lib_gb
    from neurobrix.core.config import memory_class_gb as eng_gb
    from neurobrix.pytorch.prism.structure import memory_class_gb, single_card_profile_id

    cases = [
        None, "", "bad", 0, -1, -1024, 512, 513, 1024, 1536, 2560,
        16151, 16384, 18186, 24576, 32510, 32768, 49152, 81920,
        "16384", float("nan"), True, False,
    ]
    for mb in cases:
        assert eng_gb(mb) == lib_gb(mb), f"drift on {mb!r}"
        assert memory_class_gb(mb) == lib_gb(mb), f"structure drift on {mb!r}"
    assert single_card_profile_id("v100", 16151) == "auto-v100-16g"
    assert single_card_profile_id("v100", 32510) == "auto-v100-32g"


def test_host_memory_state_matches_nbxtensor_and_handles_all_platforms(monkeypatch):
    from nbxtensor.backend import host_memory as lib_hm
    from neurobrix.core import host_memory as eng_hm

    import builtins
    import io

    synthetic_meminfo = (
        "MemTotal:       33554432 kB\n"
        "MemFree:         4194304 kB\n"
        "MemAvailable:   25165824 kB\n"
        "SwapTotal:       8388608 kB\n"
        "SwapFree:        6291456 kB\n"
    )
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return io.StringIO(synthetic_meminfo)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(eng_hm.sys, "platform", "linux")
    monkeypatch.setattr(lib_hm.sys, "platform", "linux")
    monkeypatch.setattr(eng_hm, "_largest_residents", lambda: ())
    monkeypatch.setattr(lib_hm, "_largest_residents", lambda: ())
    monkeypatch.setattr(builtins, "open", fake_open)
    lib_st = lib_hm.memory_state()
    eng_st = eng_hm.memory_state()
    monkeypatch.undo()
    assert eng_st.measured is True and lib_st.measured is True
    assert eng_st.total_mb == lib_st.total_mb == 32768
    assert eng_st.available_mb == lib_st.available_mb == 24576
    assert eng_st.swap_total_mb == lib_st.swap_total_mb == 8192
    assert eng_st.swap_used_mb == lib_st.swap_used_mb == 2048
    assert eng_st.source == lib_st.source == "/proc/meminfo"
    assert eng_st.describe() == lib_st.describe()

    # macOS vm_stat parser parity
    vm_sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 21203.\nPages purgeable: 5893.\nFile-backed pages: 924473.\n"
    )
    assert eng_hm._available_mb_from_vm_stat(vm_sample) == lib_hm._available_mb_from_vm_stat(vm_sample)

    # Unknown platform parity
    monkeypatch.setattr(eng_hm.sys, "platform", "plan9")
    monkeypatch.setattr(lib_hm.sys, "platform", "plan9")
    u_eng = eng_hm.memory_state()
    u_lib = lib_hm.memory_state()
    assert not u_eng.measured and u_eng.source == u_lib.source and u_eng.describe() == u_lib.describe()

    # Windows GlobalMemoryStatusEx simulation
    def fake_global_mem(ref):
        obj = ref._obj
        obj.ullTotalPhys = 32768 * (1 << 20)
        obj.ullAvailPhys = 24000 * (1 << 20)
        obj.ullTotalPageFile = 40960 * (1 << 20)
        obj.ullAvailPageFile = 30000 * (1 << 20)
        return 1

    monkeypatch.setattr(eng_hm.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=fake_global_mem)), raising=False)
    win_st = eng_hm.memory_state()
    assert win_st.measured and win_st.total_mb == 32768 and win_st.available_mb == 24000
    assert win_st.swap_total_mb == 8192 and win_st.swap_used_mb == 2192


def test_io_rate_matches_nbxtensor_read_rate(tmp_path, monkeypatch):
    from nbxtensor.io import read_rate as lib_rr
    from neurobrix.core.runtime import io_rate as eng_rr

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    empty = weights_dir / "empty.bin"
    empty.write_bytes(b"")
    shard = weights_dir / "model.safetensors"
    shard_bytes = 4 << 20
    shard.write_bytes(b"x" * shard_bytes)

    evicted_files = []
    real_evict_file = eng_rr._evict_file

    def spy_evict_file(path: str, size: int) -> None:
        evicted_files.append((path, size))
        real_evict_file(path, size)

    monkeypatch.setattr(eng_rr, "_evict_file", spy_evict_file)
    eng_rr.evict([empty, shard])
    lib_rr.evict([empty, shard])
    assert evicted_files == [(str(shard), shard_bytes)]

    evict_batches = []
    real_evict = eng_rr.evict

    def spy_evict(paths) -> None:
        batch = [str(p) for p in paths]
        evict_batches.append(batch)
        real_evict(paths)

    monkeypatch.setattr(eng_rr, "evict", spy_evict)
    ticks = iter([10.0, 10.5, 20.0, 20.25])
    monkeypatch.setattr(eng_rr.time, "perf_counter", lambda: next(ticks))
    assert eng_rr.cold_read_gbps(shard) == pytest.approx(shard_bytes / 0.5 / 1e9)
    assert eng_rr.cold_read_gbps(shard) == pytest.approx(shard_bytes / 0.25 / 1e9)
    assert evict_batches == [[str(shard)], [str(shard)]]

    evict_batches.clear()
    trial_ticks = iter([30.0, 30.5, 40.0, 40.5])
    monkeypatch.setattr(eng_rr.time, "perf_counter", lambda: next(trial_ticks))
    assert eng_rr.read_seconds(tmp_path, 8 << 20) == pytest.approx(1.0)
    assert eng_rr.read_seconds(tmp_path, 16 << 20) == pytest.approx(2.0)
    assert evict_batches == [[str(shard)], [str(shard)]]


def test_pci_display_devices_matches_nbxtensor_install_help(tmp_path):
    from nbxtensor.backend.install_help import pci_display_devices as lib_pci
    from neurobrix.core.runtime.pci import pci_display_devices as eng_pci

    for bus, cls, ven, dev in (
        ("0000:00:02.0", "0x030000", "0x8086", "0x9a49"),
        ("0000:01:00.0", "0x030200", "0x10de", "0x1db5"),
        ("0000:02:00.0", "0x038000", "0x8086", "0x56a0"),
        ("0000:00:1f.0", "0x060100", "0x8086", "0xa082"),
    ):
        d = tmp_path / bus
        d.mkdir()
        (d / "class").write_text(cls + "\n")
        (d / "vendor").write_text(ven + "\n")
        (d / "device").write_text(dev + "\n")
    (tmp_path / "broken").mkdir()
    assert eng_pci(str(tmp_path)) == lib_pci(str(tmp_path))


def test_one_device_env_matches_nbxtensor_for_cuda_hip_and_darwin(monkeypatch):
    from nbxtensor.backend import install_help as lib_ih
    from nbxtensor.backend import runtime as lib_rt
    from neurobrix.core.runtime import device_visibility as dv

    # CUDA
    monkeypatch.setattr(lib_rt, "backend_table", lambda: {"visible_env": ("CUDA_VISIBLE_DEVICES",)})
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    assert dv.one_device_env(1)["CUDA_VISIBLE_DEVICES"] == lib_ih.one_device_env(1)["CUDA_VISIBLE_DEVICES"] == "5"
    with pytest.raises(RuntimeError):
        dv.one_device_env(2)

    # Unset CUDA/HIP -> sets CUDA_VISIBLE_DEVICES to device index
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(dv.sys, "platform", "linux")
    assert dv.one_device_env(3)["CUDA_VISIBLE_DEVICES"] == lib_ih.one_device_env(3)["CUDA_VISIBLE_DEVICES"] == "3"

    # ROCm/HIP
    monkeypatch.setattr(lib_rt, "backend_table", lambda: {"visible_env": ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")})
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,2")
    assert dv.one_device_env(1)["HIP_VISIBLE_DEVICES"] == lib_ih.one_device_env(1)["HIP_VISIBLE_DEVICES"] == "2"

    # macOS Metal with no visible_env set refuses
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(dv.sys, "platform", "darwin")
    with pytest.raises(RuntimeError):
        dv.one_device_env(0)


def test_fp16_range_scan_matches_nbxtensor_across_dtypes_and_boundaries(tmp_path):
    from nbxtensor.io.safetensors import fp16_range_scan as lib_scan
    from neurobrix.nbx.safetensors_scan import fp16_range_scan as eng_scan

    # 1. All fitting (F16 max 65504, BF16 65504.0, F32 NaN + 1.5, F64 -65504.0, I32 ignored)
    s1 = tmp_path / "fit.safetensors"
    bf16_ok = np.array([0x477F], dtype=np.uint16).tobytes()  # 65280.0 in bf16
    f32_ok = np.array([float("nan"), -65504.0, 1.5], dtype=np.float32).tobytes()
    f64_ok = np.array([65504.0], dtype=np.float64).tobytes()
    f16_ok = np.array([65504.0], dtype=np.float16).tobytes()
    i32_skip = np.array([1000000], dtype=np.int32).tobytes()
    _write_safetensors(s1, {
        "bf": ("BF16", [1], bf16_ok),
        "f32": ("F32", [3], f32_ok),
        "f64": ("F64", [1], f64_ok),
        "f16": ("F16", [1], f16_ok),
        "i32": ("I32", [1], i32_skip),
    })
    assert tuple(eng_scan([s1])) == tuple(lib_scan([s1]))
    assert eng_scan([s1]).fits is True and eng_scan([s1]).scanned == 6

    # 2. Overflow in F32 (65505.0)
    s2 = tmp_path / "over_f32.safetensors"
    _write_safetensors(s2, {"w": ("F32", [2], np.array([1.0, -65505.0], dtype=np.float32).tobytes())})
    assert tuple(eng_scan([s1, s2])) == tuple(lib_scan([s1, s2]))

    # 3. Overflow in BF16 (0x4780 = 65536.0)
    s3 = tmp_path / "over_bf16.safetensors"
    _write_safetensors(s3, {"b": ("BF16", [1], np.array([0x4780], dtype=np.uint16).tobytes())})
    assert tuple(eng_scan([s3])) == tuple(lib_scan([s3]))

    # 4. Infinity in F32
    s4 = tmp_path / "inf_f32.safetensors"
    _write_safetensors(s4, {"z": ("F32", [1], np.array([float("-inf")], dtype=np.float32).tobytes())})
    assert tuple(eng_scan([s4])) == tuple(lib_scan([s4]))
