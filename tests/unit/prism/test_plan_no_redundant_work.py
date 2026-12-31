"""Tests for card #4122: read-only plan memo, fast image_gen_owned_components, cached vendor file lookup,
and bit-level fp16_range_scan."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from neurobrix.core.config import loader as config_loader
from neurobrix.core.flow import base as flow_base
from neurobrix.core.read_only import ReadOnlyDict
from neurobrix.nbx.safetensors_scan import FP16_MAX, _tensor_abs_max, fp16_range_scan


def test_image_gen_owned_components_short_circuits_without_image_gen(monkeypatch):
    called = []
    orig = flow_base._named_outside_image_gen

    def spy(flow):
        called.append(True)
        return orig(flow)

    monkeypatch.setattr(flow_base, "_named_outside_image_gen", spy)
    assert flow_base.image_gen_owned_components({"type": "vlm", "vlm": {"lm": "m"}}) == ()
    assert called == [], "_named_outside_image_gen must not run when flow has no image_gen section"

    # With image_gen present, owned components exclude shared ones
    flow_with_ig = {
        "type": "vlm",
        "vlm": {"lm": "llm"},
        "image_gen": {"components": {"lm": "llm", "denoiser": "dit", "vae": "vae"}},
    }
    assert flow_base.image_gen_owned_components(flow_with_ig) == ("dit", "vae")
    assert len(called) == 1


def test_vendor_file_for_device_caches_directory_scan(monkeypatch):
    config_loader._resolve_vendor_file.cache_clear()
    monkeypatch.setattr(config_loader, "_side", lambda: "triton")
    globs = []
    orig_glob = Path.glob

    def spy_glob(self, pattern):
        if "vendors" in str(self):
            globs.append((str(self), pattern))
        return orig_glob(self, pattern)

    monkeypatch.setattr(Path, "glob", spy_glob)
    first = config_loader._vendor_file_for_device("nvidia", "7.0", "Tesla V100-SXM2-16GB")
    second = config_loader._vendor_file_for_device("nvidia", "7.0", "Tesla V100-SXM2-16GB")
    third = config_loader._vendor_file_for_device("nvidia", "7.0", "Tesla V100-SXM2-16GB")
    assert first == second == third
    assert len(globs) == 1, f"expected 1 directory scan, got {len(globs)}"


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_memo_read_defaults_and_topology_are_read_only_without_deepcopy(tmp_path, branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.prism import plan_cache as pc
    else:
        from neurobrix.triton.prism import plan_cache as pc

    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"max_tokens": 128, "nested": [1, 2]}))
    (tmp_path / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive_generation"}}))
    c = SimpleNamespace(cache_path=tmp_path)
    solver = SimpleNamespace()
    with pc.use_plan_session_memo(solver):
        d1 = pc.memo_read_defaults(c)
        d2 = pc.memo_read_defaults(c)
        assert d1 is d2
        assert isinstance(d1, ReadOnlyDict)
        with pytest.raises(TypeError):
            d1["max_tokens"] = 999

        t1 = pc.memo_flow_topology(c, None)
        t2 = pc.memo_flow_topology(c, None)
        assert t1 is t2
        assert isinstance(t1, ReadOnlyDict)
        with pytest.raises(TypeError):
            t1["flow"] = {}


def _write_safetensors(path: Path, tensors: dict) -> Path:
    header = {}
    chunks = []
    off = 0
    for name, (dt, arr_bytes, shape) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(arr_bytes)]}
        chunks.append(arr_bytes)
        off += len(arr_bytes)
    hbytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for ch in chunks:
            f.write(ch)
    return path


def _f32_to_bf16_u16(vals) -> np.ndarray:
    return (np.asarray(vals, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def test_safetensors_scan_bit_level_matches_float_rule_for_bf16_f16_f32_f64(tmp_path):
    # BF16: NaN ignored, negative max, exact value, infinity -> inf, multi-step buffer
    bf16_ok = _f32_to_bf16_u16([0.0, -123.5, float("nan"), 64000.0])
    assert _tensor_abs_max(bf16_ok.view(np.uint8), "BF16") == pytest.approx(64000.0)
    bf16_all_nan = np.array([0x7FC0, 0xFFC1], dtype=np.uint16)
    assert _tensor_abs_max(bf16_all_nan.view(np.uint8), "BF16") == 0.0
    bf16_inf = _f32_to_bf16_u16([1.0, float("-inf"), float("nan")])
    assert _tensor_abs_max(bf16_inf.view(np.uint8), "BF16") == float("inf")
    bf16_big = _f32_to_bf16_u16([100000.0, float("nan")])
    assert _tensor_abs_max(bf16_big.view(np.uint8), "BF16") > FP16_MAX

    # Multi-step (> _STEP = 262144) BF16 with peak in second chunk
    big_arr = np.zeros(300_000, dtype=np.uint16)
    big_arr[290_000] = _f32_to_bf16_u16([-500.0])[0]
    big_arr[10] = np.uint16(0x7FC0)  # NaN in first chunk
    assert _tensor_abs_max(big_arr.view(np.uint8), "BF16") == pytest.approx(500.0)

    # F16: NaN ignored, inf -> inf
    f16_ok = np.array([1.5, -1024.0, np.nan], dtype=np.float16)
    assert _tensor_abs_max(f16_ok.view(np.uint8), "F16") == pytest.approx(1024.0)
    f16_inf = np.array([1.0, np.inf, np.nan], dtype=np.float16)
    assert _tensor_abs_max(f16_inf.view(np.uint8), "F16") == float("inf")

    # F32: NaN ignored, > FP16_MAX detected, inf -> inf
    f32_ok = np.array([-32000.25, np.nan, 10.0], dtype=np.float32)
    assert _tensor_abs_max(f32_ok.view(np.uint8), "F32") == pytest.approx(32000.25)
    f32_inf = np.array([np.nan, -np.inf], dtype=np.float32)
    assert _tensor_abs_max(f32_inf.view(np.uint8), "F32") == float("inf")

    # End-to-end fp16_range_scan on safetensors files
    p_ok = _write_safetensors(tmp_path / "ok.safetensors", {"w": ("BF16", bf16_ok.tobytes(), bf16_ok.shape)})
    r_ok = fp16_range_scan([p_ok])
    assert r_ok.fits is True and r_ok.scanned == 4

    p_bad = _write_safetensors(tmp_path / "bad.safetensors", {"w": ("BF16", bf16_inf.tobytes(), bf16_inf.shape)})
    r_bad = fp16_range_scan([p_bad])
    assert r_bad.fits is False and r_bad.abs_max == float("inf")
