"""Unit tests for the host KV tier roofline break-even gate (`host_tier_pays_off` & `kv_tier_for`)."""
from __future__ import annotations

import sys

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from neurobrix.core.state.kv_tier import host_tier_pays_off, kv_tier_for
from neurobrix.pytorch.torch_dtypes import itemsize as pt_itemsize
from neurobrix.serving.engine import InferenceEngine


def _load_v100_16g_profile():
    raw = yaml.safe_load(Path("src/neurobrix/config/hardware/v100-16g.yml").read_text(encoding="utf-8"))
    dev = SimpleNamespace(has_unified_memory=False, measured=raw["devices"][0]["measured"])
    return SimpleNamespace(devices=[dev], cpu=SimpleNamespace(ram_mb=65536))


def _make_plan(*, kv_bpp: int, weight_bytes: int, dtype: str = "float16", dense_arena_bytes: int = 0):
    kv_plan = SimpleNamespace(per_token_bytes=kv_bpp, dtype=dtype, kv_quant="none", max_cache_len=4096)
    comp = SimpleNamespace(kv_bytes=1 << 20, weight_bytes=weight_bytes, dense_arena_bytes=dense_arena_bytes)
    return SimpleNamespace(
        kv_cache_plan=kv_plan,
        target_dtype=dtype,
        component_memory={"model": comp},
        host_footprint={"total_bytes": 0},
    )


def test_real_v100_profile_granite_off_and_qwen_on():
    profile = _load_v100_16g_profile()
    # Granite-3.1-1B-A400M: 24 layers, 8 kv heads, head_dim 64, fp16 -> 49,152 B/pos; 2546 MiB; 32 experts, top 8
    granite_plan = _make_plan(kv_bpp=24 * 8 * (64 + 64) * 2, weight_bytes=2546 * (1 << 20))
    granite_cfg = {"num_local_experts": 32, "num_experts_per_tok": 8}
    pays_g, why_g = host_tier_pays_off(granite_plan, profile, pinned=True, engine="compiled", lm_config=granite_cfg, itemsize=pt_itemsize)
    assert pays_g is False, f"expected Granite-1B OFF on V100-16G, got {pays_g} ({why_g})"
    assert "<=" in why_g

    # Qwen2.5-Coder-7B: 28 layers, 4 kv heads, head_dim 128, fp16 -> 57,344 B/pos; 13486 MiB; dense
    qwen_plan = _make_plan(kv_bpp=28 * 4 * (128 + 128) * 2, weight_bytes=13486 * (1 << 20))
    pays_q, why_q = host_tier_pays_off(qwen_plan, profile, pinned=True, engine="compiled", lm_config={}, itemsize=pt_itemsize)
    assert pays_q is True, f"expected Qwen-7B ON on V100-16G, got {pays_q} ({why_q})"
    assert ">" in why_q


def test_pinned_vs_pageable_and_asymmetric_d2h_h2d():
    # Craft a profile where pinned h2d=16 GB/s (d2h=16 GB/s) pays off,
    # while pageable h2d=2 GB/s makes round-trip slower than recompute.
    measured = {
        "matmul_tflops": {"compiled": {"float16": 40.0}},
        "h2d_gbps": {"compiled": 16.0},
        "d2h_gbps": {"compiled": 16.0},
        "h2d_pageable_gbps": {"compiled": 2.0},
    }
    profile = SimpleNamespace(devices=[SimpleNamespace(has_unified_memory=False, measured=measured)])
    # recompute = 2 * (400MB / 2) / 40e12 = 10 us/pos
    # pinned round-trip = 64KB/16e9 + 64KB/16e9 = 8.19 us/pos (< 10 -> True)
    # pageable round-trip = 64KB/16e9 + 64KB/2e9 = 36.86 us/pos (> 10 -> False)
    plan = _make_plan(kv_bpp=65536, weight_bytes=400 * 10**6)
    pays_pin, _ = host_tier_pays_off(plan, profile, pinned=True, engine="compiled", itemsize=pt_itemsize)
    pays_pag, _ = host_tier_pays_off(plan, profile, pinned=False, engine="compiled", itemsize=pt_itemsize)
    assert pays_pin is True
    assert pays_pag is False

    # Asymmetric d2h_gbps (slow D2H=2 GB/s, fast H2D=16 GB/s) must also flip pinned to False
    measured_asym = dict(measured, d2h_gbps={"compiled": 2.0})
    profile_asym = SimpleNamespace(devices=[SimpleNamespace(has_unified_memory=False, measured=measured_asym)])
    pays_asym, _ = host_tier_pays_off(plan, profile_asym, pinned=True, engine="compiled", itemsize=pt_itemsize)
    assert pays_asym is False


def test_the_break_even_is_the_generating_model_s_dtype_not_the_plan_s_widest():
    """A plan is named by its widest component (a float32 VAE): the recompute is still the decoder's, in float16."""
    measured = {"matmul_tflops": {"compiled": {"float16": 40.0, "float32": 40.0}},
                "h2d_gbps": {"compiled": 16.0}, "d2h_gbps": {"compiled": 16.0}}
    profile = SimpleNamespace(devices=[SimpleNamespace(has_unified_memory=False, measured=measured)])
    plan = _make_plan(kv_bpp=65536, weight_bytes=400 * 10**6)
    plan.target_dtype = "float32"          # read as the decoder's: half the elements, a recompute that would win
    assert host_tier_pays_off(plan, profile, pinned=True, engine="compiled", itemsize=pt_itemsize)[0] is True
    plan.kv_cache_plan.dtype = None
    with pytest.raises(RuntimeError, match="kv_cache_plan.dtype"):
        host_tier_pays_off(plan, profile, pinned=True, engine="compiled", itemsize=pt_itemsize)


def test_bfloat16_rate_note_and_unknown_dtype_refused():
    measured = {
        "matmul_tflops": {"compiled": {"float16": 40.0}},
        "h2d_gbps": {"compiled": 8.0},
        "d2h_gbps": {"compiled": 4.0},
    }
    profile = SimpleNamespace(devices=[SimpleNamespace(has_unified_memory=False, measured=measured)])
    plan_bf16 = _make_plan(kv_bpp=65536, weight_bytes=400 * 10**6, dtype="bfloat16")
    pays, why = host_tier_pays_off(plan_bf16, profile, pinned=True, engine="compiled", itemsize=pt_itemsize)
    assert pays is False
    assert "profile has no measured bf16 rate; using fp16 rate" in why

    # Unknown dtype with explicit itemsize must raise (no silent 2-byte fallback)
    plan_bad = _make_plan(kv_bpp=65536, weight_bytes=400 * 10**6, dtype="float16")

    def _strict_itemsize(dt: str) -> int:
        raise KeyError(f"unknown dtype: {dt}")
    with pytest.raises(KeyError):
        host_tier_pays_off(plan_bad, profile, pinned=True, engine="compiled", itemsize=_strict_itemsize)


def test_kv_tier_for_default_off_and_explicit_overrides(tmp_path, monkeypatch):
    import neurobrix.core.workspace as ws
    from neurobrix import branch_door as bd

    sys_yml = tmp_path / "system.yml"
    sys_yml.write_text("serving:\n  kv_host_tier_mb: null\n", encoding="utf-8")
    monkeypatch.setattr(ws, "SYSTEM_YML", sys_yml)

    class _SolverStub:
        @staticmethod
        def _less_the_system_share(_profile, ram):
            return ram - 4096.0

    monkeypatch.setattr(bd, "names", lambda *a, **k: (_SolverStub,))

    profile = _load_v100_16g_profile()
    granite_plan = _make_plan(kv_bpp=24 * 8 * (64 + 64) * 2, weight_bytes=2546 * (1 << 20))
    granite_cfg = {"num_local_experts": 32, "num_experts_per_tok": 8}
    backend = SimpleNamespace(L3PageStore=lambda d: d, itemsize=pt_itemsize)

    # Default (system.yml null, no flags): off by default
    tier, note = kv_tier_for(granite_plan, profile, backend=backend, engine="compiled", lm_config=granite_cfg)
    assert tier is None
    assert "off by default" in note

    # Explicit --hicache-l2-mb > 0 forces ON
    tier_l2, note_l2 = kv_tier_for(
        granite_plan, profile, backend=backend, hicache_l2_mb=1024, engine="compiled", lm_config=granite_cfg
    )
    assert tier_l2 is not None
    assert "1024 MB" in note_l2

    # Explicit system.yml serving.kv_host_tier_mb > 0 forces ON
    sys_yml.write_text("serving:\n  kv_host_tier_mb: 2048\n", encoding="utf-8")
    tier_cap, note_cap = kv_tier_for(granite_plan, profile, backend=backend, engine="compiled", lm_config=granite_cfg)
    assert tier_cap is not None
    assert "2048 MB" in note_cap


def test_inference_engine_build_kv_tier_passes_engine_and_lm_config(monkeypatch):
    from neurobrix import branch_door as bd

    captured = {}

    def _fake_kv_tier_for(plan, profile, *, backend, hicache_l2_mb=None, hicache_l3_dir=None, engine="compiled", lm_config=None):
        captured["engine"] = engine
        captured["lm_config"] = lm_config
        return None, "ok"

    monkeypatch.setattr(sys.modules["neurobrix.core.state.kv_tier"], "kv_tier_for", _fake_kv_tier_for)
    monkeypatch.setattr(bd, "module", lambda name, **k: object())

    eng = object.__new__(InferenceEngine)
    eng._plan = object()
    eng._kv_opts = {"hicache_l2_mb": 0, "hicache_l3_dir": None}
    eng._pkg = SimpleNamespace(defaults={"lm_config": {"num_local_experts": 32, "num_experts_per_tok": 8}})

    eng.mode = "triton"
    eng._build_kv_tier(object(), {"triton", "triton-sequential"})
    assert captured["engine"] == "triton"
    assert captured["lm_config"] == {"num_local_experts": 32, "num_experts_per_tok": 8}

    eng.mode = "compiled"
    eng._build_kv_tier(object(), {"triton", "triton-sequential"})
    assert captured["engine"] == "compiled"
    assert captured["lm_config"] == {"num_local_experts": 32, "num_experts_per_tok": 8}


def test_missing_dtype_and_missing_itemsize_refused():
    profile = _load_v100_16g_profile()
    no_dtype_plan = _make_plan(kv_bpp=49152, weight_bytes=2546 * (1 << 20), dtype=None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        host_tier_pays_off(no_dtype_plan, profile, pinned=True, engine="compiled", itemsize=pt_itemsize)

    good_plan = _make_plan(kv_bpp=49152, weight_bytes=2546 * (1 << 20), dtype="float16")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        host_tier_pays_off(good_plan, profile, pinned=True, engine="compiled", itemsize=None)


def test_kv_tier_for_l3_dir_counts_as_explicit_override(tmp_path):
    """Kills M9: --hicache-l3-dir forces the host KV tier on even when the roofline gate is off."""
    from neurobrix.pytorch import kv_host_tier as pt_backend
    profile = _load_v100_16g_profile()
    plan = _make_plan(kv_bpp=49152, weight_bytes=2546 * (1 << 20), dtype="float16")
    tier, note = kv_tier_for(
        plan,
        profile,
        backend=pt_backend,
        hicache_l2_mb=0,
        hicache_l3_dir=str(tmp_path / "l3"),
        engine="compiled",
        lm_config={"num_local_experts": 32, "num_experts_per_tok": 8},
    )
    assert tier is not None, f"expected tier ON under hicache_l3_dir, got note={note!r}"
