"""Regression tests for Ada / Windows never refused (Discussion #5 & issue #6)."""
from __future__ import annotations

import argparse
import logging
import pytest
import yaml


@pytest.mark.parametrize("arch", ["ada", "turing", "blackwell", "blackwell_consumer", "pascal", "maxwell"])
def test_nvidia_vendor_profiles_merge_cleanly_and_provide_autotune_buckets(arch):
    from nbxtensor.ops.autotune_bucket import ladder_for
    from neurobrix.core.config.loader import get_vendor_config

    cfg = get_vendor_config("nvidia", arch)
    buckets = (cfg.get("autotune") or {}).get("buckets") or {}
    assert "default" in buckets and "elements" in buckets and "W" in buckets
    assert ladder_for("default", cfg)
    assert ladder_for("elements", cfg)
    assert ladder_for("W", cfg)


def test_default_mode_is_compiled_on_windows_and_triton_on_linux_and_macos(monkeypatch):
    from neurobrix.core.runtime import engines

    monkeypatch.setattr(engines.sys, "platform", "win32")
    mode_win, said_win = engines.default_mode()
    assert mode_win == "compiled"
    assert "Windows" in said_win

    for plat in ("linux", "darwin"):
        monkeypatch.setattr(engines.sys, "platform", plat)
        mode, said = engines.default_mode()
        assert mode == "triton"
        assert "triton" in said


def test_windows_cli_defaults_to_compiled_and_honors_explicit_flags(monkeypatch):
    from neurobrix import branch_door
    from neurobrix.cli.engine_choice import asked_mode, choose_engine
    from neurobrix.core.runtime import engines

    monkeypatch.setattr(engines.sys, "platform", "win32")
    monkeypatch.setattr(engines, "require_engine", lambda mode: None)
    monkeypatch.setattr("neurobrix.cli.engine_choice._triton_backend_present", lambda log: True)
    monkeypatch.setattr(branch_door, "choose", lambda mode: None)

    branch_door._CHOSEN[0] = None
    no_flags = argparse.Namespace(compiled=False, sequential=False, triton=False, triton_sequential=False)
    assert asked_mode(no_flags) == "compiled"
    assert choose_engine(no_flags, logging.getLogger("test_win")) == "compiled"

    for flag in ("sequential", "triton", "triton_sequential"):
        branch_door._CHOSEN[0] = None
        args = argparse.Namespace(compiled=False, sequential=False, triton=False, triton_sequential=False)
        setattr(args, flag, True)
        assert asked_mode(args) == flag
        assert choose_engine(args, logging.getLogger("test_win")) == flag


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_pytorch_modes_never_touch_triton_only_profile_keys_on_bucketless_profile(tmp_path, monkeypatch, mode):
    """End-to-end guard: serve --compiled and run --sequential on a bucket-less profile never call
    Triton autotune.buckets, block_sizes, sdpa_thresholds, or declare_hardware_profile."""
    from nbxtensor.ops import autotune_bucket
    from neurobrix import branch_door
    from neurobrix.cli.engine_choice import choose_engine, declare_for
    from neurobrix.core.runtime import engines
    from neurobrix.pytorch.prism import autodetect, facts_probe as P, host_footprint

    def _forbid_triton(*args, **kwargs):
        raise AssertionError("PyTorch mode must never touch Triton-only profile keys or ladder_for!")

    monkeypatch.setattr(autotune_bucket, "ladder_for", _forbid_triton)
    monkeypatch.setattr(engines, "require_engine", lambda m: None)
    monkeypatch.setattr("neurobrix.triton.dtype.declare_hardware_profile", _forbid_triton)

    branch_door._CHOSEN[0] = None
    args = argparse.Namespace(
        compiled=(mode == "compiled"),
        sequential=(mode == "sequential"),
        triton=False,
        triton_sequential=False,
    )
    chosen = choose_engine(args, logging.getLogger("test_pt"))
    assert chosen == mode

    # declare_for must be a no-op for compiled/sequential (never calls triton.dtype.declare_hardware_profile)
    declare_for(chosen, hw_profile=object())

    # Bucket-less, block_sizes-less, sdpa_thresholds-less profile for Ada
    hw_id = f"default-bucketless-e2e-{mode}"
    prof_path = tmp_path / f"{hw_id}.yml"
    prof_path.write_text(
        yaml.safe_dump(
            {
                "hardware_id": hw_id,
                "cpu": {"runtime_base_mb": {"compiled": 512}},
                "devices": [
                    {
                        "id": 0,
                        "name": "NVIDIA GeForce RTX 4070",
                        "vendor": "nvidia",
                        "architecture": "ada",
                        "compute_capability": "8.9",
                        "supports_dtypes": ["float32"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def _strict_vendor_block(dev, key):
        if key in ("autotune", "block_sizes", "sdpa_thresholds", "tiling", "pipelining"):
            raise AssertionError(f"PyTorch mode read Triton-only vendor key {key!r}!")
        return {}

    monkeypatch.setattr("neurobrix.pytorch.prism.loader.vendor_block", _strict_vendor_block)
    monkeypatch.setattr(autodetect, "generated_profile", lambda hid: prof_path if hid == hw_id else None)
    monkeypatch.setattr(autodetect.other_card_models, "from_siblings", lambda path, data, devices: {})
    monkeypatch.setattr(P, "card_facts_readers", lambda devices: ({}, {}))
    monkeypatch.setattr(P, "complete_runtime_card_facts", lambda devices, now: {})
    monkeypatch.setattr(autodetect.kept, "chunk_owed", lambda dev, first, idx: False)
    monkeypatch.setattr(autodetect.kept, "sweep_chunks", lambda devices, first, measured_of, q, replay: {})
    monkeypatch.setattr(P, "copies", lambda copy_bytes, copy_reps: {"h2d_gbps": 12.0, "d2h_gbps": 12.0})
    monkeypatch.setattr(P, "gemv_gbps", lambda t, eng, k, n, reps: 100.0)
    monkeypatch.setattr(
        autodetect,
        "FIRST_LAUNCH",
        {**autodetect.FIRST_LAUNCH, "gemm_sizes": (512,), "gemm_warmup": 1, "gemm_rep": 1},
    )

    added = autodetect.ensure_measured_facts(hw_id, engine=host_footprint.engine_of(chosen))
    assert "measured" in added
