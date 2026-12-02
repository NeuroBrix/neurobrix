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


def test_triton_plan_on_ada_is_planned_not_refused_and_logs_uncertified_once(caplog):
    """A1 E2E: a --triton plan on ada.yml (bucket-full, drain-less Ada profile) is PLANNED, not refused,
    and logs the uncertified deferred-drain cliff warning ONCE per profile."""
    from types import SimpleNamespace
    from neurobrix.core.config.loader import get_vendor_config
    from neurobrix.pytorch.prism import memory_budget as pt_mb
    from neurobrix.triton.prism import memory_budget as tr_mb
    from neurobrix.triton.prism.solver import ComponentAllocation, DeviceState, ExecutionPlan, PrismSolver

    tr_mb._UNCERTIFIED_DRAIN_LOGGED.clear()
    pt_mb._UNCERTIFIED_DRAIN_LOGGED.clear()

    solver = PrismSolver()
    solver._mode = "triton"
    spec = SimpleNamespace(
        index=0,
        name="NVIDIA GeForce RTX 4070",
        brand="nvidia",
        architecture="ada",
        memory_mb=12288,
        has_unified_memory=False,
        supports_dtypes=["float32", "float16", "bfloat16"],
    )
    dev = DeviceState(device_string="cuda:0", capacity_mb=12288.0, used_mb=0.0, components=[], spec=spec)
    solver._rung_part_mb = lambda d: 11000.0
    solver._held_component_mb = lambda container, name, cm, d, alloc: 2048.0

    alloc = ComponentAllocation(
        name="model",
        devices=["cuda:0"],
        strategy="whole",
        dtype="float16",
        memory_mb=2304.0,
        architecture="ada",
        vendor="nvidia",
        deferred_drain_cliff_bytes=None,
    )
    plan = ExecutionPlan(
        strategy="whole",
        target_dtype="float16",
        total_memory_mb=2304.0,
        components={"model": alloc},
        component_memory={"model": SimpleNamespace(weight_bytes=2048 << 20, activation_bytes=256 << 20, total_mb=2304.0)},
    )

    with caplog.at_level(logging.WARNING, logger="neurobrix.triton.prism.memory_budget"):
        assert solver._deferred_drain_mb(dev) == 0.0
        assert solver._deferred_drain_floor_mb(dev) == 0.0
        solver._assign_drain_cliffs(None, plan, [dev])
        # Second pass verifies once-per-profile deduplication
        solver._assign_drain_cliffs(None, plan, [dev])

    assert alloc.deferred_drain_cliff_bytes == 0
    assert plan.deferred_drain_cliffs == {"cuda:0": 0}
    drain_warnings = [r for r in caplog.records if "deferred_drain_cliff_bytes" in r.getMessage()]
    assert len(drain_warnings) == 1, [r.getMessage() for r in drain_warnings]

    # Both twins agree on all uncertified NVIDIA profiles (no refusal, 0 cliff)
    for arch in ("ada", "turing", "blackwell", "blackwell_consumer"):
        mem = get_vendor_config("nvidia", arch)["memory"]
        assert tr_mb.deferred_drain_policy_of(mem, profile_label=f"nvidia/{arch}") == (0, 0, 0, 1 << 30)
        assert pt_mb.deferred_drain_policy_of(mem, profile_label=f"nvidia/{arch}") == (0, 0, 0, 1 << 30)


def test_compiled_conv3d_on_ada_is_priced_not_refused_and_logs_uncertified_once(caplog):
    """A2 E2E: a conv3d --compiled plan on ada.yml (no compiled_conv3d_workspace_*) returns 0 extra
    workspace without refusal and logs the uncertified conv3d warning ONCE per profile."""
    from types import SimpleNamespace
    from neurobrix.pytorch.prism import PrismSolver, op_workspace as pt_ow
    from neurobrix.triton.prism import op_workspace as tr_ow
    from neurobrix.core.config.loader import get_vendor_config

    pt_ow._UNCERTIFIED_CONV3D_LOGGED.clear()
    tr_ow._UNCERTIFIED_CONV3D_LOGGED.clear()

    solver = PrismSolver()
    solver._mode = "compiled"
    prof = SimpleNamespace(
        devices=[SimpleNamespace(memory_mb=12288, architecture="ada", brand="nvidia", index=0)]
    )
    hook = solver._conv3d_workspace(prof)

    with caplog.at_level(logging.WARNING, logger="neurobrix.pytorch.prism.op_workspace"):
        ws1 = hook((1, 96, 3, 64, 64), (96, 96, 3, 3, 3), {}, 2, 2)
        ws2 = hook((1, 128, 8, 128, 128), (128, 128, 3, 3, 3), {}, 2, 2)

    assert ws1 == 0 and ws2 == 0
    conv3d_warnings = [r for r in caplog.records if "compiled_conv3d_workspace" in r.getMessage()]
    assert len(conv3d_warnings) == 1, [r.getMessage() for r in conv3d_warnings]

    # Both twins agree on all uncertified NVIDIA profiles
    for arch in ("ada", "turing", "blackwell", "blackwell_consumer", "pascal", "maxwell"):
        mem = get_vendor_config("nvidia", arch)["memory"]
        assert pt_ow.conv3d_workspace_bytes(mem, 1024 * 1024, profile_label=f"nvidia/{arch}") == 0
        assert tr_ow.conv3d_workspace_bytes(mem, 1024 * 1024, profile_label=f"nvidia/{arch}") == 0


def test_cuda_arch_sm90a_exact_match_only_and_compat_note_ptx_vs_binary():
    """m1 & m2: architecture-specific tokens ending in `a` (sm_90a, sm_100a) match ONLY their exact
    target arch, and cuda_arch_compat_note accurately distinguishes PTX vs same-major binary compat."""
    from neurobrix.core.runtime.setup_resolver import cuda_arch_compat_note, cuda_arch_runnable

    # m2: sm_90a is NOT forward-compatible with sm_91, sm_100, sm_120
    assert cuda_arch_runnable("sm_90", ["sm_90a"]) is True
    assert cuda_arch_runnable("sm_91", ["sm_90a"]) is False
    assert cuda_arch_runnable("sm_100", ["sm_90a"]) is False
    assert cuda_arch_runnable("sm_120", ["sm_90a"]) is False
    assert cuda_arch_runnable("sm_100", ["sm_100a"]) is True
    assert cuda_arch_runnable("sm_120", ["sm_100a"]) is False
    assert cuda_arch_compat_note("sm_90", ["sm_90a"]) is None
    assert cuda_arch_compat_note("sm_100", ["sm_90a"]) is None

    # m1: PTX vs binary compatibility notes
    assert cuda_arch_compat_note("sm_89", ["sm_80", "sm_86", "sm_90"]) == "runs via sm_86 binary"
    assert cuda_arch_compat_note("sm_89", ["sm_80", "sm_86+PTX", "sm_90"]) == "runs via sm_86+PTX"
    assert cuda_arch_compat_note("sm_89", ["sm_80", "compute_86"]) == "runs via sm_86+PTX"
    assert cuda_arch_compat_note("sm_120", ["sm_80", "sm_90+PTX"]) == "runs via sm_90+PTX"
    assert cuda_arch_compat_note("sm_89", ["sm_89"]) is None
