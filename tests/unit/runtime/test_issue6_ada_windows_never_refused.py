"""Regression tests for Ada / Windows never refused (Discussion #5 & issue #6)."""
from __future__ import annotations

import argparse
import logging
import pytest
import yaml

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)


@pytest.fixture(autouse=True)
def _a_gpu_machine(monkeypatch):
    """These tests describe a machine with a GPU in sight and its Triton backend installed, whatever runs them: the
    default engine and the backend gate are pinned to that (a CPU-only machine's default and refusal are
    tests/unit/runtime/test_a_cpu_only_machine_defaults_to_the_pytorch_engine.py)."""
    monkeypatch.setattr("neurobrix.core.runtime.engines.gpu_in_sight", lambda: True)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)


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
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)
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
    from neurobrix.core.config import engine_facts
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
    monkeypatch.setattr(engine_facts, "complete_runtime_card_facts", lambda devices, now, engine: {})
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
    from neurobrix.triton.prism import memory_budget as tr_mb
    from neurobrix.triton.prism.solver import ComponentAllocation, DeviceState, ExecutionPlan, PrismSolver

    tr_mb._UNCERTIFIED_DRAIN_LOGGED.clear()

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
    assert "slower until measured" in drain_warnings[0].getMessage()

    # Every uncertified NVIDIA profile runs on the Triton branch's drain policy (no refusal, 0 cliff); the PyTorch
    # branch queues no dead tensor and reads none
    for arch in ("ada", "turing", "blackwell", "blackwell_consumer"):
        mem = get_vendor_config("nvidia", arch)["memory"]
        assert tr_mb.deferred_drain_policy_of(mem, profile_label=f"nvidia/{arch}") == (0, 0, 0, 1 << 30)


def test_compiled_conv3d_on_ada_is_priced_by_the_cuda_policy_not_refused(caplog):
    """A2 E2E: a conv3d --compiled plan on ada.yml (which states no compiled_conv3d_workspace_*) returns 0 extra
    workspace without refusal: cuDNN's workspace is the CUDA policy (config/vendors/policies.yml), nothing uncertified."""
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
    assert not conv3d_warnings, [r.getMessage() for r in conv3d_warnings]

    # the control: an Ada card that measured its conv3d workspace is priced by the same hook at max(floor, fraction x
    # input), so a hook that always answered 0 is red
    from neurobrix import branch_door
    from neurobrix.core.config.loader import vendor_profile_for_device
    from neurobrix.pytorch.prism import hardware_facts as pt_hf
    chosen = branch_door._CHOSEN[0]
    branch_door._CHOSEN[0] = "pytorch"
    try:
        pt_hf.declare([{"brand": "nvidia", "architecture": "ada", "compute_capability": "8.9", "memory_mb": 12288,
                        "measured": {"memory": {"compiled_conv3d_workspace_floor_bytes": 4 << 20,
                                                "compiled_conv3d_workspace_input_fraction": 0.5}}}],
                      vendor_profile_for_device)
        hook = solver._conv3d_workspace(prof)
        assert hook((1, 96, 3, 64, 64), (96, 96, 3, 3, 3), {}, 2, 2) == 4 << 20                 # the floor
        assert hook((1, 128, 8, 128, 128), (128, 128, 3, 3, 3), {}, 2, 2) == 128 * 8 * 128 * 128  # half its input
    finally:
        pt_hf.forget()
        branch_door._CHOSEN[0] = chosen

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


def _ada_12gb_profile_spec():
    return {
        "id": "scenario-rtx4070-ada-12gb",
        "vendor": "generic",
        "cpu": {
            "model": "Synthetic x86_64",
            "cores": 8,
            "threads": 16,
            "ram_mb": 32768,
            "architecture": "x86_64",
            "features": ["avx2"],
        },
        "devices": [{
            "index": 0,
            "brand": "nvidia",
            "model": "NVIDIA GeForce RTX 4070",
            "memory_mb": 12288,
            "runtime_total_mb": 12000,
            "runtime_context_mb": {"compiled": 306, "triton": 306},
            "compute_capability": "8.9",
            "supports_dtypes": ["float32", "float16", "bfloat16"],
            "architecture": "ada",
            "pcie_version": "4.0",
        }],
        "interconnect": {"groups": []},
        "pcie_fallback": {"version": "4.0", "lanes": 16, "bandwidth_gbps": 32},
    }


def _build_synthetic_llm_container(root):
    import json
    from neurobrix.nbx import NBXContainer

    cdir = root / "synth_ada_llm"
    comp = cdir / "components" / "model"
    (comp / "weights").mkdir(parents=True)
    H, V = 2048, 32000
    tensors = {
        "input_ids": {"shape": [1, 128], "dtype": "int64", "is_input": True},
        "param::embed.weight": {"shape": [V, H], "dtype": "bfloat16", "is_parameter": True, "weight_name": "embed.weight"},
        "param::layers.0.q_proj.weight": {"shape": [H, H], "dtype": "bfloat16", "is_parameter": True, "weight_name": "layers.0.q_proj.weight"},
        "param::layers.0.k_proj.weight": {"shape": [H, H], "dtype": "bfloat16", "is_parameter": True, "weight_name": "layers.0.k_proj.weight"},
        "param::layers.0.v_proj.weight": {"shape": [H, H], "dtype": "bfloat16", "is_parameter": True, "weight_name": "layers.0.v_proj.weight"},
        "param::layers.0.o_proj.weight": {"shape": [H, H], "dtype": "bfloat16", "is_parameter": True, "weight_name": "layers.0.o_proj.weight"},
        "param::lm_head.weight": {"shape": [V, H], "dtype": "bfloat16", "is_parameter": True, "weight_name": "lm_head.weight"},
        "t_emb": {"shape": [1, 128, H], "dtype": "bfloat16"},
        "t_q": {"shape": [1, 128, H], "dtype": "bfloat16"},
        "t_k": {"shape": [1, 128, H], "dtype": "bfloat16"},
        "t_v": {"shape": [1, 128, H], "dtype": "bfloat16"},
        "t_attn": {"shape": [1, 128, H], "dtype": "bfloat16"},
        "t_out": {"shape": [1, 128, H], "dtype": "bfloat16"},
        "logits": {"shape": [1, 128, V], "dtype": "bfloat16", "is_output": True},
    }

    def _op(op_type, ins, out):
        return {
            "op_type": op_type,
            "input_tensor_ids": ins,
            "output_tensor_ids": [out],
            "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins]},
        }

    ops = {
        "op_emb": _op("aten::embedding", ["param::embed.weight", "input_ids"], "t_emb"),
        "op_q": _op("aten::linear", ["t_emb", "param::layers.0.q_proj.weight"], "t_q"),
        "op_k": _op("aten::linear", ["t_emb", "param::layers.0.k_proj.weight"], "t_k"),
        "op_v": _op("aten::linear", ["t_emb", "param::layers.0.v_proj.weight"], "t_v"),
        "op_sdpa": _op("aten::scaled_dot_product_attention", ["t_q", "t_k", "t_v"], "t_attn"),
        "op_o": _op("aten::linear", ["t_attn", "param::layers.0.o_proj.weight"], "t_out"),
        "op_head": _op("aten::linear", ["t_out", "param::lm_head.weight"], "logits"),
    }
    graph = {
        "tensors": tensors,
        "ops": ops,
        "execution_order": list(ops.keys()),
        "inputs": ["input_ids"],
        "outputs": ["logits"],
    }
    (comp / "graph.json").write_text(json.dumps(graph))
    (comp / "profile.json").write_text(json.dumps({"config": {"creator_dtype": "bfloat16"}}))
    manifest = {
        "nbx_container_version": "0.2",
        "model_name": "synth_ada_llm",
        "model_id": "synth/synth_ada_llm",
        "family": "llm",
        "flow": {"type": "autoregressive_generation", "components": ["model"]},
        "components": {"model": {"dtype": "bfloat16"}},
        "architecture_config": {
            "num_hidden_layers": 16,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_size": H,
            "max_position_embeddings": 4096,
        },
    }
    (cdir / "manifest.json").write_text(json.dumps(manifest))
    return NBXContainer.load(str(cdir))


def _build_synthetic_conv3d_video_container(root):
    import json
    from neurobrix.nbx import NBXContainer

    cdir = root / "synth_ada_video"
    comp = cdir / "components" / "vae_decoder"
    (comp / "weights").mkdir(parents=True)
    tensors = {
        "latent": {"shape": [1, 16, 8, 64, 64], "dtype": "bfloat16", "is_input": True},
        "param::conv_in.weight": {"shape": [96, 16, 3, 3, 3], "dtype": "bfloat16", "is_parameter": True, "weight_name": "conv_in.weight"},
        "param::conv_mid.weight": {"shape": [96, 96, 3, 3, 3], "dtype": "bfloat16", "is_parameter": True, "weight_name": "conv_mid.weight"},
        "t_h1": {"shape": [1, 96, 8, 64, 64], "dtype": "bfloat16"},
        "t_out": {"shape": [1, 96, 8, 64, 64], "dtype": "bfloat16", "is_output": True},
    }

    def _conv_op(ins, out):
        return {
            "op_type": "aten::convolution",
            "input_tensor_ids": ins,
            "output_tensor_ids": [out],
            "attributes": {
                "args": [
                    {"type": "tensor", "tensor_id": ins[0]},
                    {"type": "tensor", "tensor_id": ins[1]},
                    None, [1, 1, 1], [1, 1, 1], [1, 1, 1], False, [0, 0, 0], 1,
                ],
                "stride": [1, 1, 1],
                "padding": [1, 1, 1],
                "dilation": [1, 1, 1],
                "groups": 1,
            },
        }

    ops = {
        "conv_in": _conv_op(["latent", "param::conv_in.weight"], "t_h1"),
        "conv_mid": _conv_op(["t_h1", "param::conv_mid.weight"], "t_out"),
    }
    graph = {
        "tensors": tensors,
        "ops": ops,
        "execution_order": list(ops.keys()),
        "inputs": ["latent"],
        "outputs": ["t_out"],
    }
    (comp / "graph.json").write_text(json.dumps(graph))
    (comp / "profile.json").write_text(json.dumps({"config": {"creator_dtype": "bfloat16"}}))
    manifest = {
        "nbx_container_version": "0.2",
        "model_name": "synth_ada_video",
        "model_id": "synth/synth_ada_video",
        "family": "video",
        "flow": {"type": "forward_pass", "components": ["vae_decoder"]},
        "components": {"vae_decoder": {"dtype": "bfloat16"}},
    }
    (cdir / "manifest.json").write_text(json.dumps(manifest))
    return NBXContainer.load(str(cdir))


def test_full_prism_solve_triton_llm_on_12gb_ada_succeeds_without_refusal(tmp_path, monkeypatch, caplog):
    """C1a: card-less FULL PrismSolver.solve(--triton) for a realistic LLM on a synthetic 12 GB Ada
    (sm_89) GPU backed by the real merged ada.yml profile returns a valid plan. ada.yml states no drain cliff: the
    policy's fraction of the card's memory holds it (config/vendors/policies.yml); the pressure floor, measured once on a
    card and not yet measured, is the one uncertified key, logged strictly once."""
    import nbxtensor.backend.host_memory as hm
    from neurobrix.core.config.loader import get_vendor_config
    import neurobrix.triton.prism.host_footprint as tr_hf
    import neurobrix.triton.prism.loader as tr_loader
    from neurobrix.triton.prism import memory_budget as tr_mb
    import neurobrix.triton.prism.solver as tr_solver

    ada_mem = get_vendor_config("nvidia", "ada")["memory"]
    assert ada_mem.get("deferred_drain_cliff_bytes") is None

    tr_mb._UNCERTIFIED_DRAIN_LOGGED.clear()
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    monkeypatch.delenv("NBX_DEFERRED_DRAIN_BYTES", raising=False)

    spec = _ada_12gb_profile_spec()
    (tmp_path / f"{spec['id']}.yml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(tr_loader, "HARDWARE_DIR", tmp_path)
    prof = tr_loader.load_profile(spec["id"])

    st = hm.MemoryState(total_mb=32768, available_mb=24576, source="injected: synthetic host")
    dr = tr_mb.DeviceReading(
        kind="device", capacity_mb=12000, free_mb=11694, own_context_mb=306,
        measured=True, source="injected: synthetic 12GB Ada",
    )
    monkeypatch.setattr(tr_solver, "memory_state", lambda: st)
    monkeypatch.setattr(hm, "memory_state", lambda: st)
    monkeypatch.setattr(tr_hf, "process_footprint_now", lambda: 0)
    monkeypatch.setattr(tr_solver, "read_device_sharing", lambda _i: dr)

    container = _build_synthetic_llm_container(tmp_path)
    with caplog.at_level(logging.WARNING, logger="neurobrix.triton.prism.memory_budget"):
        plan = tr_solver.PrismSolver().solve(
            container,
            prof,
            tr_solver.InputConfig(batch_size=1, seq_len=128, decode_tokens=64),
            mode="triton",
        )

    assert plan.strategy == "single_gpu", (plan.strategy, plan.selection_reason)
    assert plan.execution_door is None
    from neurobrix.triton.prism import hardware_facts
    cliff = int(hardware_facts.policies()["memory.deferred_drain_cliff_bytes"]["fraction_of_device_memory"]
                * (spec["devices"][0]["memory_mb"] << 20))
    assert plan.deferred_drain_cliffs == {"cuda:0": cliff}
    assert plan.components["model"].deferred_drain_cliff_bytes == cliff
    assert plan.component_memory["model"].weight_bytes > 0
    assert plan.component_memory["model"].activation_profiled is True
    drain_warnings = [r.getMessage() for r in caplog.records if "deferred_drain_" in r.getMessage()]
    assert len(drain_warnings) == 1 and "deferred_drain_floor_bytes" in drain_warnings[0], drain_warnings


def test_full_prism_solve_compiled_conv3d_video_on_12gb_ada_succeeds_without_refusal(tmp_path, monkeypatch, caplog):
    """C1b: card-less FULL PrismSolver.solve(--compiled) for a realistic conv3d video model on a
    synthetic 12 GB Ada (sm_89) GPU backed by the real merged ada.yml profile returns a valid plan; ada.yml states no
    conv3d workspace and the CUDA policy prices none (cuDNN), so nothing is logged uncertified."""
    import neurobrix.core.host_memory as hm
    from neurobrix.core.config.loader import get_vendor_config
    import neurobrix.pytorch.prism.host_footprint as pt_hf
    import neurobrix.pytorch.prism.loader as pt_loader
    from neurobrix.pytorch.prism import memory_budget as pt_mb, op_workspace as pt_ow
    import neurobrix.pytorch.prism.solver as pt_solver

    ada_mem = get_vendor_config("nvidia", "ada")["memory"]
    assert ada_mem.get("compiled_conv3d_workspace_floor_bytes") == 0          # the CUDA policy
    assert ada_mem.get("compiled_conv3d_workspace_input_fraction") == 0.0

    pt_ow._UNCERTIFIED_CONV3D_LOGGED.clear()
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)

    spec = _ada_12gb_profile_spec()
    (tmp_path / f"{spec['id']}.yml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(pt_loader, "HARDWARE_DIR", tmp_path)
    prof = pt_loader.load_profile(spec["id"])

    st = hm.MemoryState(total_mb=32768, available_mb=24576, source="injected: synthetic host")
    dr = pt_mb.DeviceReading(
        kind="device", capacity_mb=12000, free_mb=11694, own_context_mb=306,
        measured=True, source="injected: synthetic 12GB Ada",
    )
    monkeypatch.setattr(pt_solver, "memory_state", lambda: st)
    monkeypatch.setattr(hm, "memory_state", lambda: st)
    monkeypatch.setattr(pt_hf, "process_footprint_now", lambda: 0)
    monkeypatch.setattr(pt_solver, "read_device_sharing", lambda _i: dr)

    container = _build_synthetic_conv3d_video_container(tmp_path)
    with caplog.at_level(logging.WARNING, logger="neurobrix.pytorch.prism.op_workspace"):
        plan = pt_solver.PrismSolver().solve(
            container,
            prof,
            pt_solver.InputConfig(batch_size=1, num_frames=8, height=512, width=512),
            mode="compiled",
        )

    assert plan.strategy == "single_gpu", (plan.strategy, plan.selection_reason)
    assert plan.execution_door is None
    assert plan.component_memory["vae_decoder"].activation_profiled is True
    assert plan.component_memory["vae_decoder"].peak_op_uid in ("conv_in", "conv_mid")
    conv3d_warnings = [r.getMessage() for r in caplog.records if "compiled_conv3d_workspace" in r.getMessage()]
    assert not conv3d_warnings, conv3d_warnings


def test_conv3d_workspace_half_stated_profile_is_still_refused():
    """n2: conv3d_workspace_bytes takes the uncertified 0-workspace path ONLY when BOTH
    compiled_conv3d_workspace_floor_bytes and compiled_conv3d_workspace_input_fraction are absent/None;
    a half-stated profile (exactly one set) is refused with KeyError in both twins."""
    from neurobrix.pytorch.prism import op_workspace as pt_ow
    from neurobrix.triton.prism import op_workspace as tr_ow

    for ow in (pt_ow, tr_ow):
        ow._UNCERTIFIED_CONV3D_LOGGED.clear()
        # Both absent or both None -> uncertified 0-workspace path
        assert ow.conv3d_workspace_bytes({}, 4096, profile_label="synth/empty") == 0
        assert ow.conv3d_workspace_bytes(
            {"compiled_conv3d_workspace_floor_bytes": None, "compiled_conv3d_workspace_input_fraction": None},
            4096,
            profile_label="synth/nulls",
        ) == 0

        # Half-stated profiles -> refused with KeyError
        for broken in (
            {"compiled_conv3d_workspace_floor_bytes": 1024},
            {"compiled_conv3d_workspace_floor_bytes": 1024, "compiled_conv3d_workspace_input_fraction": None},
            {"compiled_conv3d_workspace_input_fraction": 1.6},
            {"compiled_conv3d_workspace_floor_bytes": None, "compiled_conv3d_workspace_input_fraction": 1.6},
        ):
            with pytest.raises(KeyError, match="half-stated"):
                ow.conv3d_workspace_bytes(broken, 4096, profile_label="synth/broken")


@pytest.mark.parametrize("quiet_default", [False, True])
def test_uncertified_warnings_are_emitted_at_default_cli_verbosity(quiet_default, monkeypatch):
    """n3: verify default CLI logging (nbxtensor.terminal.configure with verbose=0, both normal
    INFO and --json WARNING) emits both uncertified WARNINGs from memory_budget and op_workspace."""
    import io
    from nbxtensor import terminal
    from neurobrix.cli import LOGGERS
    from neurobrix.core.config.loader import get_vendor_config
    from neurobrix.pytorch.prism import op_workspace as pt_ow
    from neurobrix.triton.prism import memory_budget as tr_mb

    buf = io.StringIO()
    monkeypatch.setattr(terminal, "_HANDLER", None)
    monkeypatch.setattr(terminal, "_TRACEBACKS", list(terminal._TRACEBACKS))
    # configure() sets the root and the LOGGERS levels (WARNING with quiet_default). Left in place, they dropped every
    # neurobrix INFO record for the rest of the session, which made the log assertions of later tests (chunked
    # prefill gating, the fusion store line, both added on 2026-12-12) capture nothing. Restored in the finally.
    levels = {name: logging.getLogger(name).level for name in ("", *LOGGERS)}
    handler = terminal.configure(*terminal.resolve(0, quiet_default=quiet_default), roots=LOGGERS, stream=buf)
    try:
        tr_mb._UNCERTIFIED_DRAIN_LOGGED.clear()
        pt_ow._UNCERTIFIED_CONV3D_LOGGED.clear()
        # a memory section that states neither (ada's file, without the CUDA policy's conv3d workspace)
        ada_mem = {k: v for k, v in get_vendor_config("nvidia", "ada")["memory"].items()
                   if not k.startswith("compiled_conv3d_workspace")}
        tr_mb.deferred_drain_policy_of(ada_mem, profile_label="nvidia/ada")
        pt_ow.conv3d_workspace_bytes(ada_mem, 1024 * 1024, profile_label="nvidia/ada")
    finally:
        logging.getLogger().removeHandler(handler)
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)

    emitted = buf.getvalue()
    assert "deferred_drain_cliff_bytes" in emitted and "slower until measured" in emitted, emitted
    assert "compiled_conv3d_workspace" in emitted, emitted
