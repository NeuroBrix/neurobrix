"""A requested `--flow-shift` replaces the computed linear dynamic shift of a FlowMatchEulerDiscreteScheduler
(e.g. Open-Sora-v2 `get_schedule(shift_alpha=opt.flow_shift)`), while an exponential dynamic shift stays ignored."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.scheduler.sasolver_iddpm import resolve_scheduler_choice
from neurobrix.core.module.scheduler.solver import solver_of
from neurobrix.core.runtime.request_options import Model, settle


def _linear_dynamic_cfg() -> dict:
    return {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "prediction_type": "flow_prediction",
        "scheduler_state_dtype": "float32",
        "noise_dtype": "bfloat16",
        "latents_dtype": "bfloat16",
        "time_shift_type": "linear",
        "shift": 1.0,
        "use_dynamic_shifting": True,
        "base_shift": 1.0,
        "max_shift": 3.0,
        "base_image_seq_len": 256,
        "max_image_seq_len": 4096,
        "invert_sigmas": False,
        "sigma_schedule": {"family": "linspace"},
        "dynamic_shift_length": {
            "family": "per_frame_sqrt_frames",
            "frames": "runtime.latent_frames",
        },
        "custom_sigmas": None,
    }


def _exponential_dynamic_cfg() -> dict:
    return {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "prediction_type": "flow_prediction",
        "scheduler_state_dtype": "float32",
        "noise_dtype": "bfloat16",
        "latents_dtype": "bfloat16",
        "time_shift_type": "exponential",
        "shift": 1.0,
        "use_dynamic_shifting": True,
        "base_shift": 0.5,
        "max_shift": 1.15,
        "base_image_seq_len": 256,
        "max_image_seq_len": 4096,
        "invert_sigmas": False,
        "sigma_schedule": {"family": "linspace"},
        "dynamic_shift_length": {"family": "total"},
        "custom_sigmas": None,
    }


def _fixed_flow_euler_cfg() -> dict:
    return {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "prediction_type": "flow_prediction",
        "scheduler_state_dtype": "float32",
        "noise_dtype": "bfloat16",
        "latents_dtype": "bfloat16",
        "shift": 3.0,
        "use_dynamic_shifting": False,
        "invert_sigmas": False,
        "sigma_schedule": {"family": "linspace"},
        "custom_sigmas": None,
    }


def _write_container(tmp_path: Path, name: str, sched_cfg: dict) -> tuple[Path, SimpleNamespace, Model]:
    root = tmp_path / name
    (root / "modules" / "scheduler").mkdir(parents=True)
    (root / "modules" / "scheduler" / "scheduler_config.json").write_text(
        json.dumps(sched_cfg), encoding="utf-8"
    )
    (root / "components" / "transformer").mkdir(parents=True)
    (root / "components" / "transformer" / "profile.json").write_text(
        json.dumps({"config": {}}), encoding="utf-8"
    )
    topology = {
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}},
        "components": {"transformer": {}},
    }
    defaults = {
        "num_inference_steps": 50,
        "guidance_scale": 7.5,
        "num_frames": 17,
        "fps": 24,
    }
    pkg = SimpleNamespace(
        cache_path=root,
        defaults=defaults,
        topology=topology,
        manifest={"model_name": name},
    )
    model = Model(
        name=name,
        family="video",
        cache_path=root,
        topology=topology,
        defaults=defaults,
    )
    return root, pkg, model


def _creator_get_schedule_fixed(num_steps: int, shift_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference hpcaitech/Open-Sora `opensora/utils/sampling.py`:
    `t = linspace(1, 0, num_steps + 1); alpha * t / (1 + (alpha - 1) * t)` in float32."""
    t = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float64)
    sigmas = (shift_alpha * t / (1.0 + (shift_alpha - 1.0) * t)).astype(np.float32)
    timesteps = (sigmas[:-1] * 1000.0).astype(np.float32)
    return sigmas, timesteps


@pytest.mark.parametrize("num_steps", [50, 20])
@pytest.mark.parametrize("flow_shift", [5.0, 3.0])
def test_linear_dynamic_flow_shift_matches_creator_get_schedule(tmp_path, num_steps, flow_shift):
    _, pkg, _ = _write_container(tmp_path, "linear_video", _linear_dynamic_cfg())
    cfg_ov, where, d_steps, d_cfg, infos = resolve_scheduler_choice(
        pkg, None, flow_shift, explicit_steps=False, explicit_cfg=False
    )
    assert infos == []
    assert d_steps is None and d_cfg is None
    assert where == "modules/scheduler/scheduler_config.json"
    assert cfg_ov is not None
    assert cfg_ov["use_dynamic_shifting"] is False
    assert cfg_ov["shift"] == flow_shift

    solver = solver_of(cfg_ov, where)
    assert solver.shift_frames_pointer is None
    solver.set_timesteps(num_steps, image_seq_len=1024, frames=4)

    expected_sigmas, expected_timesteps = _creator_get_schedule_fixed(num_steps, flow_shift)
    np.testing.assert_array_equal(solver.sigmas, expected_sigmas)
    np.testing.assert_allclose(np.asarray(solver.timesteps, dtype=np.float32), expected_timesteps, rtol=0, atol=1e-4)

    # Fixed shift does not depend on image_seq_len or frames.
    solver_other_size = solver_of(cfg_ov, where)
    solver_other_size.set_timesteps(num_steps, image_seq_len=4096, frames=8)
    np.testing.assert_array_equal(solver_other_size.sigmas, expected_sigmas)

    # And it differs from the un-overridden dynamic schedule for the same size.
    orig_solver = solver_of(_linear_dynamic_cfg(), where)
    orig_solver.set_timesteps(num_steps, image_seq_len=1024, frames=4)
    assert not np.allclose(orig_solver.sigmas, expected_sigmas)


def test_without_flow_shift_linear_dynamic_schedule_is_unchanged(tmp_path):
    _, pkg, _ = _write_container(tmp_path, "linear_video", _linear_dynamic_cfg())
    cfg_ov, where, d_steps, d_cfg, infos = resolve_scheduler_choice(
        pkg, None, None, explicit_steps=False, explicit_cfg=False
    )
    assert (cfg_ov, where, d_steps, d_cfg, infos) == (None, None, None, None, [])

    solver = solver_of(_linear_dynamic_cfg(), "modules/scheduler/scheduler_config.json")
    solver.set_timesteps(20, image_seq_len=1024, frames=4)
    # per_frame_sqrt_frames: per_frame = 256 -> lin(256) = 1.0 -> alpha = 1.0 * sqrt(4) = 2.0
    expected_sigmas, _ = _creator_get_schedule_fixed(20, 2.0)
    np.testing.assert_array_equal(solver.sigmas, expected_sigmas)


def test_request_options_and_resolver_accept_linear_and_ignore_exponential(tmp_path):
    _, pkg_lin, m_lin = _write_container(tmp_path, "linear_video", _linear_dynamic_cfg())
    _, pkg_exp, m_exp = _write_container(tmp_path, "exp_video", _exponential_dynamic_cfg())
    _, pkg_fix, m_fix = _write_container(tmp_path, "fixed_video", _fixed_flow_euler_cfg())

    res_lin = settle(m_lin, {"prompt": "a cat", "flow_shift": 5.0})
    assert "flow_shift" not in res_lin.unread
    assert res_lin.said is None

    res_fix = settle(m_fix, {"prompt": "a cat", "flow_shift": 5.0})
    assert "flow_shift" not in res_fix.unread
    assert res_fix.said is None

    res_exp = settle(m_exp, {"prompt": "a cat", "flow_shift": 5.0})
    assert "flow_shift" in res_exp.unread
    assert res_exp.said is not None and "ignored" in res_exp.said

    # Resolver also leaves exponential dynamic shifting untouched and reports ignored.
    cfg_exp, _, _, _, infos_exp = resolve_scheduler_choice(
        pkg_exp, None, 5.0, explicit_steps=False, explicit_cfg=False
    )
    assert cfg_exp["use_dynamic_shifting"] is True
    assert cfg_exp["shift"] == 1.0
    assert any("ignored" in msg for msg in infos_exp)

    # Non-positive flow_shift is refused.
    with pytest.raises(ContractRefusal, match="> 0"):
        resolve_scheduler_choice(pkg_lin, None, 0.0, explicit_steps=False)


class _FakeVariableResolver:
    def __init__(self, resolved: dict):
        self.resolved = dict(resolved)

    def set(self, key: str, value):
        self.resolved[key] = value


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_replace_scheduler_and_restore_in_both_branches(tmp_path, branch):
    if branch == "pytorch":
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as HandlerCls
        from neurobrix.pytorch.core.module.scheduler.stepper import SchedulerStepper as StepperCls
    else:
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as HandlerCls
        from neurobrix.triton.scheduler.stepper import TritonSchedulerStepper as StepperCls

    _, pkg, _ = _write_container(tmp_path, f"linear_{branch}", _linear_dynamic_cfg())
    orig_stepper = StepperCls(solver_of(_linear_dynamic_cfg(), "modules/scheduler/scheduler_config.json"))

    handler = HandlerCls.__new__(HandlerCls)
    handler._cfg_engine = None
    handler.ctx = SimpleNamespace(
        pkg=pkg,
        variable_resolver=_FakeVariableResolver({"global.flow_shift": 5.0}),
        modules={"scheduler": orig_stepper},
    )

    handler._prepare_run_overrides()
    active = handler.ctx.modules["scheduler"]
    assert isinstance(active, StepperCls)
    assert active is not orig_stepper
    assert active.solver.facts["use_dynamic_shifting"] is False
    assert active.solver.facts["shift"] == 5.0

    active.set_timesteps(20, image_seq_len=1024, frames=4)
    expected_sigmas, expected_timesteps = _creator_get_schedule_fixed(20, 5.0)
    np.testing.assert_array_equal(active.solver.sigmas, expected_sigmas)
    np.testing.assert_allclose(np.asarray(active.timesteps, dtype=np.float32), expected_timesteps, rtol=0, atol=1e-4)

    # Warm daemon restoration: original scheduler is put back untouched.
    handler._restore_run_overrides()
    assert handler.ctx.modules["scheduler"] is orig_stepper
    assert not hasattr(handler, "_orig_scheduler")
    assert orig_stepper.solver.facts["use_dynamic_shifting"] is True

    # Next warm request without flow_shift keeps the original dynamic scheduler.
    handler.ctx.variable_resolver = _FakeVariableResolver({})
    handler._prepare_run_overrides()
    assert handler.ctx.modules["scheduler"] is orig_stepper
    handler._restore_run_overrides()
    assert handler.ctx.modules["scheduler"] is orig_stepper


def test_flow_shift_wired_through_cli_run_serve_and_api(tmp_path):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs, _attach_vision_cold_inputs
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api import routes

    parser = create_parser()
    args = parser.parse_args(["run", "--model", "video-model", "--prompt", "a cat", "--flow-shift", "5"])
    assert args.flow_shift == 5.0

    cold_inputs: dict = {}
    _attach_vision_cold_inputs(args, cold_inputs)
    assert cold_inputs["global.flow_shift"] == 5.0

    warm_kwargs: dict = {}
    _attach_optional_warm_kwargs(args, warm_kwargs)
    assert warm_kwargs["flow_shift"] == 5.0

    assert InferenceEngine._GENERATE_INPUTS["flow_shift"] == "global.flow_shift"
    assert "flow_shift" in routes._IMAGE_KEYS
    assert "flow_shift" in routes._VIDEO_KEYS

    # End-to-end option settlement for a linear-dynamic video model in t2v mode.
    _, _, model = _write_container(tmp_path, "linear_video_t2v", _linear_dynamic_cfg())
    settled = settle(model, {"prompt": "a cat", "flow_shift": 5.0, "mode": "t2v"})
    assert "flow_shift" not in settled.unread
    assert settled.said is None
