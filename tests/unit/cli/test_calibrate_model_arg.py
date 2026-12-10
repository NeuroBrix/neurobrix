"""Regression tests: cmd_calibrate and --time-arms must preserve args.model for cmd_run while using the resolved cache entry."""
from __future__ import annotations

import types
from pathlib import Path
from types import SimpleNamespace

from neurobrix.cli import utils as cli_utils
from neurobrix.cli.commands import calibrate as cal_cmd
from neurobrix.core.config import loader as cfg_loader
from neurobrix.core.dtype import calibration as cal_mod
from neurobrix.core.runtime import output_dispatch as out_disp
from neurobrix.serving import client as srv_client


def test_cmd_calibrate_preserves_full_model_name_for_cmd_run(monkeypatch, tmp_path) -> None:
    """resolve_model_arg returns the short cache entry; args.model passed to cmd_run must remain <org>/<name>."""
    full_name = "org/model-name"
    short_entry = "model-name"

    monkeypatch.setattr(cli_utils, "resolve_model_arg", lambda m: short_entry if m == full_name else m)
    monkeypatch.setattr(srv_client.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(cal_cmd, "_engine_of", lambda _args: "triton")
    monkeypatch.setattr(cal_cmd, "_identity_of", lambda entry: ("text", entry))
    monkeypatch.setattr(cal_cmd, "_apply_family_stimulus", lambda _args, _fam: {"prompt": "hi"})
    monkeypatch.setattr(cfg_loader, "get_precision_calibration_policy", lambda: {"reference": "fp32"})
    monkeypatch.setattr(cal_mod, "STORE_ROOT", tmp_path)
    monkeypatch.setattr(cal_mod, "begin_calibration", dict)
    monkeypatch.setattr(cal_mod, "end_calibration", lambda: None)

    resolved_output_calls = []
    monkeypatch.setattr(
        out_disp,
        "resolve_output_path",
        lambda base, model_arg, fam, mode=None: (resolved_output_calls.append((base, model_arg, fam, mode)) or base),
    )

    seen_cmd_run_models = []
    from neurobrix.cli.commands import run as run_cmd

    def _fake_cmd_run(a):
        seen_cmd_run_models.append(a.model)
        return 0

    monkeypatch.setattr(run_cmd, "cmd_run", _fake_cmd_run)

    args = SimpleNamespace(model=full_name, output=None, mode=None, prompt=None)
    rc = cal_cmd.cmd_calibrate(args)

    assert rc == 0
    assert seen_cmd_run_models == [full_name]
    assert resolved_output_calls and resolved_output_calls[0][1] == short_entry


def test_time_arms_preserves_original_model_arg_when_cmd_run_mutates_args(tmp_path, monkeypatch):
    seen_models = []

    def fake_cmd_run(args):
        seen_models.append(args.model)
        # Simulate cmd_run normalizing/mutating args.model to the short installed name.
        args.model = "Real-ESRGAN-RealESRGAN_x2"
        if len(seen_models) > 1:
            print("[Timing] Total execution: 0.123s")
            Path(args.output).write_bytes(b"img")
        return 0

    class FakeSession(dict):
        pass

    class FakeCensus:
        dag = {"ops": {}}
        passes = 1
        signature = "sig"
        def finalize(self):
            return {}
        def non_finite_ops(self):
            return []

    class FakeRecord:
        max_abs = {"op0": 1.0}
        passes = 1
        non_finite = []
        prefer = {}
        timing = {}
        def save(self, path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("{}")

    from neurobrix.cli.commands import run as run_cmd

    monkeypatch.setattr(cal_mod, "STORE_ROOT", tmp_path / "cal")
    monkeypatch.setattr(cal_mod, "begin_calibration", lambda: FakeSession({"sr": FakeCensus()}))
    monkeypatch.setattr(cal_mod, "end_calibration", lambda: None)
    monkeypatch.setattr(cal_mod, "hardware_arch_key", lambda: "sm70")
    monkeypatch.setattr(cal_mod.CalibrationRecord, "build", staticmethod(lambda *a, **kw: FakeRecord()))
    monkeypatch.setattr(cal_mod.CalibrationRecord, "load", staticmethod(lambda *a, **kw: FakeRecord()))
    monkeypatch.setattr(srv_client.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(cli_utils, "resolve_model_arg", lambda m: "Real-ESRGAN-RealESRGAN_x2")
    monkeypatch.setattr(cal_cmd, "_identity_of", lambda entry: ("upscaling", entry))
    monkeypatch.setattr(cal_cmd, "_apply_family_stimulus", lambda args, fam: "upscaling")
    monkeypatch.setattr(cal_cmd, "_engine_of", lambda args: "triton")
    monkeypatch.setattr(out_disp, "resolve_output_path", lambda out, *a, **kw: out + ".png")
    monkeypatch.setattr(run_cmd, "cmd_run", fake_cmd_run)

    args = types.SimpleNamespace(
        model="ai-forever/Real-ESRGAN-RealESRGAN_x2",
        output=None,
        mode="triton",
        time_arms=1,
    )
    rc = cal_cmd.cmd_calibrate(args)
    assert rc == 0
    assert seen_models == [
        "ai-forever/Real-ESRGAN-RealESRGAN_x2",
        "ai-forever/Real-ESRGAN-RealESRGAN_x2",
        "ai-forever/Real-ESRGAN-RealESRGAN_x2",
    ]
