"""`calibrate --time-arms` must preserve the caller's `--model <org>/<name>` across `cmd_run` calls."""
from __future__ import annotations

import types
from pathlib import Path

from neurobrix.cli.commands import calibrate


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

    from neurobrix.core.dtype import calibration as cal
    from neurobrix.core.runtime import output_dispatch
    from neurobrix.serving.client import DaemonClient
    from neurobrix.cli import utils as cli_utils
    from neurobrix.cli.commands import run as run_cmd

    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "cal")
    monkeypatch.setattr(cal, "begin_calibration", lambda: FakeSession({"sr": FakeCensus()}))
    monkeypatch.setattr(cal, "end_calibration", lambda: None)
    monkeypatch.setattr(cal, "hardware_arch_key", lambda: "sm70")
    monkeypatch.setattr(cal.CalibrationRecord, "build", staticmethod(lambda *a, **kw: FakeRecord()))
    monkeypatch.setattr(cal.CalibrationRecord, "load", staticmethod(lambda *a, **kw: FakeRecord()))
    monkeypatch.setattr(DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(cli_utils, "resolve_model_arg", lambda m: {
        "model_name": "Real-ESRGAN-RealESRGAN_x2",
        "family": "upscaling",
        "nbx_path": str(tmp_path / "model.nbx"),
    })
    monkeypatch.setattr(calibrate, "_identity_of", lambda entry: ("upscaling", "Real-ESRGAN-RealESRGAN_x2"))
    monkeypatch.setattr(calibrate, "_apply_family_stimulus", lambda args, fam: "upscaling")
    monkeypatch.setattr(calibrate, "_engine_of", lambda args: "triton")
    monkeypatch.setattr(output_dispatch, "resolve_output_path", lambda out, *a, **kw: out + ".png")
    monkeypatch.setattr(run_cmd, "cmd_run", fake_cmd_run)

    args = types.SimpleNamespace(
        model="ai-forever/Real-ESRGAN-RealESRGAN_x2",
        output=None,
        mode="triton",
        time_arms=1,
    )
    rc = calibrate.cmd_calibrate(args)
    assert rc == 0
    assert seen_models == [
        "ai-forever/Real-ESRGAN-RealESRGAN_x2",
        "ai-forever/Real-ESRGAN-RealESRGAN_x2",
        "ai-forever/Real-ESRGAN-RealESRGAN_x2",
    ]
