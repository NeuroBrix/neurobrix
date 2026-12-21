"""Regression tests: cmd_calibrate and --time-arms must preserve args.model for cmd_run while using the resolved cache entry."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from neurobrix.cli import utils as cli_utils
from neurobrix.cli.commands import calibrate as cal_cmd
from neurobrix.core.config import loader as cfg_loader
from neurobrix.core.dtype import calibration as cal_mod
# Imported before any test patches `cfg_loader.get_precision_calibration_policy`: the contract binds that function by
# name at its import, and a first import under the patch kept the fake (no `headroom_bits`) for the rest of the
# session (tests/unit/dtype/test_precision_contract.py red after this file).
from neurobrix.core.runtime import precision_contract as _precision_contract  # noqa: E402,F401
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
        decode_steps = 0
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

    args = SimpleNamespace(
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


def test_time_arms_captures_logging_timing_populates_record_and_sets_accept_slow(tmp_path, monkeypatch, capsys):
    """_time_arms captures logging-emitted [Timing], populates timing/prefer, and sets accept_slow=True."""
    import logging

    from neurobrix.cli.commands import run as run_cmd

    class FakeRecord:
        def __init__(self):
            self.timing = {}
            self.prefer = {"sm70": "conservative"}
            self.saved = []

        def save(self, path):
            self.saved.append(Path(path))

    rec = FakeRecord()
    monkeypatch.setattr(cal_mod, "hardware_arch_key", lambda: "sm70")
    monkeypatch.setattr(cal_mod.CalibrationRecord, "load", staticmethod(lambda _p: rec))

    seen = []
    timings = iter([0.500, 0.400])  # conservative=0.5s, calibrated=0.4s -> identical + faster -> calibrated
    log_obj = logging.getLogger("neurobrix.test.time_arms")
    old_level = log_obj.level
    log_obj.setLevel(logging.INFO)

    def fake_cmd_run(run_args):
        seen.append(bool(getattr(run_args, "accept_slow", False)))
        t = next(timings)
        log_obj.info(f"[Timing] Total execution: {t:.3f}s")
        Path(run_args.output).write_bytes(b"identical-bytes")
        return 0

    monkeypatch.setattr(run_cmd, "cmd_run", fake_cmd_run)
    try:
        args = SimpleNamespace(model="org/sana-1600m", output=str(tmp_path / "out.png"), accept_slow=False)
        cal_cmd._time_arms(args, "sana-1600m", "image", [tmp_path / "rec.json"], reps=1)
    finally:
        log_obj.setLevel(old_level)

    assert seen == [True, True]
    assert rec.timing["sm70"] == {"conservative_s": 0.5, "calibrated_s": 0.4, "identical": True, "reps": 1}
    assert "sm70" not in rec.prefer  # calibrated was faster so prefer.pop(arch)
    assert rec.saved == [tmp_path / "rec.json"]

    # Now verify identical + calibrated >= conservative sets prefer[arch] = "conservative".
    timings2 = iter([0.300, 0.350])
    monkeypatch.setattr(
        run_cmd,
        "cmd_run",
        lambda ra: (
            log_obj.info(f"[Timing] Total execution: {next(timings2):.3f}s"),
            Path(ra.output).write_bytes(b"same"),
            0,
        )[-1],
    )
    log_obj.setLevel(logging.INFO)
    try:
        cal_cmd._time_arms(args, "sana-1600m", "image", [tmp_path / "rec.json"], reps=1)
    finally:
        log_obj.setLevel(old_level)
    assert rec.prefer["sm70"] == "conservative"


def test_time_arms_reports_last_error_line_on_failure(tmp_path, monkeypatch, capsys):
    """When an arm fails, _time_arms prints the last captured output/log line alongside rc."""
    import sys
    from neurobrix.cli.commands import run as run_cmd

    monkeypatch.setattr(cal_mod, "hardware_arch_key", lambda: "sm70")

    def failing_cmd_run(_ra):
        print("slow plan consent required", file=sys.stderr)
        return 75

    monkeypatch.setattr(run_cmd, "cmd_run", failing_cmd_run)
    args = SimpleNamespace(model="org/sana-1600m", output=str(tmp_path / "out.png"))
    cal_cmd._time_arms(args, "sana-1600m", "image", [tmp_path / "rec.json"], reps=1)
    out = capsys.readouterr().out
    assert "failed (75)" in out
    assert "slow plan consent required" in out
