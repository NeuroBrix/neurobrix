"""Regression test: cmd_calibrate must preserve args.model for cmd_run while using the resolved cache entry."""
from __future__ import annotations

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
