"""Windows Visual C++ Redistributable (WinError 126 / c10.dll) handling in setup and doctor."""

from __future__ import annotations

import builtins
import json
import sys
import types

import pytest

from neurobrix.cli.commands import doctor, setup
from neurobrix.core.runtime.setup_resolver import HardwareProbe, SetupPlan

_VCREDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
_C10_ERR = "OSError: [WinError 126] The specified module could not be found. Error loading torch/lib/c10.dll or one of its dependencies."


def _win_cpu_plan() -> SetupPlan:
    return SetupPlan(
        default_branch="pytorch",
        target_branch="pytorch",
        action="install_pytorch",
        hardware_summary="windows_x86_64 (CPU)",
        summary_line="Installing PyTorch 2.14.0 (CPU)",
        torch_version="2.14.0",
        build_tag="cpu",
        backend="cpu",
        index_url="https://download.pytorch.org/whl/cpu",
        pip_spec="torch==2.14.0",
        install_command=("pip", "install", "torch==2.14.0"),
        expected_arch=None,
    )


def _win_probe() -> HardwareProbe:
    return HardwareProbe(
        os_name="windows",
        machine="AMD64",
        python_version="3.10.12",
        devices=(),
    )


def test_setup_returns_nonzero_and_names_vcredist_on_winerror_126(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(setup, "detect_hardware_fast", lambda force=False: _win_probe())
    monkeypatch.setattr(setup, "load_runtime_matrix", lambda: {})
    monkeypatch.setattr(setup, "resolve_runtime_plan", lambda probe, matrix, requested_branch: _win_cpu_plan())
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(setup, "_verify_installed", lambda plan: (False, _C10_ERR))

    args = types.SimpleNamespace(
        force_detect=False,
        branch=None,
        json=False,
        plan_only=False,
        yes=True,
    )
    rc = setup.cmd_setup(args)
    captured = capsys.readouterr()

    assert rc != 0
    assert "Microsoft Visual C++ Redistributable (x64)" in captured.err
    assert _VCREDIST_URL in captured.err


def test_cli_main_propagates_nonzero_exit_code_from_setup(monkeypatch, tmp_path):
    import neurobrix.cli as cli_mod

    called = []

    def _stub_cmd_setup(args):
        called.append(args)
        return 7

    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["neurobrix", "setup", "--yes"])
    monkeypatch.setattr(setup, "cmd_setup", _stub_cmd_setup)

    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main()
    assert len(called) == 1
    assert exc_info.value.code == 7


def test_winerror_193_is_not_misclassified_as_missing_vcredist():
    from neurobrix.core.runtime.setup_resolver import is_windows_vcredist_error

    msg = "OSError: [WinError 193] %1 is not a valid Win32 application. Error loading c10.dll"
    assert is_windows_vcredist_error(msg, winerror=193, platform_name="win32") is False
    assert is_windows_vcredist_error(msg, platform_name="win32") is False
    assert is_windows_vcredist_error(_C10_ERR, winerror=126, platform_name="win32") is True
    assert is_windows_vcredist_error(_C10_ERR, platform_name="win32") is True


def _patch_doctor_missing_c10(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(doctor, "is_intel_mac", lambda: False)
    monkeypatch.setattr(doctor, "_apple_silicon", lambda: False)
    monkeypatch.setattr(doctor, "_report_gpu_drivers", lambda: None)
    monkeypatch.setattr(doctor, "_triton_engine", lambda: (False, "not installed (No module named triton)"))
    monkeypatch.setattr(doctor, "_torch_present", lambda: True)
    monkeypatch.setattr(
        doctor._branch_door,
        "names",
        lambda *a, **kw: (types.SimpleNamespace(doctor_lines=lambda: []),),
    )
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    real_import = builtins.__import__

    def _failing_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            err = OSError(126, "The specified module could not be found. Error loading c10.dll")
            err.winerror = 126
            raise err
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _failing_import)

    import neurobrix.cli._path_helper as path_helper
    monkeypatch.setattr(path_helper, "print_path_diagnostics", lambda: None)


def test_doctor_human_handles_winerror_126_c10_dll_cleanly(monkeypatch, capsys):
    _patch_doctor_missing_c10(monkeypatch)
    args = types.SimpleNamespace(json=False)

    rc = doctor.cmd_doctor(args)
    captured = capsys.readouterr()

    assert rc != 0
    assert "Microsoft Visual C++ Redistributable (x64)" in captured.out
    assert _VCREDIST_URL in captured.out


def test_doctor_json_handles_winerror_126_c10_dll_cleanly(monkeypatch, capsys):
    _patch_doctor_missing_c10(monkeypatch)
    args = types.SimpleNamespace(json=True)

    rc = doctor.cmd_doctor(args)
    captured = capsys.readouterr()

    assert rc != 0
    payload = json.loads(captured.out.strip())
    assert payload["ok"] is False
    assert payload["problems"]
    joined = " ".join(payload["problems"])
    assert "c10.dll" in joined
    assert "Microsoft Visual C++ Redistributable (x64)" in joined
    assert _VCREDIST_URL in joined
