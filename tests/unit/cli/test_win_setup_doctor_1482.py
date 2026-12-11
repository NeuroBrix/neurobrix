"""Unit tests for Windows setup VC++ probe silence and doctor PATH/Triton hints."""

from __future__ import annotations

import builtins
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from neurobrix.cli import _path_helper
from neurobrix.cli.commands import setup as setup_cmd
from neurobrix.triton import cli_support


def test_setup_verify_with_vc_runtime_hides_raw_winerror_126_traceback(monkeypatch, capsys, tmp_path):
    calls = {"n": 0}
    raw_tb = "Traceback (most recent call last):\nOSError: [WinError 126] Error loading c10.dll"

    def fake_verify(_plan):
        calls["n"] += 1
        if calls["n"] == 1:
            return False, raw_tb
        return True, "torch=2.14.0+cpu ver_ok=True cpu=True"

    monkeypatch.setattr(setup_cmd, "_verify_installed", fake_verify)
    monkeypatch.setattr(setup_cmd, "is_windows_vcredist_error", lambda d: "WinError 126" in d)
    monkeypatch.setattr(
        setup_cmd.branch_door,
        "module",
        lambda name, mode=None: SimpleNamespace(find_torch_lib_dir=lambda: tmp_path),
    )
    monkeypatch.setattr(setup_cmd, "install_applocal_vc_runtime", lambda *_a, **_k: [tmp_path / "msvcp140.dll"])

    plan = SimpleNamespace()
    probe = SimpleNamespace(os_arch="windows_x86_64")
    rc = setup_cmd._verify_with_vc_runtime(plan, {}, probe)
    out = capsys.readouterr().out
    assert rc is None
    assert "Traceback" not in out
    assert "WinError 126" not in out
    assert "Missing Microsoft C++ runtime DLLs detected" in out
    assert "Verification: torch=2.14.0+cpu ver_ok=True cpu=True" in out


def test_get_scripts_dir_finds_windows_exe_in_own_scripts(monkeypatch, tmp_path):
    venv_scripts = tmp_path / "venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    exe = venv_scripts / "neurobrix.exe"
    exe.write_bytes(b"")
    user_scripts = tmp_path / "AppData" / "Scripts"
    user_scripts.mkdir(parents=True)

    monkeypatch.setattr(_path_helper.sys, "platform", "win32")
    monkeypatch.setattr(_path_helper.sys, "executable", str(venv_scripts / "python.exe"))
    monkeypatch.setattr(_path_helper.sysconfig, "get_path", lambda _k, scheme=None: str(user_scripts if scheme else venv_scripts))
    assert Path(_path_helper.get_scripts_dir()) == venv_scripts


def test_triton_engine_status_windows_and_linux_hints(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("nbxtensor", "triton"):
            raise ImportError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(sys, "platform", "win32")
    ok, msg = cli_support.triton_engine_status("mac-hint", lambda: "", lambda: False)
    assert not ok
    assert "pip install neurobrix" not in msg
    assert "Windows" in msg

    monkeypatch.setattr(sys, "platform", "linux")
    ok2, msg2 = cli_support.triton_engine_status("mac-hint", lambda: "", lambda: False)
    assert not ok2
    assert "pip install neurobrix" not in msg2
    assert "nbxtensor" in msg2
