"""Intel Mac (Darwin + x86_64/i386/amd64) must be refused BY NAME in `neurobrix setup` and `neurobrix doctor`."""
from __future__ import annotations

import json
import platform
import types

import pytest

from neurobrix.cli.commands import doctor, setup as setup_cmd
from neurobrix.core.runtime.setup_resolver import (
    DetectedDevice,
    HardwareProbe,
    resolve_runtime_plan,
)


@pytest.mark.parametrize("machine", ["x86_64", "i386", "amd64"])
@pytest.mark.parametrize("branch", [None, "auto", "triton", "pytorch"])
def test_setup_resolver_refuses_intel_mac_by_name(machine: str, branch):
    probe = HardwareProbe(
        os_name="macos",
        machine=machine,
        python_version="3.12",
        devices=(DetectedDevice(vendor="cpu", name="CPU", arch="cpu"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch=branch)
    assert plan.action == "refused"
    assert plan.refusal_reason is not None
    assert "Apple Silicon" in plan.refusal_reason
    assert "Intel Mac" in plan.refusal_reason


def test_cmd_setup_refuses_intel_mac_cleanly_without_stack_dump(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))

    args = types.SimpleNamespace(force_detect=True, branch=None, json=False, plan_only=True, yes=False)
    rc = setup_cmd.cmd_setup(args)
    captured = capsys.readouterr()
    combined = captured.out + captured.err

    assert rc != 0
    assert "Traceback" not in combined
    assert "Apple Silicon" in combined
    assert "Intel Mac" in combined


def test_cmd_setup_json_refuses_intel_mac_cleanly(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))

    args = types.SimpleNamespace(force_detect=True, branch=None, json=True, plan_only=True, yes=False)
    rc = setup_cmd.cmd_setup(args)
    captured = capsys.readouterr()

    assert rc != 0
    assert "Traceback" not in captured.err
    payload = json.loads(captured.out)
    assert payload["action"] == "refused"
    assert "Apple Silicon" in payload["refusal_reason"]
    assert "Intel Mac" in payload["refusal_reason"]


def test_cmd_doctor_refuses_intel_mac_cleanly_without_stack_dump(monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    args = types.SimpleNamespace(json=False)
    rc = doctor.cmd_doctor(args)
    captured = capsys.readouterr()
    combined = captured.out + captured.err

    assert rc != 0
    assert "Traceback" not in combined
    assert "Apple Silicon" in combined
    assert "Intel Mac" in combined


def test_cmd_doctor_json_refuses_intel_mac_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    args = types.SimpleNamespace(json=True)
    rc = doctor.cmd_doctor(args)
    captured = capsys.readouterr()

    assert rc != 0
    assert "Traceback" not in captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert any("Apple Silicon" in p and "Intel Mac" in p for p in payload["problems"])
