"""An x86_64 Mac (Darwin + x86_64/i386/amd64) is not set up by `neurobrix setup` and `neurobrix doctor` (code path since
0.7.9), and what the user reads is one neutral sentence that names no platform (owner decision 03/12 01:5x): no
"Intel Mac", no "Apple Silicon" in the output, and no stack dump."""
from __future__ import annotations

import json
import platform
import types

import pytest

from neurobrix.cli.commands import doctor, setup as setup_cmd
from neurobrix.core.runtime.setup_resolver import (
    INTEL_MAC_REFUSAL_REASON,
    DetectedDevice,
    HardwareProbe,
    resolve_runtime_plan,
)

NEUTRAL = "This application does not run on this machine."
NAMED = ("Intel Mac", "Apple Silicon", "Apple silicon", "M1")


def _names_no_platform(text: str) -> None:
    assert not [w for w in NAMED if w in text], text


def test_the_reason_is_the_neutral_sentence():
    assert INTEL_MAC_REFUSAL_REASON == NEUTRAL


@pytest.mark.parametrize("machine", ["x86_64", "i386", "amd64"])
@pytest.mark.parametrize("branch", [None, "auto", "triton", "pytorch"])
def test_setup_resolver_refuses_an_x86_mac_neutrally(machine: str, branch):
    probe = HardwareProbe(
        os_name="macos",
        machine=machine,
        python_version="3.12",
        devices=(DetectedDevice(vendor="cpu", name="CPU", arch="cpu"),),
    )
    plan = resolve_runtime_plan(probe, requested_branch=branch)
    assert plan.action == "refused"
    assert plan.refusal_reason == NEUTRAL
    assert plan.remedy is None
    _names_no_platform(json.dumps(plan.to_dict()))


def _on_an_x86_mac(monkeypatch, tmp_path=None):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    if tmp_path is not None:
        monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path))


def test_cmd_setup_refuses_cleanly_and_neutrally(monkeypatch, capsys, tmp_path):
    _on_an_x86_mac(monkeypatch, tmp_path)
    args = types.SimpleNamespace(force_detect=True, branch=None, json=False, plan_only=True, yes=False)
    rc = setup_cmd.cmd_setup(args)
    combined = "".join(capsys.readouterr())
    assert rc != 0
    assert "Traceback" not in combined
    assert NEUTRAL in combined
    _names_no_platform(combined)


def test_cmd_setup_json_refuses_cleanly_and_neutrally(monkeypatch, capsys, tmp_path):
    _on_an_x86_mac(monkeypatch, tmp_path)
    args = types.SimpleNamespace(force_detect=True, branch=None, json=True, plan_only=True, yes=False)
    rc = setup_cmd.cmd_setup(args)
    captured = capsys.readouterr()
    assert rc != 0
    assert "Traceback" not in captured.err
    payload = json.loads(captured.out)
    assert payload["action"] == "refused"
    assert payload["refusal_reason"] == NEUTRAL
    _names_no_platform(captured.out + captured.err)


def test_cmd_doctor_refuses_cleanly_and_neutrally(monkeypatch, capsys):
    _on_an_x86_mac(monkeypatch)
    rc = doctor.cmd_doctor(types.SimpleNamespace(json=False))
    combined = "".join(capsys.readouterr())
    assert rc != 0
    assert "Traceback" not in combined
    assert NEUTRAL in combined
    _names_no_platform(combined)


def test_cmd_doctor_json_refuses_cleanly_and_neutrally(monkeypatch, capsys):
    _on_an_x86_mac(monkeypatch)
    rc = doctor.cmd_doctor(types.SimpleNamespace(json=True))
    captured = capsys.readouterr()
    assert rc != 0
    assert "Traceback" not in captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert NEUTRAL in payload["problems"]
    _names_no_platform(captured.out + captured.err)
