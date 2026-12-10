"""Device-free tests for `neurobrix doctor` in torch-free environments."""
from __future__ import annotations

import sys

from neurobrix.cli.commands import doctor


def test_check_compute_environment_catches_import_error_from_branch_door(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "_intel_mac_refusal", lambda: None)
    monkeypatch.setattr(doctor, "_triton_engine", lambda: (True, "ready"))
    monkeypatch.setattr(doctor, "_report_gpu_drivers", lambda: None)
    monkeypatch.setattr(doctor, "_torch_present", lambda: True)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert doctor.check_compute_environment() == []
    out = capsys.readouterr().out
    assert "installed, but failed to load" in out
