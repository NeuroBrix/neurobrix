"""Device-free tests for `neurobrix doctor` in torch-free environments."""
from __future__ import annotations

from neurobrix.cli.commands import doctor


def test_check_compute_environment_catches_import_error_from_branch_door(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "_intel_mac_refusal", lambda: None)
    monkeypatch.setattr(doctor, "_triton_engine", lambda: (True, "ready"))
    monkeypatch.setattr(doctor, "_report_gpu_drivers", lambda: None)
    monkeypatch.setattr(doctor, "_torch_present", lambda: True)

    def _raise_missing(name: str, *_args, **_kwargs):
        if name == "torch":
            raise ModuleNotFoundError("No module named 'torch'")
        raise AssertionError(f"unexpected library call: {name}")

    monkeypatch.setattr(doctor._branch_door, "library", _raise_missing)
    assert doctor.check_compute_environment() == []
    out = capsys.readouterr().out
    assert "installed, but failed to load" in out
