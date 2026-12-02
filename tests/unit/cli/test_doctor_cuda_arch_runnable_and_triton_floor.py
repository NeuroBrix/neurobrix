"""Doctor must test CUDA arch runnability (same major / minor >= listed or PTX) and enforce Triton >= 3.5.0 by name."""
from __future__ import annotations

import types
import sys


def test_doctor_accepts_sm89_on_cu126_wheel_via_runnability(monkeypatch):
    from neurobrix.cli.commands import doctor

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.14.0+cu126"
    fake_torch.version = types.SimpleNamespace(cuda="12.6", hip=None)
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_arch_list=lambda: ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
        get_device_capability=lambda idx: (8, 9),
        get_device_name=lambda idx: "NVIDIA GeForce RTX 4070",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(doctor, "_triton_engine", lambda: (False, "not installed"))
    monkeypatch.setattr(doctor, "_nvidia_smi_gpus", lambda: [("NVIDIA GeForce RTX 4070", "8.9")])
    monkeypatch.setattr(doctor, "_driver_version", lambda: "610.88")

    problems = doctor.check_compute_environment()
    assert not problems, f"Expected sm_89 to be runnable on cu126 (sm_86 binary compat), got: {problems}"


def test_doctor_refuses_old_triton_below_3_5_0_by_name(monkeypatch):
    from neurobrix.cli.commands import doctor

    fake_triton = types.ModuleType("triton")
    fake_triton.__version__ = "3.2.0"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)

    ready, msg = doctor._triton_engine()
    assert not ready
    assert "3.5.0" in msg


def test_doctor_refuses_unparsable_triton_version_by_name(monkeypatch):
    from neurobrix.cli.commands import doctor

    fake_triton = types.ModuleType("triton")
    fake_triton.__version__ = "not-a-version"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)

    ready, msg = doctor._triton_engine()
    assert not ready
    assert "no version" in msg.lower()


def test_doctor_prints_binary_and_ptx_compat_notes_for_sm89_on_cu126(monkeypatch, capsys):
    from neurobrix.cli.commands import doctor

    for arch_list, expected_note in (
        (["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"], "runs via sm_86 binary"),
        (["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86+PTX", "sm_90"], "runs via sm_86+PTX"),
        (["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "compute_86"], "runs via sm_86+PTX"),
    ):
        fake_torch = types.ModuleType("torch")
        fake_torch.__version__ = "2.14.0+cu126"
        fake_torch.version = types.SimpleNamespace(cuda="12.6", hip=None)
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_arch_list=lambda al=arch_list: al,
            device_count=lambda: 1,
            get_device_capability=lambda i: (8, 9),
            get_device_name=lambda i: "NVIDIA GeForce RTX 4070",
        )
        fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(doctor, "_triton_engine", lambda: (False, "not installed"))
        monkeypatch.setattr(doctor, "_nvidia_smi_gpus", lambda: [("NVIDIA GeForce RTX 4070", "8.9")])
        monkeypatch.setattr(doctor, "_driver_version", lambda: "576.28")

        problems = doctor.check_compute_environment()
        out = capsys.readouterr().out
        assert not problems
        assert "sm_89" in out
        assert expected_note in out


def test_doctor_names_install_fix_for_truly_unsupported_arch(monkeypatch, capsys):
    from neurobrix.cli.commands import doctor

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.14.0+cu130"
    fake_torch.version = types.SimpleNamespace(cuda="13.0", hip=None)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_arch_list=lambda: ["sm_80", "sm_86", "sm_90"],
        device_count=lambda: 1,
        get_device_capability=lambda i: (7, 0),
        get_device_name=lambda i: "Tesla V100",
    )
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(doctor, "_triton_engine", lambda: (False, "not installed"))
    monkeypatch.setattr(doctor, "_nvidia_smi_gpus", lambda: [("Tesla V100", "7.0")])
    monkeypatch.setattr(doctor, "_driver_version", lambda: "576.28")

    problems = doctor.check_compute_environment()
    out = capsys.readouterr().out
    assert problems, "Expected unsupported sm_70 on cu130 to report a problem"
    assert "NOT SUPPORTED by this PyTorch build" in out
    assert "Fix:" in problems[0]
