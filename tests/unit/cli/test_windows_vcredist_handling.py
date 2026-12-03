"""Windows Visual C++ runtime (WinError 126 / c10.dll) app-local setup and doctor diagnosis."""

from __future__ import annotations

import builtins
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from neurobrix.cli.commands import doctor, setup
from neurobrix.core.runtime.setup_resolver import HardwareProbe, SetupPlan, load_runtime_matrix

_C10_ERR = (
    "OSError: [WinError 126] The specified module could not be found. "
    "Error loading torch/lib/c10.dll or one of its dependencies."
)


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
        pip_spec="torch==2.14.0+cpu",
        install_command=("pip", "install", "torch==2.14.0+cpu"),
        expected_arch=None,
    )


def _win_probe() -> HardwareProbe:
    return HardwareProbe(
        os_name="windows",
        machine="AMD64",
        python_version="3.12.10",
        devices=(),
    )


def test_runtime_matrix_pins_official_microsoft_vc_runtime():
    mat = load_runtime_matrix()
    vc = mat.get("windows_vc_runtime")
    assert isinstance(vc, dict)
    assert vc.get("signer_organization") == "Microsoft Corporation"
    arches = vc.get("architectures")
    assert isinstance(arches, dict)
    x64 = arches["windows_x86_64"]
    assert x64["url"].startswith("https://download.visualstudio.microsoft.com/")
    assert len(x64["sha256"]) == 64
    assert x64["sha256"].lower() in x64["url"].lower()
    for required in ("msvcp140.dll", "msvcp140_1.dll", "concrt140.dll", "vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        assert required in x64["dlls"]


def test_is_microsoft_subject_accepts_official_and_rejects_spoofed():
    from neurobrix.core.runtime.win_vc_runtime import is_microsoft_subject

    assert is_microsoft_subject(
        "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US"
    )
    assert is_microsoft_subject(
        "CN=Microsoft Windows Software Compatibility Publisher, O=Microsoft Corporation, L=Redmond, S=Washington, C=US"
    )
    assert not is_microsoft_subject("CN=Evil Corp, O=Evil Corp, L=Nowhere, C=US")
    assert not is_microsoft_subject("CN=Microsoft Impostor, O=Other Org, C=US")
    assert not is_microsoft_subject("")


def test_applocal_install_refuses_sha256_mismatch_and_copies_nothing(tmp_path):
    from neurobrix.core.runtime.win_vc_runtime import WinVCRuntimeError, install_applocal_vc_runtime

    torch_lib = tmp_path / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    mat = load_runtime_matrix()

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(b"corrupted-payload")

    with pytest.raises(WinVCRuntimeError, match="SHA-256"):
        install_applocal_vc_runtime(
            mat,
            os_arch="windows_x86_64",
            torch_lib_dir=torch_lib,
            download_fn=_fake_download,
        )
    assert list(torch_lib.iterdir()) == []


def test_applocal_install_refuses_bad_installer_signature_and_copies_nothing(tmp_path):
    from neurobrix.core.runtime.win_vc_runtime import WinVCRuntimeError, install_applocal_vc_runtime

    torch_lib = tmp_path / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    payload = b"fake-official-exe"
    sha = hashlib.sha256(payload).hexdigest()
    mat = {
        "windows_vc_runtime": {
            "signer_organization": "Microsoft Corporation",
            "architectures": {
                "windows_x86_64": {
                    "url": f"https://download.visualstudio.microsoft.com/download/pr/test/{sha.upper()}/VC_redist.x64.exe",
                    "sha256": sha,
                    "cab_path_match": "vcRuntimeMinimum_amd64/cab1.cab",
                    "dll_suffix": "_amd64",
                    "dlls": ["msvcp140.dll"],
                }
            },
        }
    }

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(payload)

    def _bad_sig(paths, *, expected_org):
        raise WinVCRuntimeError("Authenticode signature invalid: NotSigned")

    with pytest.raises(WinVCRuntimeError, match="Authenticode"):
        install_applocal_vc_runtime(
            mat,
            os_arch="windows_x86_64",
            torch_lib_dir=torch_lib,
            download_fn=_fake_download,
            verify_sig_fn=_bad_sig,
        )
    assert list(torch_lib.iterdir()) == []


def test_applocal_install_refuses_bad_dll_signature_and_copies_nothing(tmp_path):
    from neurobrix.core.runtime.win_vc_runtime import WinVCRuntimeError, install_applocal_vc_runtime

    torch_lib = tmp_path / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    payload = b"fake-official-exe"
    sha = hashlib.sha256(payload).hexdigest()
    mat = {
        "windows_vc_runtime": {
            "signer_organization": "Microsoft Corporation",
            "architectures": {
                "windows_x86_64": {
                    "url": f"https://download.visualstudio.microsoft.com/download/pr/test/{sha.upper()}/VC_redist.x64.exe",
                    "sha256": sha,
                    "cab_path_match": "vcRuntimeMinimum_amd64/cab1.cab",
                    "dll_suffix": "_amd64",
                    "dlls": ["msvcp140.dll", "vcomp140.dll"],
                }
            },
        }
    }
    sig_calls = []

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(payload)

    def _fake_extract(bundle_path: Path, work_dir: Path, *, cab_path_match: str, dll_suffix: str, dlls):
        staged = work_dir / "staged"
        staged.mkdir(parents=True, exist_ok=True)
        out = []
        for name in dlls:
            p = staged / name
            p.write_bytes(b"dll-bytes")
            out.append(p)
        return out

    def _sig_fails_on_dlls(paths, *, expected_org):
        sig_calls.append([p.name for p in paths])
        if any(p.suffix.lower() == ".dll" for p in paths):
            raise WinVCRuntimeError("Authenticode signer is not Microsoft Corporation")

    with pytest.raises(WinVCRuntimeError, match="Microsoft Corporation"):
        install_applocal_vc_runtime(
            mat,
            os_arch="windows_x86_64",
            torch_lib_dir=torch_lib,
            download_fn=_fake_download,
            verify_sig_fn=_sig_fails_on_dlls,
            extract_fn=_fake_extract,
        )
    assert len(sig_calls) == 2
    assert list(torch_lib.iterdir()) == []


def test_applocal_install_happy_path_copies_verified_dlls_and_cleans_temp(tmp_path):
    from neurobrix.core.runtime.win_vc_runtime import install_applocal_vc_runtime

    torch_lib = tmp_path / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    payload = b"fake-official-exe"
    sha = hashlib.sha256(payload).hexdigest()
    mat = {
        "windows_vc_runtime": {
            "signer_organization": "Microsoft Corporation",
            "architectures": {
                "windows_x86_64": {
                    "url": f"https://download.visualstudio.microsoft.com/download/pr/test/{sha.upper()}/VC_redist.x64.exe",
                    "sha256": sha,
                    "cab_path_match": "vcRuntimeMinimum_amd64/cab1.cab",
                    "dll_suffix": "_amd64",
                    "dlls": ["msvcp140.dll", "vcomp140.dll"],
                }
            },
        }
    }
    seen_work_dirs = []
    verified_batches = []

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(payload)

    def _fake_extract(bundle_path: Path, work_dir: Path, *, cab_path_match: str, dll_suffix: str, dlls):
        seen_work_dirs.append(work_dir)
        staged = work_dir / "staged"
        staged.mkdir(parents=True, exist_ok=True)
        out = []
        for name in dlls:
            p = staged / name
            p.write_bytes(f"signed:{name}".encode())
            out.append(p)
        return out

    def _fake_verify_sig(paths, *, expected_org):
        assert expected_org == "Microsoft Corporation"
        verified_batches.append([p.name for p in paths])

    copied = install_applocal_vc_runtime(
        mat,
        os_arch="windows_x86_64",
        torch_lib_dir=torch_lib,
        download_fn=_fake_download,
        verify_sig_fn=_fake_verify_sig,
        extract_fn=_fake_extract,
    )
    assert [p.name for p in copied] == ["msvcp140.dll", "vcomp140.dll"]
    assert (torch_lib / "msvcp140.dll").read_bytes() == b"signed:msvcp140.dll"
    assert (torch_lib / "vcomp140.dll").read_bytes() == b"signed:vcomp140.dll"
    assert len(verified_batches) == 2
    assert verified_batches[0] == ["VC_redist.exe"]
    assert verified_batches[1] == ["msvcp140.dll", "vcomp140.dll"]
    assert seen_work_dirs and not seen_work_dirs[0].exists()


def test_setup_installs_applocal_vc_runtime_on_winerror_126_and_succeeds(monkeypatch, capsys, tmp_path):
    torch_lib = tmp_path / "torch" / "lib"
    torch_lib.mkdir(parents=True)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(setup, "detect_hardware_fast", lambda force=False: _win_probe())
    monkeypatch.setattr(setup, "load_runtime_matrix", load_runtime_matrix)
    monkeypatch.setattr(setup, "resolve_runtime_plan", lambda probe, matrix, requested_branch: _win_cpu_plan())
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    verify_calls = iter([
        (False, _C10_ERR),
        (True, "torch=2.14.0+cpu ver_ok=True cpu=True"),
    ])
    monkeypatch.setattr(setup, "_verify_installed", lambda plan: next(verify_calls))
    monkeypatch.setattr(setup, "find_torch_lib_dir", lambda: torch_lib)

    installed = []

    def _fake_install(matrix, *, os_arch, torch_lib_dir):
        installed.append((os_arch, torch_lib_dir))
        return [torch_lib_dir / "msvcp140.dll"]

    monkeypatch.setattr(setup, "install_applocal_vc_runtime", _fake_install)

    args = types.SimpleNamespace(
        force_detect=False,
        branch=None,
        json=False,
        plan_only=False,
        yes=True,
    )
    rc = setup.cmd_setup(args)
    captured = capsys.readouterr()

    assert rc == 0
    assert installed == [("windows_x86_64", torch_lib)]
    assert "Setup complete and verified." in captured.out


def test_setup_returns_nonzero_when_applocal_vc_runtime_install_fails(monkeypatch, capsys, tmp_path):
    from neurobrix.core.runtime.win_vc_runtime import WinVCRuntimeError

    torch_lib = tmp_path / "torch" / "lib"
    torch_lib.mkdir(parents=True)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(setup, "detect_hardware_fast", lambda force=False: _win_probe())
    monkeypatch.setattr(setup, "load_runtime_matrix", load_runtime_matrix)
    monkeypatch.setattr(setup, "resolve_runtime_plan", lambda probe, matrix, requested_branch: _win_cpu_plan())
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(setup, "_verify_installed", lambda plan: (False, _C10_ERR))
    monkeypatch.setattr(setup, "find_torch_lib_dir", lambda: torch_lib)

    def _fail_install(matrix, *, os_arch, torch_lib_dir):
        raise WinVCRuntimeError("SHA-256 mismatch")

    monkeypatch.setattr(setup, "install_applocal_vc_runtime", _fail_install)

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
    assert "SHA-256 mismatch" in captured.err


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
        doctor,
        "_missing_windows_vc_dlls",
        lambda: ["msvcp140.dll", "vcomp140.dll"],
    )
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


def test_doctor_human_names_missing_vc_dlls_and_points_to_setup(monkeypatch, capsys):
    _patch_doctor_missing_c10(monkeypatch)
    args = types.SimpleNamespace(json=False)

    rc = doctor.cmd_doctor(args)
    captured = capsys.readouterr()

    assert rc != 0
    assert "the Microsoft C++ runtime DLLs torch needs are missing: msvcp140.dll, vcomp140.dll" in captured.out
    assert "neurobrix setup -y installs them for this environment" in captured.out
    assert "vc_redist.x64.exe" not in captured.out


def test_doctor_json_names_missing_vc_dlls_and_points_to_setup(monkeypatch, capsys):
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
    assert "msvcp140.dll, vcomp140.dll" in joined
    assert "neurobrix setup -y installs them for this environment" in joined
    assert "vc_redist.x64.exe" not in joined
