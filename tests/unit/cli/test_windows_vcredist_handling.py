"""Windows Visual C++ runtime (WinError 126 / c10.dll) app-local setup and doctor diagnosis."""

from __future__ import annotations

import builtins
import hashlib
import json
import struct
import sys
import types
from pathlib import Path

import pytest

from neurobrix.cli.commands import doctor, setup
from neurobrix.triton import cli_support
from neurobrix.pytorch import torch_version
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
    for arch_name in ("windows_x86_64", "windows_arm64"):
        entry = arches[arch_name]
        assert entry["url"].startswith("https://download.visualstudio.microsoft.com/")
        assert len(entry["sha256"]) == 64
        assert entry["sha256"].lower() in entry["url"].lower()
        members = entry["dll_members"]
        assert isinstance(members, dict) and len(members) == 10
        for required in ("msvcp140.dll", "msvcp140_1.dll", "concrt140.dll", "vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            assert required in members
    for dll, member in arches["windows_x86_64"]["dll_members"].items():
        assert member == f"{dll}_amd64"
    arm64_members = arches["windows_arm64"]["dll_members"]
    assert arm64_members["vcomp140.dll"] == "vcomp140.dll_system_arm64"
    for dll, member in arm64_members.items():
        if dll != "vcomp140.dll":
            assert member == f"{dll}_arm64"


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


def test_applocal_install_refuses_sha256_mismatch_and_copies_nothing(tmp_path, monkeypatch):
    from neurobrix.core.runtime import win_vc_runtime as wvr
    from neurobrix.core.runtime.win_vc_runtime import WinVCRuntimeError, install_applocal_vc_runtime

    torch_lib = tmp_path / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    mat = load_runtime_matrix()

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(b"corrupted-payload")

    monkeypatch.setattr(wvr, "_download_official_installer", _fake_download)
    with pytest.raises(WinVCRuntimeError, match="SHA-256"):
        install_applocal_vc_runtime(
            mat,
            os_arch="windows_x86_64",
            torch_lib_dir=torch_lib,
        )
    assert list(torch_lib.iterdir()) == []


def test_applocal_install_refuses_bad_installer_signature_and_copies_nothing(tmp_path, monkeypatch):
    from neurobrix.core.runtime import win_vc_runtime as wvr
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
                    "dll_members": {"msvcp140.dll": "msvcp140.dll_amd64"},
                }
            },
        }
    }

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(payload)

    def _bad_sig(paths, *, expected_org):
        raise WinVCRuntimeError("Authenticode signature invalid: NotSigned")

    monkeypatch.setattr(wvr, "_download_official_installer", _fake_download)
    monkeypatch.setattr(wvr, "verify_authenticode_signatures", _bad_sig)
    with pytest.raises(WinVCRuntimeError, match="Authenticode"):
        install_applocal_vc_runtime(
            mat,
            os_arch="windows_x86_64",
            torch_lib_dir=torch_lib,
        )
    assert list(torch_lib.iterdir()) == []


def test_applocal_install_refuses_bad_dll_signature_and_copies_nothing(tmp_path, monkeypatch):
    from neurobrix.core.runtime import win_vc_runtime as wvr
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
                    "dll_members": {"msvcp140.dll": "msvcp140.dll_amd64", "vcomp140.dll": "vcomp140.dll_amd64"},
                }
            },
        }
    }
    sig_calls = []

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(payload)

    def _fake_extract(bundle_path: Path, work_dir: Path, *, cab_path_match: str, dll_members):
        staged = work_dir / "staged"
        staged.mkdir(parents=True, exist_ok=True)
        out = []
        for name in dll_members:
            p = staged / name
            p.write_bytes(b"dll-bytes")
            out.append(p)
        return out

    def _sig_fails_on_dlls(paths, *, expected_org):
        sig_calls.append([p.name for p in paths])
        if any(p.suffix.lower() == ".dll" for p in paths):
            raise WinVCRuntimeError("Authenticode signer is not Microsoft Corporation")

    monkeypatch.setattr(wvr, "_download_official_installer", _fake_download)
    monkeypatch.setattr(wvr, "verify_authenticode_signatures", _sig_fails_on_dlls)
    monkeypatch.setattr(wvr, "extract_vc_runtime_dlls", _fake_extract)
    with pytest.raises(WinVCRuntimeError, match="Microsoft Corporation"):
        install_applocal_vc_runtime(
            mat,
            os_arch="windows_x86_64",
            torch_lib_dir=torch_lib,
        )
    assert len(sig_calls) == 2
    assert list(torch_lib.iterdir()) == []


def test_applocal_install_happy_path_copies_verified_dlls_and_cleans_temp(tmp_path, monkeypatch):
    from neurobrix.core.runtime import win_vc_runtime as wvr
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
                    "dll_members": {"msvcp140.dll": "msvcp140.dll_amd64", "vcomp140.dll": "vcomp140.dll_amd64"},
                }
            },
        }
    }
    seen_work_dirs = []
    verified_batches = []

    def _fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(payload)

    def _fake_extract(bundle_path: Path, work_dir: Path, *, cab_path_match: str, dll_members):
        seen_work_dirs.append(work_dir)
        staged = work_dir / "staged"
        staged.mkdir(parents=True, exist_ok=True)
        out = []
        for name in dll_members:
            p = staged / name
            p.write_bytes(f"signed:{name}".encode())
            out.append(p)
        return out

    def _fake_verify_sig(paths, *, expected_org):
        assert expected_org == "Microsoft Corporation"
        verified_batches.append([p.name for p in paths])

    monkeypatch.setattr(wvr, "_download_official_installer", _fake_download)
    monkeypatch.setattr(wvr, "verify_authenticode_signatures", _fake_verify_sig)
    monkeypatch.setattr(wvr, "extract_vc_runtime_dlls", _fake_extract)
    copied = install_applocal_vc_runtime(
        mat,
        os_arch="windows_x86_64",
        torch_lib_dir=torch_lib,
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
    monkeypatch.setattr("neurobrix.core.runtime.package_installer.shutil.which", lambda *_: None)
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
    monkeypatch.setattr(torch_version, "find_torch_lib_dir", lambda: torch_lib)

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
    monkeypatch.setattr("neurobrix.core.runtime.package_installer.shutil.which", lambda *_: None)
    monkeypatch.setattr(setup, "detect_hardware_fast", lambda force=False: _win_probe())
    monkeypatch.setattr(setup, "load_runtime_matrix", load_runtime_matrix)
    monkeypatch.setattr(setup, "resolve_runtime_plan", lambda probe, matrix, requested_branch: _win_cpu_plan())
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(setup, "_verify_installed", lambda plan: (False, _C10_ERR))
    monkeypatch.setattr(torch_version, "find_torch_lib_dir", lambda: torch_lib)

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


def test_winerror_193_is_not_misclassified_as_missing_vcredist(monkeypatch):
    from neurobrix.core.runtime import setup_resolver as sr
    from neurobrix.core.runtime.setup_resolver import is_windows_vcredist_error
    monkeypatch.setattr(sr, "sys", types.SimpleNamespace(platform="win32"))     # the resolver's view: a Windows machine

    msg = "OSError: [WinError 193] %1 is not a valid Win32 application. Error loading c10.dll"
    assert is_windows_vcredist_error(msg, winerror=193) is False
    assert is_windows_vcredist_error(msg) is False
    assert is_windows_vcredist_error(_C10_ERR, winerror=126) is True
    assert is_windows_vcredist_error(_C10_ERR) is True


def _patch_doctor_missing_c10(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(doctor, "is_intel_mac", lambda: False)
    monkeypatch.setattr(cli_support, "is_apple_silicon", lambda: False)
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



def _make_fake_cab(payload_len: int = 64) -> bytes:
    total = 36 + payload_len
    header = b"MSCF\x00\x00\x00\x00" + struct.pack("<IIIIBB", total, 0, 36, 0, 3, 1)
    return header.ljust(total, b"\x00")


@pytest.mark.parametrize(
    ("os_arch", "inner_cab_name"),
    [
        ("windows_x86_64", "a12"),
        ("windows_arm64", "a1"),
    ],
)
def test_extract_vc_runtime_dlls_real_pinned_cabinet_layouts(monkeypatch, tmp_path, os_arch, inner_cab_name):
    from neurobrix.core.runtime import win_vc_runtime as wvr

    spec = wvr.vc_runtime_spec(load_runtime_matrix(), os_arch)
    bundle = tmp_path / f"VC_redist.{os_arch}.exe"
    bundle.write_bytes(b"MZ" + b"\x00" * 62 + _make_fake_cab(32) + b"PAD" + _make_fake_cab(48))

    manifest_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<BurnManifest xmlns="http://wixtoolset.org/schemas/v4/wxs/burn">'
        f'<Payload Id="cab" FilePath="packages\\{spec["cab_path_match"]}" SourcePath="{inner_cab_name}" />'
        '</BurnManifest>'
    )

    real_members = (
        {dll: f"{dll}_amd64" for dll in spec["dlls"]}
        if os_arch == "windows_x86_64"
        else {dll: ("vcomp140.dll_system_arm64" if dll == "vcomp140.dll" else f"{dll}_arm64") for dll in spec["dlls"]}
    )

    def _fake_run_expand(cab_path: Path, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if cab_path.name == "ux.cab":
            (out_dir / "0").write_text(manifest_xml, encoding="utf-8")
        elif cab_path.name == "attached.cab":
            (out_dir / inner_cab_name).write_bytes(_make_fake_cab(16))
        elif cab_path.name == inner_cab_name:
            for member in real_members.values():
                (out_dir / member).write_bytes(f"bytes:{member}".encode())
        else:
            raise AssertionError(f"Unexpected cabinet expanded: {cab_path}")

    monkeypatch.setattr(wvr, "_run_expand", _fake_run_expand)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    staged = wvr.extract_vc_runtime_dlls(
        bundle,
        work_dir,
        cab_path_match=spec["cab_path_match"],
        dll_members=spec["dll_members"],
    )

    assert len(staged) == 10
    assert [p.name for p in staged] == list(spec["dlls"])
    for p in staged:
        expected_member = real_members[p.name]
        assert p.read_bytes() == f"bytes:{expected_member}".encode()


def test_extract_vc_runtime_dlls_fails_when_pinned_cabinet_member_missing(monkeypatch, tmp_path):
    from neurobrix.core.runtime import win_vc_runtime as wvr

    spec = wvr.vc_runtime_spec(load_runtime_matrix(), "windows_arm64")
    bundle = tmp_path / "VC_redist.arm64.exe"
    bundle.write_bytes(b"MZ" + b"\x00" * 62 + _make_fake_cab(32) + _make_fake_cab(48))
    manifest_xml = (
        '<BurnManifest>'
        f'<Payload FilePath="{spec["cab_path_match"]}" SourcePath="a1" />'
        '</BurnManifest>'
    )

    def _fake_run_expand(cab_path: Path, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if cab_path.name == "ux.cab":
            (out_dir / "0").write_text(manifest_xml, encoding="utf-8")
        elif cab_path.name == "attached.cab":
            (out_dir / "a1").write_bytes(_make_fake_cab(16))
        elif cab_path.name == "a1":
            # Deliberately place wrong member name vcomp140.dll_arm64 instead of vcomp140.dll_system_arm64
            for dll in spec["dlls"]:
                (out_dir / f"{dll}_arm64").write_bytes(b"dll")

    monkeypatch.setattr(wvr, "_run_expand", _fake_run_expand)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    with pytest.raises(wvr.WinVCRuntimeError, match="vcomp140.dll_system_arm64"):
        wvr.extract_vc_runtime_dlls(
            bundle,
            work_dir,
            cab_path_match=spec["cab_path_match"],
            dll_members=spec["dll_members"],
        )


def test_system_tools_use_absolute_systemroot_paths(monkeypatch, tmp_path):
    from neurobrix.core.runtime import win_vc_runtime as wvr

    custom_root = str(tmp_path / "WinRoot")
    monkeypatch.setenv("SystemRoot", custom_root)
    monkeypatch.delenv("WINDIR", raising=False)

    seen_cmds = []

    def _fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if "powershell.exe" in cmd[0]:
            out = json.dumps({
                "Path": str(tmp_path / "sample.dll"),
                "Status": "Valid",
                "Subject": "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US",
            })
            return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(wvr.subprocess, "run", _fake_run)

    wvr.verify_authenticode_signatures([tmp_path / "sample.dll"])
    wvr._run_expand(tmp_path / "ux.cab", tmp_path / "ux")

    expected_ps = str(Path(custom_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
    expected_expand = str(Path(custom_root) / "System32" / "expand.exe")
    assert seen_cmds[0][0] == expected_ps
    assert seen_cmds[1][0] == expected_expand

    # Fallback to WINDIR when SystemRoot is unset, then C:\Windows when both are unset
    monkeypatch.delenv("SystemRoot", raising=False)
    monkeypatch.setenv("WINDIR", str(tmp_path / "WinDirFallback"))
    assert wvr._expand_exe() == str(Path(tmp_path / "WinDirFallback") / "System32" / "expand.exe")
    monkeypatch.delenv("WINDIR", raising=False)
    assert wvr._expand_exe() == str(Path(r"C:\Windows") / "System32" / "expand.exe")
    assert wvr._powershell_exe() == str(Path(r"C:\Windows") / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")


def test_doctor_vc_check_without_the_pytorch_branch_searches_system32_alone(monkeypatch, tmp_path):
    """An install without the PyTorch branch has no torch/lib to search: doctor's VC++ check reads System32 alone and
    names what is missing there, never failing on the absent branch (the door's BranchNotInstalled is caught)."""
    from neurobrix import branch_door
    from neurobrix.core.runtime import win_vc_runtime

    def _absent(brick, sub="", *, mode=None):
        raise branch_door.BranchNotInstalled(f"BRANCH NOT INSTALLED: no neurobrix/pytorch/{brick}")

    system32 = tmp_path / "System32"
    system32.mkdir()
    spec = win_vc_runtime.vc_runtime_spec(load_runtime_matrix(), "windows_x86_64")
    present, *absent = [str(d) for d in spec["dlls"]]
    (system32 / present).write_bytes(b"")
    monkeypatch.setattr(doctor._branch_door, "module", _absent)
    monkeypatch.setattr(win_vc_runtime, "_default_system_dirs", lambda: [system32])
    monkeypatch.setattr("platform.machine", lambda: "AMD64")
    assert doctor._missing_windows_vc_dlls() == absent


def test_doctor_reports_the_system32_check_when_the_torch_lib_search_fails(monkeypatch, tmp_path, capsys):
    """torch failed to load with WinError 126: doctor names the Microsoft C++ runtime DLLs missing from System32 even
    when the search for torch/lib itself raises OSError (a path it cannot read), instead of failing in the middle of
    the report of the load error."""
    from neurobrix.core.runtime import win_vc_runtime

    def _unreadable():
        raise OSError(13, "Access is denied", "C:/env/Lib/site-packages/torch/lib")

    system32 = tmp_path / "System32"
    system32.mkdir()
    spec = win_vc_runtime.vc_runtime_spec(load_runtime_matrix(), "windows_x86_64")
    present, *absent = [str(d) for d in spec["dlls"]]
    (system32 / present).write_bytes(b"")
    monkeypatch.setattr(doctor._branch_door, "module",
                        lambda brick, sub="", *, mode=None: types.SimpleNamespace(find_torch_lib_dir=_unreadable))
    monkeypatch.setattr(win_vc_runtime, "_default_system_dirs", lambda: [system32])
    monkeypatch.setattr("platform.machine", lambda: "AMD64")
    monkeypatch.setattr(sys, "platform", "win32")
    load_error = OSError("[WinError 126] The specified module could not be found. Error loading c10.dll")
    load_error.winerror = 126
    assert doctor._handle_torch_load_error(load_error, triton_ready=True, triton_says="ready") == []
    said = capsys.readouterr().out
    assert all(dll in said for dll in absent), said
    assert present not in said.split("missing:", 1)[-1], said
