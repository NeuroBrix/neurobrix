"""App-local Microsoft Visual C++ runtime deployment for Windows (no UAC, no system install).

Downloads the pinned official Microsoft redistributable from `runtime_matrix.yml`, verifies its
SHA-256 digest and Authenticode signature, extracts the embedded runtime DLLs without executing
the installer or requiring elevation, verifies the Microsoft Authenticode signature of every
extracted DLL, and copies them app-locally into the engine environment's `torch\\lib` directory.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sysconfig
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class WinVCRuntimeError(RuntimeError):
    """Raised when downloading, verifying, or extracting the Microsoft VC++ runtime fails."""


def vc_runtime_spec(matrix: Mapping[str, Any], os_arch: str) -> Dict[str, Any]:
    """Return the pinned Windows VC++ runtime specification for `os_arch` from `runtime_matrix.yml`."""
    section = matrix.get("windows_vc_runtime")
    if not isinstance(section, Mapping):
        raise WinVCRuntimeError("runtime_matrix.yml is missing the windows_vc_runtime section.")
    arches = section.get("architectures")
    if not isinstance(arches, Mapping) or os_arch not in arches:
        raise WinVCRuntimeError(f"No pinned Microsoft VC++ runtime entry for architecture {os_arch!r}.")
    entry = dict(arches[os_arch])
    entry["signer_organization"] = str(section.get("signer_organization") or "Microsoft Corporation")
    for field in ("url", "sha256", "cab_path_match", "dll_members"):
        if not entry.get(field):
            raise WinVCRuntimeError(f"windows_vc_runtime.{os_arch} is missing required field {field!r}.")
    raw_members = entry["dll_members"]
    if not isinstance(raw_members, Mapping) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v for k, v in raw_members.items()
    ):
        raise WinVCRuntimeError(f"windows_vc_runtime.{os_arch}.dll_members must map DLL names to cabinet members.")
    entry["dll_members"] = {str(k): str(v) for k, v in raw_members.items()}
    entry["dlls"] = list(entry["dll_members"].keys())
    return entry


def find_torch_lib_dir() -> Optional[Path]:
    """Locate the engine environment's `torch/lib` directory without importing `torch`."""
    importlib.invalidate_caches()
    spec = importlib.util.find_spec("torch")
    if spec is not None:
        if spec.submodule_search_locations:
            candidate = Path(list(spec.submodule_search_locations)[0]) / "lib"
            if candidate.is_dir():
                return candidate
        if spec.origin:
            candidate = Path(spec.origin).resolve().parent / "lib"
            if candidate.is_dir():
                return candidate
    for key in ("platlib", "purelib"):
        base = sysconfig.get_paths().get(key)
        if base:
            candidate = Path(base) / "torch" / "lib"
            if candidate.is_dir():
                return candidate
    return None


def _windows_system_root() -> Path:
    return Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")


def _powershell_exe() -> str:
    return str(_windows_system_root() / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")


def _expand_exe() -> str:
    return str(_windows_system_root() / "System32" / "expand.exe")


def _default_system_dirs() -> List[Path]:
    return [_windows_system_root() / "System32"]


def missing_vc_runtime_dlls(
    matrix: Mapping[str, Any],
    *,
    os_arch: str = "windows_x86_64",
    torch_lib_dir: Optional[Path] = None,
    system_dirs: Optional[Sequence[Path]] = None,
) -> List[str]:
    """Return the pinned VC++ runtime DLL names absent from both `torch/lib` and Windows System32."""
    spec = vc_runtime_spec(matrix, os_arch)
    search_dirs: List[Path] = []
    lib_dir = torch_lib_dir if torch_lib_dir is not None else find_torch_lib_dir()
    if lib_dir is not None:
        search_dirs.append(lib_dir)
    search_dirs.extend(system_dirs if system_dirs is not None else _default_system_dirs())

    missing: List[str] = []
    for dll in spec["dlls"]:
        if not any((d / dll).is_file() for d in search_dirs):
            missing.append(str(dll))
    return missing


def verify_sha256(path: Path, expected_sha256: str) -> None:
    """Verify `path` matches `expected_sha256` (lowercase hex), raising WinVCRuntimeError on mismatch."""
    expected = expected_sha256.strip().lower()
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    if actual != expected:
        raise WinVCRuntimeError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}."
        )


def _parse_x509_rdns(subject: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in (subject or "").split(","):
        if "=" in part:
            k, _, v = part.partition("=")
            out[k.strip().upper()] = v.strip()
    return out


def is_microsoft_subject(subject: str, expected_org: str = "Microsoft Corporation") -> bool:
    """Return True when an Authenticode signer Subject belongs to Microsoft Corporation."""
    rdns = _parse_x509_rdns(subject)
    cn = rdns.get("CN", "")
    org = rdns.get("O", "")
    return org == expected_org and cn.startswith("Microsoft")


def verify_authenticode_signatures(
    paths: Sequence[Path],
    *,
    expected_org: str = "Microsoft Corporation",
) -> None:
    """Verify every file in `paths` has a Valid Authenticode signature from `expected_org`."""
    if not paths:
        raise WinVCRuntimeError("No files provided for Authenticode signature verification.")
    ps_paths = ",".join("'" + str(p).replace("'", "''") + "'" for p in paths)
    ps_script = (
        "$ErrorActionPreference='Stop'; "
        f"$paths = @({ps_paths}); "
        "$res = foreach ($p in $paths) { "
        "  $s = Get-AuthenticodeSignature -FilePath $p; "
        "  $subj = if ($s.SignerCertificate) { [string]$s.SignerCertificate.Subject } else { '' }; "
        "  [PSCustomObject]@{ Path=$p; Status=[string]$s.Status; Subject=$subj } "
        "}; "
        "$res | ConvertTo-Json -Compress"
    )
    proc = subprocess.run(
        [_powershell_exe(), "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise WinVCRuntimeError(
            f"Authenticode verification failed to run: {(proc.stderr or proc.stdout).strip()}"
        )
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise WinVCRuntimeError(f"Could not parse Authenticode output: {exc}") from exc
    items = [raw] if isinstance(raw, dict) else list(raw)
    if len(items) != len(paths):
        raise WinVCRuntimeError("Authenticode verification returned an unexpected number of results.")
    for item in items:
        name = Path(str(item.get("Path", ""))).name
        status = str(item.get("Status", ""))
        subject = str(item.get("Subject", ""))
        if status != "Valid":
            raise WinVCRuntimeError(f"Authenticode signature invalid for {name}: status={status!r}.")
        if not is_microsoft_subject(subject, expected_org=expected_org):
            raise WinVCRuntimeError(
                f"Authenticode signer for {name} is not {expected_org}: subject={subject!r}."
            )


def _find_embedded_cabs(data: bytes) -> List[Tuple[int, int]]:
    """Locate embedded Microsoft Cabinet (MSCF) containers inside a WiX Burn executable."""
    cabs: List[Tuple[int, int]] = []
    pos = 0
    total = len(data)
    while True:
        idx = data.find(b"MSCF\x00\x00\x00\x00", pos)
        if idx < 0:
            break
        if idx + 36 <= total:
            cb_cab, res2, _coff, res3, vmin, vmaj = struct.unpack_from("<IIIIBB", data, idx + 8)
            if res2 == 0 and res3 == 0 and vmin == 3 and vmaj == 1 and 36 <= cb_cab <= total - idx:
                cabs.append((idx, cb_cab))
        pos = idx + 4
    return cabs


def _run_expand(cab_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [_expand_exe(), str(cab_path), "-F:*", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise WinVCRuntimeError(
            f"expand.exe failed on {cab_path.name} (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )


def _payload_source_name(manifest_xml: str, cab_path_match: str) -> str:
    want = cab_path_match.replace("\\", "/").lower()
    root = ET.fromstring(manifest_xml)
    for elem in root.iter():
        if elem.tag.endswith("Payload"):
            fp = (elem.attrib.get("FilePath") or "").replace("\\", "/").lower()
            src = elem.attrib.get("SourcePath") or ""
            if src and (fp == want or fp.endswith("/" + want)):
                return src
    raise WinVCRuntimeError(f"Could not find payload {cab_path_match!r} in Microsoft bundle manifest.")


def extract_vc_runtime_dlls(
    bundle_path: Path,
    work_dir: Path,
    *,
    cab_path_match: str,
    dll_members: Mapping[str, str],
) -> List[Path]:
    """Extract required VC++ DLLs from the official Microsoft Burn executable without executing it."""
    data = bundle_path.read_bytes()
    cabs = _find_embedded_cabs(data)
    if len(cabs) < 2:
        raise WinVCRuntimeError(
            f"Expected at least 2 embedded CAB containers in {bundle_path.name}, found {len(cabs)}."
        )

    ux_cab = work_dir / "ux.cab"
    ux_dir = work_dir / "ux"
    ux_cab.write_bytes(data[cabs[0][0] : cabs[0][0] + cabs[0][1]])
    _run_expand(ux_cab, ux_dir)

    manifest_path = ux_dir / "0"
    if not manifest_path.is_file():
        raise WinVCRuntimeError("Burn manifest file missing from Microsoft redistributable UX container.")
    inner_name = _payload_source_name(manifest_path.read_text(encoding="utf-8", errors="replace"), cab_path_match)

    attached_cab = work_dir / "attached.cab"
    attached_dir = work_dir / "attached"
    attached_cab.write_bytes(data[cabs[1][0] : cabs[1][0] + cabs[1][1]])
    _run_expand(attached_cab, attached_dir)

    inner_cab = attached_dir / inner_name
    if not inner_cab.is_file():
        raise WinVCRuntimeError(f"Embedded runtime cabinet {inner_name!r} not found after extraction.")
    inner_dir = work_dir / "inner"
    _run_expand(inner_cab, inner_dir)

    staged_dir = work_dir / "staged"
    staged_dir.mkdir(parents=True, exist_ok=True)
    staged: List[Path] = []
    for dll, member in dll_members.items():
        src = inner_dir / member
        if not src.is_file():
            raise WinVCRuntimeError(
                f"Expected Microsoft runtime DLL {dll!r} (cabinet member {member!r}) was not found in cabinet."
            )
        dst = staged_dir / dll
        shutil.copy2(src, dst)
        staged.append(dst)
    return staged


def _download_official_installer(url: str, dest: Path) -> None:
    if not url.startswith("https://"):
        raise WinVCRuntimeError(f"Refusing non-HTTPS VC++ runtime URL: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "neurobrix-setup"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def install_applocal_vc_runtime(
    matrix: Mapping[str, Any],
    *,
    os_arch: str,
    torch_lib_dir: Path,
    download_fn: Optional[Callable[[str, Path], None]] = None,
    verify_sig_fn: Optional[Callable[..., None]] = None,
    extract_fn: Optional[Callable[..., List[Path]]] = None,
) -> List[Path]:
    """Download, verify, extract, re-verify, and copy official Microsoft VC++ DLLs into `torch/lib`."""
    if not torch_lib_dir.is_dir():
        raise WinVCRuntimeError(f"Target torch/lib directory does not exist: {torch_lib_dir}")

    spec = vc_runtime_spec(matrix, os_arch)
    dl = download_fn or _download_official_installer
    vsig = verify_sig_fn or verify_authenticode_signatures
    ext = extract_fn or extract_vc_runtime_dlls
    expected_org = spec["signer_organization"]

    with tempfile.TemporaryDirectory(prefix="nbx_vcredist_") as tmp:
        work_dir = Path(tmp)
        installer_path = work_dir / "VC_redist.exe"
        dl(spec["url"], installer_path)
        verify_sha256(installer_path, spec["sha256"])
        vsig([installer_path], expected_org=expected_org)

        staged_dlls = ext(
            installer_path,
            work_dir,
            cab_path_match=spec["cab_path_match"],
            dll_members=spec["dll_members"],
        )
        vsig(staged_dlls, expected_org=expected_org)

        copied: List[Path] = []
        for src in staged_dlls:
            dst = torch_lib_dir / src.name
            shutil.copy2(src, dst)
            copied.append(dst)
        return copied
