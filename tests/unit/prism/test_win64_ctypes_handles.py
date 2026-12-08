"""64-bit Windows ctypes handle safety for process memory and liveness queries.

On 64-bit Windows, ctypes defaults function restype to c_int (32-bit signed),
which truncates 64-bit HANDLE values (such as GetCurrentProcess() pseudo-handle
0xFFFFFFFFFFFFFFFF or OpenProcess() handles above 4 GiB) and causes
GetProcessMemoryInfo / CloseHandle to fail with WinError 6 (ERROR_INVALID_HANDLE).
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import importlib
import socket
import sys
import types

import pytest

_PSEUDO_HANDLE_64 = 0xFFFFFFFFFFFFFFFF
_OPEN_HANDLE_64 = 0x0000000100004321


class _FakeWinFunc:
    """Simulates a Win64 ctypes function that enforces explicit argtypes/restype."""

    def __init__(self, impl):
        self.argtypes = None
        self.restype = ctypes.c_int  # ctypes default: 32-bit signed int
        self._impl = impl
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self._impl(self, *args)


def _install_fake_windll(monkeypatch, *, working_set_bytes: int = 123_456_789):
    last_error = {"code": 0}

    def _get_current_process(fn):
        # Without restype = wintypes.HANDLE, ctypes truncates to 32-bit c_int (-1).
        if fn.restype is wintypes.HANDLE:
            return _PSEUDO_HANDLE_64
        return -1

    def _get_process_memory_info(fn, process, counters_ptr, size):
        if fn.argtypes is None or fn.argtypes[0] is not wintypes.HANDLE:
            last_error["code"] = 6  # ERROR_INVALID_HANDLE
            return 0
        if process != _PSEUDO_HANDLE_64:
            last_error["code"] = 6  # ERROR_INVALID_HANDLE
            return 0
        # Populate WorkingSetSize through ctypes.byref(c)
        counters_obj = counters_ptr._obj
        counters_obj.WorkingSetSize = working_set_bytes
        return 1

    def _get_last_error(fn):
        return last_error["code"]

    def _open_process(fn, access, inherit, pid):
        if fn.restype is wintypes.HANDLE:
            return _OPEN_HANDLE_64
        return _OPEN_HANDLE_64 & 0xFFFFFFFF

    def _close_handle(fn, handle):
        if fn.argtypes != [wintypes.HANDLE] or handle != _OPEN_HANDLE_64:
            last_error["code"] = 6
            return 0
        return 1

    def _get_exit_code_process(fn, handle, status_ptr):
        if fn.argtypes != [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)] or handle != _OPEN_HANDLE_64:
            last_error["code"] = 6
            return 0
        status_ptr._obj.value = 259  # STILL_ACTIVE
        return 1

    kernel32 = types.SimpleNamespace(
        GetCurrentProcess=_FakeWinFunc(_get_current_process),
        GetLastError=_FakeWinFunc(_get_last_error),
        OpenProcess=_FakeWinFunc(_open_process),
        CloseHandle=_FakeWinFunc(_close_handle),
        GetExitCodeProcess=_FakeWinFunc(_get_exit_code_process),
    )
    psapi = types.SimpleNamespace(
        GetProcessMemoryInfo=_FakeWinFunc(_get_process_memory_info),
    )
    fake_windll = types.SimpleNamespace(kernel32=kernel32, psapi=psapi)
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    return kernel32, psapi


@pytest.mark.parametrize(
    "module_name",
    [
        "neurobrix.pytorch.prism.host_footprint",
        "neurobrix.triton.prism.host_footprint",
    ],
)
def test_process_footprint_now_sets_win64_handle_types_and_succeeds(monkeypatch, module_name):
    mod = importlib.import_module(module_name)
    monkeypatch.setattr(sys, "platform", "win32")
    kernel32, psapi = _install_fake_windll(monkeypatch, working_set_bytes=268_435_456)

    got = mod.process_footprint_now()

    assert got == 268_435_456
    assert kernel32.GetCurrentProcess.argtypes == []
    assert kernel32.GetCurrentProcess.restype is wintypes.HANDLE
    assert kernel32.GetLastError.argtypes == []
    assert kernel32.GetLastError.restype is wintypes.DWORD
    assert psapi.GetProcessMemoryInfo.argtypes is not None
    assert len(psapi.GetProcessMemoryInfo.argtypes) == 3
    assert psapi.GetProcessMemoryInfo.argtypes[0] is wintypes.HANDLE
    assert psapi.GetProcessMemoryInfo.argtypes[2] is wintypes.DWORD
    assert psapi.GetProcessMemoryInfo.restype is wintypes.BOOL
    assert psapi.GetProcessMemoryInfo.calls[0][0] == _PSEUDO_HANDLE_64


def test_serving_client_is_running_sets_win64_open_and_close_handle_types(monkeypatch, tmp_path):
    from neurobrix.serving import client

    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text("4242")
    monkeypatch.setattr(client, "PID_PATH", pid_file)
    monkeypatch.setattr(client, "IS_WINDOWS", True)
    kernel32, _ = _install_fake_windll(monkeypatch)

    assert client.DaemonClient.is_running() is True
    assert kernel32.OpenProcess.argtypes == [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    assert kernel32.OpenProcess.restype is wintypes.HANDLE
    assert kernel32.CloseHandle.argtypes == [wintypes.HANDLE]
    assert kernel32.CloseHandle.restype is wintypes.BOOL
    assert kernel32.CloseHandle.calls == [(_OPEN_HANDLE_64,)]


def test_atomic_install_is_our_dead_lock_sets_win64_open_and_close_handle_types(monkeypatch):
    from neurobrix.nbx import atomic_install

    kernel32, _ = _install_fake_windll(monkeypatch)
    owner = {"host": socket.gethostname(), "pid": 4242}
    orig_os_name = atomic_install.os.name
    try:
        atomic_install.os.name = "nt"
        stale = atomic_install._is_our_dead_lock(owner)
    finally:
        atomic_install.os.name = orig_os_name
    assert stale is False
    assert kernel32.OpenProcess.argtypes == [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    assert kernel32.OpenProcess.restype is wintypes.HANDLE
    assert kernel32.CloseHandle.argtypes == [wintypes.HANDLE]
    assert kernel32.CloseHandle.restype is wintypes.BOOL
    assert kernel32.GetLastError.argtypes == []
    assert kernel32.GetLastError.restype is wintypes.DWORD
    assert kernel32.CloseHandle.calls == [(_OPEN_HANDLE_64,)]


@pytest.mark.parametrize(
    "module_path",
    [
        "neurobrix.pytorch.prism.autodetect",
        "neurobrix.triton.prism.autodetect",
    ],
)
def test_autodetect_canonicalizes_windows_and_arm_cpu_arch(monkeypatch, module_path):
    import importlib
    import platform
    import subprocess

    mod = importlib.import_module(module_path)
    def _fake_run(cmd, *a, **kw):
        if any("TotalVisibleMemorySize" in str(arg) for arg in cmd):
            return types.SimpleNamespace(returncode=0, stdout="16777216\n", stderr="")
        return types.SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    import ctypes     # the architecture is the subject: the processor's features are asked of a stand-in kernel32
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(
        kernel32=types.SimpleNamespace(IsProcessorFeaturePresent=lambda pf: False)), raising=False)

    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    assert mod._detect_cpu("Windows")["architecture"] == "x86_64"
    assert mod._detect_cpu("UnknownOS")["architecture"] == "x86_64"

    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    assert mod._detect_cpu("Windows")["architecture"] == "arm64"

    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert mod._detect_cpu("UnknownOS")["architecture"] == "arm64"

    monkeypatch.setattr(platform, "machine", lambda: "RISCV64")
    assert mod._detect_cpu("UnknownOS")["architecture"] == "riscv64"


@pytest.mark.parametrize(
    "module_path",
    [
        "neurobrix.pytorch.prism.host_footprint",
        "neurobrix.triton.prism.host_footprint",
    ],
)
def test_host_footprint_reuses_module_level_win_counters_type(monkeypatch, module_path):
    import importlib

    mod = importlib.import_module(module_path)
    monkeypatch.setattr(sys, "platform", "win32")
    _, psapi = _install_fake_windll(monkeypatch)

    mod.process_footprint_now()
    first_ptr = psapi.GetProcessMemoryInfo.argtypes[1]
    mod.process_footprint_now()
    second_ptr = psapi.GetProcessMemoryInfo.argtypes[1]

    assert first_ptr is second_ptr
    assert first_ptr is mod._WinProcessMemoryCountersPtr


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_cached_windows_amd64_cpu_profile_canonicalizes_on_load(branch):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.cpu_config")
    cfg = mod.CPUConfig.from_yaml_dict({
        "model": "Intel Xeon",
        "cores": 8,
        "threads": 8,
        "ram_mb": 16384,
        "architecture": "AMD64",
    })
    assert cfg.architecture == "x86_64"
    cfg_arm = mod.CPUConfig.from_yaml_dict({
        "model": "ARM CPU",
        "cores": 8,
        "threads": 8,
        "ram_mb": 16384,
        "architecture": "aarch64",
    })
    assert cfg_arm.architecture == "arm64"
