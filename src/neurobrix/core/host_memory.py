"""Live host memory readings across Linux, macOS, and Windows.

Reads OS-reported available RAM without caching so planners and measurement
gates observe real host memory pressure. Zero torch, zero nbxtensor.
"""
from __future__ import annotations

import ctypes
import functools
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

_MB = 1024 * 1024
_RESIDENT_LIMIT = 3


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class MemoryState:
    """One reading of the machine, at one instant."""

    total_mb: Optional[int] = None
    available_mb: Optional[int] = None
    swap_used_mb: Optional[int] = None
    swap_total_mb: Optional[int] = None
    largest_residents: Tuple[Tuple[str, int], ...] = field(default=())
    source: str = "not measured"

    @property
    def measured(self) -> bool:
        return self.available_mb is not None

    def describe(self) -> str:
        """Human-readable summary line for logs and error messages."""
        if not self.measured:
            return f"machine memory: NOT MEASURED ({self.source})"
        fields = [f"{self.available_mb} MB free"]
        if self.total_mb:
            fields.append(f"of {self.total_mb} MB")
        if self.swap_total_mb:
            fields.append(f"swap {self.swap_used_mb}/{self.swap_total_mb} MB")
        if self.largest_residents:
            top = ", ".join(f"{name} {mb} MB" for name, mb in self.largest_residents)
            fields.append(f"largest resident: {top}")
        summary = ", ".join(fields)
        return f"machine memory: {summary}"


def _run_stdout(cmd: Sequence[str]) -> Optional[str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _largest_residents() -> Tuple[Tuple[str, int], ...]:
    """Return top resident processes by RSS (name, MB) without acting on them."""
    text = _run_stdout(["ps", "-Ao", "rss,comm", "-r"])
    if not text:
        return ()
    entries = []
    for raw in text.splitlines()[1:]:
        parts = raw.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        mb = int(parts[0]) // 1024
        if mb > 0:
            entries.append((os.path.basename(parts[1].strip()), mb))
            if len(entries) >= _RESIDENT_LIMIT:
                break
    return tuple(entries)


def _available_mb_from_vm_stat(vm_text: str) -> int:
    """Compute reclaimable available MB from macOS ``vm_stat`` output."""
    page_match = re.search(r"page size of (\d+) bytes", vm_text)
    page_bytes = int(page_match.group(1)) if page_match else 4096
    reclaimable_pages = 0
    for label in ("Pages free", "Pages purgeable", "File-backed pages"):
        match = re.search(rf"{label}:\s+(\d+)", vm_text)
        if match:
            reclaimable_pages += int(match.group(1))
    return (reclaimable_pages * page_bytes) // _MB


def _macos_state() -> MemoryState:
    """Read host memory on macOS via ``vm_stat`` and ``sysctl``."""
    vm_text = _run_stdout(["vm_stat"])
    if not vm_text:
        return MemoryState(source="vm_stat unavailable")
    available_mb = _available_mb_from_vm_stat(vm_text)
    memsize = _run_stdout(["sysctl", "-n", "hw.memsize"])
    total_mb = int(memsize.strip()) // _MB if memsize and memsize.strip().isdigit() else None
    swap_used = swap_total = None
    swap_text = _run_stdout(["sysctl", "-n", "vm.swapusage"])
    if swap_text:
        tot = re.search(r"total\s*=\s*([\d.]+)M", swap_text)
        use = re.search(r"used\s*=\s*([\d.]+)M", swap_text)
        swap_total = int(float(tot.group(1))) if tot else None
        swap_used = int(float(use.group(1))) if use else None
    return MemoryState(
        total_mb=total_mb,
        available_mb=available_mb,
        swap_used_mb=swap_used,
        swap_total_mb=swap_total,
        largest_residents=_largest_residents(),
        source="vm_stat + sysctl",
    )


def _linux_state() -> MemoryState:
    """Read host memory on Linux from ``/proc/meminfo``."""
    mem_kb: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                tokens = rest.strip().split()
                if tokens and tokens[0].isdigit():
                    mem_kb[key] = int(tokens[0])
    except OSError:
        return MemoryState(source="/proc/meminfo unreadable")

    total = mem_kb.get("MemTotal")
    avail = mem_kb.get("MemAvailable")
    swap_total = mem_kb.get("SwapTotal")
    swap_free = mem_kb.get("SwapFree")
    return MemoryState(
        total_mb=total // 1024 if total else None,
        available_mb=avail // 1024 if avail is not None else None,
        swap_total_mb=swap_total // 1024 if swap_total else None,
        swap_used_mb=(
            (swap_total - swap_free) // 1024
            if swap_total is not None and swap_free is not None
            else None
        ),
        largest_residents=_largest_residents(),
        source="/proc/meminfo",
    )


def _windows_state() -> MemoryState:
    """Read host memory on Windows via ``GlobalMemoryStatusEx``."""
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel32 is None:
        return MemoryState(source="GlobalMemoryStatusEx unavailable")
    stat = _MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(stat)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return MemoryState(source="GlobalMemoryStatusEx failed")
    page_total = max(0, int(stat.ullTotalPageFile) - int(stat.ullTotalPhys))
    page_avail = max(0, int(stat.ullAvailPageFile) - int(stat.ullAvailPhys))
    return MemoryState(
        total_mb=int(stat.ullTotalPhys) // _MB,
        available_mb=int(stat.ullAvailPhys) // _MB,
        swap_used_mb=max(0, page_total - page_avail) // _MB,
        swap_total_mb=page_total // _MB,
        source="GlobalMemoryStatusEx",
    )


def memory_state() -> MemoryState:
    """Read current host memory availability without caching."""
    if sys.platform == "darwin":
        return _macos_state()
    if sys.platform.startswith("linux"):
        return _linux_state()
    if sys.platform == "win32":
        return _windows_state()
    return MemoryState(source=f"no reader for platform {sys.platform!r}")


class _PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t), ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t), ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t), ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32), ("ProcessCount", ctypes.c_uint32), ("ThreadCount", ctypes.c_uint32),
    ]


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class CommitUnreadable(RuntimeError):
    """A Windows commit reading that failed: which call, and the OS error number."""


@functools.lru_cache(maxsize=1)
def _private_kernel32():
    """kernel32 as THIS module's own handle (`use_last_error`: the failure's number is readable), its prototypes set
    once here: the process-wide kernel32 object, which other code calls too, is never touched."""
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)       # absent off Windows: AttributeError
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetPerformanceInfo.argtypes = [wintypes.LPVOID, wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD]
    return kernel32


def _windows_commit() -> Dict[str, int]:
    """{commit_mb, commit_limit_mb, process_private_mb} read from the OS on Windows (`GetPerformanceInfo`: the
    machine's commit charge and its limit, RAM plus page files; `GetProcessMemoryInfo`: the bytes THIS process has
    committed, `PrivateUsage`). Raises CommitUnreadable naming the call and the OS error when a reading fails."""
    try:
        kernel32 = _private_kernel32()
    except (AttributeError, OSError) as exc:
        raise CommitUnreadable(f"kernel32 unavailable: {exc}") from exc
    perf = _PerformanceInformation()
    perf.cb = ctypes.sizeof(perf)
    proc = _ProcessMemoryCountersEx()
    proc.cb = ctypes.sizeof(proc)
    if not kernel32.K32GetPerformanceInfo(ctypes.byref(perf), perf.cb):
        raise CommitUnreadable(f"K32GetPerformanceInfo failed, error {ctypes.get_last_error()}")
    if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(proc), proc.cb):
        raise CommitUnreadable(f"K32GetProcessMemoryInfo failed, error {ctypes.get_last_error()}")
    page = int(perf.PageSize)
    return {"commit_mb": int(perf.CommitTotal) * page // _MB, "commit_limit_mb": int(perf.CommitLimit) * page // _MB,
            "process_private_mb": int(proc.PrivateUsage) // _MB}


def commit_line(read=None, platform: Optional[str] = None) -> str:
    """The Windows commit figures as one log phrase, '' on any other platform. Windows refuses an allocation (os error
    1455) when the machine's commit charge reaches its limit, whatever RAM is free: said beside the device figures of
    every streamed segment, the commit charge and this process's private bytes show what a held tier really commits
    against what the plan priced. A reading that FAILS on Windows is said, with the call and the OS error: the one
    run this line exists for must never look like a run off Windows. `read`/`platform`: the readers' seams."""
    if (platform or sys.platform) != "win32":
        return ""
    try:
        figures = (read or _windows_commit)()
    except CommitUnreadable as exc:
        return f"host commit unreadable ({exc})"
    return (f"host commit {figures['commit_mb']} of {figures['commit_limit_mb']} MB, "
            f"this process private {figures['process_private_mb']} MB")
