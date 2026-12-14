"""Where model data lives, read from configuration. Nothing downloads a copy.

A snapshot is downloaded ONCE, into the configured snapshots root, and every
consumer reads it THERE - the build toolchain builds from it, vendor tools and
oracles load from it, the engine's own third-party fallbacks resolve against it.

The rule exists because a bare hub id handed to `from_pretrained` silently
fetches a second copy into `~/.cache/huggingface/hub`. On 2026-09-17 that cache
held 4.0 G across 25 entries - every single one of which already had its
snapshot on the NAS - on a local disk that had reached 0 MB the same day.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

import yaml
import logging
from neurobrix import branch_door as _branch_door
_log = logging.getLogger(__name__)

SYSTEM_YML = Path(__file__).resolve().parent.parent / "config" / "system.yml"

_root: Optional[Path] = None


#: the reads in flight a weight load may grow to, as the plan in force priced host memory for them (`declare_load_ceiling`,
#: Prism's host estimate); None: no plan priced them in this process
_LOAD_CEILING: Optional[int] = None
#: (pid, thread, reader): the process's weight reader (`weight_reader`) and the thread that made it; a forked child
#: builds its own
_READER: Optional[tuple] = None


def declare_load_ceiling(n: int) -> None:
    """The reads in flight Prism's host estimate priced for the plan in force (`PrismSolver`, step 7.9): the ceiling the
    weight reader may grow to (`weight_reader`)."""
    global _LOAD_CEILING
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"ZERO FALLBACK: a load ceiling is a count of reads >= 1, not {n!r}")
    _LOAD_CEILING = n


def adopt_load_ceiling(plan) -> None:
    """The plan an executor runs is the plan in force: its priced reads (`plan.load_ceiling`, Prism step 7.9) become
    the ceiling the weight reader may grow to. A plan that priced none (0: built before step 7.9) leaves no ceiling,
    so the reader is bounded by the processors (`load_ceiling`), not by another plan's figure."""
    global _LOAD_CEILING
    n = getattr(plan, "load_ceiling", 0)
    if n:
        declare_load_ceiling(n)
    else:
        _LOAD_CEILING = None


def processors() -> int:
    """The processors this process may run on (its affinity where the system states one, else the machine's count): the
    most reads and conversions that can work at once. Refused by name when the system states neither."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    n = os.cpu_count()
    if not n:
        raise RuntimeError("ZERO FALLBACK: the system states no processor count: no bound for parallel reads")
    return n


def load_ceiling() -> int:
    """The most reads a weight load keeps in flight: what the plan in force priced host memory for
    (`declare_load_ceiling`); with no plan in this process (a probe child, a tool), the processors it may run on - the
    bound of what can work at once, and nothing is priced against it there."""
    return _LOAD_CEILING if _LOAD_CEILING is not None else processors()


def weight_reader(source=None):
    """The process's weight reader (`nbxtensor.io.Reader`): parallel reads that start at one and grow by their own
    measure up to `load_ceiling()`, or at the width the machine kept from an earlier load (`kept_launch_facts.kept_read_width`,
    written by `kept_launch_facts.note_read_width` after a load). No up-front trial (the launch-time cure, 2026-11-19). A new ceiling
    (another plan) starts a new reader, and the one it replaces is closed when this thread made
    it (another thread's load may still read through it). `source` (a weight file the load reads):
    the kept width is the one kept for its storage, the library and the kernel (`kept_launch_facts.read_key`); a
    reader made without one starts at one."""
    global _READER
    ceiling = load_ceiling()
    if _READER is None or _READER[0] != os.getpid() or _READER[2].ceiling != ceiling:
        Reader = _branch_door.module("io_reader", mode="triton").reader_class()
        _ad, _kept = _branch_door.names("prism", "", "autodetect", "kept_launch_facts")
        if _READER is not None and _READER[:2] == (os.getpid(), threading.get_ident()):
            # the reader a new ceiling replaces ends its threads when this thread made it: a load of another thread
            # (a daemon holding two models) may still read through it, and its pool is not shut under it; a forked
            # child owns none
            _READER[2].close()
        # the width this machine kept from an earlier load (row 167: measured once, never paid twice), else one
        _READER = (os.getpid(), threading.get_ident(),
                   Reader(ceiling, start=_kept.kept_read_width(_ad.ACTIVE_HARDWARE_ID, source)))
    return _READER[2]


def weight_reader_measured() -> Optional[dict]:
    """What this process's weight reader measured (`Reader.measured()`), for the engine to keep; None before any read."""
    if _READER is None or _READER[0] != os.getpid() or not _READER[2].bytes:
        return None
    return _READER[2].measured()


def weight_reader_said() -> Optional[str]:
    """What this process's weight loads measured, worded for the launch line; None when nothing was read here."""
    if _READER is None or _READER[0] != os.getpid() or not _READER[2].bytes:
        return None
    return _READER[2].said()


def pinned_uploads_in_flight() -> int:
    """How many non-blocking uploads one loader worker keeps outstanding (`io.pinned_uploads_in_flight`
    in config/system.yml), the slots of its pinned staging ring - read by both loaders (the compiled one, the Triton one
    through nbxtensor's `load_into_arenas`) AND by Prism's host
    estimate, which prices the pinned bytes of a load as workers x this x one slot (`direct_read_bound`)."""
    cfg = yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}
    n = (cfg.get("io") or {}).get("pinned_uploads_in_flight")
    if not isinstance(n, int) or n < 1:
        raise RuntimeError(
            f"ZERO FALLBACK: no pinned upload depth is configured: looked at {SYSTEM_YML} under "
            f"`io.pinned_uploads_in_flight` (got {n!r}).")
    return n


def direct_read_chunk_bytes() -> int:
    """The most bytes a loader asks the weight reader for at once: a run of adjacent tensors, one slot of its pinned
    staging ring (`io.direct_read_chunk_bytes` in config/system.yml), read by the compiled loader and by the Triton
    loader (nbxtensor's `load_into_arenas`)."""
    cfg = yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}
    n = (cfg.get("io") or {}).get("direct_read_chunk_bytes")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise RuntimeError(
            f"ZERO FALLBACK: no direct read size is configured: looked at {SYSTEM_YML} under "
            f"`io.direct_read_chunk_bytes` (got {n!r}; an integer >= 1).")
    return n


#: a direct load's bound is a multiple of this, which every dtype's width divides: a cut at a multiple of the bound (or
#: of the bound over a widening's ratio) from a tensor's start holds whole elements
DIRECT_READ_ALIGN = 4096


def direct_read_bound(largest: int, chunk: Optional[int] = None) -> int:
    """The bound of one direct load (pytorch/core/io/direct_safetensors.py), ONE rule for the loader that reads at it
    and Prism's host estimate that prices it: `chunk` (default `io.direct_read_chunk_bytes`), never above `largest`
    (the largest tensor the load reads), rounded up to a multiple of `DIRECT_READ_ALIGN`; a `chunk` given that is not
    an integer >= 1 is refused, as the configured one is."""
    if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1):
        raise ValueError(f"ZERO FALLBACK: a direct read size of {chunk!r} bytes (an integer >= 1)")
    n = max(1, min(direct_read_chunk_bytes() if chunk is None else chunk, largest))
    return -(-n // DIRECT_READ_ALIGN) * DIRECT_READ_ALIGN


def expert_host_compute_max_tokens() -> int:
    """The most tokens an expert store's call may carry for a routed expert that is not on the card to be computed on
    the host instead of uploaded (`experts.host_compute_max_tokens` in config/system.yml; 0 = never)."""
    cfg = yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}
    n = (cfg.get("experts") or {}).get("host_compute_max_tokens")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise RuntimeError(
            f"ZERO FALLBACK: no host-compute threshold for off-card experts is configured: looked at {SYSTEM_YML} "
            f"under `experts.host_compute_max_tokens` (got {n!r}; an integer >= 0).")
    return n


_mmap_threshold_set = False


def _libc():
    import ctypes
    import ctypes.util
    return ctypes.CDLL(ctypes.util.find_library("c"))


def apply_host_mmap_threshold() -> None:
    """Pin glibc's mmap threshold to `io.host_mmap_threshold_bytes` (config/system.yml), once per process.

    A weight loader's large temporaries must go back to the OS when freed; with glibc's dynamic threshold
    they stay in the heap (measured figures beside the value). Not glibc (macOS, musl, Windows): there is
    no such threshold and nothing is done."""
    global _mmap_threshold_set
    if _mmap_threshold_set:
        return
    _mmap_threshold_set = True
    import platform
    if platform.libc_ver()[0] != "glibc":
        return
    cfg = yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}
    n = (cfg.get("io") or {}).get("host_mmap_threshold_bytes")
    if not isinstance(n, int) or n < 1:
        raise RuntimeError(
            f"ZERO FALLBACK: no host mmap threshold is configured: {SYSTEM_YML} under "
            f"`io.host_mmap_threshold_bytes` (got {n!r}).")
    M_MMAP_THRESHOLD = -3  # glibc <malloc.h>
    if _libc().mallopt(M_MMAP_THRESHOLD, n) != 1:
        raise RuntimeError(f"mallopt(M_MMAP_THRESHOLD, {n}) refused by glibc")


_huge_pages_set = False


def apply_host_huge_pages() -> None:
    """Tell numpy whether its large arrays may ask for transparent huge pages (`io.host_huge_pages`,
    config/system.yml), once per process: a weight loader's read and cast buffers are numpy arrays, and a
    huge-page request on a fragmented host compacts memory synchronously (measured figures beside the
    value). numpy's own switch (`_set_madvise_hugepage`, the in-process form of NUMPY_MADVISE_HUGEPAGE);
    where numpy never madvises (not Linux) the switch changes nothing."""
    global _huge_pages_set
    if _huge_pages_set:
        return
    _huge_pages_set = True
    cfg = yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}
    v = (cfg.get("io") or {}).get("host_huge_pages")
    if not isinstance(v, bool):
        raise RuntimeError(
            f"ZERO FALLBACK: no host huge-page policy is configured: {SYSTEM_YML} under "
            f"`io.host_huge_pages` (got {v!r}).")
    from numpy._core import multiarray as _ma
    _ma._set_madvise_hugepage(v)


class SnapshotNotPresent(Exception):
    """A snapshot is not in the configured root, and nothing fetches it here."""


def snapshots_root() -> Path:
    """The configured snapshots root. `NEUROBRIX_HF_SNAPSHOTS` overrides it."""
    global _root
    env = os.environ.get("NEUROBRIX_HF_SNAPSHOTS")
    if env:
        return Path(env)
    if _root is None:
        cfg = yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}
        declared = (cfg.get("paths") or {}).get("snapshots")
        if not declared:
            raise SnapshotNotPresent(
                f"no snapshots root is configured: looked at "
                f"$NEUROBRIX_HF_SNAPSHOTS and {SYSTEM_YML} under "
                f"`paths.snapshots`. There is deliberately no default - a "
                f"default here downloads model data onto whichever disk the "
                f"process happens to run on.")
        _root = Path(declared).expanduser()      # `~/...`: the shipped value names no machine's home
    return _root


def snapshot_path(*names: str) -> Path:
    """The first of `names` present under the root, or a refusal naming them all.

    Several names because a directory on disk is not always spelled like the hub
    id it came from.
    """
    root = snapshots_root()
    for n in names:
        candidate = root / n
        if candidate.is_dir():
            return candidate
    raise SnapshotNotPresent(
        f"none of {list(names)} is in {root}. Download it THERE once; this "
        f"engine reads snapshots in place and does not fetch a second copy "
        f"into the Hugging Face hub cache, which must stay empty.")
