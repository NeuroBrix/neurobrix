"""Shared pure-Python layout, marker, and component lock helpers for NBXQ1 weight caches."""
from __future__ import annotations

from contextlib import contextmanager
import json
import logging
from pathlib import Path
from typing import Optional

from neurobrix.core.paths import engine_home

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

_log = logging.getLogger(__name__)


def quant_cache_dir(fingerprint: str) -> Path:
    """Return persistent NBXQ1 cache directory under `engine_home() / cache / quant / <fingerprint>`."""
    safe_fp = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(fingerprint or "default"))
    return engine_home() / "cache" / "quant" / safe_fp


def component_lock_path(nbx_path: str, component: str) -> Path:
    """Return the component-level lockfile path for extracted shard access."""
    return Path(nbx_path) / "components" / component / ".weights.lock"


def dropped_marker_path(nbx_path: str, component: str) -> Path:
    """Return the `.shards_dropped.json` marker path for `component`."""
    return Path(nbx_path) / "components" / component / ".shards_dropped.json"


def read_dropped_marker(nbx_path: str, component: str) -> Optional[dict]:
    """Read and parse `.shards_dropped.json` for `component`, or return None if absent."""
    marker = dropped_marker_path(nbx_path, component)
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def refuse_if_shards_dropped(
    nbx_path: str,
    component: str,
    *,
    requested_mode: str = "none",
    requested_dtype: Optional[str] = None,
) -> None:
    """Raise a named `ZERO FALLBACK` error if original shards for `component` were dropped."""
    info = read_dropped_marker(nbx_path, component)
    if info is None:
        return
    dropped_mode = str(info.get("mode") or "int8")
    dropped_dtype = str(info.get("torch_dtype") or "")
    mismatch_detail = f"mode={requested_mode!r} (dropped for {dropped_mode!r})"
    if requested_dtype and dropped_dtype and str(requested_dtype) != dropped_dtype:
        mismatch_detail = f"dtype={requested_dtype} (dropped for dtype={dropped_dtype}, mode={dropped_mode!r})"
    raise RuntimeError(
        f"ZERO FALLBACK: original weight shards for component {component!r} were dropped by "
        f"--drop-original-weights and cannot serve {mismatch_detail}; "
        f"re-import the model (neurobrix remove ... && neurobrix import ...) to restore them "
        f"or run with --quantize-weights {dropped_mode}"
    )


def _acquire_file_lock(fh, *, exclusive: bool, nonblocking: bool) -> None:
    """Acquire an OS file lock on `fh`, refusing by name if locking is unavailable."""
    if _fcntl is None:
        raise RuntimeError(
            "ZERO FALLBACK: --drop-original-weights requires POSIX fcntl.flock file locking for safe reader/dropper coordination"
        )
    flags = _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH
    if nonblocking:
        flags |= _fcntl.LOCK_NB
    _fcntl.flock(fh.fileno(), flags)


def _release_file_lock(fh) -> None:
    """Release an OS file lock on `fh`, logging any `OSError`."""
    if _fcntl is None:
        return
    try:
        _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
    except OSError as exc:
        _log.warning(f"[RuntimeQuant] failed to release component lock: {exc}")


@contextmanager
def shared_component_lock(nbx_path: str, component: str):
    """Hold a shared `flock` while reading extracted shards when `nbx_path` is a directory."""
    root = Path(nbx_path)
    if not root.is_dir() or _fcntl is None:
        yield
        return
    lock_path = component_lock_path(nbx_path, component)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        _acquire_file_lock(fh, exclusive=False, nonblocking=False)
        try:
            yield
        finally:
            _release_file_lock(fh)


@contextmanager
def exclusive_component_lock_nonblocking(nbx_path: str, component: str):
    """Acquire a non-blocking exclusive `flock` on `component`, raising `BlockingIOError` if busy."""
    lock_path = component_lock_path(nbx_path, component)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        _acquire_file_lock(fh, exclusive=True, nonblocking=True)
        try:
            yield
        finally:
            _release_file_lock(fh)
