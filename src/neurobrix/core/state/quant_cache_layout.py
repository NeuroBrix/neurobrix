"""Shared pure-Python layout, marker, and component lock helpers for NBXQ1 weight caches."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Dict, Iterable, List, Optional, Union

from neurobrix.core.paths import engine_home

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

_log = logging.getLogger(__name__)

VALID_RUNTIME_QUANT_MODES = ("int8",)


def quant_cache_dir(fingerprint: str) -> Path:
    """Return persistent NBXQ1 cache directory under `engine_home() / cache / quant / <fingerprint>`."""
    safe_fp = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(fingerprint or "default"))
    return engine_home() / "cache" / "quant" / safe_fp


def cache_key_path(cache_dir: Union[str, os.PathLike], fingerprint: str, tensor_name: str, mode: str = "int8") -> Path:
    """Return deterministic `.nbxq1` cache path for `(fingerprint, tensor_name, mode)`."""
    norm_mode = str(mode).strip().lower()
    if norm_mode not in VALID_RUNTIME_QUANT_MODES:
        raise ValueError(f"ZERO FALLBACK: unsupported quant cache mode {mode!r}; expected one of {', '.join(VALID_RUNTIME_QUANT_MODES)}")
    digest = hashlib.sha256(f"{fingerprint}|{tensor_name}|{norm_mode}".encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / f"{digest}.nbxq1"


def component_lock_path(nbx_path: str, component: str) -> Path:
    """Return the component-level lockfile path for extracted shard access."""
    return Path(nbx_path) / "components" / component / ".weights.lock"


def dropped_marker_path(nbx_path: str, component: str) -> Path:
    """Return the `.shards_dropped.json` marker path for `component`."""
    return Path(nbx_path) / "components" / component / ".shards_dropped.json"


def _norm_dtype_name(dtype_val: Optional[str]) -> str:
    """Normalize `torch.float16` / `DType.float16` / `float16` to a canonical lowercase dtype token."""
    raw = str(dtype_val or "").strip().lower()
    return raw.split(".")[-1] if raw else ""


def read_dropped_marker(nbx_path: str, component: str) -> Optional[dict]:
    """Read `.shards_dropped.json` for `component`, raising `RuntimeError` if corrupt or missing `mode`."""
    marker = dropped_marker_path(nbx_path, component)
    if not marker.exists():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"ZERO FALLBACK: corrupt .shards_dropped.json marker at {marker} ({exc}); "
            "re-import the model (neurobrix remove ... && neurobrix import ...)"
        ) from exc
    if not isinstance(data, dict) or not str(data.get("mode") or "").strip():
        raise RuntimeError(
            f"ZERO FALLBACK: incomplete .shards_dropped.json marker at {marker} (missing mode); "
            "re-import the model (neurobrix remove ... && neurobrix import ...)"
        )
    return data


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
    dropped_mode = str(info["mode"]).strip()
    req_dt = _norm_dtype_name(requested_dtype)
    drop_dt = _norm_dtype_name(info.get("torch_dtype"))
    if req_dt and drop_dt and req_dt != drop_dt:
        mismatch_detail = f"dtype={req_dt} (dropped for dtype={drop_dt}, mode={dropped_mode!r})"
    else:
        mismatch_detail = f"mode={requested_mode!r} (dropped for mode={dropped_mode!r})"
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


_SHARD_SUFFIXES = (".safetensors", ".bin", ".pt")


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _scan_original_shards(nbx_path: str) -> tuple[bool, int, Dict[str, dict]]:
    comp_root = Path(nbx_path) / "components"
    orig_bytes, has_orig, dropped = 0, False, {}
    if not comp_root.is_dir():
        return has_orig, orig_bytes, dropped
    for comp_dir in sorted(p for p in comp_root.iterdir() if p.is_dir()):
        marker = read_dropped_marker(nbx_path, comp_dir.name)
        if marker is not None:
            dropped[comp_dir.name] = marker
        for f in comp_dir.iterdir():
            if f.is_file() and f.suffix in _SHARD_SUFFIXES:
                has_orig = True
                orig_bytes += f.stat().st_size
    return has_orig, orig_bytes, dropped


def _scan_quant_caches(fingerprints: Optional[Iterable[str]]) -> Dict[str, int]:
    q_root = engine_home() / "cache" / "quant"
    if not q_root.is_dir():
        return {}
    fp_filter = {str(fp) for fp in fingerprints} if fingerprints is not None else None
    bytes_by_mode: Dict[str, int] = {}
    for cdir in sorted(p for p in q_root.iterdir() if p.is_dir()):
        if fp_filter is not None and cdir.name not in fp_filter:
            continue
        idx_path = cdir / "component_index.json"
        if not idx_path.is_file():
            continue
        try:
            mode = str(json.loads(idx_path.read_text(encoding="utf-8")).get("mode") or "").strip().lower()
        except (OSError, ValueError):
            continue
        if mode:
            bytes_by_mode[mode] = bytes_by_mode.get(mode, 0) + _dir_size_bytes(cdir)
    return bytes_by_mode


def inspect_quant_disk_cache(
    nbx_path: str,
    fingerprints: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Inspect on-disk original weight shards and NBXQ1 quant caches for a model container."""
    has_orig, orig_bytes, dropped = _scan_original_shards(nbx_path)
    bytes_by_mode = _scan_quant_caches(fingerprints)
    return {
        "has_original_weights": has_orig,
        "original_weights_bytes": orig_bytes,
        "dropped_components": dropped,
        "cached_quant_modes": sorted(bytes_by_mode),
        "quant_cache_bytes_by_mode": bytes_by_mode,
        "total_quant_cache_bytes": sum(bytes_by_mode.values()),
    }


def purge_other_quant_caches(
    keep_mode: str,
    *,
    fingerprints: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Delete persistent NBXQ1 cache directories whose mode differs from ``keep_mode``."""
    norm_keep = str(keep_mode or "").strip().lower()
    if norm_keep not in VALID_RUNTIME_QUANT_MODES:
        expected = ", ".join(VALID_RUNTIME_QUANT_MODES)
        raise ValueError(f"ZERO FALLBACK: unsupported quant cache mode {keep_mode!r}; expected one of {expected}")
    q_root = engine_home() / "cache" / "quant"
    fp_filter = {str(fp) for fp in fingerprints} if fingerprints is not None else None
    purged: List[str] = []
    freed = 0
    if q_root.is_dir():
        for cdir in sorted(p for p in q_root.iterdir() if p.is_dir()):
            if fp_filter is not None and cdir.name not in fp_filter:
                continue
            idx_path = cdir / "component_index.json"
            if not idx_path.is_file():
                continue
            try:
                mode = str(json.loads(idx_path.read_text(encoding="utf-8")).get("mode") or "").strip().lower()
            except (OSError, ValueError):
                continue
            if mode and mode != norm_keep:
                sz = _dir_size_bytes(cdir)
                shutil.rmtree(cdir)
                purged.append(cdir.name)
                freed += sz
    return {"purged_dirs": purged, "freed_bytes": freed, "kept_mode": norm_keep}
