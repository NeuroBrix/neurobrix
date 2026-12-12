"""Shared pure-Python layout, marker, and component lock helpers for NBXQ1 weight caches."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple, Union

from neurobrix.core.paths import engine_home

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

_log = logging.getLogger(__name__)

VALID_RUNTIME_QUANT_MODES = ("int8",)
DEFAULT_QUANT_CACHE_MAX_ENTRIES = 16
DEFAULT_QUANT_CACHE_MAX_BYTES = 32 * 1024 * 1024 * 1024  # 32 GiB


def triton_quant_cache_limits(
    max_entries: Optional[int] = None,
    max_bytes: Optional[int] = None,
) -> tuple[int, int]:
    """Return `(max_entries, max_bytes)` for Triton NBXQ1 cache eviction, honoring declared env overrides."""
    if max_entries is None:
        raw_entries = os.environ.get("NBX_QUANT_CACHE_MAX_ENTRIES")
        max_entries = int(raw_entries) if raw_entries is not None else DEFAULT_QUANT_CACHE_MAX_ENTRIES
    if max_bytes is None:
        raw_bytes = os.environ.get("NBX_QUANT_CACHE_MAX_BYTES")
        max_bytes = int(raw_bytes) if raw_bytes is not None else DEFAULT_QUANT_CACHE_MAX_BYTES
    return max(1, int(max_entries)), max(1, int(max_bytes))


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


def acquire_file_lock(
    fh,
    *,
    exclusive: bool,
    nonblocking: bool,
    operation: str = "--drop-original-weights",
) -> None:
    """Acquire an OS file lock on `fh`, refusing by name if locking is unavailable."""
    if _fcntl is None:
        raise RuntimeError(
            f"ZERO FALLBACK: {operation} requires POSIX fcntl.flock file locking for safe coordination"
        )
    flags = _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH
    if nonblocking:
        flags |= _fcntl.LOCK_NB
    _fcntl.flock(fh.fileno(), flags)


def release_file_lock(fh) -> None:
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
        acquire_file_lock(fh, exclusive=False, nonblocking=False)
        try:
            yield
        finally:
            release_file_lock(fh)


@contextmanager
def exclusive_component_lock_nonblocking(nbx_path: str, component: str):
    """Acquire a non-blocking exclusive `flock` on `component`, raising `BlockingIOError` if busy."""
    lock_path = component_lock_path(nbx_path, component)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        acquire_file_lock(fh, exclusive=True, nonblocking=True)
        try:
            yield
        finally:
            release_file_lock(fh)


_SHARD_SUFFIXES = (".safetensors", ".bin", ".pt")


def _dir_size_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _resolve_extracted_root(nbx_path: str) -> Path:
    raw = Path(nbx_path)
    if raw.is_file():
        from neurobrix.nbx.cache import ensure_extracted
        return ensure_extracted(raw)
    return raw


def _scan_original_shards(extracted_root: Path) -> Tuple[bool, int, Dict[str, dict]]:
    comp_root = extracted_root / "components"
    orig_bytes, has_orig, dropped = 0, False, {}
    if not comp_root.is_dir():
        return has_orig, orig_bytes, dropped
    for comp_dir in sorted(p for p in comp_root.iterdir() if p.is_dir()):
        marker = read_dropped_marker(str(extracted_root), comp_dir.name)
        if marker is not None:
            dropped[comp_dir.name] = marker
        for f in comp_dir.iterdir():
            if f.is_file() and f.suffix in _SHARD_SUFFIXES:
                has_orig = True
                orig_bytes += f.stat().st_size
    return has_orig, orig_bytes, dropped


def _matches_model_cache(payload: dict, targets: Set[str]) -> bool:
    idx_nbx = payload.get("nbx_path")
    return isinstance(idx_nbx, str) and bool(idx_nbx.strip()) and str(Path(idx_nbx).resolve()) in targets


def _scan_quant_caches(extracted_root: Path, raw_path: Path) -> Dict[str, int]:
    q_root = engine_home() / "cache" / "quant"
    if not q_root.is_dir():
        return {}
    targets = {str(extracted_root.resolve()), str(raw_path.resolve())}
    model_prefix = f"{extracted_root.name}_"
    bytes_by_mode: Dict[str, int] = {}
    for cdir in sorted(p for p in q_root.iterdir() if p.is_dir()):
        idx_path = cdir / "component_index.json"
        if not idx_path.is_file():
            continue
        try:
            payload = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            # Fingerprints are named <model_name>_<component>_<hash>; models sharing an underscore prefix (A / A_B) share refusal scope.
            if cdir.name.startswith(model_prefix):
                raise RuntimeError(f"ZERO FALLBACK: unreadable quant cache index at {idx_path}: {exc}") from exc
            continue
        if not isinstance(payload, dict):
            if cdir.name.startswith(model_prefix):
                raise RuntimeError(f"ZERO FALLBACK: invalid quant cache index at {idx_path}")
            continue
        if not _matches_model_cache(payload, targets):
            continue
        mode = str(payload.get("mode") or "").strip().lower()
        if not mode:
            raise RuntimeError(f"ZERO FALLBACK: incomplete quant cache index at {idx_path} (missing mode)")
        bytes_by_mode[mode] = bytes_by_mode.get(mode, 0) + _dir_size_bytes(cdir)
    return bytes_by_mode


def inspect_quant_disk_cache(nbx_path: str) -> Dict[str, Any]:
    """Inspect on-disk original weight shards and NBXQ1 quant caches for a model container."""
    raw_path = Path(nbx_path)
    extracted_root = _resolve_extracted_root(nbx_path)
    has_orig, orig_bytes, dropped = _scan_original_shards(extracted_root)
    bytes_by_mode = _scan_quant_caches(extracted_root, raw_path)
    return {
        "has_original_weights": has_orig,
        "original_weights_bytes": orig_bytes,
        "dropped_components": dropped,
        "cached_quant_modes": sorted(bytes_by_mode),
        "quant_cache_bytes_by_mode": bytes_by_mode,
        "total_quant_cache_bytes": sum(bytes_by_mode.values()),
    }
