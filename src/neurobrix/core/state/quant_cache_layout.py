"""Shared pure-Python layout, marker, and component lock helpers for NBXQ1 weight caches."""
from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from neurobrix.core.paths import engine_home

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

_log = logging.getLogger(__name__)

VALID_RUNTIME_QUANT_MODES = ("int8", "int4", "int4_hadamard")
DEFAULT_QUANT_CACHE_MAX_ENTRIES = 16
DEFAULT_QUANT_CACHE_MAX_BYTES = 32 * 1024 * 1024 * 1024  # 32 GiB


def triton_quant_cache_limits() -> tuple[int, int]:
    """Return `(max_entries, max_bytes)` for Triton NBXQ1 cache eviction, honoring declared env overrides."""
    raw_entries = os.environ.get("NBX_QUANT_CACHE_MAX_ENTRIES")
    max_entries = int(raw_entries) if raw_entries is not None else DEFAULT_QUANT_CACHE_MAX_ENTRIES
    raw_bytes = os.environ.get("NBX_QUANT_CACHE_MAX_BYTES")
    max_bytes = int(raw_bytes) if raw_bytes is not None else DEFAULT_QUANT_CACHE_MAX_BYTES
    return max(1, int(max_entries)), max(1, int(max_bytes))


#: the branches that each keep their own NBXQ1 cache (`<branch>/runtime_quant._quant_cache_root`)
QUANT_CACHE_BRANCHES = ("pytorch", "triton")


def quant_cache_root(branch: str) -> Path:
    """The NBXQ1 cache root of `branch`: `engine_home() / cache / quant / <branch>`, one directory a fingerprint, each
    holding its `manifest.json`, its `weights_index.json` and its `.nbxq1` files."""
    if branch not in QUANT_CACHE_BRANCHES:
        raise ValueError(f"ZERO FALLBACK: no quant cache for branch {branch!r}; expected one of {QUANT_CACHE_BRANCHES}")
    return engine_home() / "cache" / "quant" / branch


def quant_cache_lock_name(branch: str) -> str:
    """The name of `branch`'s cache lock file, kept in its cache root: eviction and the drop take it exclusive, the warm
    load shared, and the purge exclusive on every branch before its component locks (the drop's own order)."""
    if branch not in QUANT_CACHE_BRANCHES:
        raise ValueError(f"ZERO FALLBACK: no quant cache for branch {branch!r}; expected one of {QUANT_CACHE_BRANCHES}")
    return f".{branch}_quant_cache.lock"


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


@contextmanager
def quant_cache_lock(cache_root: Path, branch: str, *, exclusive: bool, operation: str = "--quantize-weights"):
    """Hold `branch`'s blocking cache lock on `cache_root` (`quant_cache_root(branch)`, or the root a test names)."""
    cache_root.mkdir(parents=True, exist_ok=True)
    with (cache_root / quant_cache_lock_name(branch)).open("a+", encoding="utf-8") as fh:
        acquire_file_lock(fh, exclusive=exclusive, nonblocking=False, operation=operation)
        try:
            yield
        finally:
            release_file_lock(fh)


_SHARD_SUFFIXES = (".safetensors", ".bin", ".pt")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path` via a same-directory temp file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, path)


def extracted_shard_files(nbx_path: str, component: str) -> List[Path]:
    """Return extracted weight shard files for `component` under `components/<component>`."""
    root = Path(nbx_path)
    if not root.is_dir():
        return []
    comp_dir = root / "components" / component
    found: List[Path] = []
    for search_dir in (comp_dir / "weights", comp_dir):
        if not search_dir.is_dir():
            continue
        for f in search_dir.iterdir():
            if f.is_file() and f.suffix in _SHARD_SUFFIXES:
                found.append(f)
    return sorted(set(found))


def unlink_extracted_shards_under_lock(
    nbx_path: str,
    component: str,
    *,
    fingerprint: str,
    mode: str,
    dtype_label: Optional[str],
) -> int:
    """Acquire exclusive component lock, write `.shards_dropped.json`, and unlink extracted shards."""
    shards = extracted_shard_files(nbx_path, component)
    if not shards:
        return 0
    try:
        with exclusive_component_lock_nonblocking(nbx_path, component):
            marker = {
                "component": component,
                "fingerprint": fingerprint,
                "mode": mode,
                "torch_dtype": dtype_label,
                "dropped_count": len(shards),
            }
            atomic_write_bytes(
                dropped_marker_path(nbx_path, component),
                json.dumps(marker, indent=2).encode("utf-8"),
            )
            for shard in shards:
                shard.unlink()
            _log.info(f"[RuntimeQuant] dropped {len(shards)} extracted shard(s) for component={component!r}")
            return len(shards)
    except BlockingIOError:
        _log.warning(
            f"[RuntimeQuant] skipped --drop-original-weights for component={component!r}: "
            "component lock held by another process"
        )
        return 0


DROP_PIN = "drop_pin.json"


def write_drop_pin(cache_dir: Path, nbx_path: str, component: str) -> None:
    """Pin `cache_dir` before its component's shards are dropped (under the branch's cache lock, which eviction holds):
    it names the container and the component whose live `.shards_dropped.json` makes it their only copy."""
    payload = {"nbx_path": str(Path(nbx_path).resolve()), "component": component}
    atomic_write_bytes(cache_dir / DROP_PIN, json.dumps(payload, indent=2).encode("utf-8"))


def drop_pin_is_live(cache_dir: Path) -> bool:
    """Whether `cache_dir` is the only copy of a dropped component's weights: its pin names a component whose dropped
    marker's fingerprint is this directory. Eviction never removes such a directory."""
    pin = cache_dir / DROP_PIN
    if not pin.is_file():
        return False
    named = json.loads(pin.read_text(encoding="utf-8"))
    marker = read_dropped_marker(str(named["nbx_path"]), str(named["component"]))
    return marker is not None and str(marker.get("fingerprint") or "") == cache_dir.name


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
        for f in extracted_shard_files(str(extracted_root), comp_dir.name):
            has_orig = True
            orig_bytes += f.stat().st_size
    return has_orig, orig_bytes, dropped


def _matches_model_cache(payload: dict, targets: Set[str]) -> bool:
    idx_nbx = payload.get("nbx_path")
    return isinstance(idx_nbx, str) and bool(idx_nbx.strip()) and str(Path(idx_nbx).resolve()) in targets


def _iter_matching_cache_dirs(
    q_root: Path,
    index_filename: str,
    targets: Set[str],
    model_prefix: str,
) -> List[Tuple[Path, str]]:
    if not q_root.is_dir():
        return []
    matches: List[Tuple[Path, str]] = []
    for cdir in sorted(p for p in q_root.iterdir() if p.is_dir()):
        idx_path = cdir / index_filename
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
        matches.append((cdir, mode))
    return matches


def _scan_quant_caches(extracted_root: Path, raw_path: Path) -> Dict[str, int]:
    targets = {str(extracted_root.resolve()), str(raw_path.resolve())}
    model_prefix = f"{extracted_root.name}_"
    bytes_by_mode: Dict[str, int] = {}
    for branch in QUANT_CACHE_BRANCHES:
        for cdir, mode in _iter_matching_cache_dirs(quant_cache_root(branch), "manifest.json", targets, model_prefix):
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


def _refuse_purge_if_dropped(extracted_root: Path) -> None:
    """Refuse the purge by name while any component's original shards are dropped: its cache is their only copy."""
    _, _, dropped = _scan_original_shards(extracted_root)
    if dropped:
        comps = ", ".join(sorted(dropped))
        raise RuntimeError(
            f"ZERO FALLBACK: cannot --purge-quant-cache for {extracted_root.name!r}: "
            f"original weight shards were dropped for component(s) ({comps}); "
            "re-import the model first (neurobrix remove ... && neurobrix import ...)"
        )


def _purge_under_component_locks(
    extracted_root: Path, dirs: List[Path],
) -> Tuple[int, List[Dict[str, Any]]]:
    from contextlib import ExitStack

    bytes_freed = 0
    entries: List[Dict[str, Any]] = []
    comp_root = extracted_root / "components"
    comp_names = sorted(p.name for p in comp_root.iterdir() if p.is_dir()) if comp_root.is_dir() else []
    with ExitStack() as stack:
        # every branch's cache lock first, blocking: a drop holds its branch's from the cache check to the shards'
        # unlink, so the purge waits for it to finish (then refuses below on its marker) or runs before its check
        for branch in QUANT_CACHE_BRANCHES:
            stack.enter_context(quant_cache_lock(quant_cache_root(branch), branch, exclusive=True,
                                                 operation="--purge-quant-cache"))
        for cname in comp_names:
            stack.enter_context(exclusive_component_lock_nonblocking(str(extracted_root), cname))
        _refuse_purge_if_dropped(extracted_root)          # a drop that finished before the locks were taken
        for cdir in dirs:
            sz = _dir_size_bytes(cdir)
            bytes_freed += sz
            entries.append({"path": str(cdir), "bytes": sz})
            shutil.rmtree(cdir)
    return bytes_freed, entries


def purge_quant_caches(nbx_path: str) -> Dict[str, Any]:
    """Purge NBXQ1 quant caches scoped to `nbx_path` under component locks."""
    raw_path = Path(nbx_path)
    extracted_root = _resolve_extracted_root(nbx_path)
    _refuse_purge_if_dropped(extracted_root)
    targets = {str(extracted_root.resolve()), str(raw_path.resolve())}
    model_prefix = f"{extracted_root.name}_"
    matched: List[Tuple[Path, str]] = []
    for branch in QUANT_CACHE_BRANCHES:
        matched.extend(_iter_matching_cache_dirs(quant_cache_root(branch), "manifest.json", targets, model_prefix))
    # the flat layout PyTorch quant wrote before the per-branch roots (`quant/<fp>/component_index.json`), still on
    # disk on older installs: found here only so the purge removes it, nothing reads or loads it
    matched.extend(_iter_matching_cache_dirs(quant_cache_root("pytorch").parent, "component_index.json", targets,
                                             model_prefix))
    dirs = [d for d, _ in matched]
    bytes_freed, entries = _purge_under_component_locks(extracted_root, dirs) if dirs else (0, [])
    return {
        "removed_dirs": [str(d) for d in dirs],
        "removed_entries": entries,
        "bytes_freed": bytes_freed,
        "modes": sorted({m for _, m in matched}),
    }
