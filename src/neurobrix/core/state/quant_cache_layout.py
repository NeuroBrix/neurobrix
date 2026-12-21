"""Shared pure-Python layout, marker, and component lock helpers for NBXQ1 weight caches."""
from __future__ import annotations

from contextlib import contextmanager
import errno
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from neurobrix.core.paths import engine_home
from neurobrix.core.state.engine_stores import BRANCHES

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None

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


#: the branches that each keep their own NBXQ1 cache (`<branch>/runtime_quant._quant_cache_root`): the engine's
#: branches, as every branch-keyed store under the engine home names them (`engine_stores.BRANCHES`)
QUANT_CACHE_BRANCHES = BRANCHES


def quant_cache_root(branch: str) -> Path:
    """The NBXQ1 cache root of `branch`: `engine_home() / cache / quant / <branch>`, one directory a fingerprint, each
    holding its `manifest.json`, its `weights_index.json` and its `.nbxq1` files. Not a work file of `.cache/`: for a
    model imported with --drop-original-weights these files are its only weights, so they stay with the extracted
    models."""
    if branch not in QUANT_CACHE_BRANCHES:
        raise ValueError(f"ZERO FALLBACK: no quant cache for branch {branch!r}; expected one of {QUANT_CACHE_BRANCHES}")
    return engine_home() / "cache" / "quant" / branch


def quant_cache_lock_name(branch: str) -> str:
    """The name of `branch`'s cache lock file, kept in its cache root: eviction and the drop take it exclusive, the warm
    load shared, and the purge exclusive on every branch before its component locks (the drop's own order)."""
    if branch not in QUANT_CACHE_BRANCHES:
        raise ValueError(f"ZERO FALLBACK: no quant cache for branch {branch!r}; expected one of {QUANT_CACHE_BRANCHES}")
    return f".{branch}_quant_cache.lock"


COMPONENT_LOCK_NAME = ".weights.lock"
"""The component lock's file name. The engine writes it beside a component's extracted shards the first time it reads
them (`shared_component_lock`); no `.nbx` carries it, so a tool that compares an installed entry with its container
reads this name to leave it out (`nbx.names.container_files`)."""
DROPPED_MARKER_NAME = ".shards_dropped.json"


def component_lock_path(nbx_path: str, component: str) -> Path:
    """Return the component-level lockfile path for extracted shard access."""
    return Path(nbx_path) / "components" / component / COMPONENT_LOCK_NAME


def dropped_marker_path(nbx_path: str, component: str) -> Path:
    """Return the `.shards_dropped.json` marker path for `component`."""
    return Path(nbx_path) / "components" / component / DROPPED_MARKER_NAME


def dropped_components(nbx_path: str) -> List[str]:
    """The components of an installed entry whose original shards `--drop-original-weights` unlinked (those holding a
    `.shards_dropped.json` marker), sorted: such an entry no longer holds its container's files."""
    root = Path(nbx_path) / "components"
    if not root.is_dir():
        return []
    return sorted(c.name for c in root.iterdir() if (c / DROPPED_MARKER_NAME).is_file())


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
    """Acquire an OS file lock on `fh`: POSIX `fcntl.flock`, else Windows `msvcrt.locking` on the file's first byte
    (exclusive only: a shared request is held exclusive there, so holders run one at a time); refused by name where
    neither exists. A busy non-blocking request raises `BlockingIOError` on both."""
    if _fcntl is not None:
        flags = _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH
        if nonblocking:
            flags |= _fcntl.LOCK_NB
        _fcntl.flock(fh.fileno(), flags)
        return
    if _msvcrt is None:
        raise RuntimeError(
            f"ZERO FALLBACK: {operation} requires an OS file lock (POSIX fcntl.flock or Windows msvcrt.locking) "
            "for safe coordination"
        )
    while True:
        fh.seek(0)
        try:
            _msvcrt.locking(fh.fileno(), _msvcrt.LK_NBLCK if nonblocking else _msvcrt.LK_LOCK, 1)
            return
        except OSError as exc:
            if nonblocking and exc.errno in (errno.EACCES, errno.EDEADLOCK):
                raise BlockingIOError(errno.EAGAIN, f"{fh.name} is locked by another process") from exc
            if nonblocking or exc.errno != errno.EDEADLOCK:
                raise


def release_file_lock(fh) -> None:
    """Release an OS file lock on `fh`, logging any `OSError`."""
    try:
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
        elif _msvcrt is not None:
            fh.seek(0)
            _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)
    except OSError as exc:
        _log.warning(f"[RuntimeQuant] failed to release component lock: {exc}")


def refuse_drop_without_posix_locks(component: str) -> None:
    """Refuse `--drop-original-weights` by name where POSIX `flock` is missing: the drop's safety rests on every reader
    holding its component lock shared while it reads the shards, which readers take only through `flock`
    (`shared_component_lock`), and a Windows lock cannot hold shared. Called before the drop writes anything."""
    if _fcntl is None:
        raise RuntimeError(
            f"ZERO FALLBACK: --drop-original-weights for component {component!r} requires POSIX fcntl.flock file "
            "locking (readers hold the component lock shared while they read the shards); its shards are kept"
        )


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


def fsync_dir(directory: Path) -> None:
    """Make `directory`'s entries (a rename, a new file) durable. POSIX only: its callers serve the drop, refused elsewhere."""
    dfd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path` durably: a same-directory temp file synced, `os.replace`, then the directory synced. Its
    callers are the drop's (marker, pin, dense table): each must survive a crash before an original shard goes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def fsync_cache_dir(cache_dir: Path) -> None:
    """Make a quant cache directory durable before the shards it replaces are unlinked: every file in it, the
    directory's entries, and its own entry in the cache root."""
    for item in sorted(cache_dir.iterdir()):
        if item.is_file():
            with item.open("rb") as fh:
                os.fsync(fh.fileno())
    fsync_dir(cache_dir)
    fsync_dir(cache_dir.parent)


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
    """Under the exclusive component lock, write `.shards_dropped.json` durably and unlink the extracted shards. Shards
    another request already dropped: done if its marker installed this mode and dtype, else refused by name naming the
    installed one (this request's replacement was never installed)."""
    if not Path(nbx_path).is_dir():
        return 0
    try:
        with exclusive_component_lock_nonblocking(nbx_path, component):
            shards = extracted_shard_files(nbx_path, component)
            if not shards:
                installed = read_dropped_marker(nbx_path, component)
                if installed is not None:
                    inst_mode = str(installed["mode"]).strip().lower()
                    inst_dt = _norm_dtype_name(installed.get("torch_dtype"))
                    req_dt = _norm_dtype_name(dtype_label)
                    if inst_mode != mode or (req_dt and inst_dt and req_dt != inst_dt):
                        refuse_if_shards_dropped(nbx_path, component, requested_mode=mode, requested_dtype=dtype_label)
                return 0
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


def _matching_cache_dirs(extracted_root: Path, raw_path: Path) -> List[Tuple[Path, str]]:
    """The model's cache directories with their modes: every branch's root, and the flat layout PyTorch quant wrote
    before the per-branch roots (`quant/<fp>/component_index.json`), still on disk on older installs: found here only
    so the purge removes it, nothing reads or loads it."""
    targets = {str(extracted_root.resolve()), str(raw_path.resolve())}
    model_prefix = f"{extracted_root.name}_"
    matched: List[Tuple[Path, str]] = []
    for branch in QUANT_CACHE_BRANCHES:
        matched.extend(_iter_matching_cache_dirs(quant_cache_root(branch), "manifest.json", targets, model_prefix))
    matched.extend(_iter_matching_cache_dirs(quant_cache_root("pytorch").parent, "component_index.json", targets,
                                             model_prefix))
    return matched


def _purge_under_component_locks(extracted_root: Path, raw_path: Path) -> List[Tuple[Path, str, int]]:
    """Remove the model's caches holding every branch's cache lock and every component lock, selecting them only once
    those are held: an eviction or a drop that ran first is seen as it left the disk. Returns what was removed."""
    from contextlib import ExitStack

    removed: List[Tuple[Path, str, int]] = []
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
        for cdir, mode in _matching_cache_dirs(extracted_root, raw_path):
            sz = _dir_size_bytes(cdir)
            shutil.rmtree(cdir)
            removed.append((cdir, mode, sz))
    return removed


def purge_quant_caches(nbx_path: str) -> Dict[str, Any]:
    """Purge NBXQ1 quant caches scoped to `nbx_path` under the cache and component locks; the report names what the
    purge removed."""
    raw_path = Path(nbx_path)
    extracted_root = _resolve_extracted_root(nbx_path)
    _refuse_purge_if_dropped(extracted_root)
    # nothing of the model's on disk: no lock taken (a reader's shared component lock would refuse it as busy)
    removed = _purge_under_component_locks(extracted_root, raw_path) \
        if _matching_cache_dirs(extracted_root, raw_path) else []
    return {
        "removed_dirs": [str(d) for d, _, _ in removed],
        "removed_entries": [{"path": str(d), "bytes": sz} for d, _, sz in removed],
        "bytes_freed": sum(sz for _, _, sz in removed),
        "modes": sorted({m for _, m, _ in removed}),
    }
