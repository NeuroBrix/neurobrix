"""Persistent NBXQ1 binary disk cache for runtime quantized `int8` weights.

Stores `.nbxq1` files persistently under `engine_home() / "cache" / "quant" / <fingerprint>`
keyed by container manifest/weights_index hash + compute dtype, and refuses shape/dtype mismatches.
"""
from __future__ import annotations

from contextlib import contextmanager
try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import time
from typing import Dict, List, Optional, Set, Union
import uuid
import zipfile

import torch

from neurobrix.core.paths import engine_home
from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.pytorch.core.dtype.runtime_quant import (
    QUANT_CACHE_MAGIC,
    QuantizedWeight,
    VALID_RUNTIME_QUANT_MODES,
    quantize_tensor,
)

_log = logging.getLogger(__name__)
_CODE_TO_MODE = {1: "int8"}
_DTYPE_CODES = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.int8: 3,
    torch.uint8: 4,
}
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_CODES.items()}


def _atomic_write_bytes(target: Path, data: bytes) -> Path:
    """Atomically write `data` to `target` via a same-directory temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _atomic_torch_save(target: Path, obj: dict) -> Path:
    """Atomically write `obj` with `torch.save` to `target`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def quant_cache_dir(fingerprint: str) -> Path:
    """Return persistent NBXQ1 cache directory under `engine_home() / cache / quant / <fingerprint>`."""
    safe_fp = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(fingerprint or "default"))
    return engine_home() / "cache" / "quant" / safe_fp


def container_quant_fingerprint(nbx_path: str, component: str, torch_dtype) -> str:
    """Derive a content-addressed cache fingerprint from container manifest/weights_index + dtype."""
    root = Path(nbx_path)
    h = hashlib.sha256()
    h.update(f"{component}|{torch_dtype}".encode("utf-8"))
    hashed_file = False
    for rel in (Path("manifest.json"), Path("components") / component / "weights_index.json"):
        p = root / rel
        if p.is_file():
            h.update(p.read_bytes())
            hashed_file = True
    if not hashed_file:
        raise RuntimeError(
            f"ZERO FALLBACK: cannot derive NBXQ1 fingerprint for {nbx_path}/{component}; "
            "neither manifest.json nor weights_index.json exists"
        )
    return f"{root.name}_{component}_{h.hexdigest()[:16]}"


def cache_key_path(
    cache_dir: Union[str, os.PathLike],
    fingerprint: str,
    tensor_name: str,
    mode: str = "int8",
) -> Path:
    """Return deterministic `.nbxq1` cache path for `(fingerprint, tensor_name, mode)`."""
    norm_mode = str(mode).strip().lower()
    if norm_mode not in VALID_RUNTIME_QUANT_MODES:
        raise ValueError(f"ZERO FALLBACK: unsupported quant cache mode {mode!r}; expected {VALID_RUNTIME_QUANT_MODES}")
    digest = hashlib.sha256(f"{fingerprint}|{tensor_name}|{norm_mode}".encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / f"{digest}.nbxq1"


def save_quantized_tensor(path: Union[str, os.PathLike], qw: QuantizedWeight) -> Path:
    """Atomically write `qw` in `NBXQ1` binary format to `path`."""
    if qw.mode not in VALID_RUNTIME_QUANT_MODES:
        raise ValueError(f"ZERO FALLBACK: unsupported quant mode {qw.mode!r}")
    if qw.orig_dtype not in _DTYPE_CODES or qw.data.dtype not in _DTYPE_CODES:
        raise ValueError(f"ZERO FALLBACK: unsupported dtype for NBXQ1 cache: {qw.orig_dtype} / {qw.data.dtype}")

    target = Path(path)
    header = qw.header_bytes()
    data_cpu = qw.data.detach().cpu().contiguous()
    scale_cpu = qw.scale.detach().to(device="cpu", dtype=torch.float32).contiguous()
    data_raw = data_cpu.view(torch.uint8).numpy().tobytes()
    scale_raw = scale_cpu.numpy().tobytes()
    meta = struct.pack("<BBQQ", _DTYPE_CODES[qw.orig_dtype], _DTYPE_CODES[data_cpu.dtype], len(data_raw), len(scale_raw))
    return _atomic_write_bytes(target, header + meta + data_raw + scale_raw)


def load_quantized_tensor(path: Union[str, os.PathLike]) -> QuantizedWeight:
    """Load and validate an `NBXQ1` binary quantized weight from `path`."""
    blob = Path(path).read_bytes()
    if len(blob) < 11 or blob[:5] != QUANT_CACHE_MAGIC:
        raise ValueError(f"ZERO FALLBACK: invalid NBXQ1 header in {path}")

    _, version, mode_id, _, _, ndim = struct.unpack_from("<5sBBHBB", blob, 0)
    if version != 1 or mode_id not in _CODE_TO_MODE:
        raise ValueError(f"ZERO FALLBACK: unsupported NBXQ1 version={version} mode_id={mode_id}")

    offset = 11
    orig_shape = struct.unpack_from(f"<{ndim}I", blob, offset)
    offset += 4 * ndim
    orig_dtype_code, data_dtype_code, data_len, scale_len = struct.unpack_from("<BBQQ", blob, offset)
    offset += 18

    if len(blob) < offset + data_len + scale_len:
        raise ValueError(f"ZERO FALLBACK: truncated NBXQ1 payload in {path}")
    data_raw = blob[offset : offset + data_len]
    offset += data_len
    scale_raw = blob[offset : offset + scale_len]

    orig_dtype = _CODE_TO_DTYPE[orig_dtype_code]
    data_dtype = _CODE_TO_DTYPE[data_dtype_code]
    data_flat = torch.frombuffer(bytearray(data_raw), dtype=torch.uint8).view(data_dtype).clone()
    scale_flat = torch.frombuffer(bytearray(scale_raw), dtype=torch.uint8).view(torch.float32).clone()

    last_dim = orig_shape[-1] if orig_shape else 1
    rows = data_flat.numel() // last_dim
    return QuantizedWeight(
        mode=_CODE_TO_MODE[mode_id],
        data=data_flat.reshape(rows, last_dim),
        scale=scale_flat.reshape(rows, 1),
        orig_shape=orig_shape,
        orig_dtype=orig_dtype,
    )


def _verify_cached_meta(cpath: Path, key: str, qw: QuantizedWeight, tensor: torch.Tensor) -> None:
    if qw.orig_shape != tuple(tensor.shape) or qw.orig_dtype != tensor.dtype:
        raise RuntimeError(
            f"ZERO FALLBACK: NBXQ1 cache mismatch for {key!r} ({cpath}): "
            f"cached=({qw.orig_shape}, {qw.orig_dtype}) vs loaded=({tuple(tensor.shape)}, {tensor.dtype})"
        )


def _extracted_shard_files(nbx_path: str, component: str) -> List[Path]:
    """Return extracted shard files under `components/<component>/weights/*.{safetensors,bin}`."""
    root = Path(nbx_path)
    if not root.is_dir():
        return []
    weights_dir = root / "components" / component / "weights"
    if not weights_dir.is_dir():
        return []
    return sorted([*weights_dir.glob("*.safetensors"), *weights_dir.glob("*.bin")])


def _component_lock_path(nbx_path: str, component: str) -> Path:
    return Path(nbx_path) / "components" / component / ".weights.lock"


def _dropped_marker_path(nbx_path: str, component: str) -> Path:
    return Path(nbx_path) / "components" / component / ".shards_dropped.json"


def _acquire_file_lock(fh, *, exclusive: bool, nonblocking: bool) -> None:
    if _fcntl is not None:
        flags = _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH
        if nonblocking:
            flags |= _fcntl.LOCK_NB
        _fcntl.flock(fh.fileno(), flags)
    elif _msvcrt is not None and exclusive:
        mode = _msvcrt.LK_NBLCK if nonblocking else _msvcrt.LK_LOCK
        try:
            _msvcrt.locking(fh.fileno(), mode, 1)
        except OSError as exc:
            raise BlockingIOError(str(exc)) from exc


def _release_file_lock(fh) -> None:
    if _fcntl is not None:
        _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
    elif _msvcrt is not None:
        try:
            _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


@contextmanager
def _shared_component_lock(nbx_path: str, component: str):
    """Hold a shared `flock` while reading extracted shards so concurrent drops skip safely."""
    root = Path(nbx_path)
    if not root.is_dir():
        yield
        return
    lock_path = _component_lock_path(nbx_path, component)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as fh:
        _acquire_file_lock(fh, exclusive=False, nonblocking=False)
        try:
            yield
        finally:
            _release_file_lock(fh)


def _check_dropped_shards_or_reextract(nbx_path: str, component: str) -> None:
    """When extracted shards are absent due to `--drop-original-weights`, re-extract or refuse cleanly."""
    root = Path(nbx_path)
    if not root.is_dir() or _extracted_shard_files(nbx_path, component):
        return
    marker = _dropped_marker_path(nbx_path, component)
    if not marker.is_file():
        return
    info = json.loads(marker.read_text(encoding="utf-8"))
    source_nbx = info.get("source_nbx")
    if source_nbx and Path(source_nbx).is_file():
        prefix = f"components/{component}/weights/"
        with zipfile.ZipFile(source_nbx, "r") as zf:
            members = [m for m in zf.namelist() if m.startswith(prefix) and not m.endswith("/") and ".." not in Path(m).parts]
            if members:
                for member in members:
                    dest = root / member
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(member))
                marker.unlink(missing_ok=True)
                _log.info(f"[RuntimeQuant] re-extracted {len(members)} shard(s) for component={component!r} from {source_nbx}")
                return
    mode = info.get("mode", "int8")
    raise RuntimeError(
        f"ZERO FALLBACK: original weight shards for component {component!r} were dropped by "
        f"--drop-original-weights and no source .nbx archive is available; re-import the model "
        f"(neurobrix import) or run with --quantize-weights {mode}"
    )


def _try_load_complete_quant_cache(
    cdir: Path,
    fingerprint: str,
    mode: str,
    *,
    device: Union[str, torch.device],
    shard_map: Optional[dict],
    only_keys: Optional[Set[str]],
) -> Optional[Dict[str, Union[torch.Tensor, QuantizedWeight]]]:
    """Load 100% from persistent NBXQ1 + `nonquant.pt` if the component cache is complete."""
    idx_path = cdir / "component_index.json"
    if not idx_path.is_file():
        return None
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    if idx.get("mode") != mode:
        return None

    q_keys = list(idx.get("quantized_keys") or [])
    n_keys = list(idx.get("native_keys") or [])
    all_keys = set(q_keys) | set(n_keys)
    if only_keys is not None and not only_keys.issubset(all_keys):
        return None

    want_q = [k for k in q_keys if only_keys is None or k in only_keys]
    want_n = [k for k in n_keys if only_keys is None or k in only_keys]
    nonquant_path = cdir / "nonquant.pt"
    if want_n and not nonquant_path.is_file():
        return None

    cpaths = {}
    for k in want_q:
        cp = cache_key_path(cdir, fingerprint, k, mode)
        if not cp.is_file():
            return None
        cpaths[k] = cp

    t0 = time.perf_counter()
    out: Dict[str, Union[torch.Tensor, QuantizedWeight]] = {}
    if want_n:
        nonquant_cpu = torch.load(nonquant_path, map_location="cpu", weights_only=True)
        for k in want_n:
            if k not in nonquant_cpu:
                return None
            t = nonquant_cpu[k]
            target_dev = shard_map.get(k, device) if shard_map else device
            out[k] = t.to(target_dev) if isinstance(t, torch.Tensor) else t

    saved_bytes = 0
    for k in want_q:
        target_dev = shard_map.get(k, device) if shard_map else device
        if isinstance(target_dev, str) and not (target_dev == "cpu" or target_dev.startswith(("cuda", "mps"))):
            raise RuntimeError(f"ZERO FALLBACK: --quantize-weights does not support shard target {target_dev!r} for {k!r}")
        qw = load_quantized_tensor(cpaths[k])
        qw_dev = qw.to(target_dev)
        numel = 1
        for dim in qw.orig_shape:
            numel *= int(dim)
        orig_bytes = numel * int(torch.empty((), dtype=qw.orig_dtype).element_size())
        saved_bytes += max(0, orig_bytes - qw_dev.nbytes_total())
        out[k] = qw_dev

    load_s = time.perf_counter() - t0
    _log.info(
        f"[RuntimeQuant] active: mode={mode} quantized_tensors={len(want_q)} "
        f"cache_hits={len(want_q)} saved_mb={saved_bytes / (1024 * 1024):.1f} "
        f"quant_time_s=0.000 load_s={load_s:.3f}"
    )
    return out


def _declared_component_tensors(nbx_path: str, component: str) -> Optional[Set[str]]:
    """Return tensor names declared in `weights_index.json` when present."""
    widx = Path(nbx_path) / "components" / component / "weights_index.json"
    if not widx.is_file():
        return None
    data = json.loads(widx.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if isinstance(data.get("weight_map"), dict):
            return set(data["weight_map"].keys())
        if isinstance(data.get("tensors"), dict):
            return set(data["tensors"].keys())
    return None


def _unlink_shards_under_lock(
    idx_path: Path, idx_payload: dict, fingerprint: str, mode: str, nbx_path: str, component: str,
) -> None:
    """Acquire exclusive component lock, unlink extracted shards, and record `.shards_dropped.json`."""
    shards = _extracted_shard_files(nbx_path, component)
    if not shards:
        return
    lock_path = _component_lock_path(nbx_path, component)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as fh:
        try:
            _acquire_file_lock(fh, exclusive=True, nonblocking=True)
        except BlockingIOError:
            _log.warning(f"[RuntimeQuant] skipped --drop-original-weights for component={component!r}: component lock held by another process")
            return
        try:
            for shard in shards:
                shard.unlink()
            marker = {"component": component, "fingerprint": fingerprint, "mode": mode, "dropped_count": len(shards),
                      "source_nbx": str(nbx_path) if Path(nbx_path).is_file() else None}
            _atomic_write_bytes(_dropped_marker_path(nbx_path, component), json.dumps(marker, indent=2).encode("utf-8"))
            idx_payload["shards_dropped"] = True
            _atomic_write_bytes(idx_path, json.dumps(idx_payload, indent=2).encode("utf-8"))
            _log.info(f"[RuntimeQuant] dropped {len(shards)} extracted shard(s) for component={component!r}")
        finally:
            _release_file_lock(fh)


def _drop_extracted_shards_safely(
    cdir: Path, fingerprint: str, mode: str, *, nbx_path: str, component: str,
    quantized_keys: List[str], native_cpu: Dict[str, torch.Tensor],
) -> None:
    """Verify full NBXQ1 + nonquant persistence, then unlink extracted shards under component lock."""
    idx_path, nonquant_path = cdir / "component_index.json", cdir / "nonquant.pt"
    merged_q = list(dict.fromkeys(quantized_keys))
    merged_native = dict(native_cpu)
    if idx_path.is_file():
        prev = json.loads(idx_path.read_text(encoding="utf-8"))
        if prev.get("mode") == mode:
            merged_q = list(dict.fromkeys([*(prev.get("quantized_keys") or []), *merged_q]))
            if nonquant_path.is_file():
                prev_native = torch.load(nonquant_path, map_location="cpu", weights_only=True)
                prev_native.update(merged_native)
                merged_native = prev_native
    if merged_native:
        _atomic_torch_save(nonquant_path, merged_native)
    missing = [k for k in merged_q if not cache_key_path(cdir, fingerprint, k, mode).is_file()]
    if missing or (merged_native and not nonquant_path.is_file()):
        raise RuntimeError(f"ZERO FALLBACK: incomplete NBXQ1 cache for {component!r} ({len(missing)} missing); refusing drop")
    idx_payload = {"version": 1, "component": component, "mode": mode, "quantized_keys": merged_q,
                   "native_keys": list(merged_native.keys()), "nbx_path": str(nbx_path), "shards_dropped": False}
    _atomic_write_bytes(idx_path, json.dumps(idx_payload, indent=2).encode("utf-8"))
    declared = _declared_component_tensors(nbx_path, component)
    if declared is not None and not declared.issubset(set(merged_q) | set(merged_native.keys())):
        _log.info(f"[RuntimeQuant] deferred --drop-original-weights for partial load of component={component!r}")
        return
    _unlink_shards_under_lock(idx_path, idx_payload, fingerprint, mode, nbx_path, component)


def quantize_loaded_linear_weights(
    loaded: Dict[str, torch.Tensor],
    eligible_tids: Set[str],
    mode: str,
    *,
    device: Union[str, torch.device],
    fingerprint: str,
    shard_map: Optional[dict] = None,
    drop_original_weights: bool = False,
    nbx_path: Optional[str] = None,
    component: Optional[str] = None,
) -> Dict[str, Union[torch.Tensor, QuantizedWeight]]:
    """Quantize eligible 2D linear weights on CPU with persistent NBXQ1 caching, then move to `device`."""
    t0 = time.perf_counter()
    norm_mode = validate_weight_quant_option(mode)
    if norm_mode != "int8":
        raise ValueError(f"ZERO FALLBACK: quantize_loaded_linear_weights expects int8, got {mode!r}")

    cdir = quant_cache_dir(fingerprint)
    cdir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Union[torch.Tensor, QuantizedWeight]] = {}
    quantized_keys: List[str] = []
    native_cpu: Dict[str, torch.Tensor] = {}
    n_quant, cache_hits, saved_bytes, quant_time_s = 0, 0, 0, 0.0

    for k, t in loaded.items():
        target_dev = shard_map.get(k, device) if shard_map else device
        if isinstance(target_dev, str) and not (target_dev == "cpu" or target_dev.startswith(("cuda", "mps"))):
            raise RuntimeError(f"ZERO FALLBACK: --quantize-weights does not support shard target {target_dev!r} for {k!r}")
        if not (k in eligible_tids and isinstance(t, torch.Tensor) and t.ndim == 2 and t.is_floating_point()):
            if drop_original_weights and isinstance(t, torch.Tensor):
                native_cpu[k] = t.detach().cpu()
            out[k] = t.to(target_dev) if isinstance(t, torch.Tensor) else t
            continue

        cpath = cache_key_path(cdir, fingerprint, k, norm_mode)
        if cpath.is_file():
            qw = load_quantized_tensor(cpath)
            _verify_cached_meta(cpath, k, qw, t)
            cache_hits += 1
        else:
            tq = time.perf_counter()
            qw = quantize_tensor(t, norm_mode)
            save_quantized_tensor(cpath, qw)
            quant_time_s += time.perf_counter() - tq
        qw_dev = qw.to(target_dev)
        saved_bytes += max(0, (int(t.numel()) * int(t.element_size())) - qw_dev.nbytes_total())
        n_quant += 1
        quantized_keys.append(k)
        out[k] = qw_dev

    load_s = time.perf_counter() - t0
    _log.info(
        f"[RuntimeQuant] active: mode={norm_mode} quantized_tensors={n_quant} "
        f"cache_hits={cache_hits} saved_mb={saved_bytes / (1024 * 1024):.1f} "
        f"quant_time_s={quant_time_s:.3f} load_s={load_s:.3f}"
    )

    if drop_original_weights and nbx_path and component:
        _drop_extracted_shards_safely(cdir, fingerprint, norm_mode, nbx_path=nbx_path, component=component, quantized_keys=quantized_keys, native_cpu=native_cpu)
    return out


def eligible_linear_weight_ids(dag) -> set:
    """Return linear-eligible weight IDs in both DAG (`param::...`) and loader key spaces."""
    if not isinstance(dag, dict):
        return set()
    ops_raw = dag.get("ops_metadata") or dag.get("ops") or {}
    ops_iter = ops_raw.values() if isinstance(ops_raw, dict) else ops_raw
    consumers: dict = {}
    t_map: dict = {}
    for op_data in ops_iter:
        op_type = str(op_data.get("op_type") or "").replace("aten.", "aten::")
        in_tids = list(op_data.get("input_tensor_ids") or [])
        for arg in ((op_data.get("attributes") or {}).get("args") or []):
            if isinstance(arg, dict) and arg.get("type") == "tensor" and arg.get("tensor_id"):
                tid = arg["tensor_id"]
                if tid not in in_tids:
                    in_tids.append(tid)
        if op_type == "aten::t" and in_tids:
            for out_tid in (op_data.get("output_tensor_ids") or []):
                t_map[out_tid] = in_tids[0]
        for tid in in_tids:
            consumers.setdefault(tid, set()).add(op_type)
    for out_tid, src_tid in t_map.items():
        consumers.setdefault(src_tid, set()).update(consumers.get(out_tid, ()))
    allowed = {"aten::t", "aten::mm", "aten::addmm", "aten::matmul", "aten::linear"}
    eligible = set()
    for tid, ops in consumers.items():
        if tid.startswith("param::") and ops and ops.issubset(allowed):
            eligible.add(tid)
            eligible.add(tid[len("param::"):])
    return eligible


def load_native_or_quantized(executor, read_fn, held_weights_fn, nbx_path: str, component: str,
                            shard_map, only, *, weight_loader_cls, torch_dtype, only_keys):
    """Load native weights via `quant_cache` when `--quantize-weights` is active, else normal path."""
    qmode = str(getattr(executor, "quantize_weights", "none") or "none")
    drop_orig = bool(getattr(executor, "drop_original_weights", False))
    if drop_orig and qmode == "none":
        raise ValueError("ZERO FALLBACK: --drop-original-weights requires --quantize-weights (e.g. int8)")
    if qmode == "none":
        _check_dropped_shards_or_reextract(nbx_path, component)
        return held_weights_fn(executor.host_held, lambda: read_fn("cpu"), executor.device) if (executor.host_held is not None and only is None) else read_fn(executor.device)
    if executor.host_held is not None:
        raise RuntimeError("ZERO FALLBACK: --quantize-weights is not supported with host_held pieces")
    fp = container_quant_fingerprint(nbx_path, component, torch_dtype)
    cdir = quant_cache_dir(fp)
    cached_full = _try_load_complete_quant_cache(
        cdir, fp, qmode, device=executor.device, shard_map=shard_map, only_keys=only_keys,
    )
    if cached_full is not None:
        return cached_full

    _check_dropped_shards_or_reextract(nbx_path, component)
    eligible = eligible_linear_weight_ids(getattr(executor, "_dag", None))
    with _shared_component_lock(nbx_path, component):
        with weight_loader_cls(nbx_path) as loader:
            raw_cpu = loader.load_component(component, "cpu", torch_dtype, only=only_keys)
    return quantize_loaded_linear_weights(
        raw_cpu,
        eligible,
        qmode,
        device=executor.device,
        fingerprint=fp,
        shard_map=shard_map,
        drop_original_weights=drop_orig,
        nbx_path=nbx_path,
        component=component,
    )
