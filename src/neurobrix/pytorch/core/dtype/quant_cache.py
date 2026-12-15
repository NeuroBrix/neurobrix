"""Persistent NBXQ1 binary disk cache for runtime quantized `int8` / `int4` / `int4_hadamard` weights.

Stores `.nbxq1` files persistently under `engine_home() / "cache" / "quant" / <fingerprint>`
keyed by container manifest/weights_index hash + compute dtype, and refuses shape/dtype mismatches.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import time
from typing import Dict, List, Optional, Set, Union
import uuid

import torch

from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.core.state.quant_cache_layout import (
    cache_key_path,
    dropped_marker_path,
    exclusive_component_lock_nonblocking,
    quant_cache_dir,
    refuse_if_shards_dropped,
    shared_component_lock,
)
from neurobrix.pytorch.core.dtype.runtime_quant import (
    INT4_GROUP_SIZE,
    QUANT_CACHE_MAGIC,
    QuantizedWeight,
    VALID_RUNTIME_QUANT_MODES,
    bind_fused_gemm,
    device_gemm_facts,
    fused_gemm_for,
    quantize_tensor,
)

_log = logging.getLogger(__name__)
_CODE_TO_MODE = {1: "int8", 2: "int4", 3: "int4_hadamard"}
_DTYPE_CODES = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.int8: 3,
    torch.uint8: 4,
}
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_CODES.items()}


def _posix_dir_fsync() -> bool:
    """True on POSIX hosts where opening a directory for fsync is supported."""
    return os.name == "posix"


def _fsync_dir(directory: Path) -> None:
    """Flush directory entries to disk after atomic rename on POSIX hosts."""
    # Windows refuses os.open() on directories (PermissionError 13) and NTFS journals renames.
    if not _posix_dir_fsync():
        return
    dfd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _atomic_write_bytes(target: Path, data: bytes) -> Path:
    """Atomically write `data` to `target` via a same-directory temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _atomic_torch_save(target: Path, obj: dict) -> Path:
    """Atomically write `obj` with `torch.save` to `target`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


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

    _, version, mode_id, group_size, _, ndim = struct.unpack_from("<5sBBHBB", blob, 0)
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

    rows = 1
    for d in orig_shape[:-1]:
        rows *= int(d)
    return QuantizedWeight(
        mode=_CODE_TO_MODE[mode_id],
        data=data_flat.reshape(rows, -1),
        scale=scale_flat.reshape(rows, -1),
        orig_shape=orig_shape,
        orig_dtype=orig_dtype,
        group_size=int(group_size),
    )


def _verify_cached_meta(cpath: Path, key: str, qw: QuantizedWeight, tensor: torch.Tensor) -> None:
    """Refuse NBXQ1 cache hits whose stored shape or dtype differs from `tensor`."""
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


def _resolve_complete_cache_paths(
    cdir: Path, fingerprint: str, mode: str, nbx_path: str, component: str, only_keys: Optional[Set[str]],
):
    """Verify component_index coverage and payload file presence; return `(want_n, nonquant_path, cpaths)` or None."""
    idx_path = cdir / "component_index.json"
    if not idx_path.is_file():
        return None
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    if idx.get("mode") != mode:
        return None
    q_keys, n_keys = list(idx.get("quantized_keys") or []), list(idx.get("native_keys") or [])
    all_keys = set(q_keys) | set(n_keys)
    if only_keys is not None:
        if not only_keys.issubset(all_keys):
            return None
    else:
        declared = _declared_component_tensors(nbx_path, component)
        if declared is not None and not declared.issubset(all_keys):
            return None
    want_q = [k for k in q_keys if only_keys is None or k in only_keys]
    want_n = [k for k in n_keys if only_keys is None or k in only_keys]
    nonquant_path = cdir / "nonquant.pt"
    if want_n and not nonquant_path.is_file():
        return None
    cpaths = {k: cache_key_path(cdir, fingerprint, k, mode) for k in want_q}
    if any(not cp.is_file() for cp in cpaths.values()):
        return None
    return want_n, nonquant_path, cpaths


def _try_load_complete_quant_cache(
    cdir: Path, fingerprint: str, mode: str, *, nbx_path: str, component: str,
    device: Union[str, torch.device], shard_map: Optional[dict], only_keys: Optional[Set[str]],
) -> Optional[Dict[str, Union[torch.Tensor, QuantizedWeight]]]:
    """Load 100% from persistent NBXQ1 + `nonquant.pt` if the component cache is complete."""
    resolved = _resolve_complete_cache_paths(cdir, fingerprint, mode, nbx_path, component, only_keys)
    if resolved is None:
        return None
    want_n, nonquant_path, cpaths = resolved
    want_q = list(cpaths.keys())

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


def _unlink_shards_under_lock(
    idx_path: Path,
    idx_payload: dict,
    fingerprint: str,
    mode: str,
    nbx_path: str,
    component: str,
    torch_dtype_label: Optional[str],
) -> None:
    """Acquire exclusive component lock, unlink extracted shards, and record `.shards_dropped.json`."""
    shards = _extracted_shard_files(nbx_path, component)
    if not shards:
        return
    try:
        with exclusive_component_lock_nonblocking(nbx_path, component):
            marker = {
                "component": component,
                "fingerprint": fingerprint,
                "mode": mode,
                "torch_dtype": torch_dtype_label,
                "dropped_count": len(shards),
            }
            _atomic_write_bytes(dropped_marker_path(nbx_path, component), json.dumps(marker, indent=2).encode("utf-8"))
            idx_payload["shards_dropped"] = True
            _atomic_write_bytes(idx_path, json.dumps(idx_payload, indent=2).encode("utf-8"))
            for shard in shards:
                shard.unlink()
            _log.info(f"[RuntimeQuant] dropped {len(shards)} extracted shard(s) for component={component!r}")
    except BlockingIOError:
        _log.warning(
            f"[RuntimeQuant] skipped --drop-original-weights for component={component!r}: "
            "component lock held by another process"
        )


def _drop_extracted_shards_safely(
    cdir: Path,
    fingerprint: str,
    mode: str,
    *,
    nbx_path: str,
    component: str,
    quantized_keys: List[str],
    native_cpu: Dict[str, torch.Tensor],
    torch_dtype_label: Optional[str] = None,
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
    idx_payload = {
        "version": 1,
        "component": component,
        "mode": mode,
        "quantized_keys": merged_q,
        "native_keys": list(merged_native.keys()),
        "nbx_path": str(nbx_path),
        "shards_dropped": False,
    }
    _atomic_write_bytes(idx_path, json.dumps(idx_payload, indent=2).encode("utf-8"))
    declared = _declared_component_tensors(nbx_path, component)
    if declared is not None and not declared.issubset(set(merged_q) | set(merged_native.keys())):
        _log.info(f"[RuntimeQuant] deferred --drop-original-weights for partial load of component={component!r}")
        return
    _unlink_shards_under_lock(idx_path, idx_payload, fingerprint, mode, nbx_path, component, torch_dtype_label)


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
    torch_dtype_label: Optional[str] = None,
) -> Dict[str, Union[torch.Tensor, QuantizedWeight]]:
    """Quantize eligible 2D linear weights on CPU with persistent NBXQ1 caching, then move to `device`. An int4 mode keeps a
    weight whose input columns do not divide by its group dense, as the Triton branch does."""
    t0 = time.perf_counter()
    norm_mode = validate_weight_quant_option(mode)
    if norm_mode == "none":
        raise ValueError(f"ZERO FALLBACK: quantize_loaded_linear_weights expects a quantized mode, got {mode!r}")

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
        if not (k in eligible_tids and isinstance(t, torch.Tensor) and t.ndim == 2 and t.is_floating_point()
                and (norm_mode == "int8" or t.shape[1] % INT4_GROUP_SIZE == 0)):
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
        _drop_extracted_shards_safely(cdir, fingerprint, norm_mode, nbx_path=nbx_path, component=component, quantized_keys=quantized_keys, native_cpu=native_cpu, torch_dtype_label=torch_dtype_label)
    return out


def eligible_linear_weight_ids(dag, mode: str = "int8") -> set:
    """Return linear-eligible weight IDs in both DAG (`param::...`) and loader key spaces. An int4 mode takes only the
    weights every GEMM reads as `W[N, K]` (through `aten::t` or `aten::linear`): its groups and rotation run along `K`."""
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
    as_k_by_n = {tid for tid, ops in consumers.items() if ops & {"aten::mm", "aten::addmm", "aten::matmul"}}
    for out_tid, src_tid in t_map.items():
        consumers.setdefault(src_tid, set()).update(consumers.get(out_tid, ()))
    allowed = {"aten::t", "aten::mm", "aten::addmm", "aten::matmul", "aten::linear"}
    eligible = set()
    for tid, ops in consumers.items():
        if mode != "int8" and tid in as_k_by_n:
            continue
        if tid.startswith("param::") and ops and ops.issubset(allowed):
            eligible.add(tid)
            eligible.add(tid[len("param::"):])
    return eligible


def _gemm_choice(device: str, dtype: torch.dtype, mode: str):
    """`fused_gemm_for` on one device. An int4 mode the device cannot run is refused by name: the PyTorch branch has no int4
    GEMM of its own."""
    spec, reason = fused_gemm_for(*device_gemm_facts(device), dtype, mode)
    if spec is None and mode != "int8":
        raise RuntimeError(f"ZERO FALLBACK: --quantize-weights={mode} runs on the PyTorch branch only through a fused "
                           f"int4 GEMM, and {device} has none: {reason}")
    return spec, reason


def _bind_fused_gemms(weights: Dict[str, Union[torch.Tensor, QuantizedWeight]], mode: str, dtype: torch.dtype) -> None:
    """Bind every quantized weight to the fused GEMM its device runs it with, in place, and say per device which one."""
    choices: Dict[str, tuple] = {}
    tally: Dict[str, List[int]] = {}
    for k, w in weights.items():
        if not isinstance(w, QuantizedWeight):
            continue
        dev = str(w.device)
        if dev not in choices:
            choices[dev], tally[dev] = _gemm_choice(dev, dtype, mode), [0, 0]
        weights[k] = bind_fused_gemm(w, choices[dev][0], dtype)
        tally[dev][0 if isinstance(weights[k], QuantizedWeight) else 1] += 1
    for dev, (spec, reason) in choices.items():
        kernel = f"aten::{spec.kernel}" if spec is not None else f"dequantized row tiles+aten::mm ({reason})"
        _log.info(f"[RuntimeQuant] gemm: mode={mode} device={dev} dtype={str(dtype).split('.')[-1]} kernel={kernel} "
                  f"weights={tally[dev][0]} dense_untileable={tally[dev][1]}")


def load_native_or_quantized(executor, read_fn, held_weights_fn, nbx_path: str, component: str,
                            shard_map, only, *, weight_loader_cls, torch_dtype, only_keys):
    """Load native weights via `quant_cache` when `--quantize-weights` is active, else normal path."""
    qmode = str(getattr(executor, "quantize_weights", "none") or "none")
    drop_orig = bool(getattr(executor, "drop_original_weights", False))
    if drop_orig and qmode == "none":
        raise ValueError("ZERO FALLBACK: --drop-original-weights requires --quantize-weights (e.g. int8)")
    if qmode == "none":
        with shared_component_lock(nbx_path, component):
            refuse_if_shards_dropped(nbx_path, component, requested_mode="none", requested_dtype=str(torch_dtype))
            return held_weights_fn(executor.host_held, lambda: read_fn("cpu"), executor.device) if (executor.host_held is not None and only is None) else read_fn(executor.device)
    if executor.host_held is not None:
        raise RuntimeError("ZERO FALLBACK: --quantize-weights is not supported with host_held pieces")
    _gemm_choice(str(executor.device), torch_dtype, qmode)     # an int4 mode the device cannot run refuses before any read
    fp = container_quant_fingerprint(nbx_path, component, torch_dtype)
    cdir = quant_cache_dir(fp)
    cached_full = _try_load_complete_quant_cache(
        cdir, fp, qmode, nbx_path=nbx_path, component=component, device=executor.device, shard_map=shard_map, only_keys=only_keys,
    )
    if cached_full is not None:
        if drop_orig:
            idx_path = cdir / "component_index.json"
            idx_payload = json.loads(idx_path.read_text(encoding="utf-8"))
            _unlink_shards_under_lock(idx_path, idx_payload, fp, qmode, nbx_path, component, str(torch_dtype))
        _bind_fused_gemms(cached_full, qmode, torch_dtype)
        return cached_full

    refuse_if_shards_dropped(nbx_path, component, requested_mode=qmode, requested_dtype=str(torch_dtype))
    eligible = eligible_linear_weight_ids(getattr(executor, "_dag", None), qmode)
    with shared_component_lock(nbx_path, component):
        with weight_loader_cls(nbx_path) as loader:
            raw_cpu = loader.load_component(component, "cpu", torch_dtype, only=only_keys)
    out = quantize_loaded_linear_weights(
        raw_cpu,
        eligible,
        qmode,
        device=executor.device,
        fingerprint=fp,
        shard_map=shard_map,
        drop_original_weights=drop_orig,
        nbx_path=nbx_path,
        component=component,
        torch_dtype_label=str(torch_dtype),
    )
    _bind_fused_gemms(out, qmode, torch_dtype)
    return out
