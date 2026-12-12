"""Persistent NBXQ1 binary disk cache for runtime quantized weights (`int8`, `int4`, `int4_hadamard`).

Stores `.nbxq1` files persistently under `engine_home() / "cache" / "quant" / <fingerprint>`
keyed by container manifest/weights_index hash + compute dtype, and refuses 2-bit / shape mismatches.
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import struct
import time
from typing import Dict, Optional, Set, Union
import uuid

import torch

from neurobrix.core.paths import engine_home
from neurobrix.pytorch.core.dtype.runtime_quant import (
    QUANT_CACHE_MAGIC,
    QuantizedWeight,
    VALID_RUNTIME_QUANT_MODES,
    parse_weight_quant_mode,
    quantize_tensor,
)

_log = logging.getLogger(__name__)
_CODE_TO_MODE = {0: "none", 1: "int8", 2: "int4"}
_DTYPE_CODES = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.int8: 3,
    torch.uint8: 4,
}
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_CODES.items()}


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
        h.update(str(root).encode("utf-8"))
    return f"{root.name}_{component}_{h.hexdigest()[:16]}"


def cache_key_path(
    cache_dir: Union[str, os.PathLike],
    fingerprint: str,
    tensor_name: str,
    mode: str,
    *,
    group_size: int = 64,
    hadamard: bool = False,
) -> Path:
    """Return deterministic `.nbxq1` cache path for `(fingerprint, tensor_name, mode, ...)`."""
    norm_mode = str(mode).strip().lower()
    if norm_mode not in VALID_RUNTIME_QUANT_MODES:
        raise ValueError(
            f"ZERO FALLBACK: unsupported quant cache mode {mode!r} "
            f"(supported: {VALID_RUNTIME_QUANT_MODES}; 2-bit is explicitly refused)"
        )
    digest = hashlib.sha256(
        f"{fingerprint}|{tensor_name}|{norm_mode}|{int(group_size)}|{int(bool(hadamard))}".encode("utf-8")
    ).hexdigest()[:24]
    return Path(cache_dir) / f"{digest}.nbxq1"


def save_quantized_tensor(path: Union[str, os.PathLike], qw: QuantizedWeight) -> Path:
    """Atomically write `qw` in `NBXQ1` binary format to `path`."""
    if qw.mode not in VALID_RUNTIME_QUANT_MODES:
        raise ValueError(f"ZERO FALLBACK: unsupported quant mode {qw.mode!r}")
    if qw.orig_dtype not in _DTYPE_CODES or qw.data.dtype not in _DTYPE_CODES:
        raise ValueError(f"ZERO FALLBACK: unsupported dtype for NBXQ1 cache: {qw.orig_dtype} / {qw.data.dtype}")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = qw.header_bytes()
    data_cpu = qw.data.detach().cpu().contiguous()
    scale_cpu = qw.scale.detach().to(device="cpu", dtype=torch.float32).contiguous()
    data_raw = data_cpu.view(torch.uint8).numpy().tobytes()
    scale_raw = scale_cpu.numpy().tobytes()
    meta = struct.pack(
        "<BBQQ",
        _DTYPE_CODES[qw.orig_dtype],
        _DTYPE_CODES[data_cpu.dtype],
        len(data_raw),
        len(scale_raw),
    )

    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(header + meta + data_raw + scale_raw)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def load_quantized_tensor(path: Union[str, os.PathLike]) -> QuantizedWeight:
    """Load and validate an `NBXQ1` binary quantized weight from `path`."""
    blob = Path(path).read_bytes()
    if len(blob) < 11 or blob[:5] != QUANT_CACHE_MAGIC:
        raise ValueError(f"ZERO FALLBACK: invalid NBXQ1 header in {path}")

    _, version, mode_id, group_size, hadamard_flag, ndim = struct.unpack_from("<5sBBHBB", blob, 0)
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

    mode = _CODE_TO_MODE[mode_id]
    if mode == "none":
        data_tensor = data_flat.reshape(orig_shape)
        scale_tensor = scale_flat
    elif mode == "int8":
        last_dim = orig_shape[-1] if orig_shape else 1
        rows = data_flat.numel() // last_dim
        data_tensor = data_flat.reshape(rows, last_dim)
        scale_tensor = scale_flat.reshape(rows, 1)
    else:
        packed_cols = group_size // 2
        rows = data_flat.numel() // packed_cols
        data_tensor = data_flat.reshape(rows, packed_cols)
        scale_tensor = scale_flat.reshape(rows, 1)

    return QuantizedWeight(
        mode=mode,
        data=data_tensor,
        scale=scale_tensor,
        orig_shape=orig_shape,
        orig_dtype=orig_dtype,
        group_size=group_size,
        hadamard=bool(hadamard_flag),
    )


def _verify_cached_meta(cpath: Path, key: str, qw: QuantizedWeight, tensor: torch.Tensor) -> None:
    if qw.orig_shape != tuple(tensor.shape) or qw.orig_dtype != tensor.dtype:
        raise RuntimeError(
            f"ZERO FALLBACK: NBXQ1 cache mismatch for {key!r} ({cpath}): "
            f"cached=({qw.orig_shape}, {qw.orig_dtype}) vs loaded=({tuple(tensor.shape)}, {tensor.dtype})"
        )


def _try_load_from_nbxq1(
    keys,
    eligible_tids: Set[str],
    cdir: Path,
    fingerprint: str,
    base_mode: str,
    use_hadamard: bool,
    group_size: int,
    device: Union[str, torch.device],
    shard_map: Optional[dict],
) -> Optional[tuple]:
    """Return `(loaded_dict, n_quant, cache_hits, saved_bytes)` if ALL `keys` exist in NBXQ1."""
    if not keys or not cdir.is_dir():
        return None
    out: Dict[str, Union[torch.Tensor, QuantizedWeight]] = {}
    n_quant, cache_hits, saved_bytes = 0, 0, 0
    for k in keys:
        target_dev = shard_map.get(k, device) if shard_map else device
        if isinstance(target_dev, str) and not (target_dev == "cpu" or target_dev.startswith(("cuda", "mps"))):
            raise RuntimeError(f"ZERO FALLBACK: --quantize-weights does not support shard target {target_dev!r} for {k!r}")
        if k in eligible_tids:
            cpath = cache_key_path(cdir, fingerprint, k, base_mode, group_size=group_size, hadamard=use_hadamard)
            if not cpath.is_file():
                return None
            qw = load_quantized_tensor(cpath).to(target_dev)
            orig_bytes = 1
            for d in qw.orig_shape:
                orig_bytes *= int(d)
            orig_bytes *= int(torch.empty((), dtype=qw.orig_dtype).element_size())
            saved_bytes += max(0, orig_bytes - qw.nbytes_total())
            n_quant += 1
            cache_hits += 1
            out[k] = qw
        else:
            cpath = cache_key_path(cdir, fingerprint, k, "none", group_size=0, hadamard=False)
            if not cpath.is_file():
                return None
            qw = load_quantized_tensor(cpath)
            out[k] = qw.data.to(device=target_dev, dtype=qw.orig_dtype)
    return out, n_quant, cache_hits, saved_bytes


def _unlink_extracted_shards(nbx_path: str, component: str) -> int:
    """Unlink extracted `.safetensors`/`.bin` files in `nbx_path` cache dir; never touch symlinks or `.nbx` files."""
    root = Path(nbx_path)
    if root.is_symlink() or not root.is_dir():
        return 0
    comp_dir = root / "components" / component
    if not comp_dir.is_dir():
        return 0
    removed = 0
    for pat in ("*.safetensors", "*.bin"):
        for f in comp_dir.glob(pat):
            if f.is_file() and not f.is_symlink():
                f.unlink()
                removed += 1
    return removed


def quantize_loaded_linear_weights(
    loaded: Dict[str, torch.Tensor],
    eligible_tids: Set[str],
    mode: str,
    *,
    device: Union[str, torch.device],
    fingerprint: str,
    group_size: int = 64,
    shard_map: Optional[dict] = None,
    drop_original_weights: bool = False,
) -> Dict[str, Union[torch.Tensor, QuantizedWeight]]:
    """Quantize eligible 2D linear weights on CPU with persistent NBXQ1 caching, then move to `device`."""
    t0 = time.perf_counter()
    base_mode, use_hadamard = parse_weight_quant_mode(mode)
    if base_mode == "none":
        raise ValueError("ZERO FALLBACK: quantize_loaded_linear_weights called with mode=none")

    cdir = quant_cache_dir(fingerprint)
    cdir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Union[torch.Tensor, QuantizedWeight]] = {}
    n_quant, cache_hits, saved_bytes, quant_time_s = 0, 0, 0, 0.0

    for k, t in loaded.items():
        target_dev = shard_map.get(k, device) if shard_map else device
        if isinstance(target_dev, str) and not (target_dev == "cpu" or target_dev.startswith(("cuda", "mps"))):
            raise RuntimeError(f"ZERO FALLBACK: --quantize-weights does not support shard target {target_dev!r} for {k!r}")
        can_quant = (
            k in eligible_tids
            and isinstance(t, torch.Tensor)
            and t.ndim == 2
            and t.is_floating_point()
            and (base_mode == "int8" or int(t.shape[-1]) % group_size == 0)
        )
        if not can_quant:
            if drop_original_weights and isinstance(t, torch.Tensor) and t.dtype in _DTYPE_CODES:
                cpath = cache_key_path(cdir, fingerprint, k, "none", group_size=0, hadamard=False)
                if not cpath.is_file():
                    save_quantized_tensor(cpath, quantize_tensor(t, "none"))
            out[k] = t.to(target_dev) if isinstance(t, torch.Tensor) else t
            continue

        cpath = cache_key_path(cdir, fingerprint, k, base_mode, group_size=group_size, hadamard=use_hadamard)
        if cpath.is_file():
            qw = load_quantized_tensor(cpath)
            _verify_cached_meta(cpath, k, qw, t)
            cache_hits += 1
        else:
            tq = time.perf_counter()
            qw = quantize_tensor(t, base_mode, group_size=group_size, hadamard=use_hadamard)
            save_quantized_tensor(cpath, qw)
            quant_time_s += time.perf_counter() - tq
        qw_dev = qw.to(target_dev)
        saved_bytes += max(0, (int(t.numel()) * int(t.element_size())) - qw_dev.nbytes_total())
        n_quant += 1
        out[k] = qw_dev

    load_s = time.perf_counter() - t0
    _log.info(
        f"[RuntimeQuant] active: mode={mode} quantized_tensors={n_quant} "
        f"cache_hits={cache_hits} saved_mb={saved_bytes / (1024 * 1024):.1f} "
        f"quant_time_s={quant_time_s:.3f} load_s={load_s:.3f}"
    )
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
    if qmode == "none":
        return held_weights_fn(executor.host_held, lambda: read_fn("cpu"), executor.device) if (executor.host_held is not None and only is None) else read_fn(executor.device)
    if executor.host_held is not None:
        raise RuntimeError("ZERO FALLBACK: --quantize-weights is not supported with host_held pieces")
    drop_orig = bool(getattr(executor, "drop_original_weights", False))
    base_mode, use_hadamard = parse_weight_quant_mode(qmode)
    fp = container_quant_fingerprint(nbx_path, component, torch_dtype)
    eligible = eligible_linear_weight_ids(getattr(executor, "_dag", None))
    if drop_orig and only_keys:
        t0 = time.perf_counter()
        hit = _try_load_from_nbxq1(
            only_keys, eligible, quant_cache_dir(fp), fp, base_mode, use_hadamard, 64, executor.device, shard_map,
        )
        if hit is not None:
            out, n_quant, cache_hits, saved_bytes = hit
            load_s = time.perf_counter() - t0
            _log.info(
                f"[RuntimeQuant] active: mode={qmode} quantized_tensors={n_quant} "
                f"cache_hits={cache_hits} saved_mb={saved_bytes / (1024 * 1024):.1f} "
                f"quant_time_s=0.000 load_s={load_s:.3f}"
            )
            return out
    with weight_loader_cls(nbx_path) as loader:
        raw_cpu = loader.load_component(component, "cpu", torch_dtype, only=only_keys)
    out = quantize_loaded_linear_weights(
        raw_cpu, eligible, qmode, device=executor.device,
        fingerprint=fp, shard_map=shard_map, drop_original_weights=drop_orig,
    )
    if drop_orig:
        removed = _unlink_extracted_shards(nbx_path, component)
        if removed:
            _log.info(f"[RuntimeQuant] dropped {removed} extracted shard(s) for {component} after NBXQ1 cache write")
    return out
