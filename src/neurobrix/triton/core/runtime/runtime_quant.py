"""Triton runtime weight quantization and persistent NBXQ1 caching via public `nbxtensor` API."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set, Tuple

from nbxtensor.dtype import parse_dtype
from nbxtensor import (
    DType,
    QuantizedWeight,
    Tensor,
    load_quantized_weight,
    parse_weight_quant_mode,
    quantize_weight_2d,
    quantized_addmm,
    quantized_linear,
    quantized_matmul,
    save_quantized_weight,
)

from neurobrix.core.paths import engine_home
from neurobrix.core.state.price import validate_weight_quant_option

_log = logging.getLogger("neurobrix.triton.runtime_quant")

_FLOAT_DTYPES = (DType.float16, DType.bfloat16, DType.float32)


def _quant_cache_root() -> Path:
    return engine_home() / "cache" / "quant"


def _weight_nbytes(tensor: Any) -> int:
    if isinstance(tensor, QuantizedWeight):
        return int(tensor.nbytes_total())
    if hasattr(tensor, "nbytes") and callable(tensor.nbytes):
        return int(tensor.nbytes())
    return int(getattr(tensor, "numel", lambda: 0)()) * 2


def _is_eligible_linear(tensor: Any, norm_mode: str, group_size: int) -> bool:
    if not isinstance(tensor, Tensor) or tensor.ndim != 2:
        return False
    if parse_dtype(tensor.dtype) not in _FLOAT_DTYPES:
        return False
    if norm_mode in ("int4", "int4_hadamard") and int(tensor.shape[1]) % int(group_size) != 0:
        return False
    return True


def collect_linear_weight_ids(dag: Optional[dict]) -> Set[str]:
    """Return linear-eligible weight IDs in both DAG (`param::...`) and loader key spaces."""
    if not isinstance(dag, dict):
        return set()
    ops_raw = dag.get("ops_metadata") or dag.get("ops") or {}
    ops_iter = ops_raw.values() if isinstance(ops_raw, dict) else ops_raw
    consumers: Dict[str, Set[str]] = {}
    t_map: Dict[str, str] = {}
    for op_data in ops_iter:
        if not isinstance(op_data, dict):
            continue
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
    tensors_meta = dag.get("tensors") or {}
    eligible: Set[str] = set()
    for tid, ops in consumers.items():
        if tid.startswith("param::") and ops and ops.issubset(allowed):
            eligible.add(tid)
            eligible.add(tid[len("param::"):])
            wname = (tensors_meta.get(tid) or {}).get("weight_name") if isinstance(tensors_meta, dict) else None
            if wname:
                eligible.add(str(wname))
    return eligible


def collect_pretransposed_linear_ids(dag: Optional[dict]) -> Set[str]:
    """Return linear weight names consumed exclusively via `aten::t` (so caching pretransposed avoids duplicate VRAM)."""
    if not isinstance(dag, dict):
        return set()
    ops_raw = dag.get("ops_metadata") or dag.get("ops") or {}
    ops_iter = ops_raw.values() if isinstance(ops_raw, dict) else ops_raw
    consumers: Dict[str, Set[str]] = {}
    for op_data in ops_iter:
        if not isinstance(op_data, dict):
            continue
        op_type = str(op_data.get("op_type") or "").replace("aten.", "aten::")
        for tid in (op_data.get("input_tensor_ids") or []):
            consumers.setdefault(tid, set()).add(op_type)
    tensors_meta = dag.get("tensors") or {}
    out: Set[str] = set()
    for tid, ops in consumers.items():
        if tid.startswith("param::") and ops == {"aten::t"}:
            bare = tid[len("param::"):]
            out.add(bare)
            for pfx in ("model.", "encoder."):
                if bare.startswith(pfx):
                    out.add(bare[len(pfx):])
            wname = (tensors_meta.get(tid) or {}).get("weight_name") if isinstance(tensors_meta, dict) else None
            if wname:
                out.add(str(wname))
    return out


def _quant_fingerprint(
    model_name: str, component: str, mode: str, group_size: int, entries: Dict[str, Tensor]
) -> str:
    h = hashlib.sha256()
    h.update(f"triton|{model_name}|{component}|{mode}|{group_size}|NBXQ1-PT1\n".encode("utf-8"))
    for k in sorted(entries.keys()):
        t = entries[k]
        dt_s = parse_dtype(t.dtype).name
        h.update(f"{k}:{tuple(int(d) for d in t.shape)}:{dt_s}\n".encode("utf-8"))
    return h.hexdigest()[:24]


def _fingerprint_from_index(
    model_name: str,
    component: str,
    mode: str,
    group_size: int,
    compute_dtype_name: str,
    keys: Set[str],
    index_tensors: Optional[dict],
) -> Optional[str]:
    if not isinstance(index_tensors, dict):
        return None
    h = hashlib.sha256()
    h.update(f"triton|{model_name}|{component}|{mode}|{group_size}|{compute_dtype_name}|NBXQ1-PT1\n".encode("utf-8"))
    for k in sorted(keys):
        info = index_tensors.get(k)
        if not isinstance(info, dict):
            return None
        shape = tuple(int(d) for d in (info.get("shape") or ()))
        dt_s = info.get("dtype", "")
        h.update(f"{k}:{shape}:{dt_s}\n".encode("utf-8"))
    return h.hexdigest()[:24]


def _write_nbxq1_manifest(
    root: Path,
    norm_mode: str,
    group_size: int,
    compute_dtype_name: str,
    model_name: str,
    component: str,
    n_quant: int,
    saved_bytes: int,
    new_index: Dict[str, str],
) -> None:
    manifest_tmp = root / f"manifest.{os.getpid()}.tmp"
    index_tmp = root / f"weights_index.{os.getpid()}.tmp"
    manifest_tmp.write_text(
        json.dumps(
            {
                "format": "NBXQ1",
                "backend": "triton",
                "mode": norm_mode,
                "group_size": int(group_size),
                "compute_dtype": compute_dtype_name,
                "model": model_name,
                "component": component,
                "num_weights": n_quant,
                "saved_bytes": saved_bytes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    index_tmp.write_text(json.dumps(new_index, indent=2), encoding="utf-8")
    os.replace(index_tmp, root / "weights_index.json")
    os.replace(manifest_tmp, root / "manifest.json")


def _read_cached_index(root: Path, norm_mode: str, group_size: int) -> Tuple[Dict[str, str], int]:
    manifest_path = root / "manifest.json"
    index_path = root / "weights_index.json"
    if not (manifest_path.is_file() and index_path.is_file()):
        return {}, 0
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("format") == "NBXQ1"
            and manifest.get("mode") == norm_mode
            and int(manifest.get("group_size", group_size)) == int(group_size)
        ):
            return json.loads(index_path.read_text(encoding="utf-8")), int(manifest.get("saved_bytes", 0))
    except Exception as exc:
        _log.warning(f"[RuntimeQuant] ignoring corrupt cache index in {root}: {exc}")
    return {}, 0


def _try_warm_nbxq1_load(
    root: Path,
    norm_mode: str,
    group_size: int,
    dev_str: str,
    only_quant: Set[str],
    nbx_path: str,
    component: str,
    device_idx: int,
    compute_dtype: DType,
    krsc: Optional[Set[str]],
    load_fn: Callable,
    t0: float,
    shard_map: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[Dict[str, Any], int, float]]:
    cached_index, saved_bytes = _read_cached_index(root, norm_mode, group_size)
    if not cached_index or not all((root / rel).is_file() for rel in cached_index.values()):
        return None
    try:
        out_weights: Dict[str, Any] = {
            k: load_quantized_weight(root / rel, device=dev_str) for k, rel in cached_index.items()
        }
        remaining = set(only_quant) - set(cached_index.keys())
        if remaining:
            out_weights.update(load_fn(nbx_path, component, device_idx, compute_dtype, shard_map=shard_map, only=remaining, krsc=krsc))
        _log.info(
            f"[RuntimeQuant] active: mode={norm_mode} quantized_tensors={len(cached_index)} "
            f"cache_hits={len(cached_index)} saved_mb={saved_bytes / (1024 * 1024):.1f} "
            f"quant_time_s=0.000 load_s={time.perf_counter() - t0:.3f}"
        )
        return out_weights, len(cached_index), 0.0
    except Exception as exc:
        _log.warning(f"[RuntimeQuant] warm cache reload failed in {root}, re-quantizing: {exc}")
        return None


def _quantize_entry_to_cache(
    orig: Tensor,
    nbxq_path: Path,
    norm_mode: str,
    group_size: int,
    dev_str: str,
    pretranspose: bool = False,
) -> Tuple[QuantizedWeight, int, float]:
    orig_bytes = _weight_nbytes(orig)
    tq = time.perf_counter()
    qw = quantize_weight_2d(orig, mode=norm_mode, group_size=int(group_size))
    if pretranspose:
        qw = qw.with_pretransposed(True)
    qt = time.perf_counter() - tq
    save_quantized_weight(qw, nbxq_path)
    if str(getattr(orig, "device", "")).startswith("cpu"):
        del qw
        qw = load_quantized_weight(nbxq_path, device=dev_str)
    return qw, max(0, orig_bytes - _weight_nbytes(qw)), qt


def quantize_loaded_linear_weights_triton(
    loaded_weights: Dict[str, Any],
    dag: Optional[dict],
    mode: str,
    *,
    device: str,
    model_name: str = "",
    component: str = "",
    group_size: int = 64,
    cache_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], int, float]:
    """Quantize eligible 2D linear weights via `nbxtensor` public API with persistent NBXQ1 caching."""
    t0 = time.perf_counter()
    norm_mode = validate_weight_quant_option(mode, execution_mode="triton")
    if norm_mode == "none":
        return loaded_weights, 0, 0.0
    parse_weight_quant_mode(norm_mode)

    linear_tids = collect_linear_weight_ids(dag) if dag else set(loaded_weights.keys())
    eligible = {
        k: v for k, v in loaded_weights.items()
        if k in linear_tids and _is_eligible_linear(v, norm_mode, int(group_size))
    }
    if not eligible:
        return loaded_weights, 0, 0.0

    fp = _quant_fingerprint(model_name, component, norm_mode, int(group_size), eligible)
    root = Path(cache_dir) if cache_dir is not None else (_quant_cache_root() / fp)
    root.mkdir(parents=True, exist_ok=True)
    cached_index, _ = _read_cached_index(root, norm_mode, int(group_size))

    out_weights = dict(loaded_weights)
    new_index: Dict[str, str] = dict(cached_index)
    n_quant, cache_hits, saved_bytes, quant_time_s = 0, 0, 0, 0.0

    for idx, k in enumerate(sorted(eligible.keys())):
        orig = eligible[k]
        rel = cached_index.get(k)
        nbxq_path = (root / rel) if rel else (root / f"w_{idx:05d}.nbxq1")
        qw: Optional[QuantizedWeight] = None
        if rel and nbxq_path.is_file():
            try:
                qw = load_quantized_weight(nbxq_path, device=device)
                cache_hits += 1
            except Exception as exc:
                _log.warning(f"[RuntimeQuant] cache reload failed for {k}: {exc}")
        if qw is None:
            qw, saved, qt = _quantize_entry_to_cache(orig, nbxq_path, norm_mode, int(group_size), device)
            quant_time_s += qt
            new_index[k] = nbxq_path.name
        else:
            saved = max(0, _weight_nbytes(orig) - _weight_nbytes(qw))
        out_weights[k] = qw
        n_quant += 1
        saved_bytes += saved

    if cache_hits < n_quant:
        _write_nbxq1_manifest(root, norm_mode, int(group_size), "float16", model_name, component, n_quant, saved_bytes, new_index)

    _log.info(
        f"[RuntimeQuant] active: mode={norm_mode} quantized_tensors={n_quant} "
        f"cache_hits={cache_hits} saved_mb={saved_bytes / (1024 * 1024):.1f} "
        f"quant_time_s={quant_time_s:.3f} load_s={time.perf_counter() - t0:.3f}"
    )
    return out_weights, n_quant, quant_time_s


def _partition_cpu_loaded(
    loaded_q: Dict[str, Any], norm_mode: str, group_size: int, dev_str: str
) -> Tuple[Dict[str, Tensor], Dict[str, Any], Any]:
    arenas = loaded_q.pop("_arenas", None)
    eligible: Dict[str, Tensor] = {}
    passthrough: Dict[str, Any] = {}
    for k in sorted(list(loaded_q.keys())):
        v = loaded_q.pop(k)
        if _is_eligible_linear(v, norm_mode, group_size):
            eligible[k] = v
        elif isinstance(v, Tensor) and str(getattr(v, "device", "")).startswith("cpu"):
            passthrough[k] = Tensor.from_numpy(v.numpy(), device=dev_str)
            del v
        else:
            passthrough[k] = v
    loaded_q.clear()
    return eligible, passthrough, arenas


def _quantize_eligible_map(
    eligible: Dict[str, Tensor],
    out_weights: Dict[str, Any],
    root: Path,
    norm_mode: str,
    group_size: int,
    compute_dtype_name: str,
    model_name: str,
    component: str,
    dev_str: str,
    pretrans_keys: Optional[Set[str]] = None,
) -> Tuple[int, int, float]:
    root.mkdir(parents=True, exist_ok=True)
    new_index: Dict[str, str] = {}
    n_quant, saved_bytes, quant_time_s = 0, 0, 0.0
    for idx, k in enumerate(sorted(eligible.keys())):
        orig = eligible.pop(k)
        nbxq_path = root / f"w_{idx:05d}.nbxq1"
        qw, saved, qt = _quantize_entry_to_cache(orig, nbxq_path, norm_mode, group_size, dev_str, pretranspose=bool(pretrans_keys and k in pretrans_keys))
        del orig
        out_weights[k] = qw
        new_index[k] = nbxq_path.name
        n_quant += 1
        saved_bytes += saved
        quant_time_s += qt
    _write_nbxq1_manifest(root, norm_mode, group_size, compute_dtype_name, model_name, component, n_quant, saved_bytes, new_index)
    return n_quant, saved_bytes, quant_time_s


def load_or_quantize_triton_linear_weights(
    nbx_path: str,
    component: str,
    device_idx: int,
    compute_dtype: DType,
    only_quant: Set[str],
    mode: str,
    *,
    model_name: str = "",
    group_size: int = 64,
    cache_dir: Optional[Path] = None,
    krsc: Optional[Set[str]] = None,
    load_fn: Optional[Callable] = None,
    shard_map: Optional[Dict[str, str]] = None,
    pretrans_keys: Optional[Set[str]] = None,
) -> Tuple[Dict[str, Any], int, float]:
    """Load cached NBXQ1 weights directly to GPU or quantize via CPU staging without keeping dense FP16 on GPU."""
    t0 = time.perf_counter()
    norm_mode = validate_weight_quant_option(mode, execution_mode="triton")
    if norm_mode == "none":
        return {}, 0, 0.0
    parse_weight_quant_mode(norm_mode)
    if not only_quant:
        raise RuntimeError(f"ZERO FALLBACK: --quantize-weights {norm_mode} matched 0 linear weights in '{component}'")

    if load_fn is None:
        from neurobrix.triton.weight_loader import load_component_weights
        load_fn = load_component_weights
    from neurobrix.nbx.weight_presence import read_weights_index

    from nbxtensor.backend.runtime import gpu_backend
    dev_str = f"{gpu_backend()}:{device_idx}"
    index_tensors = read_weights_index(component, Path(nbx_path) / "components" / component)
    fp = _fingerprint_from_index(
        model_name, component, norm_mode, int(group_size), compute_dtype.name, only_quant, index_tensors
    )
    if fp is not None:
        warm = _try_warm_nbxq1_load(
            Path(cache_dir) if cache_dir is not None else (_quant_cache_root() / fp),
            norm_mode, int(group_size), dev_str, only_quant, nbx_path, component, device_idx, compute_dtype, krsc, load_fn, t0, shard_map=shard_map
        )
        if warm is not None:
            return warm

    loaded_q = load_fn(
        nbx_path, component, device_idx, compute_dtype, shard_map={"__all__": "cpu"}, only=only_quant, krsc=krsc
    )
    eligible, out_weights, kept_arenas = _partition_cpu_loaded(loaded_q, norm_mode, int(group_size), dev_str)
    if not eligible:
        del kept_arenas
        raise RuntimeError(f"ZERO FALLBACK: --quantize-weights {norm_mode} found 0 eligible 2D linear weights in '{component}'")

    if fp is None:
        fp = _quant_fingerprint(model_name, component, norm_mode, int(group_size), eligible)
    root = Path(cache_dir) if cache_dir is not None else (_quant_cache_root() / fp)
    n_quant, saved_bytes, quant_time_s = _quantize_eligible_map(
        eligible, out_weights, root, norm_mode, int(group_size), compute_dtype.name, model_name, component, dev_str, pretrans_keys=pretrans_keys
    )
    del kept_arenas
    _log.info(
        f"[RuntimeQuant] active: mode={norm_mode} quantized_tensors={n_quant} "
        f"cache_hits=0 saved_mb={saved_bytes / (1024 * 1024):.1f} "
        f"quant_time_s={quant_time_s:.3f} load_s={time.perf_counter() - t0:.3f}"
    )
    return out_weights, n_quant, quant_time_s


def load_triton_weights_split(
    quantize_weights: str,
    dag: Optional[dict],
    model_name: str,
    consumed_fn: Callable,
    nbx_path: str,
    component: str,
    device_idx: int,
    compute_dtype: Any,
    only: Optional[Set[str]],
    krsc: Optional[Set[str]],
    load_fn: Callable,
    shard_map: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load non-linear weights onto GPU and quantized linear weights via NBXQ1/CPU staging."""
    qw_mode = str(quantize_weights or "none").strip().lower()
    lin_ids = collect_linear_weight_ids(dag)
    lin_bare = {lid for lid in lin_ids if not lid.startswith("param::")}
    lin_stripped = set(lin_bare)
    for lid in lin_bare:
        for pfx in ("model.", "encoder."):
            if lid.startswith(pfx):
                lin_stripped.add(lid[len(pfx):])
    if only is not None:
        only_quant = {k for k in only if k in lin_stripped}
    else:
        raw_quant = consumed_fn(lin_ids, nbx_path, component)
        only_quant = {k for k in (raw_quant or ()) if k in lin_stripped}
    only_dense = (set(only) - only_quant) if only is not None else None
    loaded = (
        load_fn(nbx_path, component, device_idx, compute_dtype, shard_map=shard_map, only=only_dense, krsc=krsc)
        if (only_dense is None or len(only_dense) > 0)
        else {}
    )
    pretrans_keys = collect_pretransposed_linear_ids(dag)
    q_weights, _, _ = load_or_quantize_triton_linear_weights(
        nbx_path, component, device_idx, compute_dtype, only_quant, qw_mode,
        model_name=str(model_name or ""), krsc=krsc, load_fn=load_fn, shard_map=shard_map, pretrans_keys=pretrans_keys,
    )
    return loaded, q_weights


def resolve_triton_quantized_linear_op(op_name: str, fallback_func: Callable) -> Callable:
    """Wrap `fallback_func` for `mm`/`addmm`/`matmul`/`linear` to dispatch `QuantizedWeight` via `nbxtensor`."""
    if op_name in ("mm", "matmul"):
        def _quant_mm(a: Tensor, b: Any) -> Tensor:
            return quantized_matmul(a, b) if isinstance(b, QuantizedWeight) else fallback_func(a, b)
        return _quant_mm
    if op_name == "addmm":
        def _quant_addmm(bias: Tensor, a: Tensor, b: Any, *, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
            if isinstance(b, QuantizedWeight):
                if float(beta) != 1.0 or float(alpha) != 1.0:
                    raise ValueError(f"ZERO FALLBACK: quantized_addmm requires alpha=1, beta=1 (got {alpha}, {beta})")
                return quantized_addmm(bias, a, b)
            return fallback_func(bias, a, b, beta=beta, alpha=alpha)
        return _quant_addmm
    if op_name == "linear":
        def _quant_linear(x: Tensor, w: Any, bias: Optional[Tensor] = None) -> Tensor:
            return quantized_linear(x, w, bias=bias) if isinstance(w, QuantizedWeight) else fallback_func(x, w, bias)
        return _quant_linear
    raise ValueError(f"ZERO FALLBACK: unsupported quantized linear op {op_name!r}")


def maybe_wrap_quantized_op(enabled: bool, op_name: str, fallback_func: Callable) -> Callable:
    """Return quantized linear wrapper when `enabled` and `op_name` is a linear op."""
    if enabled and op_name in ("mm", "addmm", "matmul", "linear"):
        return resolve_triton_quantized_linear_op(op_name, fallback_func)
    return fallback_func


def apply_runtime_quant_triton(
    weights: Dict[str, Any],
    quant_weights: Dict[str, Any],
    qw_mode: str,
    dag: Optional[dict],
    device: str,
    model_name: str,
    component: str,
    join_fn: Callable,
) -> Dict[str, Any]:
    """Merge pre-quantized weights or quantize loaded weights in place."""
    if quant_weights:
        weights.update(join_fn(weights, quant_weights))
        return weights
    if qw_mode != "none":
        weights, _, _ = quantize_loaded_linear_weights_triton(
            weights, dag, qw_mode, device=device, model_name=model_name, component=component,
        )
    return weights


def wrap_compiled_op(dtype_engine: Any, use_quantized: bool, bare_name: str, func: Callable, op_uid: str, op_data: dict) -> Callable:
    """Wrap compiled op with dtype engine and optional quantized linear dispatch."""
    wrapped = dtype_engine.wrap_op(bare_name, func, op_uid=op_uid, op_record=op_data)
    return maybe_wrap_quantized_op(use_quantized, bare_name, wrapped)


def load_triton_component_or_quant(
    qw_mode: str,
    dag: Optional[dict],
    model_name: str,
    consumed_fn: Callable,
    nbx_path: str,
    component: str,
    device_idx: int,
    compute_dtype: Any,
    shard_map: Optional[Dict[str, str]],
    only: Optional[Set[str]],
    krsc: Optional[Set[str]],
    load_fn: Callable,
    join_fn: Callable,
) -> Dict[str, Any]:
    """Load component weights on GPU, splitting quantized linear weights when enabled."""
    is_cpu_offload = bool(shard_map) and all(str(v).lower() == "cpu" for v in shard_map.values())
    if qw_mode != "none" and not is_cpu_offload:
        loaded, qw = load_triton_weights_split(qw_mode, dag, model_name, consumed_fn, nbx_path, component, device_idx, compute_dtype, only, krsc, load_fn, shard_map=shard_map)
        loaded.update(join_fn(loaded, qw))
        return loaded
    return load_fn(nbx_path, component, device_idx, compute_dtype, shard_map=shard_map, only=only, krsc=krsc)
