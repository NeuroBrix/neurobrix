"""Triton runtime weight quantization and persistent NBXQ1 caching via public `nbxtensor` API."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set, Tuple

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
import logging

_log = logging.getLogger("neurobrix.triton.runtime_quant")

_LINEAR_OP_NAMES = frozenset({"mm", "addmm", "matmul", "linear"})
_FLOAT_DTYPES = (DType.float16, DType.bfloat16, DType.float32)


def _quant_cache_root() -> Path:
    return engine_home() / "cache" / "quant"


def _weight_nbytes(tensor: Any) -> int:
    if isinstance(tensor, QuantizedWeight):
        return int(tensor.nbytes_total())
    if hasattr(tensor, "nbytes") and callable(tensor.nbytes):
        return int(tensor.nbytes())
    return int(getattr(tensor, "numel", lambda: 0)()) * 2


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
    eligible: Set[str] = set()
    for tid, ops in consumers.items():
        if tid.startswith("param::") and ops and ops.issubset(allowed):
            eligible.add(tid)
            eligible.add(tid[len("param::"):])
    return eligible


def _quant_fingerprint(
    model_name: str,
    component: str,
    mode: str,
    group_size: int,
    entries: Dict[str, Tensor],
) -> str:
    h = hashlib.sha256()
    h.update(f"triton|{model_name}|{component}|{mode}|{group_size}|NBXQ1\n".encode("utf-8"))
    for k in sorted(entries.keys()):
        t = entries[k]
        h.update(f"{k}:{tuple(int(d) for d in t.shape)}:{t._dtype.name}\n".encode("utf-8"))
    return h.hexdigest()[:24]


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
    eligible: Dict[str, Tensor] = {}
    for k, v in loaded_weights.items():
        if k not in linear_tids or not isinstance(v, Tensor):
            continue
        if v.ndim != 2 or v._dtype not in _FLOAT_DTYPES:
            continue
        if norm_mode in ("int4", "int4_hadamard") and int(v.shape[1]) % int(group_size) != 0:
            continue
        eligible[k] = v

    if not eligible:
        return loaded_weights, 0, 0.0

    fp = _quant_fingerprint(model_name, component, norm_mode, int(group_size), eligible)
    root = Path(cache_dir) if cache_dir is not None else (_quant_cache_root() / fp)
    manifest_path = root / "manifest.json"
    index_path = root / "weights_index.json"

    cached_index: Dict[str, str] = {}
    if manifest_path.is_file() and index_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format") == "NBXQ1" and manifest.get("mode") == norm_mode:
                cached_index = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            _log.warning(f"[RuntimeQuant] ignoring corrupt cache index in {root}: {exc}")
            cached_index = {}

    out_weights = dict(loaded_weights)
    n_quant = 0
    cache_hits = 0
    saved_bytes = 0
    quant_time_s = 0.0
    new_index: Dict[str, str] = dict(cached_index)
    root.mkdir(parents=True, exist_ok=True)

    for idx, k in enumerate(sorted(eligible.keys())):
        orig = eligible[k]
        orig_bytes = _weight_nbytes(orig)
        rel_name = cached_index.get(k)
        nbxq_path = (root / rel_name) if rel_name else (root / f"w_{idx:05d}.nbxq1")
        qw: Optional[QuantizedWeight] = None
        if rel_name and nbxq_path.is_file():
            try:
                qw = load_quantized_weight(nbxq_path, device=device)
                cache_hits += 1
            except Exception as exc:
                _log.warning(f"[RuntimeQuant] cache reload failed for {k}, re-quantizing: {exc}")
                qw = None
        if qw is None:
            tq = time.perf_counter()
            qw = quantize_weight_2d(orig, mode=norm_mode, group_size=int(group_size))
            quant_time_s += time.perf_counter() - tq
            save_quantized_weight(qw, nbxq_path)
            new_index[k] = nbxq_path.name

        out_weights[k] = qw
        n_quant += 1
        saved_bytes += max(0, orig_bytes - _weight_nbytes(qw))

    if cache_hits < n_quant:
        manifest_tmp = root / f"manifest.{os.getpid()}.tmp"
        index_tmp = root / f"weights_index.{os.getpid()}.tmp"
        manifest_tmp.write_text(
            json.dumps(
                {
                    "format": "NBXQ1",
                    "backend": "triton",
                    "mode": norm_mode,
                    "group_size": int(group_size),
                    "model": model_name,
                    "component": component,
                    "num_weights": n_quant,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        index_tmp.write_text(json.dumps(new_index, indent=2), encoding="utf-8")
        os.replace(index_tmp, index_path)
        os.replace(manifest_tmp, manifest_path)

    load_s = time.perf_counter() - t0
    _log.info(
        f"[RuntimeQuant] active: mode={norm_mode} quantized_tensors={n_quant} "
        f"cache_hits={cache_hits} saved_mb={saved_bytes / (1024 * 1024):.1f} "
        f"quant_time_s={quant_time_s:.3f} load_s={load_s:.3f}"
    )
    return out_weights, n_quant, quant_time_s


def resolve_triton_quantized_linear_op(op_name: str, fallback_func: Callable) -> Callable:
    """Wrap `fallback_func` for `mm`/`addmm`/`matmul`/`linear` to dispatch `QuantizedWeight` via `nbxtensor`."""
    if op_name in ("mm", "matmul"):
        def _quant_mm(a: Tensor, b: Any) -> Tensor:
            if isinstance(b, QuantizedWeight):
                return quantized_matmul(a, b)
            return fallback_func(a, b)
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
            if isinstance(w, QuantizedWeight):
                return quantized_linear(x, w, bias=bias)
            return fallback_func(x, w, bias)
        return _quant_linear

    raise ValueError(f"ZERO FALLBACK: unsupported quantized linear op {op_name!r}")
