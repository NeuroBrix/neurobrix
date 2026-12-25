"""Triton runtime weight quantization and persistent NBXQ1 caching via public `nbxtensor` API."""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import nbxtensor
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
from nbxtensor.device import gpu_backend
from nbxtensor.dtype import parse_dtype

from neurobrix.core.state.price import validate_weight_quant_option
from neurobrix.core.state.quant_cache_layout import (
    quant_cache_root,
    atomic_write_bytes,
    drop_pin_is_live,
    fsync_cache_dir,
    quant_cache_lock,
    read_dropped_marker,
    refuse_drop_without_posix_locks,
    refuse_if_shards_dropped,
    shared_component_lock,
    triton_quant_cache_limits,
    unlink_extracted_shards_under_lock,
    write_drop_pin,
)

_log = logging.getLogger("neurobrix.triton.runtime_quant")

QUANTIZABLE_DTYPES = (DType.float16, DType.bfloat16, DType.float32)


def _quant_cache_root() -> Path:
    return quant_cache_root("triton")


def default_group_size() -> int:
    return int(inspect.signature(quantize_weight_2d).parameters["group_size"].default)


def _library_quant_format_tag() -> str:
    return f"nbxtensor:{nbxtensor.__version__}:pt1"


def triton_tensor_nbytes(tensor: Any) -> int:
    """Return byte size for either a `QuantizedWeight` or a dense `Tensor`."""
    if isinstance(tensor, QuantizedWeight):
        return int(tensor.nbytes_total())
    return int(tensor.nbytes())


def _is_eligible_linear(tensor: Any, norm_mode: str, group_size: int) -> bool:
    if not isinstance(tensor, Tensor) or tensor.ndim != 2:
        return False
    if parse_dtype(tensor.dtype) not in QUANTIZABLE_DTYPES:
        return False
    if norm_mode in ("int4", "int4_hadamard") and int(tensor.shape[1]) % int(group_size) != 0:
        return False
    return True


def _require_dag(dag: Optional[dict], norm_mode: str) -> dict:
    if not isinstance(dag, dict):
        raise RuntimeError(f"ZERO FALLBACK: --quantize-weights={norm_mode} requires a compiled DAG")
    return dag


#: the operand position a GEMM reads its weight at as `x @ W.T` once that weight is transposed (`aten::t`, or stamped
#: `pretransposed` by the compile that removed the transpose); `aten::linear` reads it there untransposed
_RIGHT_OPERAND = {"aten::mm": 1, "aten::matmul": 1, "aten::addmm": 2,
                  "custom::mm_epilogue": 1, "custom::addmm_epilogue": 2}


def _operands(op_data: dict) -> List[Tuple[int, str]]:
    """The op's tensor operands with their positions: the recorded args' (each arg one position), else the input ids';
    an input id the args do not carry has no known position (-1)."""
    args = (op_data.get("attributes") or {}).get("args") or []
    out = [(i, a["tensor_id"]) for i, a in enumerate(args)
           if isinstance(a, dict) and a.get("type") == "tensor" and a.get("tensor_id")]
    in_tids = list(op_data.get("input_tensor_ids") or [])
    if not out:
        return list(enumerate(in_tids))
    seen = {tid for _, tid in out}
    return out + [(-1, tid) for tid in in_tids if tid not in seen]


def collect_linear_weight_ids(dag: Optional[dict]) -> Set[str]:
    """Return linear-eligible weight IDs in both DAG (`param::...`) and loader key spaces: a parameter every use of
    which reads it as a linear's weight, the product the quantized GEMM forms (`x @ W.T`): `aten::linear` at position
    1, an `aten::t` whose every output is a GEMM's right operand, or a GEMM's right operand directly when the tensor
    record says `pretransposed`. A left operand, or an untransposed right one, would be run transposed: never quantized;
    nor a weight the graph returns (`output_tensor_ids`), itself or through its transpose: the compile keeps a returned
    transpose (`compiled_sequence._eliminate_weight_transpose_ops`), which cannot run on a quantized weight."""
    if not isinstance(dag, dict):
        return set()
    ops_raw = dag.get("ops") or {}
    ops_iter = ops_raw.values() if isinstance(ops_raw, dict) else ops_raw
    tensors_meta = dag.get("tensors") or {}
    tensors_meta = tensors_meta if isinstance(tensors_meta, dict) else {}
    returned = set(dag.get("output_tensor_ids") or ())
    uses: Dict[str, List[Tuple[str, int, Tuple[str, ...]]]] = {}
    for op_data in ops_iter:
        if not isinstance(op_data, dict):
            continue
        op_type = str(op_data.get("op_type") or "").replace("aten.", "aten::")
        outs = tuple(op_data.get("output_tensor_ids") or ())
        for pos, tid in _operands(op_data):
            uses.setdefault(tid, []).append((op_type, pos, outs))

    def _right(op_type: str, pos: int) -> bool:
        return _RIGHT_OPERAND.get(op_type) == pos

    def _as_weight(tid: str, op_type: str, pos: int, outs: Tuple[str, ...]) -> bool:
        if op_type == "aten::linear":
            return pos == 1
        if op_type == "aten::t":
            return returned.isdisjoint(outs) and all(_right(o, p) for out in outs for o, p, _ in uses.get(out, ()))
        return _right(op_type, pos) and bool((tensors_meta.get(tid) or {}).get("pretransposed"))

    eligible: Set[str] = set()
    for tid, tid_uses in uses.items():
        if tid.startswith("param::") and tid not in returned and all(_as_weight(tid, *u) for u in tid_uses):
            eligible.add(tid)
            eligible.add(tid[len("param::"):])
            wname = (tensors_meta.get(tid) or {}).get("weight_name")
            if wname:
                eligible.add(str(wname))
    return eligible


def collect_pretransposed_linear_ids(dag: Optional[dict], component: str = "") -> Set[str]:
    """Return linear weight names consumed exclusively via `aten::t`."""
    if not isinstance(dag, dict):
        return set()
    ops_raw = dag.get("ops") or {}
    ops_iter = ops_raw.values() if isinstance(ops_raw, dict) else ops_raw
    consumers: Dict[str, Set[str]] = {}
    for op_data in ops_iter:
        if not isinstance(op_data, dict):
            continue
        op_type = str(op_data.get("op_type") or "").replace("aten.", "aten::")
        for tid in (op_data.get("input_tensor_ids") or []):
            consumers.setdefault(tid, set()).add(op_type)
    tensors_meta = dag.get("tensors") or {}
    comp_pfx = f"{component}." if component else ""
    out: Set[str] = set()
    for tid, ops in consumers.items():
        if tid.startswith("param::") and ops == {"aten::t"}:
            bare = tid[len("param::"):]
            out.add(bare)
            if comp_pfx and bare.startswith(comp_pfx):
                out.add(bare[len(comp_pfx):])
            wname = (tensors_meta.get(tid) or {}).get("weight_name") if isinstance(tensors_meta, dict) else None
            if wname:
                out.add(str(wname))
    return out


def _load_shard_digest_cache(cache_file: Path) -> Dict[str, dict]:
    if not cache_file.is_file():
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_shard_digest_cache(cache_file: Path, updates: Dict[str, dict]) -> None:
    with quant_cache_lock(cache_file.parent, "triton", exclusive=True):
        merged = _load_shard_digest_cache(cache_file)
        merged.update(updates)
        tmp = cache_file.parent / f".shard_digests.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(merged, sort_keys=True), encoding="utf-8")
        os.replace(tmp, cache_file)


def _stat_entry_is_fresh(cached: Any, st: os.stat_result) -> bool:
    if not isinstance(cached, dict) or not isinstance(cached.get("sha256"), str):
        return False
    if (
        cached.get("size") != st.st_size
        or cached.get("mtime_ns") != st.st_mtime_ns
        or cached.get("ctime_ns") != st.st_ctime_ns
        or cached.get("ino") != st.st_ino
    ):
        return False
    hashed_at_ns = cached.get("hashed_at_ns")
    if not isinstance(hashed_at_ns, int):
        return False
    racy_cutoff = hashed_at_ns - 10_000_000
    return st.st_mtime_ns < racy_cutoff and st.st_ctime_ns < racy_cutoff


def _hash_shard_with_stat_cache(shard_path: Path, stat_cache: Dict[str, dict]) -> Tuple[int, str, bool]:
    st = shard_path.stat()
    cache_key = str(shard_path.resolve())
    cached = stat_cache.get(cache_key)
    if _stat_entry_is_fresh(cached, st):
        return st.st_size, cached["sha256"], False
    hashed_at_ns = time.time_ns()
    sh = hashlib.sha256()
    with shard_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            sh.update(chunk)
    shard_hex = sh.hexdigest()
    stat_cache[cache_key] = {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "ctime_ns": st.st_ctime_ns,
        "ino": st.st_ino,
        "hashed_at_ns": hashed_at_ns,
        "sha256": shard_hex,
    }
    return st.st_size, shard_hex, True


def _shard_content_digest(nbx_path: str, component: str, index_tensors: dict, keys: Set[str]) -> str:
    h = hashlib.sha256()
    weights_dir = Path(nbx_path) / "components" / component / "weights"
    cache_file = _quant_cache_root() / ".shard_digests.json"
    stat_cache = _load_shard_digest_cache(cache_file)
    cache_dirty = False
    seen_shards: Set[str] = set()
    for k in sorted(keys):
        info = index_tensors.get(k) or {}
        shard_name = info.get("shard") or info.get("file") or ""
        if shard_name and shard_name not in seen_shards:
            seen_shards.add(shard_name)
            shard_path = weights_dir / shard_name
            if shard_path.is_file():
                sz, shard_hex, dirty = _hash_shard_with_stat_cache(shard_path, stat_cache)
                cache_dirty = cache_dirty or dirty
                h.update(f"shard:{shard_name}:{sz}:{shard_hex}".encode("utf-8"))
                continue
        h.update(json.dumps(info, sort_keys=True).encode("utf-8"))
    if cache_dirty:
        updates = {k: v for k, v in stat_cache.items() if isinstance(v, dict)}
        _save_shard_digest_cache(cache_file, updates)
    return h.hexdigest()[:16]


def _quant_fingerprint(
    model_name: str,
    component: str,
    mode: str,
    group_size: int,
    compute_dtype_name: str,
    entries: Dict[str, Tensor],
) -> str:
    h = hashlib.sha256()
    fmt_tag = _library_quant_format_tag()
    h.update(f"triton|{model_name}|{component}|{mode}|{group_size}|{compute_dtype_name}|{fmt_tag}\n".encode("utf-8"))
    for k in sorted(entries.keys()):
        t = entries[k]
        dt_s = parse_dtype(t.dtype).name
        h.update(f"{k}:{tuple(int(d) for d in t.shape)}:{dt_s}\n".encode("utf-8"))
    return h.hexdigest()[:24]


def _fingerprint_from_index(
    model_name: str,
    nbx_path: str,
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
    fmt_tag = _library_quant_format_tag()
    shard_sig = _shard_content_digest(nbx_path, component, index_tensors, keys)
    h.update(
        f"triton|{model_name}|{nbx_path}|{component}|{mode}|{group_size}|{compute_dtype_name}|{fmt_tag}|{shard_sig}\n".encode(
            "utf-8"
        )
    )
    for k in sorted(keys):
        info = index_tensors.get(k)
        if not isinstance(info, dict):
            return None
        shape = tuple(int(d) for d in (info.get("shape") or ()))
        dt_s = info.get("dtype", "")
        h.update(f"{k}:{shape}:{dt_s}\n".encode("utf-8"))
    return h.hexdigest()[:24]


def _evict_quant_cache(cache_root: Path, *, keep_dir: Optional[Path] = None) -> None:
    max_entries, max_bytes = triton_quant_cache_limits()
    if not cache_root.is_dir():
        return
    with quant_cache_lock(cache_root, "triton", exclusive=True):
        dirs = [d for d in cache_root.iterdir() if d.is_dir()]
        sized = []
        total_bytes = 0
        for d in dirs:
            d_bytes = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            total_bytes += d_bytes
            sized.append((d.stat().st_mtime, d, d_bytes))
        sized.sort(key=lambda item: item[0])
        remaining = len(sized)
        for _mtime, d, d_bytes in sized:
            entries_ok = remaining <= max_entries
            bytes_ok = total_bytes <= max_bytes
            if entries_ok and bytes_ok:
                break
            if keep_dir is not None and d.resolve() == keep_dir.resolve():
                continue
            if drop_pin_is_live(d):            # a dropped component's only copy of its weights
                continue
            shutil.rmtree(d)
            remaining -= 1
            total_bytes -= d_bytes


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
    nbx_path: str = "",
) -> None:
    manifest_tmp = root / f"manifest.{os.getpid()}.tmp"
    index_tmp = root / f"weights_index.{os.getpid()}.tmp"
    manifest_tmp.write_text(
        json.dumps(
            {
                "format": "NBXQ1",
                "format_tag": _library_quant_format_tag(),
                "backend": "triton",
                "mode": norm_mode,
                "group_size": int(group_size),
                "compute_dtype": compute_dtype_name,
                "model": model_name,
                "component": component,
                "nbx_path": str(Path(nbx_path).resolve()) if nbx_path else "",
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
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("format") == "NBXQ1"
        and manifest.get("format_tag") == _library_quant_format_tag()
        and manifest.get("mode") == norm_mode
        and int(manifest.get("group_size", -1)) == int(group_size)
    ):
        return json.loads(index_path.read_text(encoding="utf-8")), int(manifest.get("saved_bytes", 0))
    return {}, 0


def _planned_devices(keys, shard_map: Optional[Dict[str, str]], index_tensors: Optional[dict]) -> Dict[str, str]:
    """Each key's card as the plan's `shard_map` names it (`weight_presence.planned_device`), as the loader places the
    dense weights (a `<backend>:N` or `N` entry); a key the map does not name lands on the component's card."""
    from neurobrix.nbx.weight_presence import planned_device
    named = {k: planned_device(k, shard_map, index_tensors) for k in keys}
    return {k: f"{gpu_backend()}:{d.split(':')[-1]}" for k, d in named.items()
            if d is not None and (":" in d or d.isdigit())}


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
    placed: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[Dict[str, Any], int, float]]:
    with quant_cache_lock(root.parent, "triton", exclusive=False):
        cached_index, saved_bytes = _read_cached_index(root, norm_mode, group_size)
        if not cached_index or not all((root / rel).is_file() for rel in cached_index.values()):
            return None
        out_weights: Dict[str, Any] = {
            k: load_quantized_weight(root / rel, device=(placed or {}).get(k, dev_str)) for k, rel in cached_index.items()
        }
        remaining = set(only_quant) - set(cached_index.keys())
        if remaining:
            out_weights.update(
                load_fn(nbx_path, component, device_idx, compute_dtype, shard_map=shard_map, only=remaining, krsc=krsc)
            )
        os.utime(root, None)
    _log.info(
        f"[RuntimeQuant] active: mode={norm_mode} quantized_tensors={len(cached_index)} "
        f"cache_hits={len(cached_index)} saved_mb={saved_bytes / (1024 * 1024):.1f} "
        f"quant_time_s=0.000 load_s={time.perf_counter() - t0:.3f}"
    )
    return out_weights, len(cached_index), 0.0


def _quantize_entry_to_cache(
    orig: Tensor,
    nbxq_path: Path,
    norm_mode: str,
    group_size: int,
    dev_str: str,
    pretranspose: bool = False,
) -> Tuple[QuantizedWeight, int, float]:
    orig_bytes = triton_tensor_nbytes(orig)
    tq = time.perf_counter()
    qw = quantize_weight_2d(orig, mode=norm_mode, group_size=int(group_size))
    if pretranspose:
        qw = qw.with_pretransposed(True)
    qt = time.perf_counter() - tq
    tmp_path = nbxq_path.with_name(f".{nbxq_path.name}.{os.getpid()}.tmp")
    save_quantized_weight(qw, tmp_path)
    os.replace(tmp_path, nbxq_path)
    if str(getattr(orig, "device", "")).startswith("cpu"):
        del qw
        qw = load_quantized_weight(nbxq_path, device=dev_str)
    return qw, max(0, orig_bytes - triton_tensor_nbytes(qw)), qt


def _partition_cpu_loaded(
    loaded_q: Dict[str, Any], norm_mode: str, group_size: int, dev_str: str, placed: Optional[Dict[str, str]] = None
) -> Tuple[Dict[str, Tensor], Dict[str, Any], Any]:
    arenas = loaded_q.pop("_arenas", None)
    eligible: Dict[str, Tensor] = {}
    passthrough: Dict[str, Any] = {}
    for k in sorted(list(loaded_q.keys())):
        v = loaded_q.pop(k)
        if _is_eligible_linear(v, norm_mode, group_size):
            eligible[k] = v
        elif isinstance(v, Tensor) and str(getattr(v, "device", "")).startswith("cpu"):
            passthrough[k] = Tensor.from_numpy(v.numpy(), device=(placed or {}).get(k, dev_str))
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
    nbx_path: str = "",
    placed: Optional[Dict[str, str]] = None,
) -> Tuple[int, int, float]:
    root.mkdir(parents=True, exist_ok=True)
    new_index: Dict[str, str] = {}
    n_quant, saved_bytes, quant_time_s = 0, 0, 0.0
    for idx, k in enumerate(sorted(eligible.keys())):
        orig = eligible.pop(k)
        nbxq_path = root / f"w_{idx:05d}.nbxq1"
        qw, saved, qt = _quantize_entry_to_cache(
            orig, nbxq_path, norm_mode, group_size, (placed or {}).get(k, dev_str),
            pretranspose=bool(pretrans_keys and k in pretrans_keys),
        )
        del orig
        out_weights[k] = qw
        new_index[k] = nbxq_path.name
        n_quant += 1
        saved_bytes += saved
        quant_time_s += qt
    _write_nbxq1_manifest(root, norm_mode, group_size, compute_dtype_name, model_name, component, n_quant, saved_bytes, new_index, nbx_path=nbx_path)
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
    krsc: Optional[Set[str]] = None,
    load_fn: Optional[Callable] = None,
    shard_map: Optional[Dict[str, str]] = None,
    pretrans_keys: Optional[Set[str]] = None,
    resolved_root_out: Optional[List[Path]] = None,
) -> Tuple[Dict[str, Any], int, float]:
    """Load cached NBXQ1 weights directly to GPU or quantize via CPU staging without keeping dense FP16 on GPU."""
    t0 = time.perf_counter()
    norm_mode = validate_weight_quant_option(mode)
    if norm_mode == "none":
        return {}, 0, 0.0
    parse_weight_quant_mode(norm_mode)
    gs = default_group_size()
    if not only_quant:
        raise RuntimeError(f"ZERO FALLBACK: --quantize-weights {norm_mode} matched 0 linear weights in '{component}'")

    if load_fn is None:
        from neurobrix.triton.weight_loader import load_component_weights
        load_fn = load_component_weights
    from neurobrix.nbx.weight_presence import read_weights_index

    dev_str = f"{gpu_backend()}:{device_idx}"
    index_tensors = read_weights_index(component, Path(nbx_path) / "components" / component)
    placed = _planned_devices(only_quant, shard_map, index_tensors)
    fp = _fingerprint_from_index(
        model_name, nbx_path, component, norm_mode, gs, compute_dtype.name, only_quant, index_tensors
    )
    if fp is not None:
        warm_root = _quant_cache_root() / fp
        warm = _try_warm_nbxq1_load(
            warm_root, norm_mode, gs, dev_str, only_quant, nbx_path, component,
            device_idx, compute_dtype, krsc, load_fn, t0, shard_map=shard_map, placed=placed,
        )
        if warm is not None:
            if resolved_root_out is not None:
                resolved_root_out.append(warm_root)
            return warm

    return _cold_quantize_and_log(
        nbx_path, component, device_idx, compute_dtype, only_quant, norm_mode, gs,
        dev_str, fp, model_name, krsc, load_fn, pretrans_keys, t0,
        resolved_root_out=resolved_root_out, placed=placed,
    )


def _cold_quantize_and_log(
    nbx_path: str,
    component: str,
    device_idx: int,
    compute_dtype: DType,
    only_quant: Set[str],
    norm_mode: str,
    gs: int,
    dev_str: str,
    fp: Optional[str],
    model_name: str,
    krsc: Optional[Set[str]],
    load_fn: Callable,
    pretrans_keys: Optional[Set[str]],
    t0: float,
    resolved_root_out: Optional[List[Path]] = None,
    placed: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], int, float]:
    loaded_q = load_fn(
        nbx_path, component, device_idx, compute_dtype, shard_map={"__all__": "cpu"}, only=only_quant, krsc=krsc
    )
    eligible, out_weights, kept_arenas = _partition_cpu_loaded(loaded_q, norm_mode, gs, dev_str, placed)
    if not eligible:
        del kept_arenas
        raise RuntimeError(f"ZERO FALLBACK: --quantize-weights {norm_mode} found 0 eligible 2D linear weights in '{component}'")
    if fp is None:
        fp = _quant_fingerprint(model_name, component, norm_mode, gs, compute_dtype.name, eligible)
    root = _quant_cache_root() / fp
    n_quant, saved_bytes, quant_time_s = _quantize_eligible_map(
        eligible, out_weights, root, norm_mode, gs, compute_dtype.name,
        model_name, component, dev_str, pretrans_keys=pretrans_keys, nbx_path=nbx_path, placed=placed,
    )
    if kept_arenas is not None and any(not isinstance(v, QuantizedWeight) for v in out_weights.values()):
        out_weights["_arenas"] = kept_arenas
    else:
        del kept_arenas
    if resolved_root_out is not None:
        resolved_root_out.append(root)
    _evict_quant_cache(_quant_cache_root(), keep_dir=root)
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
    resolved_root_out: Optional[List[Path]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load non-linear weights onto GPU and quantized linear weights via NBXQ1/CPU staging."""
    qw_mode = validate_weight_quant_option(quantize_weights)
    dag_obj = _require_dag(dag, qw_mode)
    lin_ids = collect_linear_weight_ids(dag_obj)
    lin_bare = {lid for lid in lin_ids if not lid.startswith("param::")}
    comp_pfx = f"{component}." if component else ""
    lin_stripped = set(lin_bare)
    if comp_pfx:
        for lid in lin_bare:
            if lid.startswith(comp_pfx):
                lin_stripped.add(lid[len(comp_pfx):])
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
    pretrans_keys = collect_pretransposed_linear_ids(dag_obj, component=component)
    q_weights, _, _ = load_or_quantize_triton_linear_weights(
        nbx_path, component, device_idx, compute_dtype, only_quant, qw_mode,
        model_name=str(model_name or ""), krsc=krsc, load_fn=load_fn, shard_map=shard_map, pretrans_keys=pretrans_keys,
        resolved_root_out=resolved_root_out,
    )
    return loaded, q_weights


def resolve_quantized_linear_op(op_name: str, fallback_func: Callable) -> Callable:
    """Wrap `fallback_func` for `mm`/`addmm`/`matmul`/`linear` to dispatch `QuantizedWeight` via `nbxtensor`."""
    if op_name in ("mm", "matmul"):
        def _quant_mm(a: Tensor, b: Any, contract_half: bool = False) -> Tensor:
            # a quantized product stores conservative (the library's quantized products take no width); a dense one
            # takes the DtypeEngine's decision bound into the call
            return quantized_matmul(a, b) if isinstance(b, QuantizedWeight) else fallback_func(
                a, b, contract_half=contract_half)
        return _quant_mm
    if op_name == "addmm":
        def _quant_addmm(bias: Tensor, a: Tensor, b: Any, *, beta: float = 1.0, alpha: float = 1.0,
                         contract_half: bool = False) -> Tensor:
            if isinstance(b, QuantizedWeight):
                if float(beta) != 1.0 or float(alpha) != 1.0:
                    raise ValueError(f"ZERO FALLBACK: quantized_addmm requires alpha=1, beta=1 (got {alpha}, {beta})")
                return quantized_addmm(bias, a, b)
            return fallback_func(bias, a, b, beta=beta, alpha=alpha, contract_half=contract_half)
        return _quant_addmm
    if op_name == "linear":
        def _quant_linear(x: Tensor, w: Any, bias: Optional[Tensor] = None, contract_half: bool = False) -> Tensor:
            return quantized_linear(x, w, bias=bias) if isinstance(w, QuantizedWeight) else fallback_func(
                x, w, bias, contract_half=contract_half)
        return _quant_linear
    if op_name == "mm_epilogue":
        def _quant_mm_epilogue(a: Tensor, b: Any, *, epilogue: str = "silu", approximate: str = "none",
                               other: Any = None, contract_half: bool = False, **kwargs: Any) -> Tensor:
            if isinstance(b, QuantizedWeight):
                if other is not None:
                    raise ValueError("ZERO FALLBACK: quantized mm_epilogue does not support binary epilogue")
                return _apply_quantized_epilogue(quantized_matmul(a, b), epilogue, approximate)
            if other is not None:
                kwargs["other"] = other
            return fallback_func(
                a, b, epilogue=epilogue, approximate=approximate, contract_half=contract_half, **kwargs)
        return _quant_mm_epilogue
    if op_name == "addmm_epilogue":
        def _quant_addmm_epilogue(bias: Tensor, a: Tensor, b: Any, *, beta: float = 1.0, alpha: float = 1.0,
                                  epilogue: str = "silu", approximate: str = "none",
                                  other: Any = None, contract_half: bool = False, **kwargs: Any) -> Tensor:
            if isinstance(b, QuantizedWeight):
                if float(beta) != 1.0 or float(alpha) != 1.0:
                    raise ValueError(f"ZERO FALLBACK: quantized_addmm requires alpha=1, beta=1 (got {alpha}, {beta})")
                if other is not None:
                    raise ValueError("ZERO FALLBACK: quantized addmm_epilogue does not support binary epilogue")
                return _apply_quantized_epilogue(quantized_addmm(bias, a, b), epilogue, approximate)
            if other is not None:
                kwargs["other"] = other
            return fallback_func(
                bias, a, b, beta=beta, alpha=alpha, epilogue=epilogue, approximate=approximate,
                contract_half=contract_half, **kwargs)
        return _quant_addmm_epilogue
    raise ValueError(f"ZERO FALLBACK: unsupported quantized linear op {op_name!r}")


def _apply_quantized_epilogue(out: Tensor, epilogue: str, approximate: str = "none") -> Tensor:
    """Apply a vertical-fusion unary epilogue via the public `nbxtensor.nn.functional` API."""
    import nbxtensor.nn.functional as nbx_f
    if epilogue == "silu":
        return nbx_f.silu(out)
    if epilogue == "gelu":
        return nbx_f.gelu(out, approximate=approximate)
    if epilogue == "relu":
        return nbx_f.relu(out)
    if epilogue == "tanh":
        return nbx_f.tanh(out)
    if epilogue == "sigmoid":
        return nbx_f.sigmoid(out)
    raise ValueError(f"ZERO FALLBACK: unsupported quantized epilogue {epilogue!r}")


def maybe_wrap_quantized_op(enabled: bool, op_name: str, fallback_func: Callable) -> Callable:
    """Return quantized linear wrapper when `enabled` and `op_name` is a linear op."""
    if enabled and op_name in ("mm", "addmm", "matmul", "linear", "mm_epilogue", "addmm_epilogue"):
        return resolve_quantized_linear_op(op_name, fallback_func)
    return fallback_func


def wrap_compiled_op(dtype_engine: Any, use_quantized: bool, bare_name: str, func: Callable, op_uid: str, op_data: dict) -> Callable:
    """Wrap compiled op with dtype engine and optional quantized linear dispatch."""
    wrapped = dtype_engine.wrap_op(bare_name, func, op_uid=op_uid, op_record=op_data)
    return maybe_wrap_quantized_op(use_quantized, bare_name, wrapped)


def _save_triton_nonquant_cache(root: Path, dense_weights: Dict[str, Any]) -> None:
    import numpy as np

    arrays: Dict[str, Any] = {}
    meta: Dict[str, str] = {}
    for k, t in dense_weights.items():
        if k == "_arenas" or not isinstance(t, Tensor):
            continue
        dt = parse_dtype(t.dtype)
        meta[k] = dt.name
        t_cpu = t.to("cpu")
        arrays[k] = t_cpu.view(DType.int16).numpy() if dt == DType.bfloat16 else t_cpu.numpy()
    if not meta:
        return
    root.mkdir(parents=True, exist_ok=True)
    tmp_npz = root / f"nonquant.{os.getpid()}.tmp.npz"
    with tmp_npz.open("wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp_npz, root / "nonquant.npz")
    atomic_write_bytes(root / "nonquant_meta.json", json.dumps(meta, indent=2).encode("utf-8"))


def _load_triton_nonquant_cache(root: Path, dev_str: str, placed: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    import numpy as np

    meta_path = root / "nonquant_meta.json"
    npz_path = root / "nonquant.npz"
    if not (meta_path.is_file() and npz_path.is_file()):
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}
    with np.load(npz_path, allow_pickle=False) as data:
        for k, dt_name in meta.items():
            dt = parse_dtype(dt_name)
            arr = data[k]
            out[k] = (
                Tensor.from_numpy_as(arr, dt, device=(placed or {}).get(k, dev_str))
                if dt == DType.bfloat16
                else Tensor.from_numpy(arr, device=(placed or {}).get(k, dev_str))
            )
    return out


def _load_dropped_triton_cache(
    marker: dict,
    nbx_path: str,
    component: str,
    device_idx: int,
    compute_dtype: Any,
    qw_mode: str,
    join_fn: Callable,
    shard_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    from neurobrix.nbx.weight_presence import read_weights_index
    fp = str(marker.get("fingerprint") or "").strip()
    if not fp:
        raise RuntimeError(f"ZERO FALLBACK: incomplete .shards_dropped.json for {component!r} (missing fingerprint)")
    root = _quant_cache_root() / fp
    gs = default_group_size()
    index_map, _ = _read_cached_index(root, qw_mode, gs)
    if not index_map:
        raise RuntimeError(
            f"ZERO FALLBACK: original shards for {component!r} were dropped, and Triton NBXQ1 cache at {root} is missing"
        )
    dev_str = f"{gpu_backend()}:{device_idx}"
    index_tensors = read_weights_index(component, Path(nbx_path) / "components" / component) or {}
    placed = _planned_devices(index_tensors, shard_map, index_tensors)
    qw_weights: Dict[str, Any] = {}
    for k, fname in index_map.items():
        qw_path = root / fname
        if not qw_path.is_file():
            raise RuntimeError(f"ZERO FALLBACK: missing cached weight {qw_path} after --drop-original-weights")
        qw_weights[k] = load_quantized_weight(qw_path, device=placed.get(k, dev_str))
    loaded = _load_triton_nonquant_cache(root, dev_str, placed)
    loaded.update(join_fn(loaded, qw_weights))
    _log.info(
        f"[RuntimeQuant] active: mode={qw_mode} quantized_tensors={len(qw_weights)} "
        f"cache_hits={len(qw_weights)} dropped_shards=True"
    )
    return loaded


def _require_quant_mode_for_drop(drop_original_weights: bool, qw_mode: str) -> None:
    if drop_original_weights and qw_mode == "none":
        raise ValueError("ZERO FALLBACK: --drop-original-weights requires --quantize-weights (e.g. int8)")


def _drop_triton_shards_if_ready(
    nbx_path: str,
    component: str,
    qw_mode: str,
    compute_dtype: Any,
    loaded: Dict[str, Any],
    cache_dir: Optional[Path] = None,
) -> None:
    refuse_drop_without_posix_locks(component)
    if cache_dir is None:
        raise RuntimeError(f"ZERO FALLBACK: cannot --drop-original-weights for {component!r}: no quant cache")
    # eviction's lock, held from the cache's check to the shards' unlink: an eviction that won the lock first left no
    # cache (refused here), and none can remove it once checked, before its pin lands with the marker
    with quant_cache_lock(cache_dir.parent, "triton", exclusive=True):
        if not (cache_dir / "manifest.json").is_file() or not (cache_dir / "weights_index.json").is_file():
            raise RuntimeError(
                f"ZERO FALLBACK: cannot --drop-original-weights for {component!r}: incomplete quant cache at {cache_dir}"
            )
        idx = json.loads((cache_dir / "weights_index.json").read_text(encoding="utf-8"))
        if not idx or not all((cache_dir / fname).is_file() for fname in idx.values()):
            raise RuntimeError(
                f"ZERO FALLBACK: cannot --drop-original-weights for {component!r}: missing quantized shards in {cache_dir}"
            )
        _save_triton_nonquant_cache(cache_dir, loaded)
        _refuse_a_drop_that_loses_a_tensor(nbx_path, component, cache_dir, idx)
        fsync_cache_dir(cache_dir)                      # durable before the shards it replaces go
        write_drop_pin(cache_dir, nbx_path, component)
        unlink_extracted_shards_under_lock(
            nbx_path, component,
            fingerprint=cache_dir.name,
            mode=qw_mode,
            dtype_label=getattr(compute_dtype, "name", str(compute_dtype)),
        )


def _refuse_a_drop_that_loses_a_tensor(nbx_path: str, component: str, cache_dir: Path, quant_index: dict) -> None:
    """Refuse by name, before any shard is unlinked, a drop whose cache would not hold every tensor the component's
    weights index declares (a declared tensor the graph never reads is in neither the quantized index nor the dense
    table saved from what the executor consumed): its shard would be the only copy."""
    from neurobrix.nbx.completeness import uncovered_declared
    index_path = Path(nbx_path) / "components" / component / "weights_index.json"
    meta_path = cache_dir / "nonquant_meta.json"
    dense = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    lost = uncovered_declared(json.loads(index_path.read_text(encoding="utf-8")), quant_index, dense) \
        if index_path.is_file() else []
    if lost:
        raise RuntimeError(f"ZERO FALLBACK: cannot --drop-original-weights for {component!r}: the quant cache at "
                           f"{cache_dir} would not hold {len(lost)} declared tensor(s) ({', '.join(lost[:5])}"
                           f"{', ...' if len(lost) > 5 else ''}); its shards are kept")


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
    *,
    drop_original_weights: bool = False,
) -> Dict[str, Any]:
    """Load component weights on GPU, splitting quantized linear weights when enabled."""
    is_cpu_offload = bool(shard_map) and all(str(v).lower().startswith("cpu") for v in shard_map.values())
    _require_quant_mode_for_drop(drop_original_weights, qw_mode)
    if qw_mode == "none":
        refuse_if_shards_dropped(
            nbx_path, component, requested_mode="none",
            requested_dtype=getattr(compute_dtype, "name", str(compute_dtype)),
        )
        return load_fn(nbx_path, component, device_idx, compute_dtype, shard_map=shard_map, only=only, krsc=krsc)
    if is_cpu_offload:
        raise RuntimeError(
            f"ZERO FALLBACK: --quantize-weights={qw_mode} is not supported with all-CPU shard_map"
        )
    drop_roots: List[Path] = []
    marker = read_dropped_marker(nbx_path, component) if (nbx_path and component) else None
    if marker is not None:
        drop_mode = str(marker.get("mode") or "").strip().lower()
        drop_dt = str(marker.get("torch_dtype") or "").split(".")[-1].lower()
        req_dt = getattr(compute_dtype, "name", str(compute_dtype)).split(".")[-1].lower()
        if qw_mode != drop_mode or (req_dt and drop_dt and req_dt != drop_dt):
            refuse_if_shards_dropped(
                nbx_path, component, requested_mode=qw_mode,
                requested_dtype=getattr(compute_dtype, "name", str(compute_dtype)),
            )
        return _load_dropped_triton_cache(marker, nbx_path, component, device_idx, compute_dtype, qw_mode, join_fn, shard_map)
    with shared_component_lock(nbx_path, component):
        loaded, qw = load_triton_weights_split(
            qw_mode, dag, model_name, consumed_fn, nbx_path, component,
            device_idx, compute_dtype, only, krsc, load_fn, shard_map=shard_map,
            resolved_root_out=drop_roots,
        )
        loaded.update(join_fn(loaded, qw))
    # `only` here is the executor's consumed set (the entry refuses a partial load under quantization), so it never
    # stands for a partial request: testing it for None kept the drop from ever running through the executor
    if drop_original_weights and nbx_path and component:
        _drop_triton_shards_if_ready(
            nbx_path, component, qw_mode, compute_dtype, loaded,
            cache_dir=(drop_roots[-1] if drop_roots else None),
        )
    return loaded


def load_triton_weights_entry(
    qw_mode: str,
    host_held: Any,
    dag: Optional[dict],
    model_id: str,
    consumed_fn: Callable,
    nbx_path: str,
    component: str,
    device_idx: int,
    compute_dtype: Any,
    shard_map: Optional[Dict[str, str]],
    only: Optional[Set[str]],
    effective_only: Optional[Set[str]],
    krsc: Optional[Set[str]],
    held_fn: Callable,
    load_fn: Callable,
    join_fn: Callable,
    *,
    drop_original_weights: bool = False,
) -> Dict[str, Any]:
    """Dispatch component weight load with ZERO FALLBACK guards for runtime quantization."""
    _require_quant_mode_for_drop(drop_original_weights, qw_mode)
    if qw_mode != "none" and host_held is not None:
        raise RuntimeError(
            f"ZERO FALLBACK: --quantize-weights={qw_mode} is not supported with host-held layer streaming"
        )
    if qw_mode != "none" and only is not None:
        raise RuntimeError(
            f"ZERO FALLBACK: --quantize-weights={qw_mode} is not supported with partial component loads"
        )
    if host_held is not None and only is None:
        return held_fn(host_held, nbx_path, component, device_idx, compute_dtype, effective_only, krsc)
    if only is None:
        return load_triton_component_or_quant(
            qw_mode, dag, model_id, consumed_fn, nbx_path, component,
            device_idx, compute_dtype, shard_map, effective_only, krsc, load_fn, join_fn,
            drop_original_weights=drop_original_weights,
        )
    return load_fn(
        nbx_path, component, device_idx, compute_dtype,
        shard_map=shard_map, only=effective_only, krsc=krsc,
    )
