"""User LoRA loader and weight-delta resolver (`--lora-path`, `--lora-scale`).

Pure Python + NumPy (zero Torch, zero nbxtensor): maps external safetensors LoRA pairs (Linear and
Conv1d/Conv2d/Conv3d) onto container NeuroTax keys via `components/<component>/neurotax_map.json`,
supporting PEFT/diffusers (including `__metadata__["lora_adapter_metadata"]` alpha/patterns/rslora),
legacy diffusers (`.processor.` / `to_*_lora`), and Kohya underscore formats, with exact restoration.
"""
from __future__ import annotations

import json
import logging
import math
import re
import struct
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal

_LORA_PREFIXES = ("base_model.model.", "diffusion_model.", "transformer.", "unet.")
_KOHYA_PREFIXES = ("lora_unet_", "lora_transformer_", "lora_te_", "lora_te1_", "lora_te2_")
_LEGACY_PROJ_ALIASES = (
    (".to_q", ".q_proj"),
    (".to_k", ".k_proj"),
    (".to_v", ".v_proj"),
    (".to_out", ".out_proj"),
)
_KOHYA_PROJ_ALIASES = (
    ("_to_q", "_q_proj"),
    ("_to_k", "_k_proj"),
    ("_to_v", "_v_proj"),
    ("_to_out", "_out_proj"),
)
_A_SUFFIXES = (
    ".lora_A.default.weight", ".lora_A.weight", ".lora.down.weight", ".lora_down.weight",
    ".lora_linear_layer.down.weight", "_lora.down.weight",
)
_B_SUFFIXES = (
    ".lora_B.default.weight", ".lora_B.weight", ".lora.up.weight", ".lora_up.weight",
    ".lora_linear_layer.up.weight", "_lora.up.weight",
)
_B_BIAS_SUFFIXES = (
    ".lora_B.default.bias", ".lora_B.bias", ".lora.up.bias", ".lora_up.bias",
    ".lora_linear_layer.up.bias", "_lora.up.bias",
)
_DORA_MAG_SUFFIXES = (
    ".lora_magnitude_vector.default.weight", ".lora_magnitude_vector.weight", ".lora_magnitude_vector",
)
_DORA_SCALE_SUFFIXES = (".dora_scale",)
_logger = logging.getLogger(__name__)
_ST_DTYPES = {
    "F32": np.float32, "F16": np.float16, "F64": np.float64,
    "I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64, "U8": np.uint8,
}


class LoraDelta(NamedTuple):
    target_key: str
    delta_f32: np.ndarray
    dora_magnitude_f32: Optional[np.ndarray] = None


class LoraPair(NamedTuple):
    base: str
    a_arr: np.ndarray
    b_arr: np.ndarray
    alpha: float
    use_rslora: bool = False
    b_bias: Optional[np.ndarray] = None
    dora_magnitude: Optional[np.ndarray] = None


def read_safetensors_header(path: Path) -> Dict[str, Any]:
    """Read only the JSON header of a `.safetensors` file without loading tensor payloads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"ZERO FALLBACK: LoRA file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 8:
        raise ValueError(f"ZERO FALLBACK: invalid safetensors file (too short): {p}")
    with p.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if 8 + hdr_len > file_size:
            raise ValueError(f"ZERO FALLBACK: corrupt safetensors header in {p}")
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"ZERO FALLBACK: invalid safetensors header object in {p}")
    return header


def load_safetensors_with_metadata_np(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load a `.safetensors` file as NumPy arrays plus its `__metadata__` dict without importing Torch."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"ZERO FALLBACK: LoRA file not found: {p}")
    data = p.read_bytes()
    if len(data) < 8:
        raise ValueError(f"ZERO FALLBACK: invalid safetensors file (too short): {p}")
    hdr_len = struct.unpack("<Q", data[:8])[0]
    if 8 + hdr_len > len(data):
        raise ValueError(f"ZERO FALLBACK: corrupt safetensors header in {p}")
    header = json.loads(data[8:8 + hdr_len].decode("utf-8"))
    body = data[8 + hdr_len:]
    raw_meta = header.get("__metadata__")
    metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    out: Dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt_code = meta["dtype"]
        shape = tuple(int(d) for d in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        chunk = body[start:end]
        if dt_code == "BF16":
            out[k] = (np.frombuffer(chunk, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)
        elif dt_code in _ST_DTYPES:
            out[k] = np.frombuffer(chunk, dtype=_ST_DTYPES[dt_code]).reshape(shape).copy()
        else:
            raise ValueError(f"ZERO FALLBACK: unsupported safetensors dtype {dt_code!r} for {k!r} in {p}")
    return out, metadata



def _parse_lora_adapter_metadata(raw_metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Extract the parsed JSON dict from safetensors `__metadata__["lora_adapter_metadata"]` if present."""
    if not raw_metadata or "lora_adapter_metadata" not in raw_metadata:
        return {}
    raw = raw_metadata["lora_adapter_metadata"]
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str):
        raise ValueError(f"ZERO FALLBACK: lora_adapter_metadata must be a JSON string or dict, got {type(raw).__name__}.")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"ZERO FALLBACK: corrupt lora_adapter_metadata JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("ZERO FALLBACK: lora_adapter_metadata JSON must decode to an object.")
    return parsed


def _strip_lora_prefix(name: str) -> str:
    cur = name
    changed = True
    while changed:
        changed = False
        for pref in _LORA_PREFIXES:
            if cur.startswith(pref):
                cur = cur[len(pref):]
                changed = True
    return cur


def _parse_lora_tensor_key(key: str) -> Optional[Tuple[str, str]]:
    """Classify a LoRA safetensors key into kind + base, normalizing legacy `.processor.`."""
    norm = key.replace(".processor.", ".")
    for suf in _A_SUFFIXES:
        if norm.endswith(suf):
            return "A", norm[:-len(suf)]
    for suf in _B_SUFFIXES:
        if norm.endswith(suf):
            return "B", norm[:-len(suf)]
    for suf in _B_BIAS_SUFFIXES:
        if norm.endswith(suf):
            return "B_bias", norm[:-len(suf)]
    for suf in _DORA_MAG_SUFFIXES:
        if norm.endswith(suf):
            return "dora_mag", norm[:-len(suf)]
    for suf in _DORA_SCALE_SUFFIXES:
        if norm.endswith(suf):
            return "dora_scale", norm[:-len(suf)]
    if norm.endswith(".alpha"):
        return "alpha", norm[:-len(".alpha")]
    return None


def _warn_ignored_dora_scale(key: str) -> None:
    """Emit a warning when stripping a `dora_scale` key (matching diffusers loaders)."""
    msg = f"Ignoring unsupported LoRA key {key!r} (dora_scale is stripped, matching diffusers loaders)."
    warnings.warn(msg, UserWarning, stacklevel=3)
    _logger.warning(msg)


def _validate_dora_mag_shape(shape: Tuple[int, ...], out_channels: int, base: str) -> None:
    """Validate DoRA magnitude vector shape `(out,)` or `(1, out, 1, ...)` against `out_channels`."""
    valid = (
        shape == (out_channels,)
        or (len(shape) >= 2 and shape[0] == 1 and shape[1] == out_channels and all(d == 1 for d in shape[2:]))
    )
    if not valid:
        raise ValueError(
            f"ZERO FALLBACK: incompatible DoRA magnitude shape {shape} for {base!r} "
            f"(expected ({out_channels},) or (1, {out_channels}, 1, ...))."
        )


def _check_orphan_lora_keys(
    base_set: Set[str],
    b_biases: Mapping[str, Any],
    dora_mags: Mapping[str, Any],
    alpha_bases: Set[str],
) -> None:
    """Refuse bias, DoRA magnitude, or alpha keys whose layer has no matching A/B LoRA pair."""
    for orphan in sorted(set(b_biases) - base_set):
        raise ValueError(f"ZERO FALLBACK: orphan LoRA bias for {orphan!r} (missing A/down and B/up pair).")
    for orphan in sorted(set(dora_mags) - base_set):
        raise ValueError(f"ZERO FALLBACK: orphan DoRA magnitude vector for {orphan!r} (missing A/down and B/up pair).")
    for orphan in sorted(alpha_bases - base_set):
        raise ValueError(f"ZERO FALLBACK: orphan LoRA alpha for {orphan!r} (missing A/down and B/up pair).")


def _validate_lora_ab_shapes(base: str, a_shape: Tuple[int, ...], b_shape: Tuple[int, ...]) -> Tuple[int, int]:
    """Validate Linear or Conv1d/2d/3d LoRA `(A, B)` shapes and return `(rank, out_channels)`."""
    valid_ndim = (
        len(a_shape) in (2, 3, 4, 5)
        and (
            (len(b_shape) == len(a_shape) and all(k == 1 for k in b_shape[2:]))
            or (len(a_shape) in (3, 4, 5) and len(b_shape) == 2)
        )
    )
    if not valid_ndim or b_shape[1] != a_shape[0]:
        raise ValueError(f"ZERO FALLBACK: incompatible LoRA shapes for {base!r}: B={b_shape}, A={a_shape}.")
    rank = int(a_shape[0])
    if rank <= 0:
        raise ValueError(f"ZERO FALLBACK: invalid LoRA rank {rank} for {base!r}.")
    return rank, int(b_shape[0])


def _match_pattern_key(pattern_keys: Sequence[str], key_to_match: str) -> str:
    """Match a module name against PEFT `alpha_pattern` / `rank_pattern` keys (supports `^` exact anchor)."""
    for key in pattern_keys:
        if key.startswith("^"):
            if re.match(rf"^{key[1:]}$", key_to_match):
                return key
        elif re.match(rf"(.*\.)?({key})$", key_to_match):
            return key
    return key_to_match


def _select_adapter_meta_section(
    adapter_meta: Mapping[str, Any],
    base: str,
) -> Tuple[Mapping[str, Any], str]:
    """Return `(section_dict, unprefixed_module_name)` for prefixed (`unet.lora_alpha`) or unprefixed metadata."""
    if not adapter_meta:
        return {}, _strip_lora_prefix(base)
    if "." in base:
        prefix, rest = base.split(".", 1)
        pref_dot = f"{prefix}."
        prefixed = {k[len(pref_dot):]: v for k, v in adapter_meta.items() if k.startswith(pref_dot)}
        if prefixed:
            return prefixed, _strip_lora_prefix(rest)
    return adapter_meta, _strip_lora_prefix(base)


def _resolve_pair_alpha_and_rslora(
    base: str,
    rank: int,
    alphas: Mapping[str, float],
    adapter_meta: Optional[Mapping[str, Any]],
) -> Tuple[float, bool]:
    """Resolve per-layer `(alpha, use_rslora)` from `.alpha` tensors or `lora_adapter_metadata` (peft/diffusers)."""
    section, mod_name = _select_adapter_meta_section(adapter_meta or {}, base)
    use_rslora = bool(section.get("use_rslora", False)) if section else False
    if section:
        rank_pattern = section.get("rank_pattern")
        if isinstance(rank_pattern, Mapping) and rank_pattern:
            r_keys = list(rank_pattern.keys())
            r_match = _match_pattern_key(r_keys, mod_name)
            if r_match not in rank_pattern and mod_name != base:
                r_match = _match_pattern_key(r_keys, base)
            if r_match in rank_pattern and int(rank_pattern[r_match]) != rank:
                raise ValueError(
                    f"ZERO FALLBACK: LoRA rank_pattern mismatch for {base!r}: "
                    f"metadata says {rank_pattern[r_match]}, tensor has rank {rank}."
                )
    if base in alphas:
        return float(alphas[base]), use_rslora
    if section:
        alpha_pattern = section.get("alpha_pattern")
        if isinstance(alpha_pattern, Mapping) and alpha_pattern:
            a_keys = list(alpha_pattern.keys())
            a_match = _match_pattern_key(a_keys, mod_name)
            if a_match not in alpha_pattern and mod_name != base:
                a_match = _match_pattern_key(a_keys, base)
            if a_match in alpha_pattern:
                return float(alpha_pattern[a_match]), use_rslora
        if "lora_alpha" in section and section["lora_alpha"] is not None:
            return float(section["lora_alpha"]), use_rslora
    return float(rank), use_rslora


def _collect_lora_tensor_buckets(
    tensors: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Group LoRA safetensors arrays by kind (`A`, `B`, `alpha`, `B_bias`, `dora_mag`), refusing unknown keys."""
    downs: Dict[str, np.ndarray] = {}
    ups: Dict[str, np.ndarray] = {}
    alphas: Dict[str, float] = {}
    b_biases: Dict[str, np.ndarray] = {}
    dora_mags: Dict[str, np.ndarray] = {}
    for key, arr in tensors.items():
        parsed = _parse_lora_tensor_key(key)
        if parsed is None:
            raise ValueError(f"ZERO FALLBACK: unsupported/unknown LoRA tensor key {key!r}.")
        kind, base = parsed
        if kind == "A":
            downs[base] = arr
        elif kind == "B":
            ups[base] = arr
        elif kind == "alpha":
            alphas[base] = float(np.asarray(arr).reshape(-1)[0])
        elif kind == "B_bias":
            b_biases[base] = arr
        elif kind == "dora_mag":
            dora_mags[base] = arr
        elif kind == "dora_scale":
            _warn_ignored_dora_scale(key)
    return downs, ups, alphas, b_biases, dora_mags


def extract_lora_pairs_detailed(
    tensors: Mapping[str, np.ndarray],
    *,
    adapter_metadata: Optional[Mapping[str, Any]] = None,
) -> List[LoraPair]:
    """Pair LoRA tensors with alpha, rslora, optional `lora_B.bias`, and DoRA magnitude (refusing unknown keys)."""
    downs, ups, alphas, b_biases, dora_mags = _collect_lora_tensor_buckets(tensors)
    bases = sorted(set(downs) | set(ups))
    _check_orphan_lora_keys(set(bases), b_biases, dora_mags, set(alphas))
    pairs: List[LoraPair] = []
    for base in bases:
        if base not in downs or base not in ups:
            raise ValueError(f"ZERO FALLBACK: incomplete LoRA pair for {base!r} (missing A/down or B/up).")
        a_arr = np.asarray(downs[base], dtype=np.float32)
        b_arr = np.asarray(ups[base], dtype=np.float32)
        rank, out_ch = _validate_lora_ab_shapes(base, tuple(a_arr.shape), tuple(b_arr.shape))
        b_bias_arr = np.asarray(b_biases[base], dtype=np.float32) if base in b_biases else None
        if b_bias_arr is not None and b_bias_arr.shape != (out_ch,):
            raise ValueError(
                f"ZERO FALLBACK: incompatible LoRA bias shape {b_bias_arr.shape} for {base!r} (expected ({out_ch},))."
            )
        dora_mag_arr = np.asarray(dora_mags[base], dtype=np.float32) if base in dora_mags else None
        if dora_mag_arr is not None:
            _validate_dora_mag_shape(tuple(dora_mag_arr.shape), out_ch, base)
        alpha, use_rslora = _resolve_pair_alpha_and_rslora(base, rank, alphas, adapter_metadata)
        pairs.append(LoraPair(base, a_arr, b_arr, alpha, use_rslora, b_bias_arr, dora_mag_arr))
    if not pairs:
        raise ValueError("ZERO FALLBACK: no LoRA weight pairs found in safetensors file.")
    return pairs



def _load_neurotax_map(cache_path: Path, component: str) -> Dict[str, str]:
    """Load `components/<component>/neurotax_map.json` -> `forward_map` (`{original_key: neurotax_key}`)."""
    mp = Path(cache_path) / "components" / component / "neurotax_map.json"
    if not mp.is_file():
        raise ContractRefusal(f"ZERO FALLBACK: missing {mp}; cannot map user LoRA weights for component {component!r}.")
    raw = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK: {mp} must be a JSON object.")
    mappings = raw.get("mappings") if isinstance(raw.get("mappings"), Mapping) else raw
    return {orig: dst for orig, dst in mappings.items() if isinstance(dst, str)}


def _build_underscore_index(
    forward: Mapping[str, str],
    *,
    param_suffix: str = ".weight",
) -> Dict[str, Optional[str]]:
    """Build `{dot_to_underscore_stem: neurotax_key}` for Kohya resolution; None marks collision."""
    idx: Dict[str, Optional[str]] = {}
    for orig, dst in forward.items():
        if param_suffix == ".weight":
            if orig.endswith(".bias"):
                continue
            stem = orig[:-7] if orig.endswith(".weight") else orig
        else:
            if not orig.endswith(param_suffix):
                continue
            stem = orig[:-len(param_suffix)]
        u = stem.replace(".", "_")
        if u in idx and idx[u] != dst:
            idx[u] = None
        else:
            idx[u] = dst
    return idx


def _resolve_base_to_neurotax(
    base: str,
    forward: Mapping[str, str],
    underscore_index: Mapping[str, Optional[str]],
    path: Path,
    component: str,
    *,
    param_suffix: str = ".weight",
) -> str:
    """Map a parsed LoRA base name (PEFT, diffusers, legacy diffusers, or Kohya) to a NeuroTax key."""
    stripped = _strip_lora_prefix(base)
    candidates: List[str] = [f"{base}{param_suffix}", f"{stripped}{param_suffix}"]
    if param_suffix == ".weight":
        candidates.extend((base, stripped))
    if stripped.endswith(".to_out") or stripped == "to_out":
        candidates.extend((f"{stripped}.0{param_suffix}", f"{base}.0{param_suffix}"))
    for src_suf, dst_suf in _LEGACY_PROJ_ALIASES:
        if stripped.endswith(src_suf):
            candidates.append(f"{stripped[:-len(src_suf)]}{dst_suf}{param_suffix}")
    for cand in candidates:
        if cand in forward:
            return forward[cand]

    u_base: Optional[str] = None
    for kpref in _KOHYA_PREFIXES:
        if base.startswith(kpref):
            u_base = base[len(kpref):]
            break
    if u_base is None and "." not in base:
        u_base = base
    if u_base is not None:
        u_candidates: List[str] = [u_base]
        if u_base.endswith("_to_out") or u_base == "to_out":
            u_candidates.append(f"{u_base}_0")
        for src_suf, dst_suf in _KOHYA_PROJ_ALIASES:
            if u_base.endswith(src_suf):
                u_candidates.append(f"{u_base[:-len(src_suf)]}{dst_suf}")
        for uc in u_candidates:
            if uc in underscore_index:
                dst = underscore_index[uc]
                if dst is None:
                    raise ValueError(
                        f"ZERO FALLBACK: ambiguous Kohya LoRA key {base!r} (from {path}) matches multiple tensors "
                        f"in components/{component}/neurotax_map.json."
                    )
                return dst

    raise ValueError(
        f"ZERO FALLBACK: LoRA key {base!r} (from {path}) does not match any tensor in "
        f"components/{component}/neurotax_map.json."
    )


def parse_lora_target_files(
    topology: Mapping[str, Any],
    raw_lora_path: Any,
) -> Dict[str, List[Path]]:
    """Parse `--lora-path` (`str` or sequence of `str`) into `{component_name: [Path, ...]}`."""
    if raw_lora_path is None:
        return {}
    items = list(raw_lora_path) if isinstance(raw_lora_path, (list, tuple)) else [raw_lora_path]
    items = [str(x).strip() for x in items if str(x).strip()]
    if not items:
        return {}
    flow = (topology or {}).get("flow") or {}
    loop_comps = list((flow.get("loop") or {}).get("components") or ())
    image_gen_comps: List[str] = []
    if not loop_comps:
        ig_comps = (flow.get("image_gen") or {}).get("components") or {}
        if isinstance(ig_comps, Mapping):
            for role in ("denoiser", "denoiser_with_reference"):
                comp = ig_comps.get(role)
                if isinstance(comp, str) and comp and comp not in image_gen_comps:
                    image_gen_comps.append(comp)
    denoisers = loop_comps or image_gen_comps
    if not denoisers:
        raise ContractRefusal("ZERO FALLBACK: container declares no denoiser components for --lora-path.")
    targets: Dict[str, List[Path]] = {}
    for entry in items:
        if "=" in entry:
            comp, path_str = entry.split("=", 1)
            comp = comp.strip()
            if comp not in denoisers:
                raise ValueError(f"ZERO FALLBACK: --lora-path target component {comp!r} is not in denoisers {denoisers}.")
            targets.setdefault(comp, []).append(Path(path_str.strip()))
        elif loop_comps:
            if len(loop_comps) > 1:
                raise ValueError(
                    f"ZERO FALLBACK: model has multiple denoisers {loop_comps}; specify component=path "
                    f"(e.g. --lora-path {loop_comps[0]}=file.safetensors) instead of an untargeted path."
                )
            targets.setdefault(loop_comps[0], []).append(Path(entry))
        else:
            for comp in image_gen_comps:
                targets.setdefault(comp, []).append(Path(entry))
    return targets


def parse_lora_request(
    topology: Mapping[str, Any],
    defaults: Mapping[str, Any],
    inputs: Mapping[str, Any],
) -> Optional[Dict[str, List[Tuple[Path, float]]]]:
    """Parse `global.lora_path` and `global.lora_scale` into `{component_name: [(Path, scale), ...]}`."""
    raw_paths = inputs.get("global.lora_path")
    if raw_paths is None:
        return None
    items = list(raw_paths) if isinstance(raw_paths, (list, tuple)) else [raw_paths]
    items = [str(x).strip() for x in items if str(x).strip()]
    if not items:
        return None
    req_scale = inputs.get("global.lora_scale")
    if req_scale is not None:
        scale = float(req_scale)
    elif defaults.get("lora_scale") is not None:
        scale = float(defaults["lora_scale"])
    else:
        raise ContractRefusal(
            "ZERO FALLBACK: --lora-scale is required when --lora-path is given (this container declares no default lora_scale)."
        )
    by_comp = parse_lora_target_files(topology, items)
    return {comp: [(p, scale) for p in paths] for comp, paths in by_comp.items()}


def extract_lora_base_names(header: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    """Extract and validate `(weight_bases, bias_bases)` from a safetensors header (refusing unknown keys)."""
    downs: Dict[str, Tuple[int, ...]] = {}
    ups: Dict[str, Tuple[int, ...]] = {}
    b_biases: Dict[str, Tuple[int, ...]] = {}
    dora_mags: Dict[str, Tuple[int, ...]] = {}
    alpha_bases: Set[str] = set()
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, Mapping):
            raise ValueError(f"ZERO FALLBACK: invalid safetensors header entry for {key!r}.")
        parsed = _parse_lora_tensor_key(key)
        if parsed is None:
            raise ValueError(f"ZERO FALLBACK: unsupported/unknown LoRA tensor key {key!r}.")
        kind, base = parsed
        shape = tuple(int(d) for d in (meta.get("shape") or ()))
        if kind == "A":
            downs[base] = shape
        elif kind == "B":
            ups[base] = shape
        elif kind == "B_bias":
            b_biases[base] = shape
        elif kind == "dora_mag":
            dora_mags[base] = shape
        elif kind == "alpha":
            alpha_bases.add(base)
        elif kind == "dora_scale":
            _warn_ignored_dora_scale(key)
    bases = sorted(set(downs) | set(ups))
    _check_orphan_lora_keys(set(bases), b_biases, dora_mags, alpha_bases)
    for base in bases:
        if base not in downs or base not in ups:
            raise ValueError(f"ZERO FALLBACK: incomplete LoRA pair for {base!r} (missing A/down or B/up).")
        _, out_ch = _validate_lora_ab_shapes(base, downs[base], ups[base])
        if base in b_biases and b_biases[base] != (out_ch,):
            raise ValueError(
                f"ZERO FALLBACK: incompatible LoRA bias shape {b_biases[base]} for {base!r} (expected ({out_ch},))."
            )
        if base in dora_mags:
            _validate_dora_mag_shape(dora_mags[base], out_ch, base)
    if not bases:
        raise ValueError("ZERO FALLBACK: no LoRA weight pairs found in safetensors file.")
    return bases, sorted(b_biases)


def resolve_lora_target_keys(
    cache_path: Path,
    component: str,
    lora_paths: Sequence[Path],
) -> Set[str]:
    """Resolve deduplicated NeuroTax weight and bias keys touched by `lora_paths` (header-only I/O)."""
    forward = _load_neurotax_map(cache_path, component)
    underscore_w = _build_underscore_index(forward, param_suffix=".weight")
    underscore_b = _build_underscore_index(forward, param_suffix=".bias")
    keys: Set[str] = set()
    for path in lora_paths:
        header = read_safetensors_header(path)
        weight_bases, bias_bases = extract_lora_base_names(header)
        for base in weight_bases:
            keys.add(_resolve_base_to_neurotax(base, forward, underscore_w, path, component, param_suffix=".weight"))
        for base in bias_bases:
            keys.add(_resolve_base_to_neurotax(base, forward, underscore_b, path, component, param_suffix=".bias"))
    return keys


def resolve_lora_targets_for_plan(
    cache_path: Path,
    topology: Mapping[str, Any],
    raw_lora_path: Any,
) -> Dict[str, Set[str]]:
    """Resolve `{component_name: {neurotax_weight_keys}}` for Prism planning from `--lora-path`."""
    by_comp = parse_lora_target_files(topology, raw_lora_path)
    return {comp: resolve_lora_target_keys(Path(cache_path), comp, paths) for comp, paths in by_comp.items()}


def lora_backup_weight_bytes(
    entries: Sequence[Tuple[str, int, Any, Any]],
    target_keys: Set[str],
    dtype_mult: float,
    held_quant: Optional[Mapping[str, int]] = None,
) -> int:
    """Bytes held by the original-weight backup tensors kept beside LoRA-fused weights for one component."""
    if not target_keys:
        return 0
    total = 0
    for name, stored_bytes, _shape, _dtype in entries:
        if name in target_keys:
            if held_quant and name in held_quant:
                total += int(held_quant[name])
            else:
                total += int(int(stored_bytes) * dtype_mult)
        elif name.endswith("_scale") and name[:-6] in target_keys:
            if not (held_quant and name[:-6] in held_quant):
                total += int(int(stored_bytes) * dtype_mult)
    return total


def plan_lora_targets(container: Any, topology: Mapping[str, Any], input_config: Any) -> Dict[str, Set[str]]:
    """Resolve `{component: {neurotax_weight_keys}}` for PrismSolver._compute_memory when `input_config.lora_path` is set."""
    raw_lora = getattr(input_config, "lora_path", None)
    if not raw_lora:
        return {}
    cache_path = getattr(container, "cache_path", None) or getattr(container, "_cache_path", None)
    if cache_path is None:
        raise ContractRefusal("ZERO FALLBACK: container has no cache_path; cannot price user LoRA backup weights.")
    return resolve_lora_targets_for_plan(cache_path, topology, raw_lora)


def component_lora_backup_bytes(
    executed_comp: Any,
    target_keys: Optional[Set[str]],
    entries: Optional[Sequence[Tuple[str, int, Any, Any]]],
    dtype_mult: float,
    quant: Any,
) -> int:
    """Compute original-weight backup bytes for one component during Prism memory accounting."""
    if not target_keys:
        return 0
    if entries is None:
        widx = getattr(executed_comp, "weights_index", None) or getattr(executed_comp, "weight_index", None)
        wtensors = widx.get("tensors") if isinstance(widx, dict) and isinstance(widx.get("tensors"), dict) else widx
        if isinstance(wtensors, dict):
            entries = [
                (k, int(m.get("size_bytes", 0)), m.get("shape"), m.get("dtype"))
                for k, m in wtensors.items() if isinstance(m, dict)
            ]
    if entries is None:
        return 0
    return lora_backup_weight_bytes(entries, target_keys, dtype_mult, held_quant=(quant.held if quant is not None else None))


def scale_sizes_for_lora(
    sizes_by_comp: Mapping[str, Mapping[str, int]],
    wmult: Mapping[str, float],
    lora_keys_by_comp: Mapping[str, Set[str]],
) -> Dict[str, Dict[str, int]]:
    """Scale per-key weight sizes by `wmult` and double LoRA-targeted keys (original + fused held during segment)."""
    out: Dict[str, Dict[str, int]] = {}
    for name, sizes in sizes_by_comp.items():
        mult = wmult.get(name)
        tkeys = lora_keys_by_comp.get(name)
        out[name] = {
            k: (int(v * mult) if mult is not None else v)
            * (2 if tkeys and (k in tkeys or (k.endswith("_scale") and k[:-6] in tkeys)) else 1)
            for k, v in sizes.items()
        }
    return out


def _lora_effective_scale(alpha: float, rank: int, lora_scale: float, *, use_rslora: bool = False) -> np.float32:
    denom = math.sqrt(float(rank)) if use_rslora else float(rank)
    return np.float32((float(alpha) / denom) * float(lora_scale))


def compute_lora_delta_np(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    alpha: float,
    lora_scale: float,
    *,
    use_rslora: bool = False,
) -> np.ndarray:
    """Compute exact `float32` LoRA weight delta matching peft/diffusers for Linear (2D) and Conv1d/2d/3d (3D/4D/5D)."""
    scale = _lora_effective_scale(alpha, int(a_arr.shape[0]), lora_scale, use_rslora=use_rslora)
    b_2d = b_arr.reshape(b_arr.shape[0], b_arr.shape[1])
    a_2d = a_arr.reshape(a_arr.shape[0], -1)
    out_shape = (b_arr.shape[0],) + a_arr.shape[1:]
    return (b_2d @ a_2d).reshape(out_shape) * scale


def resolve_lora_deltas(
    cache_path: Path,
    component: str,
    lora_files: Sequence[Tuple[Path, float]],
) -> List[LoraDelta]:
    """Load LoRA files for `component` and compute exact `float32` deltas (Linear, Conv1d/2d/3d, DoRA, bias)."""
    forward = _load_neurotax_map(cache_path, component)
    underscore_w = _build_underscore_index(forward, param_suffix=".weight")
    underscore_b = _build_underscore_index(forward, param_suffix=".bias")
    deltas: List[LoraDelta] = []
    for path, lora_scale in lora_files:
        tensors, raw_meta = load_safetensors_with_metadata_np(path)
        adapter_meta = _parse_lora_adapter_metadata(raw_meta)
        pairs = extract_lora_pairs_detailed(tensors, adapter_metadata=adapter_meta)
        for pair in pairs:
            delta = compute_lora_delta_np(
                pair.a_arr, pair.b_arr, pair.alpha, lora_scale, use_rslora=pair.use_rslora
            )
            dst = _resolve_base_to_neurotax(pair.base, forward, underscore_w, path, component, param_suffix=".weight")
            deltas.append(LoraDelta(dst, delta, pair.dora_magnitude))
            if pair.b_bias is not None:
                scale = _lora_effective_scale(pair.alpha, int(pair.a_arr.shape[0]), lora_scale, use_rslora=pair.use_rslora)
                bias_delta = (pair.b_bias * scale).astype(np.float32, copy=False)
                dst_bias = _resolve_base_to_neurotax(
                    pair.base, forward, underscore_b, path, component, param_suffix=".bias"
                )
                deltas.append(LoraDelta(dst_bias, bias_delta))
    return deltas


def _apply_dora_magnitude_np(eff: np.ndarray, magnitude_f32: np.ndarray, target_key: str) -> np.ndarray:
    """Rescale `(W + delta)` by `magnitude / ||W + delta||_2` along output channels (peft DoRA merge parity)."""
    out_ch = eff.shape[0]
    if magnitude_f32.size != out_ch:
        raise ValueError(
            f"ZERO FALLBACK: DoRA magnitude size {magnitude_f32.size} does not match "
            f"weight out_channels {out_ch} for {target_key!r}."
        )
    wnorm = np.linalg.norm(eff.reshape(out_ch, -1), axis=1).astype(np.float32)
    dora_factor = (magnitude_f32.reshape(out_ch) / wnorm).reshape((out_ch,) + (1,) * (eff.ndim - 1))
    return (dora_factor * eff).astype(np.float32, copy=False)


def apply_deltas_np(
    base_weight_f32: np.ndarray,
    deltas: Sequence[LoraDelta],
) -> np.ndarray:
    """Apply one or more `LoraDelta`s (including optional DoRA magnitude rescaling) onto a `float32` copy."""
    eff = np.array(base_weight_f32, dtype=np.float32, copy=True)
    for d in deltas:
        if tuple(d.delta_f32.shape) != tuple(eff.shape):
            raise ValueError(
                f"ZERO FALLBACK: LoRA delta shape {tuple(d.delta_f32.shape)} does not match weight shape {tuple(eff.shape)}."
            )
        eff = eff + d.delta_f32
        if d.dora_magnitude_f32 is not None:
            eff = _apply_dora_magnitude_np(eff, d.dora_magnitude_f32, d.target_key)
    return eff


def apply_lora_to_weights_dict(
    weights: Dict[str, Any],
    deltas: Sequence[LoraDelta],
    *,
    to_f32_np: Callable[[Any], np.ndarray],
    from_f32_np: Callable[[np.ndarray, Any], Any],
    allow_missing_for_streaming: bool = False,
) -> Dict[str, Any]:
    """Non-destructively apply `deltas` to `weights` in-place (replacing dict entries with NEW tensors),
    returning `{key: original_tensor}` for exact restoration in `finally:`. Supports quantized int8+scale weights."""
    by_key: Dict[str, List[LoraDelta]] = {}
    for d in deltas:
        by_key.setdefault(d.target_key, []).append(d)
    restores: Dict[str, Any] = {}
    updates: Dict[str, Any] = {}
    for key, key_deltas in by_key.items():
        if key not in weights:
            if allow_missing_for_streaming:
                continue
            raise ValueError(f"ZERO FALLBACK: LoRA target weight {key!r} is not present in loaded component weights.")
        orig = weights[key]
        scale_key = f"{key}_scale"
        if scale_key in weights and str(getattr(orig, "dtype", "")).lower().endswith("int8"):
            orig_scale = weights[scale_key]
            q_np = to_f32_np(orig)
            sc_np = to_f32_np(orig_scale)
            eff_f32 = apply_deltas_np(q_np * sc_np, key_deltas)
            max_abs = np.maximum(np.max(np.abs(eff_f32), axis=-1, keepdims=True), np.float32(1e-8))
            new_sc = (max_abs / np.float32(127.0)).astype(np.float32)
            new_q = np.clip(np.rint(eff_f32 / new_sc), -127, 127).astype(np.int8)
            restores[key] = orig
            restores[scale_key] = orig_scale
            updates[key] = from_f32_np(new_q, orig)
            updates[scale_key] = from_f32_np(new_sc.reshape(sc_np.shape), orig_scale)
        else:
            w_f32 = to_f32_np(orig)
            eff_f32 = apply_deltas_np(w_f32, key_deltas)
            restores[key] = orig
            updates[key] = from_f32_np(eff_f32, orig)
    weights.update(updates)
    return restores


def invalidate_executor_weight_bindings(executor: Any, strategy: Any = None, comp_name: Optional[str] = None) -> None:
    """Drop cached weight bindings, captured sequence/replay graphs, and strategy host copies (e.g. zero3)."""
    if strategy is not None and comp_name is not None:
        on_replaced = getattr(strategy, "weights_replaced", None)
        if callable(on_replaced):
            on_replaced(comp_name)
    if hasattr(executor, "_weight_map_held"):
        setattr(executor, "_weight_map_held", None)
    cseq = getattr(executor, "_compiled_seq", None)
    if cseq is not None and hasattr(cseq, "drop_slots"):
        cseq.drop_slots(weights=True)
    tseq = getattr(executor, "_triton_seq", None)
    if tseq is not None:
        if tseq.__dict__.get("_replay_plans"):
            from neurobrix import branch_door
            branch_door.module("replay", mode="triton").retire_sequence_plans(tseq)
        setattr(tseq, "_bound_sig", None)
        setattr(tseq, "_deferred_weight_bind", None)


def run_segment_with_user_lora(base: Any, seg_exec: Any, feed: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Run one streamed segment executor, applying and restoring `base.user_lora_apply` on the fly when armed."""
    apply_fn = getattr(base, "user_lora_apply", None)
    weights = getattr(seg_exec, "_weights", None) if apply_fn is not None else None
    restores = apply_fn(weights) if apply_fn is not None and isinstance(weights, dict) else None
    if restores:
        invalidate_executor_weight_bindings(seg_exec)
    try:
        return seg_exec.run(feed, *args, **kwargs) or {}
    finally:
        if restores and isinstance(weights, dict):
            weights.update(restores)
            invalidate_executor_weight_bindings(seg_exec)
