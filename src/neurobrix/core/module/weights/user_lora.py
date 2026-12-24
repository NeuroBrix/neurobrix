"""User LoRA loader and weight-delta resolver (`--lora-path`, `--lora-scale`).

Pure Python + NumPy (zero Torch, zero nbxtensor): maps external safetensors LoRA pairs onto container
NeuroTax keys via `components/<component>/neurotax_map.json`, supporting resident, fused, quantized,
TP-sharded, and streaming weights, with exact restoration at end of request.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal

_LORA_PREFIXES = ("base_model.model.", "diffusion_model.", "transformer.", "unet.")
_A_SUFFIXES = (".lora_A.default.weight", ".lora_A.weight", ".lora.down.weight", ".lora_down.weight")
_B_SUFFIXES = (".lora_B.default.weight", ".lora_B.weight", ".lora.up.weight", ".lora_up.weight")
_ST_DTYPES = {
    "F32": np.float32, "F16": np.float16, "F64": np.float64,
    "I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64, "U8": np.uint8,
}


class LoraDelta(NamedTuple):
    target_key: str
    delta_f32: np.ndarray
    fused_slice: Optional[Tuple[int, int, int]]  # (axis, start, end) when target is a fused weight


def load_safetensors_np(path: Path) -> Dict[str, np.ndarray]:
    """Load a `.safetensors` file as NumPy float32/native arrays without importing Torch."""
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
    return out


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


def extract_lora_pairs(tensors: Mapping[str, np.ndarray]) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
    """Pair `(lora_A/down, lora_B/up)` tensors and optional `alpha` (defaults to rank per peft/diffusers LoRALayer)."""
    downs: Dict[str, np.ndarray] = {}
    ups: Dict[str, np.ndarray] = {}
    alphas: Dict[str, float] = {}
    for key, arr in tensors.items():
        matched = False
        for suf in _A_SUFFIXES:
            if key.endswith(suf):
                downs[key[:-len(suf)]] = arr
                matched = True
                break
        if matched:
            continue
        for suf in _B_SUFFIXES:
            if key.endswith(suf):
                ups[key[:-len(suf)]] = arr
                matched = True
                break
        if matched:
            continue
        if key.endswith(".alpha"):
            alphas[key[:-len(".alpha")]] = float(np.asarray(arr).reshape(-1)[0])
    bases = sorted(set(downs) | set(ups))
    pairs: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
    for base in bases:
        if base not in downs or base not in ups:
            raise ValueError(f"ZERO FALLBACK: incomplete LoRA pair for {base!r} (missing A/down or B/up).")
        a_arr = np.asarray(downs[base], dtype=np.float32)
        b_arr = np.asarray(ups[base], dtype=np.float32)
        if a_arr.ndim != 2 or b_arr.ndim != 2 or b_arr.shape[1] != a_arr.shape[0]:
            raise ValueError(f"ZERO FALLBACK: incompatible LoRA shapes for {base!r}: B={b_arr.shape}, A={a_arr.shape}.")
        rank = int(a_arr.shape[0])
        if rank <= 0:
            raise ValueError(f"ZERO FALLBACK: invalid LoRA rank {rank} for {base!r}.")
        alpha = alphas.get(base, float(rank))
        pairs.append((base, a_arr, b_arr, float(alpha)))
    if not pairs:
        raise ValueError("ZERO FALLBACK: no LoRA weight pairs found in safetensors file.")
    return pairs


def _load_neurotax_map(cache_path: Path, component: str) -> Tuple[Dict[str, str], Dict[str, Tuple[str, int, int, int]]]:
    """Load `components/<component>/neurotax_map.json` -> `(forward_map, fused_slices)`."""
    mp = Path(cache_path) / "components" / component / "neurotax_map.json"
    if not mp.is_file():
        raise ContractRefusal(f"ZERO FALLBACK: missing {mp}; cannot map user LoRA weights for component {component!r}.")
    raw = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK: {mp} must be a JSON object.")
    mappings = raw.get("mappings") if isinstance(raw.get("mappings"), Mapping) else raw
    forward: Dict[str, str] = {}
    fused: Dict[str, Tuple[str, int, int, int]] = {}
    for orig, dst in mappings.items():
        if isinstance(dst, str):
            forward[orig] = dst
        elif isinstance(dst, Mapping) and "target" in dst and "start" in dst and "end" in dst:
            fused[orig] = (str(dst["target"]), int(dst.get("axis", 0)), int(dst["start"]), int(dst["end"]))
    fused_block = raw.get("fused")
    if isinstance(fused_block, Mapping):
        for orig, info in fused_block.items():
            if isinstance(info, Mapping) and "target" in info and "start" in info and "end" in info:
                fused[orig] = (str(info["target"]), int(info.get("axis", 0)), int(info["start"]), int(info["end"]))
    return forward, fused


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
    loop_comps = list((((topology or {}).get("flow") or {}).get("loop") or {}).get("components") or ())
    if not loop_comps:
        raise ContractRefusal("ZERO FALLBACK: container declares no loop denoiser components for --lora-path.")
    targets: Dict[str, List[Tuple[Path, float]]] = {}
    for entry in items:
        if "=" in entry:
            comp, path_str = entry.split("=", 1)
            comp = comp.strip()
            if comp not in loop_comps:
                raise ValueError(f"ZERO FALLBACK: --lora-path target component {comp!r} is not in loop denoisers {loop_comps}.")
        else:
            if len(loop_comps) > 1:
                raise ValueError(
                    f"ZERO FALLBACK: model has multiple denoisers {loop_comps}; specify component=path "
                    f"(e.g. --lora-path {loop_comps[0]}=file.safetensors) instead of an untargeted path."
                )
            comp, path_str = loop_comps[0], entry
        targets.setdefault(comp, []).append((Path(path_str.strip()), scale))
    return targets


def resolve_lora_deltas(
    cache_path: Path,
    component: str,
    lora_files: Sequence[Tuple[Path, float]],
) -> List[LoraDelta]:
    """Load LoRA files for `component` and compute exact `float32` deltas `(B @ A) * (alpha / rank) * lora_scale`."""
    forward, fused = _load_neurotax_map(cache_path, component)
    deltas: List[LoraDelta] = []
    for path, lora_scale in lora_files:
        tensors = load_safetensors_np(path)
        pairs = extract_lora_pairs(tensors)
        for base, a_arr, b_arr, alpha in pairs:
            rank = float(a_arr.shape[0])
            delta = (b_arr @ a_arr) * np.float32((alpha / rank) * float(lora_scale))
            stripped = _strip_lora_prefix(base)
            candidates = (f"{base}.weight", f"{stripped}.weight", base, stripped)
            found = False
            for cand in candidates:
                if cand in fused:
                    tgt, ax, st, en = fused[cand]
                    deltas.append(LoraDelta(tgt, delta, (ax, st, en)))
                    found = True
                    break
                if cand in forward:
                    deltas.append(LoraDelta(forward[cand], delta, None))
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"ZERO FALLBACK: LoRA key {base!r} (from {path}) does not match any tensor in "
                    f"components/{component}/neurotax_map.json."
                )
    return deltas


def apply_deltas_np(
    base_weight_f32: np.ndarray,
    deltas: Sequence[LoraDelta],
) -> np.ndarray:
    """Apply one or more `LoraDelta`s onto a `float32` copy of `base_weight_f32` (direct or fused-slice)."""
    eff = np.array(base_weight_f32, dtype=np.float32, copy=True)
    for d in deltas:
        if d.fused_slice is not None:
            ax, st, en = d.fused_slice
            sl = [slice(None)] * eff.ndim
            sl[ax] = slice(st, en)
            sub = eff[tuple(sl)]
            if tuple(sub.shape) != tuple(d.delta_f32.shape):
                raise ValueError(
                    f"ZERO FALLBACK: fused LoRA delta shape {tuple(d.delta_f32.shape)} does not match "
                    f"slice {d.fused_slice} shape {tuple(sub.shape)} of {d.target_key!r}."
                )
            eff[tuple(sl)] = sub + d.delta_f32
        else:
            if tuple(d.delta_f32.shape) != tuple(eff.shape):
                raise ValueError(
                    f"ZERO FALLBACK: LoRA delta shape {tuple(d.delta_f32.shape)} does not match weight shape {tuple(eff.shape)}."
                )
            eff = eff + d.delta_f32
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
