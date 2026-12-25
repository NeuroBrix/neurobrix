"""Long-context extension by the creator's method (Amendment 61, contract 2.6 `lm_config.long_context`).

Pure Python + NumPy (no torch, no nbxtensor): shared by both branches, Prism, prompt_length and serving.
- YaRN (5 models: Qwen2.5-Coder 7B/14B, Qwen3-Coder-30B, Qwen3.8-27B, Qwen3-VL-30B): computes the scaled `inv_freq`
  table (float64 ramp bounds -> float32 single-op arithmetic, bit-exact to Amendment 61 table_sha256) and attention
  scale `0.1 * ln(factor) + 1.0`, then patches the component's loaded TensorDAG BEFORE optimization passes and
  compilation.
- Selection rule (Amendment 61 §3 + QA phrase 1): ONLY an explicit request `max_tokens` pushes a prompt past the
  native `max_position_embeddings` window; the container's `max_tokens` (or open bound) stays inside the window that
  holds the prompt. An explicit `rope_factor >= 1.0` activates YaRN from the first token.
"""
from __future__ import annotations

import base64
import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

LONG_CONTEXT_METHODS = ("yarn", "dual_chunk_attention")


@dataclass(frozen=True)
class YarnPlan:
    """Resolved YaRN long-context activation for one request or session."""
    factor: float
    window: int
    scale: float
    component: str
    inv_freq: str
    scale_ops: Tuple[str, str]
    original_max_position_embeddings: int
    beta_fast: float
    beta_slow: float
    rope_theta: float
    attention_factor: Optional[float]


def parse_long_context(defaults: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Read and validate `lm_config.long_context` when present; None when the container declares none."""
    lm = (defaults or {}).get("lm_config")
    if not isinstance(lm, Mapping) or lm.get("long_context") is None:
        return None
    where = "runtime/defaults.json lm_config.long_context"
    lc = read_fact(lm, "long_context", where="runtime/defaults.json lm_config", kind=dict)
    method = read_fact(lc, "method", where=where, kind=str, allowed=LONG_CONTEXT_METHODS)
    out = dict(lc)
    out["method"] = method
    return out


def validate_rope_factor(value: Any) -> float:
    """Validate an explicit `rope_factor` / `--rope-factor`: finite float >= 1.0."""
    if isinstance(value, bool):
        raise ValueError(f"rope_factor must be a number >= 1.0, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rope_factor must be a number >= 1.0, got {value!r}") from exc
    if not math.isfinite(f) or f < 1.0:
        raise ValueError(f"rope_factor must be a finite number >= 1.0, got {value!r}")
    return f


def yarn_scale(factor: float, attention_factor: Optional[float] = None) -> float:
    """YaRN attention scale (`attention_factor` when declared, else `0.1 * ln(factor) + 1.0` in float64)."""
    if attention_factor is not None:
        return float(attention_factor)
    return float(0.1 * math.log(float(factor)) + 1.0)


def yarn_inv_freq(inv_freq: np.ndarray, *, factor: float, original_max_position_embeddings: int,
                  rope_theta: float, beta_fast: float, beta_slow: float) -> np.ndarray:
    """Compute YaRN `inv_freq` from the graph's native `inv_freq` (Amendment 61 §4, float32 little-endian)."""
    inv_f32 = np.asarray(inv_freq, dtype=np.float32)
    d = int(inv_f32.shape[0]) * 2
    o = float(original_max_position_embeddings)
    ln_theta = math.log(float(rope_theta))

    def _rot(b: float) -> float:
        return (d * math.log(o / (2.0 * math.pi * b))) / (2.0 * ln_theta)

    low = float(max(math.floor(_rot(float(beta_fast))), 0))
    high = float(min(math.ceil(_rot(float(beta_slow))), d - 1))
    if low == high:
        high += 0.001
    idx = np.arange(inv_f32.shape[0], dtype=np.float32)
    ramp = (idx - np.float32(low)) / np.float32(high - low)
    mask = np.float32(1.0) - np.clip(ramp, np.float32(0.0), np.float32(1.0))
    extrap = inv_f32 * mask
    interp = (inv_f32 / np.float32(factor)) * (np.float32(1.0) - mask)
    return (interp + extrap).astype("<f4")


def _yarn_fields(defaults: Mapping[str, Any], lc: Mapping[str, Any]) -> Dict[str, Any]:
    where = "runtime/defaults.json lm_config.long_context"
    lm = defaults["lm_config"]
    ops = read_fact(lc, "scale_ops", where=where, kind=list)
    if len(ops) != 2 or not all(isinstance(x, str) and x for x in ops):
        raise ContractRefusal(f"ZERO FALLBACK: {where} 'scale_ops' must be a list of 2 op uids, got {ops!r}")
    steps = read_fact(lc, "steps", where=where, kind=list)
    attn = lc.get("attention_factor")
    if attn is not None:
        attn = float(read_fact(lc, "attention_factor", where=where, kind=float))
    max_w = lc.get("max_window")
    if max_w is not None:
        max_w = int(read_fact(lc, "max_window", where=where, kind=int))
    return {
        "component": read_fact(lc, "component", where=where, kind=str),
        "inv_freq": read_fact(lc, "inv_freq", where=where, kind=str),
        "scale_ops": (ops[0], ops[1]),
        "original_max_position_embeddings": int(read_fact(lc, "original_max_position_embeddings", where=where, kind=int)),
        "beta_fast": float(read_fact(lc, "beta_fast", where=where, kind=float)),
        "beta_slow": float(read_fact(lc, "beta_slow", where=where, kind=float)),
        "rope_theta": float(read_fact(lm, "rope_theta", where="runtime/defaults.json lm_config", kind=float)),
        "attention_factor": attn,
        "max_window": max_w,
        "steps": steps,
    }


def yarn_window_for_factor(fields: Mapping[str, Any], factor: float) -> int:
    """Window opened by `factor`: max(floor(o * factor), step windows for step.factor <= factor), capped by max_window."""
    o = int(fields["original_max_position_embeddings"])
    opened = math.floor(o * float(factor))
    for step in fields["steps"]:
        if float(step["factor"]) <= float(factor):
            opened = max(opened, int(step["window"]))
    max_w = fields.get("max_window")
    return min(opened, int(max_w)) if max_w is not None else opened


def max_long_context_window(defaults: Optional[Mapping[str, Any]], max_context: Optional[int] = None,
                            rope_factor: Optional[float] = None) -> Optional[int]:
    """Largest context window this container can serve (native, or YaRN ceiling), capped by `max_context`.
    `dual_chunk_attention` stays at native until A15b implements its attention brick."""
    lm = (defaults or {}).get("lm_config")
    if not isinstance(lm, Mapping):
        return None
    native = int(read_fact(lm, "max_position_embeddings", where="runtime/defaults.json lm_config", kind=int))
    lc = parse_long_context(defaults)
    ceiling = native
    if lc is not None and lc["method"] == "yarn":
        fields = _yarn_fields(defaults, lc)
        step_max = max((int(s["window"]) for s in fields["steps"]), default=native)
        if rope_factor is not None:
            ceiling = max(native, yarn_window_for_factor(fields, validate_rope_factor(rope_factor)))
        else:
            ceiling = max(native, step_max)
    from neurobrix.core.state.price import effective_kv_window
    return effective_kv_window(ceiling, max_context)


def effective_long_context_window(
    defaults: Optional[Mapping[str, Any]], *, serve_mode: bool = False,
    prompt_tokens: Optional[int] = None, request_max_tokens: Optional[int] = None,
    rope_factor: Optional[float] = None, max_context: Optional[int] = None,
) -> Optional[int]:
    """Single source of truth for the effective context window (shared by Prism and runtime execution)."""
    from neurobrix.core.state.price import effective_kv_window
    lm = (defaults or {}).get("lm_config")
    if not isinstance(lm, Mapping) or lm.get("max_position_embeddings") is None:
        return None
    native = int(read_fact(lm, "max_position_embeddings", where="runtime/defaults.json lm_config", kind=int))
    lc = parse_long_context(defaults)
    if lc is None:
        return effective_kv_window(native, max_context)
    if serve_mode or prompt_tokens is None:
        if rope_factor is not None and lc["method"] == "yarn":
            fields = _yarn_fields(defaults, lc)
            return effective_kv_window(yarn_window_for_factor(fields, validate_rope_factor(rope_factor)), max_context)
        return max_long_context_window(defaults, max_context)
    if lc["method"] == "yarn":
        plan = choose_yarn(defaults, int(prompt_tokens), request_max_tokens,
                           rope_factor=rope_factor, max_context=max_context)
        return plan.window if plan is not None else effective_kv_window(native, max_context)
    return effective_kv_window(native, max_context)


def resolve_yarn_turn(
    defaults: Optional[Mapping[str, Any]], prompt_tokens: int,
    request_max_tokens: Optional[int] = None, *,
    rope_factor: Optional[float] = None, max_context: Optional[int] = None,
) -> Tuple[Optional[YarnPlan], Optional[int]]:
    """ONE decision for every door: returns `(yarn_plan_or_None, active_window)`."""
    lm = (defaults or {}).get("lm_config")
    if not isinstance(lm, Mapping) or lm.get("max_position_embeddings") is None:
        return None, None
    from neurobrix.core.state.price import effective_kv_window
    native = effective_kv_window(
        int(read_fact(lm, "max_position_embeddings", where="runtime/defaults.json lm_config", kind=int)),
        max_context,
    )
    plan = choose_yarn(defaults, int(prompt_tokens), request_max_tokens,
                       rope_factor=rope_factor, max_context=max_context)
    return plan, (plan.window if plan is not None else native)


def clamp_turn_max_tokens(
    defaults: Optional[Mapping[str, Any]], prompt_tokens: int,
    request_max_tokens: Optional[int], active_window: Optional[int],
) -> Optional[int]:
    """Bound a turn's decode length to what remains in `active_window` when the request gave no `max_tokens`."""
    if request_max_tokens is not None or active_window is None or prompt_tokens <= 0:
        return request_max_tokens
    left = int(active_window) - int(prompt_tokens)
    if left < 1:
        return None
    if defaults is not None and "max_tokens" in defaults:
        container_mt = read_fact(defaults, "max_tokens", where="runtime/defaults.json", kind=int, nullable=True)
        if container_mt is not None and container_mt > 0:
            return min(container_mt, left)
    return left


def apply_long_context_kv(decl, container_or_lm, *, serve_mode: bool = False, input_config=None):
    """Adjust a Prism `_kv_declared` `(decoder, entry)` window for YaRN / long_context when declared (no-op otherwise)."""
    if decl is None or container_or_lm is None:
        return decl
    if isinstance(container_or_lm, Mapping):
        lm_config = container_or_lm
    else:
        defaults = getattr(container_or_lm, "defaults", None)
        if not isinstance(defaults, Mapping):
            import json as _json
            cache = getattr(container_or_lm, "cache_path", None) or getattr(container_or_lm, "_cache_path", None)
            dp = Path(cache) / "runtime" / "defaults.json" if cache else None
            defaults = _json.loads(dp.read_text(encoding="utf-8")) if (dp and dp.is_file()) else {}
        lm_config = defaults.get("lm_config") if isinstance(defaults, Mapping) else None
    if not isinstance(lm_config, Mapping) or not lm_config.get("long_context"):
        return decl
    decoder, entry = decl
    win = effective_long_context_window(
        {"lm_config": lm_config}, serve_mode=bool(serve_mode),
        prompt_tokens=getattr(input_config, "seq_len", None),
        request_max_tokens=getattr(input_config, "decode_tokens", None),
        rope_factor=getattr(input_config, "rope_factor", None),
        max_context=getattr(input_config, "max_context", None),
    )
    return (decoder, {**entry, "window": int(win)}) if win is not None else decl


def _make_yarn_plan(fields: Mapping[str, Any], factor: float, window: int) -> YarnPlan:
    return YarnPlan(
        factor=float(factor), window=int(window), scale=yarn_scale(factor, fields["attention_factor"]),
        component=fields["component"], inv_freq=fields["inv_freq"], scale_ops=fields["scale_ops"],
        original_max_position_embeddings=fields["original_max_position_embeddings"],
        beta_fast=fields["beta_fast"], beta_slow=fields["beta_slow"],
        rope_theta=fields["rope_theta"], attention_factor=fields["attention_factor"],
    )


def choose_yarn(defaults: Optional[Mapping[str, Any]], prompt_tokens: int,
                request_max_tokens: Optional[int] = None, *,
                rope_factor: Optional[float] = None, max_context: Optional[int] = None) -> Optional[YarnPlan]:
    """Choose the active YaRN plan for a request, or None when native RoPE serves it (Amendment 61 §3 + QA phrase 1).

    Raises ContextLengthExceeded when the request exceeds all declared steps (naming the largest window and
    `--rope-factor` / `rope_factor`).
    """
    lc = parse_long_context(defaults)
    if lc is None or lc["method"] != "yarn":
        if rope_factor is not None:
            validate_rope_factor(rope_factor)
        return None
    fields = _yarn_fields(defaults, lc)
    native = int(read_fact(defaults["lm_config"], "max_position_embeddings",
                           where="runtime/defaults.json lm_config", kind=int))
    from neurobrix.core.state.price import effective_kv_window
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded

    if rope_factor is not None:
        f = validate_rope_factor(rope_factor)
        win = effective_kv_window(yarn_window_for_factor(fields, f), max_context)
        need = prompt_tokens + (int(request_max_tokens) if request_max_tokens is not None else 1)
        if need > win:
            raise ContextLengthExceeded(
                f"this prompt needs {need} positions and rope_factor={f} opens at most {win} positions"
            )
        return _make_yarn_plan(fields, f, win)

    # QA phrase 1: only request_max_tokens pushes past native; without it, prompt_tokens < native stays native.
    need = prompt_tokens + (int(request_max_tokens) if request_max_tokens is not None else 1)
    native_cap = effective_kv_window(native, max_context)
    if need <= native_cap:
        return None

    largest = native_cap
    for step in fields["steps"]:
        step_w = effective_kv_window(int(step["window"]), max_context)
        largest = max(largest, step_w)
        if need <= step_w:
            return _make_yarn_plan(fields, float(step["factor"]), step_w)

    raise ContextLengthExceeded(
        f"this prompt needs {need} positions and the largest declared long-context window is {largest} "
        f"(pass --rope-factor / rope_factor to open a larger window)"
    )


def _read_inv_freq_f32(record: Mapping[str, Any], constants_dir: Optional[Path]) -> np.ndarray:
    if record.get("constant_inline") is not None:
        raw = base64.b64decode(record["constant_inline"])
        return np.frombuffer(raw, dtype="<f4").copy().reshape(tuple(record["shape"]))
    key = record.get("constant_key")
    if key and constants_dir is not None:
        from neurobrix.core.runtime.stored_constants import CONSTANTS_FILE
        import struct
        sf_path = Path(constants_dir) / CONSTANTS_FILE
        with open(sf_path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = __import__("json").loads(f.read(header_len).decode("utf-8"))
            entry = header[key]
            start, end = entry["data_offsets"]
            f.seek(8 + header_len + start)
            raw = f.read(end - start)
        return np.frombuffer(raw, dtype="<f4").copy().reshape(tuple(record["shape"]))
    raise RuntimeError(
        f"ZERO FALLBACK: YaRN inv_freq tensor '{record.get('weight_name')}' has neither constant_inline nor readable constant_key"
    )


def _patch_scale_op(op: Dict[str, Any], op_uid: str, scale: float) -> None:
    if op.get("op_type") != "aten::mul":
        raise RuntimeError(f"ZERO FALLBACK: YaRN scale_op '{op_uid}' has op_type={op.get('op_type')!r}, expected 'aten::mul'")
    attrs = op.get("attributes") or {}
    args = attrs.get("args")
    if not isinstance(args, list):
        raise RuntimeError(f"ZERO FALLBACK: YaRN scale_op '{op_uid}' has no attributes.args list")
    replaced = False
    for arg in args:
        if isinstance(arg, dict) and arg.get("type") == "scalar" and float(arg.get("value", 0.0)) == 1.0:
            arg["value"] = float(scale)
            replaced = True
            break
    if not replaced:
        raise RuntimeError(f"ZERO FALLBACK: YaRN scale_op '{op_uid}' has no scalar 1.0 argument to scale")


def patch_yarn_dag(dag: Dict[str, Any], plan: YarnPlan, *, constants_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Patch a component's loaded TensorDAG with YaRN `inv_freq` and `scale_ops` BEFORE passes and compilation."""
    patched = copy.deepcopy(dag)
    tensors = patched.get("tensors") or {}
    ops = patched.get("ops") or {}

    target_tid = None
    for tid, rec in tensors.items():
        if isinstance(rec, dict) and rec.get("constant") and (tid == plan.inv_freq or rec.get("weight_name") == plan.inv_freq):
            target_tid = tid
            break
    if target_tid is None:
        raise RuntimeError(f"ZERO FALLBACK: YaRN inv_freq constant '{plan.inv_freq}' not found in component '{plan.component}' DAG")

    rec = tensors[target_tid]
    base_inv = _read_inv_freq_f32(rec, constants_dir)
    new_inv = yarn_inv_freq(
        base_inv, factor=plan.factor,
        original_max_position_embeddings=plan.original_max_position_embeddings,
        rope_theta=plan.rope_theta, beta_fast=plan.beta_fast, beta_slow=plan.beta_slow,
    )
    rec["constant_inline"] = base64.b64encode(new_inv.tobytes()).decode("ascii")
    rec.pop("constant_key", None)

    for op_uid in plan.scale_ops:
        if op_uid not in ops:
            raise RuntimeError(f"ZERO FALLBACK: YaRN scale_op '{op_uid}' not found in component '{plan.component}' DAG")
        _patch_scale_op(ops[op_uid], op_uid, plan.scale)

    return patched
