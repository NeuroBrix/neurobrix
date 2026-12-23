"""Diffusion guidance extensions (Lot C: C9 PAG, C10 Flex CFG bypass, C27 batch noise & styles, C28 Z-Image CFG,
C30 Sana guidance interval). Pure Python + numpy, zero Torch, shared by both branches."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ---- C9: Perturbed Attention Guidance (Sana, Amendment 59 A) ----

def resolve_pag_config(
    defaults: Mapping[str, Any],
    asked: Mapping[str, Any],
    *,
    scheduler_name: str,
) -> Optional[Dict[str, Any]]:
    """Resolve Sana PAG settings from `generation.guidances.skipped_attention` and request overrides."""
    guidances = defaults.get("guidances") if isinstance(defaults.get("guidances"), Mapping) else {}
    pag = guidances.get("skipped_attention")
    req_scale = asked.get("global.pag_scale")
    if pag is None:
        if req_scale is not None and float(req_scale) > 0:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal("ZERO FALLBACK (red line 23): container declares no `generation.guidances.skipped_attention` for --pag-scale.")
        return None
    if req_scale is None and str(guidances.get("default", "classifier_free")) != "skipped_attention":
        return None
    scale = float(req_scale) if req_scale is not None else float(pag.get("scale", 0.0))
    off_at_most = float(pag.get("off_at_most", 0.0))
    if scale <= off_at_most:
        return None
    allowed_scheds = [str(s) for s in (pag.get("schedulers") or ())]
    if allowed_scheds and scheduler_name not in allowed_scheds:
        log.info("Scheduler %s does not read PAG (supported: %s); falling back to classifier_free.", scheduler_name, allowed_scheds)
        return None
    layers = [int(i) for i in (pag.get("layers") or ())]
    from_time_cfg = pag.get("from_time") if isinstance(pag.get("from_time"), Mapping) else {}
    req_from = asked.get("global.pag_from_time")
    if isinstance(req_from, str) and req_from in from_time_cfg:
        from_time = float(from_time_cfg[req_from])
    elif req_from is not None:
        from_time = float(req_from)
    else:
        from_time = float(from_time_cfg.get("default", 0.0))
    return {"scale": scale, "layers": layers, "from_time": from_time}


def build_skip_self_attention_mask(batch_rows: int, num_layers: int, pag_row_indices: Sequence[int], layers: Sequence[int]) -> np.ndarray:
    """Build `skip_self_attention` int64 `[batch_rows, num_layers]` (1 at `layers` on PAG rows, 0 elsewhere)."""
    mask = np.zeros((int(batch_rows), int(num_layers)), dtype=np.int64)
    for row in pag_row_indices:
        for layer_idx in layers:
            mask[int(row), int(layer_idx)] = 1
    return mask


def combine_pag_guidance(v_uncond: np.ndarray, v_cond: np.ndarray, v_pag: np.ndarray, *, guidance_scale: float, pag_scale: float) -> np.ndarray:
    """SanaPAGPipeline guidance combination: `v_u + g * (v_c - v_u) + pag_scale * (v_c - v_pag)`."""
    return v_uncond + float(guidance_scale) * (v_cond - v_uncond) + float(pag_scale) * (v_cond - v_pag)


# ---- C10: Flex.1-alpha guidance embedder bypass + true CFG (Amendment 59 B) ----

def resolve_flex_guidance(
    defaults: Mapping[str, Any],
    asked: Mapping[str, Any],
) -> Dict[str, Any]:
    """Resolve Flex.1-alpha embedded vs true CFG mode from `generation.guidances` (Amendment 59 B)."""
    guidances = defaults.get("guidances") if isinstance(defaults.get("guidances"), Mapping) else {}
    default_mode = str(guidances.get("default", "embedded"))
    req_mode = asked.get("global.guidance_mode")
    has_neg = bool(asked.get("global.negative_prompt"))
    mode = str(req_mode).strip().lower() if req_mode is not None else ("classifier_free" if (has_neg and guidances.get("classifier_free")) else default_mode)
    if mode == "embedded":
        return {"mode": "embedded", "use_guidance_embedding": 1, "do_cfg": False, "guidance_scale": None, "num_inference_steps": None}
    if mode != "classifier_free":
        raise ValueError(f"Unsupported guidance_mode {mode!r} (expected 'embedded' or 'classifier_free').")
    cf_cfg = guidances.get("classifier_free")
    if not isinstance(cf_cfg, Mapping):
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal("ZERO FALLBACK (red line 23): container declares no `generation.guidances.classifier_free` block.")
    scale = float(asked["global.guidance_scale"]) if asked.get("global.guidance_scale") is not None else float(cf_cfg["guidance_scale"])
    steps = int(asked["global.num_inference_steps"]) if asked.get("global.num_inference_steps") is not None else int(cf_cfg["num_inference_steps"])
    off_at_most = float(cf_cfg.get("off_at_most", 1.00001))
    return {
        "mode": "classifier_free",
        "use_guidance_embedding": 0,
        "do_cfg": scale > off_at_most,
        "guidance_scale": scale,
        "num_inference_steps": steps,
        "formula": str(cf_cfg.get("formula", "uncond_plus_scale_diff")),
    }


# ---- C28: Z-Image-Turbo CFG with normalization and truncation (Tongyi-MAI/Z-Image@26f23eda) ----

def apply_zimage_cfg(
    pos: np.ndarray,
    neg: Optional[np.ndarray],
    *,
    guidance_scale: float,
    t_norm: float,
    cfg_truncation: float = 1.0,
    cfg_normalization: float = 0.0,
) -> np.ndarray:
    """Exact Z-Image CFG (`pipeline.py` L226-266): truncation on `t_norm`, then optional L2 norm clamp."""
    eff_scale = float(guidance_scale)
    if cfg_truncation <= 1.0 and float(t_norm) > float(cfg_truncation):
        eff_scale = 0.0
    if neg is None or eff_scale <= 1.0:
        return pos
    pred = pos + np.float32(eff_scale) * (pos - neg)
    norm_cap = float(cfg_normalization)
    if norm_cap > 0.0:
        if pred.ndim >= 2:
            axes = tuple(range(1, pred.ndim))
            ori_norm = np.linalg.norm(pos.astype(np.float32), axis=axes, keepdims=True)
            new_norm = np.linalg.norm(pred.astype(np.float32), axis=axes, keepdims=True)
            max_norm = ori_norm * norm_cap
            scale = np.where((new_norm > max_norm) & (new_norm > 0.0), max_norm / np.maximum(new_norm, 1e-12), 1.0)
            pred = (pred * scale).astype(pred.dtype, copy=False)
        else:
            ori_norm = float(np.linalg.norm(pos))
            new_norm = float(np.linalg.norm(pred))
            max_norm = ori_norm * norm_cap
            if new_norm > max_norm and new_norm > 0.0:
                pred = pred * np.float32(max_norm / new_norm)
    return pred


# ---- C30: Sana guidance interval (Amendment 59 A, scripts/inference.py L204, L257) ----

def parse_guidance_interval(value: Any, default_bounds: Sequence[float] = (0.0, 1.0)) -> Tuple[float, float]:
    """Parse `lo,hi` or `[lo, hi]` clamped to `[0, 1]` with `lo <= hi`."""
    if value is None or value == "":
        lo, hi = float(default_bounds[0]), float(default_bounds[1])
    elif isinstance(value, str):
        parts = [float(p.strip()) for p in value.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"guidance_interval must have 2 floats (lo,hi), got {value!r}")
        lo, hi = parts[0], parts[1]
    elif isinstance(value, Sequence) and len(value) == 2:
        lo, hi = float(value[0]), float(value[1])
    else:
        raise ValueError(f"guidance_interval must be two floats, got {value!r}")
    lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
    if lo > hi:
        raise ValueError(f"guidance_interval lower bound ({lo}) > upper bound ({hi}).")
    return lo, hi


def guidance_interval_active(
    t_sigma: float,
    bounds: Tuple[float, float],
    *,
    scheduler_name: str,
    supported_schedulers: Optional[Sequence[str]] = None,
) -> bool:
    """Whether guidance applies at sigma `t_sigma` (`bounds[0] < t_sigma < bounds[1]` strictly, Amendment 59 A)."""
    if supported_schedulers and scheduler_name not in supported_schedulers:
        log.info("Scheduler %s does not read guidance_interval (supported: %s); guiding all steps.", scheduler_name, list(supported_schedulers))
        return True
    return float(bounds[0]) < float(t_sigma) < float(bounds[1])


# ---- C27: Multi-image single-seed batch noise & container-declared styles ----

def apply_prompt_style(
    prompt: str,
    negative_prompt: Optional[str],
    style_name: Optional[str],
    styles_table: Any,
) -> Tuple[str, str]:
    """Apply container-declared style from `defaults['styles']` (list of `{name, prompt, negative_prompt}`, Amendment 54 §2)."""
    user_neg = negative_prompt or ""
    if not style_name:
        return prompt, user_neg
    if not isinstance(styles_table, (list, tuple)) or not styles_table:
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): container declares no `styles` table for --style {style_name!r}.")
    by_name = {str(entry["name"]): entry for entry in styles_table if isinstance(entry, Mapping) and "name" in entry}
    if style_name not in by_name:
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"Unknown --style {style_name!r}; container supports: {sorted(by_name)}.")
    entry = by_name[style_name]
    tmpl = str(entry["prompt"])
    out_prompt = tmpl.replace("{prompt}", prompt) if "{prompt}" in tmpl else f"{prompt}, {tmpl}"
    style_neg = str(entry.get("negative_prompt") or "")
    return out_prompt, style_neg + user_neg


def batch_noise_chunks(
    num_images: int,
    chunk_size: int,
    draw_batch: Callable[[int], np.ndarray],
) -> List[np.ndarray]:
    """Draw ONE batch noise tensor `[num_images, ...]` from ONE seed (creator order: PixArt, Sana, Z-Image),
    then split into memory-safe chunks of at most `chunk_size` so image `k` always keeps its exact creator noise."""
    if num_images < 1:
        raise ValueError(f"num_images must be >= 1, got {num_images}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    full = np.asarray(draw_batch(num_images))
    if full.shape[0] != num_images:
        raise RuntimeError(f"Expected batch noise with leading dim {num_images}, got {full.shape}")
    return [np.ascontiguousarray(full[i : i + chunk_size]) for i in range(0, num_images, chunk_size)]
