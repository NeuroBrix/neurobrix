"""Universal diffusion conditioning and CFG honesty gates (pure Python, zero Torch, zero nbxtensor).

Shared by CLI, serving, and both engine branches (`pytorch/core/flow/latent_conditioning.py` and
`triton/flow/latent_conditioning.py`). Every decision comes strictly from the container's declared topology,
component profiles, family configuration, and request flags (zero model-name hardcode).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


DEFAULT_STRENGTH = 0.75


def has_vae_encoder(topology: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Return the declared `vae_encoder` component name in `topology`, or None if absent."""
    if not isinstance(topology, Mapping):
        return None
    components = topology.get("components")
    if isinstance(components, Mapping):
        if "vae_encoder" in components:
            return "vae_encoder"
        for name, spec in components.items():
            low = str(name).lower()
            role = str((spec or {}).get("role", "")).lower() if isinstance(spec, Mapping) else ""
            if "vae_encoder" in low or role == "vae_encoder":
                return str(name)
    return None


def has_inpaint_mask_input(topology: Optional[Mapping[str, Any]]) -> bool:
    """Return True when `topology` declares an inpainting mask input (`inpaint_mask`)."""
    if not isinstance(topology, Mapping):
        return False
    flow = topology.get("flow")
    if isinstance(flow, Mapping):
        if flow.get("inpaint_mask") or flow.get("inpainting"):
            return True
        cond = flow.get("conditioning")
        if isinstance(cond, Mapping) and ("inpaint_mask" in cond or "mask_image" in cond):
            return True
    components = topology.get("components")
    if isinstance(components, Mapping):
        for spec in components.values():
            if not isinstance(spec, Mapping):
                continue
            iface = spec.get("interface")
            iface_inputs = iface.get("inputs") if isinstance(iface, Mapping) else ()
            for src in (spec.get("inputs") or (), iface_inputs or ()):
                if any("inpaint_mask" in str(i) for i in src):
                    return True
    return False


def has_vace_control(
    model_name: Optional[str],
    topology: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True when the container declares `vace_control_conditioning` on any component."""
    if not model_name:
        return False
    from neurobrix.core.runtime.registry_flags import get_component_flag

    names = list((topology.get("components") or {}).keys()) if isinstance(topology, Mapping) else []
    if "transformer" not in names:
        names.append("transformer")
    return any(
        get_component_flag(model_name, cname, "vace_control_conditioning", default=None)
        for cname in names
    )


def is_cfg_iterative_diffusion(family: str, mode: Optional[str], topology: Optional[Mapping[str, Any]]) -> bool:
    """Return True when this request runs an iterative CFG diffusion flow."""
    if isinstance(topology, Mapping):
        flow = topology.get("flow")
        if isinstance(flow, Mapping):
            ftype = str(flow.get("type") or "")
            if ftype == "iterative_process":
                return True
            if ftype:
                return False
    return family in ("image", "video")


def validate_negative_prompt(
    negative_prompt: Optional[str],
    *,
    family: str,
    mode: Optional[str],
    topology: Optional[Mapping[str, Any]] = None,
    guidance_scale: Optional[float] = None,
) -> None:
    """Honesty gate (ZERO FALLBACK): refuse non-empty `--negative-prompt` when the request does not run a CFG
    iterative diffusion flow or when effective `guidance_scale <= 1.0`."""
    if negative_prompt is None or str(negative_prompt) == "":
        return
    if not is_cfg_iterative_diffusion(family, mode, topology):
        raise RuntimeError(
            f"ZERO FALLBACK: --negative-prompt requires an iterative CFG diffusion flow; family '{family}' "
            f"(mode={mode!r}) does not run CFG diffusion. Remove --negative-prompt."
        )
    if guidance_scale is not None and float(guidance_scale) <= 1.0:
        raise RuntimeError(
            f"ZERO FALLBACK: --negative-prompt has no effect when guidance_scale <= 1.0 (effective cfg="
            f"{float(guidance_scale):g}, so the CFG negative branch does not run). Pass --cfg > 1.0 or remove "
            f"--negative-prompt."
        )


def validate_strength(strength: Optional[float], defaults: Optional[Mapping[str, Any]] = None) -> float:
    """Resolve and validate denoising strength in `(0.0, 1.0]` (container `defaults.strength`, else `0.75`)."""
    val = strength
    if val is None and isinstance(defaults, Mapping):
        val = defaults.get("strength")
    if val is None:
        val = DEFAULT_STRENGTH
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"ZERO FALLBACK: --strength must be a float in (0.0, 1.0], got {val!r}")
    fval = float(val)
    if not (0.0 < fval <= 1.0):
        raise ValueError(f"ZERO FALLBACK: --strength must be in (0.0, 1.0], got {fval}")
    return fval


def validate_diffusion_conditioning_gates(
    family: str,
    mode: Optional[str],
    args: Any,
    topology: Optional[Mapping[str, Any]] = None,
    *,
    model_name: Optional[str] = None,
) -> None:
    """Honesty gates (ZERO FALLBACK) checked upfront before loading weights."""
    mask_image = getattr(args, "mask_image", None)
    if (mask_image or mode == "inpainting") and not has_inpaint_mask_input(topology):
        raise RuntimeError(
            "ZERO FALLBACK: inpainting (--mask-image / --mode inpainting) is not supported by this container "
            "(its topology declares no inpaint_mask denoiser input)."
        )
    strength = getattr(args, "strength", None)
    if mode in ("img2img", "v2v"):
        if has_vae_encoder(topology) is None:
            raise RuntimeError(
                f"ZERO FALLBACK: mode '{mode}' requires a vae_encoder component in the container topology, "
                f"but this container declares none."
            )
        if strength is not None and has_vace_control(model_name, topology):
            raise RuntimeError(
                "ZERO FALLBACK: --strength (SDEdit partial-noise conditioning) is not supported on VACE control "
                "containers, which condition via full-trajectory VACE context frames; omit --strength for VACE v2v."
            )
        if strength is not None:
            validate_strength(strength)
    elif strength is not None:
        raise RuntimeError(
            f"ZERO FALLBACK: --strength only applies to img2img/v2v latent conditioning modes "
            f"(resolved mode={mode!r}, family={family!r})."
        )


def _read_component_cfg(cache_path: Optional[Path], topology: Optional[Mapping[str, Any]], name: str) -> dict:
    if cache_path is not None:
        prof = Path(cache_path) / "components" / name / "profile.json"
        if prof.is_file():
            data = json.loads(prof.read_text(encoding="utf-8"))
            cfg = data.get("config")
            return dict(cfg) if isinstance(cfg, Mapping) else dict(data)
    if isinstance(topology, Mapping):
        comps = topology.get("components")
        if isinstance(comps, Mapping) and isinstance(comps.get(name), Mapping):
            cfg = comps[name].get("config")
            return dict(cfg) if isinstance(cfg, Mapping) else dict(comps[name])
    return {}


def read_vae_latent_spec(
    cache_path: Optional[Path] = None,
    topology: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Read container-declared VAE latent normalization and layout from component profiles/configs.

    Refuses by name when neither `latents_mean`/`latents_std` nor `scaling_factor` is declared.
    """
    vae_cfg = _read_component_cfg(cache_path, topology, "vae")
    ve_cfg = _read_component_cfg(cache_path, topology, "vae_encoder")
    merged = {**vae_cfg, **{k: v for k, v in ve_cfg.items() if v is not None}}
    mean = merged.get("latents_mean")
    std = merged.get("latents_std")
    ch = (
        merged.get("latent_channels")
        or merged.get("z_dim")
        or merged.get("out_channels")
        or (len(mean) if isinstance(mean, (list, tuple)) else None)
    )
    layout = ve_cfg.get("output_layout") or vae_cfg.get("output_layout")
    if mean is not None and std is not None:
        return {
            "mode": "channel_stats",
            "latents_mean": [float(x) for x in mean],
            "latents_std": [float(x) for x in std],
            "latent_channels": int(ch) if ch is not None else len(mean),
            "output_layout": layout,
        }
    if merged.get("scaling_factor") is not None:
        return {
            "mode": "scale_shift",
            "scaling_factor": float(merged["scaling_factor"]),
            "shift_factor": float(merged.get("shift_factor") or 0.0),
            "latent_channels": int(ch) if ch is not None else None,
            "output_layout": layout,
        }
    raise RuntimeError(
        "ZERO FALLBACK: container vae/vae_encoder config declares neither scaling_factor nor "
        "latents_mean/latents_std for img2img/v2v latent conditioning."
    )


def strength_start_step(total_steps: int, strength: float) -> Tuple[int, int]:
    """Return `(start_idx, active_steps)` for `total_steps` and `strength` in `(0.0, 1.0]`."""
    if total_steps < 1:
        raise ValueError(f"ZERO FALLBACK: total_steps must be >= 1, got {total_steps}")
    fval = validate_strength(strength)
    active = max(1, min(total_steps, int(round(total_steps * fval))))
    return total_steps - active, active


def validate_plan_diffusion_gates(
    cache_path: Path,
    family: str,
    mode: Optional[str],
    args: Any,
    model_name: Optional[str] = None,
) -> None:
    """Plan-time wrapper checking `--negative-prompt`, `--strength`, `--mask-image`, and `vae_encoder` upfront."""
    topo_f = cache_path / "topology.json"
    topo_obj = json.loads(topo_f.read_text(encoding="utf-8")) if topo_f.is_file() else None
    eff_cfg = _resolve_effective_cfg(cache_path, args)
    validate_negative_prompt(
        getattr(args, "negative_prompt", None),
        family=family,
        mode=mode,
        topology=topo_obj,
        guidance_scale=eff_cfg,
    )
    validate_diffusion_conditioning_gates(
        family, mode, args, topology=topo_obj, model_name=model_name,
    )


def _resolve_effective_cfg(cache_path: Path, args: Any) -> Optional[float]:
    eff_cfg = getattr(args, "cfg", None)
    if eff_cfg is None:
        for item in (getattr(args, "set_var", None) or []):
            if "=" not in item:
                continue
            k, v = item.split("=", 1)
            if k.strip() in ("global.guidance_scale", "global.cfg_scale", "guidance_scale", "cfg_scale"):
                try:
                    eff_cfg = float(v.strip())
                except ValueError as exc:
                    raise ValueError(f"ZERO FALLBACK: invalid --set {k.strip()}={v!r}; expected float") from exc
    if eff_cfg is None:
        def_f = cache_path / "runtime" / "defaults.json"
        if def_f.is_file():
            d = json.loads(def_f.read_text(encoding="utf-8"))
            eff_cfg = d.get("guidance_scale", d.get("cfg_scale"))
    return float(eff_cfg) if eff_cfg is not None else None


def resolve_vae_encoder_latent(topology: Optional[Mapping[str, Any]], resolved: Mapping[str, Any]) -> Tuple[Optional[str], Any]:
    """Locate the resolved `vae_encoder` output tensor in `resolved`, returning `(component_name, latent)`."""
    vae_enc = has_vae_encoder(topology)
    if not vae_enc:
        return None, None
    for cand in (f"{vae_enc}.latents", f"{vae_enc}.latent_dist", f"{vae_enc}.output"):
        if cand in resolved and resolved[cand] is not None:
            return vae_enc, resolved[cand]
    prefix = f"{vae_enc}."
    for k, v in resolved.items():
        if k.startswith(prefix) and v is not None:
            return vae_enc, v
    return vae_enc, None
