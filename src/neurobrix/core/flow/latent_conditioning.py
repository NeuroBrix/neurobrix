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
    cache_path: Optional[Path],
    topology: Optional[Mapping[str, Any]] = None,
    model_name: Optional[str] = None,
) -> bool:
    """True when a denoiser of the loop declares `vace_control_conditioning` (contract 2.2, `vace_spec.declaration`)."""
    from neurobrix.core.runtime.resolution.vace_spec import declaration
    if not ((((topology or {}).get("flow") or {}).get("loop") or {}).get("components")):
        return False
    return declaration(cache_path, topology, model_name or "the container") is not None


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


def refuse_an_unserved_mode(mode: Optional[str], topology: Optional[Mapping[str, Any]], strength: Optional[float]) -> None:
    """Before any weight loads: a mode this container has no component for is refused by name, as is a strength outside
    its bounds."""
    if mode == "inpainting" and not has_inpaint_mask_input(topology):
        raise RuntimeError(
            "ZERO FALLBACK: --mode inpainting is not supported by this container "
            "(its topology declares no inpaint_mask denoiser input)."
        )
    if mode in ("img2img", "v2v") and has_vae_encoder(topology) is None:
        raise RuntimeError(
            f"ZERO FALLBACK: mode '{mode}' requires a vae_encoder component in the container topology, "
            f"but this container declares none."
        )
    if strength is not None:
        validate_strength(strength)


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
