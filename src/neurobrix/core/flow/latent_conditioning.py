"""Universal diffusion conditioning and CFG honesty gates (pure Python, zero Torch, zero nbxtensor).

Shared by CLI, serving, and both engine branches (`pytorch/core/flow/latent_conditioning.py` and
`triton/flow/latent_conditioning.py`). Every decision comes strictly from the container's declared topology,
component profiles, family configuration, and request flags (zero model-name hardcode).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


def has_vae_encoder(topology: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Return the declared `vae_encoder` component name in `topology`, or None if absent."""
    if not isinstance(topology, Mapping):
        return None
    components = topology.get("components")
    return "vae_encoder" if isinstance(components, Mapping) and "vae_encoder" in components else None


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


def strength_of(asked: Optional[float], defaults: Mapping[str, Any]) -> Optional[float]:
    """How far a request noises the latents it starts from: its own `--strength`, else the container's (contract 2.8
    `strength`, null for a creator that states none), None when neither says."""
    from neurobrix.core.config.container_contract import read_fact
    if asked is None:
        asked = read_fact(defaults, "strength", where="runtime/defaults.json", kind=float, nullable=True)
    return None if asked is None else validate_strength(asked)


def validate_strength(val: Any) -> float:
    """A denoising strength, in `(0.0, 1.0]`."""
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
    return vae_enc, resolved.get(f"{vae_enc}.output_0")
