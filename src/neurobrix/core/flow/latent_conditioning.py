"""Universal diffusion conditioning and CFG honesty gates (pure Python, zero Torch, zero nbxtensor).

Shared by CLI, serving, and both engine branches (`pytorch/core/flow/latent_conditioning.py` and
`triton/flow/latent_conditioning.py`). Every decision comes strictly from the container's declared topology,
component profiles, family configuration, and request flags (zero model-name hardcode).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional, Tuple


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


def starts_from_noised_latents(cache_path: Any, topology: Mapping[str, Any], model_name: str, mode: Optional[str]) -> bool:
    """Whether a run in `mode` starts from the latents of the image or the video given, noised as far as its strength says:
    a model told by a control, or told the video apart from the noise, starts from the noise alone and reads no strength."""
    from neurobrix.core.runtime.resolution.i2v_spec import clip_conditioning
    return (mode in ("img2img", "v2v") and not has_vace_control(cache_path, topology, model_name)
            and clip_conditioning(cache_path, topology, model_name) is None)


def strength_of(asked: Optional[float], defaults: Mapping[str, Any], *, zero: bool) -> Optional[float]:
    """How far a request noises the latents it starts from: its own `--strength`, else the container's (contract 2.8
    `strength`, null for a creator that states none), None when neither says. `zero`: whether the model takes 0."""
    from neurobrix.core.config.container_contract import read_fact
    if asked is None:
        asked = read_fact(defaults, "strength", where="runtime/defaults.json", kind=float, nullable=True)
    return None if asked is None else validate_strength(asked, zero=zero)


def validate_strength(val: Any, *, zero: bool) -> float:
    """A denoising strength, in `(0.0, 1.0]`; `zero`: 0 too, for a model that starts from a picture
    (`picture_start`): no step runs, and the picture comes back through its autoencoder."""
    bounds = f"{'[' if zero else '('}0.0, 1.0]"
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"ZERO FALLBACK: --strength must be a float in {bounds}, got {val!r}")
    fval = float(val)
    if not (0.0 < fval <= 1.0 or (zero and fval == 0.0)):
        raise ValueError(f"ZERO FALLBACK: --strength must be in {bounds}, got {fval}")
    return fval


def refuse_an_unserved_mode(mode: Optional[str], topology: Optional[Mapping[str, Any]], strength: Optional[float],
                            *, zero: bool) -> None:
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
        validate_strength(strength, zero=zero)


def strength_start_step(total_steps: int, strength: float) -> Tuple[int, int]:
    """Return `(start_idx, active_steps)` for `total_steps` and `strength` in `(0.0, 1.0]`."""
    if total_steps < 1:
        raise ValueError(f"ZERO FALLBACK: total_steps must be >= 1, got {total_steps}")
    fval = validate_strength(strength, zero=False)
    active = max(1, min(total_steps, int(round(total_steps * fval))))
    return total_steps - active, active


class LatentStart(NamedTuple):
    """The latents a run starts from: the component that made them, the step it starts at and the strength
    that chose it."""
    component: str
    latent: Any
    first_step: int
    strength: float


def latent_start(pkg: Any, resolver: Any, mode: str, steps: int) -> LatentStart:
    """What a request that starts from its image or its video starts at, in a schedule of `steps` steps: by the
    denoiser's `picture_start` where it declares one, else by the share of the steps its strength keeps."""
    from neurobrix.core.flow.picture_start import picture_start
    from neurobrix.core.flow.video_start import video_start
    mname = pkg.manifest["model_name"]
    start = picture_start(pkg.cache_path, pkg.topology, mname)
    vstart = video_start(pkg.cache_path, pkg.topology, mname) if start is None else None
    decl_comp = start.component if start is not None else (vstart.component if vstart is not None else None)
    component, latent = resolve_vae_encoder_latent(pkg.topology, resolver.resolved, decl_comp)
    if latent is None:
        raise RuntimeError(f"ZERO FALLBACK: --mode {mode} requires a resolved vae_encoder latent before denoising "
                           f"(component={component!r} produced no output)")
    strength = strength_of(resolver.get("global.strength", default=None), pkg.defaults, zero=start is not None)
    if strength is None:
        raise RuntimeError(f"ZERO FALLBACK: --mode {mode} is given no strength, by the request nor by the container.")
    if start is not None:
        first = start.first_step(steps, strength)
    elif vstart is not None:
        first = vstart.first_step(steps, strength)
    else:
        first = strength_start_step(steps, strength)[0]
    return LatentStart(component, latent, first, strength)


def resolve_vae_encoder_latent(topology: Optional[Mapping[str, Any]], resolved: Mapping[str, Any],
                               declared: Optional[str] = None) -> Tuple[Optional[str], Any]:
    """Locate the output of the component the denoiser declares, else of the `vae_encoder`, in `resolved`, returning
    `(component_name, latent)`."""
    vae_enc = declared or has_vae_encoder(topology)
    if not vae_enc:
        return None, None
    return vae_enc, resolved.get(f"{vae_enc}.output_0")
