"""Universal diffusion conditioning and CFG honesty gates (pure Python, zero Torch, zero nbxtensor).

Shared by CLI, serving, and both engine branches (`pytorch/core/flow/latent_conditioning.py` and
`triton/flow/latent_conditioning.py`). Every decision comes strictly from the container's declared topology,
family configuration, and request flags (zero model-name hardcode).
"""
from __future__ import annotations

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
            inputs = spec.get("inputs") or ()
            if any("inpaint_mask" in str(i) for i in inputs):
                return True
    return False


def is_cfg_iterative_diffusion(family: str, mode: Optional[str], topology: Optional[Mapping[str, Any]]) -> bool:
    """Return True when this request runs an iterative CFG diffusion flow."""
    if isinstance(topology, Mapping):
        flow = topology.get("flow")
        if isinstance(flow, Mapping):
            ftype = str(flow.get("type") or "")
            if ftype == "iterative_process":
                return True
            if ftype and ftype != "multimodal":
                return False
    if family in ("image", "video"):
        return True
    if family == "multimodal" and mode in ("image", "video"):
        return True
    return False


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
) -> None:
    """Honesty gates (ZERO FALLBACK) checked upfront before loading weights:
    - `--mask-image` / `--mode inpainting`: refused when the container declares no `inpaint_mask` input;
    - `--mode img2img` / `v2v`: refused when the container declares no `vae_encoder` component;
    - `--strength`: validated in `(0.0, 1.0]` and refused outside `img2img`/`v2v`."""
    mask_image = getattr(args, "mask_image", None)
    if mode == "inpainting" or mask_image:
        if not has_inpaint_mask_input(topology):
            raise RuntimeError(
                "ZERO FALLBACK: --mask-image / --mode inpainting requires an inpainting denoiser declaring an "
                "inpaint_mask input in topology.json; this container declares none."
            )
    if mode in ("img2img", "v2v"):
        if topology is not None and has_vae_encoder(topology) is None:
            raise RuntimeError(
                f"ZERO FALLBACK: --mode {mode} requires a 'vae_encoder' component in the container topology; "
                f"this container declares no vae_encoder."
            )
    strength = getattr(args, "strength", None)
    if strength is not None:
        validate_strength(strength)
        if mode not in ("img2img", "v2v"):
            raise RuntimeError(
                f"ZERO FALLBACK: --strength is only used in img2img/v2v mode (got mode={mode!r}); "
                f"pass --input-image / --video or remove --strength."
            )


def strength_start_step(num_steps: int, strength: float) -> Tuple[int, int]:
    """Return `(start_idx, steps_to_run)` for a schedule of `num_steps` truncated by `strength` in `(0.0, 1.0]`."""
    n = int(num_steps)
    if n <= 0:
        raise ValueError(f"ZERO FALLBACK: num_steps must be > 0, got {num_steps}")
    s = validate_strength(strength)
    steps_to_run = max(1, min(n, int(round(n * s))))
    return n - steps_to_run, steps_to_run


def vae_latent_scale_shift(
    topology: Optional[Mapping[str, Any]] = None,
    defaults: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, float]:
    """Return `(scaling_factor, shift_factor)` declared by the container's VAE metadata, defaulting to `(1.0, 0.0)`."""
    scale, shift = None, None
    if isinstance(topology, Mapping):
        ev = topology.get("extracted_values") or {}
        if isinstance(ev, Mapping):
            for key in ("vae_encoder", "vae", "vae_decoder"):
                blk = ev.get(key)
                if isinstance(blk, Mapping):
                    if scale is None and blk.get("scaling_factor") is not None:
                        scale = float(blk["scaling_factor"])
                    if shift is None and blk.get("shift_factor") is not None:
                        shift = float(blk["shift_factor"])
    if isinstance(defaults, Mapping):
        if scale is None and defaults.get("vae_scaling_factor") is not None:
            scale = float(defaults["vae_scaling_factor"])
        if shift is None and defaults.get("vae_shift_factor") is not None:
            shift = float(defaults["vae_shift_factor"])
    return (1.0 if scale is None else scale), (0.0 if shift is None else shift)
