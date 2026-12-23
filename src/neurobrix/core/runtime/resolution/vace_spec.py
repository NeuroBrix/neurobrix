"""The VACE control-conditioning facts both branches read (core/runtime/resolution/vace_control_conditioning and
triton/vace_control_conditioning): the denoiser's declared spec and the VAE profile, no tensor. Torch-free."""
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

#: contract 2.2 `config.vace_control_conditioning` (amendment 18): the four keys, all required
SPEC_KEYS = ("condition_component", "z_dim", "mask_channels", "items_per_pass")


def spec_of(cache_path: Any, component: str, model: str = "the container") -> Optional[dict]:
    """`component`'s declared VACE spec (`components/<c>/profile.json` config.vace_control_conditioning, its four
    keys, and config.vace_layers, the creator's list of the layers the control is injected at - contract 2.2,
    amendment 18), or None when it declares none: the key belongs to the VACE denoisers alone. A declared spec
    with a key missing is refused by name, the component and the key named."""
    from neurobrix.core.config.container_contract import read_fact, read_member
    where = f"{model} components/{component}/profile.json config"
    config = read_fact(read_member(Path(cache_path) / "components" / component / "profile.json"), "config",
                       where=where, kind=dict)
    if "vace_control_conditioning" not in config:
        return None
    raw = read_fact(config, "vace_control_conditioning", where=where, kind=dict)
    w = f"{where}.vace_control_conditioning"
    spec = {"condition_component": read_fact(raw, "condition_component", where=w, kind=str)}
    for key in ("z_dim", "mask_channels", "items_per_pass"):
        spec[key] = read_fact(raw, key, where=w, kind=int)
    spec["vace_layers"] = list(read_fact(config, "vace_layers", where=where, kind=list))
    if "source_clip" in raw:
        spec["source_clip"] = read_fact(raw, "source_clip", where=w, kind=dict)
    if "reference_images" in raw:
        spec["reference_images"] = read_fact(raw, "reference_images", where=w, kind=dict)
    return spec


def reference_images_spec(spec: Mapping[str, Any], model: str = "the container") -> dict:
    """Validated `config.vace_control_conditioning.reference_images` (Amendment 63 section 1), refused by name if absent."""
    from neurobrix.core.config.container_contract import read_fact
    w = f"{model} vace_control_conditioning"
    ri = read_fact(spec, "reference_images", where=w, kind=dict)
    wr = f"{w}.reference_images"
    extra_ri = set(ri) - {"max", "place", "fit", "source"}
    if extra_ri:
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra_ri)} in {wr}.")
    max_refs = read_fact(ri, "max", where=wr, kind=int, nullable=True)
    place = read_fact(ri, "place", where=wr, kind=str, allowed=("before_the_clip",))
    fit = read_fact(ri, "fit", where=wr, kind=dict)
    wf = f"{wr}.fit"
    fit_out = {
        "exif_transpose": read_fact(fit, "exif_transpose", where=wf, kind=bool),
        "crop": read_fact(fit, "crop", where=wf, kind=str, allowed=("fit_inside",)),
        "fill": read_fact(fit, "fill", where=wf, kind=float),
        "intermediate": read_fact(fit, "intermediate", where=wf, kind=str, allowed=("floor",)),
        "resample": read_fact(fit, "resample", where=wf, kind=str, allowed=("linear", "bilinear")),
        "antialias": read_fact(fit, "antialias", where=wf, kind=bool),
        "align_corners": read_fact(fit, "align_corners", where=wf, kind=bool),
    }
    return {"max": max_refs, "place": place, "fit": fit_out}


def source_clip_spec(spec: Mapping[str, Any], model: str = "the container") -> dict:
    """Validated `config.vace_control_conditioning.source_clip` (Amendment 63 section 1), refused by name if absent."""
    from neurobrix.core.config.container_contract import read_fact
    w = f"{model} vace_control_conditioning"
    sc = read_fact(spec, "source_clip", where=w, kind=dict)
    ws = f"{w}.source_clip"
    size_mode = read_fact(sc, "size", where=ws, kind=str, allowed=("from_clip_area",))
    max_tokens = read_fact(sc, "max_tokens", where=ws, kind=int)
    frames_mode = read_fact(sc, "frames", where=ws, kind=str, allowed=("spread_to_last",))
    fit = read_fact(sc, "fit", where=ws, kind=dict)
    wf = f"{ws}.fit"
    fit_out = {
        "exif_transpose": read_fact(fit, "exif_transpose", where=wf, kind=bool),
        "crop": read_fact(fit, "crop", where=wf, kind=str, allowed=("fill_center",)),
        "crop_start": read_fact(fit, "crop_start", where=wf, kind=str, allowed=("floor",)),
        "resample": read_fact(fit, "resample", where=wf, kind=str, allowed=("bicubic", "linear")),
        "antialias": read_fact(fit, "antialias", where=wf, kind=bool),
        "align_corners": read_fact(fit, "align_corners", where=wf, kind=bool),
    }
    mask = read_fact(sc, "mask", where=ws, kind=dict)
    wm = f"{ws}.mask"
    mask_out = {
        "fit": read_fact(mask, "fit", where=wm, kind=str, allowed=("as_the_clip",)),
        "channel": read_fact(mask, "channel", where=wm, kind=int),
        "threshold": read_fact(mask, "threshold", where=wm, kind=float),
        "absent": read_fact(mask, "absent", where=wm, kind=str, allowed=("all_active",)),
    }
    return {"size": size_mode, "max_tokens": max_tokens, "frames": frames_mode, "fit": fit_out, "mask": mask_out}


def resolve_control_scale(
    resolved: Optional[Mapping[str, Any]],
    defaults: Optional[Mapping[str, Any]],
    model: str = "the container",
) -> float:
    """VACE `control_hidden_states_scale` scalar: request `global.control_scale`, else container
    `runtime/defaults.json` `control_scale` (Amendment 63 section 2). Refuses absent or non-finite values;
    negative and zero values are valid (`vace_model.py:61`: `x + hints * context_scale`)."""
    from neurobrix.core.config.container_contract import read_fact
    raw = (resolved or {}).get("global.control_scale")
    if raw is None:
        val = read_fact(defaults or {}, "control_scale", where=f"{model} runtime/defaults.json", kind=float)
    else:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"control_scale must be a finite number, got {raw!r}")
        val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"control_scale must be finite, got {val!r}")
    return float(val)


def declaration(cache_path: Any, topology: Optional[Mapping[str, Any]],
                model: str = "the container") -> Optional[Tuple[str, dict]]:
    """(loop component, its spec) for the one denoiser of `topology`'s loop that declares VACE control, or None
    when none does; two declaring it are refused by name. A topology with no loop has no denoiser to declare it."""
    loop = (((topology or {}).get("flow") or {}).get("loop") or {}).get("components") or []
    found = [(c, spec) for c in loop for spec in [spec_of(cache_path, c, model)] if spec is not None]
    if len(found) > 1:
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {model} declares vace_control_conditioning on "
                              f"{[c for c, _ in found]}; one denoiser takes the control.")
    return found[0] if found else None


def conditioning_spec(ctx: Any, loop_comp: str) -> Optional[dict]:
    """The loop component's declared VACE spec (`spec_of`), or None (inert)."""
    return spec_of(ctx.pkg.cache_path, loop_comp, ctx.pkg.manifest.get("model_name") or "the container")
