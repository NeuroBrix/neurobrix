"""The VACE control-conditioning facts both branches read (core/runtime/resolution/vace_control_conditioning and
triton/vace_control_conditioning): the denoiser's declared spec and the VAE profile, no tensor. Torch-free."""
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
    return spec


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
