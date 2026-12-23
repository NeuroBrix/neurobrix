"""The CFG cascade's guidance scale and guidance decision - the ONE reader for the CFG engines and for Prism.

Torch-free (R33): Prism counts the sequences a guided decode keeps in its cache on the Triton branch too
(`core/runtime/lm_facts.decode_sequences`), and the cascade sat in `core/cfg/engine.py`, which imports torch - a
`--triton` chatterbox run loaded torch at its plan, and the shared unload then synchronised an NBX device through
`torch.cuda` (Mac, 2026-10-23: "Torch not compiled with CUDA enabled").
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from neurobrix.core.cfg_steps import DIFFUSION_FLOW, component_guides, guidance_mode_of, guided_decode_component


def guidance_cascade(topology: Mapping[str, Any], defaults: Mapping[str, Any],
                     resolved: Optional[Mapping[str, Any]] = None,
                     cache_path: Any = None) -> Tuple[Optional[float], bool]:
    """(guidance_scale, guided) of the CFG cascade - the ONE reader for the engine and for Prism, which counts the
    sequences a guided decode keeps in its cache (`lm_facts.decode_sequences`).

    The scale: the request's `global.guidance_scale`, else the container's `runtime/defaults.json` `guidance_scale`;
    None when neither declares one.
    Guided (two passes, [uncond, cond]): a diffusion flow's denoisers decide by their contract 2.2
    `config.guidance_mode` (`cfg_steps.guidance_mode_of`, read from `cache_path`): `cfg` guides, `embedded` and `none`
    do not, whatever the scale. A guided decode (Janus' image head, chatterbox's speech LM:
    `cfg_steps.guided_decode_component`) guides when its component's `guidance_mode` is `cfg` and the scale is not its
    formula's neutral one (amendment 14, `cfg_steps.component_guides`). Any other flow guides nothing."""
    scale = (resolved or {}).get("global.guidance_scale")
    if scale is None:
        scale = defaults.get("guidance_scale")
    scale = None if scale is None else float(scale)
    if (topology.get("flow") or {}).get("type") == DIFFUSION_FLOW:
        g_mode = guidance_mode_of(cache_path, topology)
        guidances = defaults.get("guidances")
        if g_mode == "embedded" and isinstance(guidances, Mapping) and isinstance(guidances.get("classifier_free"), Mapping):
            from neurobrix.core.module.vision.image_guidance import resolve_flex_guidance
            res = dict(resolved or {})
            if res.get("_explicit_cfg") is False:
                res.pop("global.guidance_scale", None)
            flex = resolve_flex_guidance(defaults, res)
            if flex["mode"] == "classifier_free":
                return float(flex["guidance_scale"]), bool(flex["do_cfg"])
        return scale, g_mode == "cfg"
    component = guided_decode_component(topology)
    return scale, component is not None and component_guides(cache_path, component, scale)


def low_noise_guidance_scale(
    topology: Mapping[str, Any],
    defaults: Mapping[str, Any],
    resolved: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """Guidance scale for the low-noise expert of a dual-denoiser model (Wan2.2, `t < boundary`), or None for a
    single-denoiser model. Resolution order (creator `wan/image2video.py:257-258`, diffusers `pipeline_wan_i2v.py:640-641`):
    request `global.guidance_scale_2` > request `global.guidance_scale` (given alone, applies to both experts) >
    container `runtime/defaults.json` `guidance_scale_2` (refused by name if absent)."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.runtime.request_runs import denoiser_experts
    loop = list(((topology.get("flow") or {}).get("loop") or {}).get("components") or ())
    if len(loop) < 2 or denoiser_experts(topology, defaults, loop) is None:
        return None
    res = resolved or {}
    if res.get("global.guidance_scale_2") is not None:
        return float(res["global.guidance_scale_2"])
    if res.get("global.guidance_scale") is not None:
        return float(res["global.guidance_scale"])
    return float(read_fact(defaults or {}, "guidance_scale_2", where="runtime/defaults.json", kind=float))
