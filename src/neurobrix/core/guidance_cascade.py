"""The CFG cascade's guidance scale and guidance decision - the ONE reader for the CFG engines and for Prism.

Torch-free (R33): Prism counts the sequences a guided decode keeps in its cache on the Triton branch too
(`core/runtime/lm_facts.decode_sequences`), and the cascade sat in `core/cfg/engine.py`, which imports torch - a
`--triton` chatterbox run loaded torch at its plan, and the shared unload then synchronised an NBX device through
`torch.cuda` (Mac, 2026-10-23: "Torch not compiled with CUDA enabled").
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from neurobrix.core.cfg_steps import (
    DIFFUSION_FLOW, component_guides, guidance_mode_of, guidance_passes_of, guided_decode_component)
from neurobrix.core.runtime_values import set_value


#: the names a door gives each scale of a request, beside its `--set <variable>=`
SCALES = {"global.guidance_scale": ("cfg", "guidance_scale"), "global.guidance_scale_2": ("cfg_2",)}


def asked_scales(request: Any) -> Dict[str, float]:
    """The guidance scales a request states, by the engine's variable, under the names the doors give them (`SCALES`);
    one it does not state is absent."""
    given = request if isinstance(request, Mapping) else vars(request) if request is not None else {}
    said = {variable: next((value for value in (set_value(given, variable), *map(given.get, names)) if value is not None), None)
            for variable, names in SCALES.items()}
    return {variable: float(scale) for variable, scale in said.items() if scale is not None}


def diffusion_passes(cache_path: Any, topology: Mapping[str, Any], defaults: Mapping[str, Any],
                     resolved: Mapping[str, Any], image: bool) -> int:
    """The passes a diffusion step makes at the scales of `resolved`, then the container's: the count of the engines, of
    their plans and of what a request may say (`cfg_steps.guidance_passes_of`)."""
    scale = resolved.get("global.guidance_scale")
    return guidance_passes_of(cache_path, topology, defaults.get("guidance_scale") if scale is None else scale, image,
                              low_noise_scale_of(cache_path, topology, defaults, resolved))


def low_noise_scale_of(cache_path: Any, topology: Mapping[str, Any], defaults: Mapping[str, Any],
                       resolved: Mapping[str, Any]) -> Optional[float]:
    """`low_noise_guidance_scale` where the denoisers guide by passes of their own; None everywhere else."""
    if (topology.get("flow") or {}).get("type") != DIFFUSION_FLOW or guidance_mode_of(cache_path, topology) != "cfg":
        return None
    return low_noise_guidance_scale(topology, defaults, resolved)


def guidance_cascade(topology: Mapping[str, Any], defaults: Mapping[str, Any],
                     resolved: Optional[Mapping[str, Any]] = None,
                     cache_path: Any = None) -> Tuple[Optional[float], bool]:
    """(guidance_scale, guided) of the CFG cascade - the ONE reader for the engine and for Prism, which counts the
    sequences a guided decode keeps in its cache (`lm_facts.decode_sequences`).

    The scale: the request's `global.guidance_scale`, else the container's `runtime/defaults.json` `guidance_scale`;
    None when neither declares one.
    Guided (more than one pass): a diffusion flow counts its passes (`cfg_steps.guidance_passes_of`, read from
    `cache_path`) at this scale and with the images `resolved` holds. A guided decode (Janus' image head, chatterbox's speech LM:
    `cfg_steps.guided_decode_component`) guides when its component's `guidance_mode` is `cfg` and the scale is not its
    formula's neutral one (amendment 14, `cfg_steps.component_guides`). Any other flow guides nothing."""
    scale = (resolved or {}).get("global.guidance_scale")
    if scale is None:
        scale = defaults.get("guidance_scale")
    scale = None if scale is None else float(scale)
    if (topology.get("flow") or {}).get("type") == DIFFUSION_FLOW:
        from neurobrix.core.runtime.resolution.i2v_spec import PLACES
        image = any((resolved or {}).get(variable) is not None for variable in PLACES.values())
        return scale, diffusion_passes(cache_path, topology, defaults, resolved or {}, image) > 1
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
