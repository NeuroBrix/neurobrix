"""The CFG cascade's guidance scale and guidance decision - the ONE reader for the CFG engines and for Prism.

Torch-free (R33): Prism counts the sequences a guided decode keeps in its cache on the Triton branch too
(`core/runtime/lm_facts.decode_sequences`), and the cascade sat in `core/cfg/engine.py`, which imports torch - a
`--triton` chatterbox run loaded torch at its plan, and the shared unload then synchronised an NBX device through
`torch.cuda` (Mac, 2026-10-23: "Torch not compiled with CUDA enabled").
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from neurobrix.core.cfg_steps import DIFFUSION_FLOW, component_guides, guidance_passes_of, guided_decode_component
from neurobrix.core.runtime_values import set_value


def asked_scale(request: Any) -> Optional[float]:
    """The guidance scale a request states, under the names the doors give it (`guidance_scale`, the command line's
    `cfg`, its `--set global.guidance_scale=`); None when it states none."""
    given = request if isinstance(request, Mapping) else vars(request) if request is not None else {}
    scales = (set_value(given, "global.guidance_scale"), given.get("cfg"), given.get("guidance_scale"))
    return next((float(scale) for scale in scales if scale is not None), None)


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
        return scale, guidance_passes_of(cache_path, topology, scale, image) > 1
    component = guided_decode_component(topology)
    return scale, component is not None and component_guides(cache_path, component, scale)
