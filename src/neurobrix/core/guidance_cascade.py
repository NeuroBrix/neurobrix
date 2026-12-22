"""The CFG cascade's guidance scale and guidance decision - the ONE reader for the CFG engines and for Prism.

Torch-free (R33): Prism counts the sequences a guided decode keeps in its cache on the Triton branch too
(`core/runtime/lm_facts.decode_sequences`), and the cascade sat in `core/cfg/engine.py`, which imports torch - a
`--triton` chatterbox run loaded torch at its plan, and the shared unload then synchronised an NBX device through
`torch.cuda` (Mac, 2026-10-23: "Torch not compiled with CUDA enabled").
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from neurobrix.core.cfg_steps import DIFFUSION_FLOW, guidance_mode_of

#: The guidance decision of a decode the contract gives no `guidance_mode` (contract 2.2 gives it to the diffusion
#: denoisers only): a speech LM guides when its scale is above this one, the rule Janus' image head runs
#: (`lm_facts.image_guidance_weight`). Read by a tts_llm decode alone.
LM_GUIDED_ABOVE = 1.0


def guidance_cascade(topology: Mapping[str, Any], defaults: Mapping[str, Any],
                     resolved: Optional[Mapping[str, Any]] = None,
                     cache_path: Any = None) -> Tuple[Optional[float], bool]:
    """(guidance_scale, guided) of the CFG cascade - the ONE reader for the engine and for Prism, which counts the
    sequences a guided decode keeps in its cache (`lm_facts.decode_sequences`).

    The scale: 1. the request's `global.guidance_scale`; 2. `topology.extracted_values._global.guidance_scale`;
    3. the container's `defaults.guidance_scale`; None when none declares one.
    Guided (two passes, [uncond, cond]): a diffusion flow's denoisers decide by their contract 2.2
    `config.guidance_mode` (`cfg_steps.guidance_mode_of`, read from `cache_path`): `cfg` guides, `embedded` and `none`
    do not, whatever the scale; any other flow guides when its scale is above `LM_GUIDED_ABOVE`."""
    scale = (resolved or {}).get("global.guidance_scale")
    if scale is None:
        scale = ((topology.get("extracted_values") or {}).get("_global") or {}).get("guidance_scale")
    if scale is None:
        scale = defaults.get("guidance_scale")
    scale = None if scale is None else float(scale)
    if (topology.get("flow") or {}).get("type") == DIFFUSION_FLOW:
        return scale, guidance_mode_of(cache_path, topology) == "cfg"
    return scale, scale is not None and scale > LM_GUIDED_ABOVE
