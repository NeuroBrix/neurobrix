"""The batch and the dtype Prism plans a request with - one rule for `neurobrix run` and for the daemon.

Contract. In: the request (an argparse namespace, or None for the daemon: a served request states neither), the
container's runtime defaults, its manifest, `single` (1 when the request carries ONE image, audio or prompt, else
None), its topology and its cache path (where a diffusion denoiser's profile.json is read). Out: (batch_size,
guidance_passes, dtype). Refuses, as `runtime_values.MissingRuntimeValue`, a dtype that neither the request, the
container nor the manifest states, and, as `container_contract.ContractRefusal`, a diffusion denoiser that declares no
`config.guidance_mode` - never a literal, never a family file.

Why it is a module: `batch_size=2` stood in `run` for every model ("CFG effectively doubles batch" - applied to
upscalers and speech models, which run no guidance, and over the batch_size: 1 diffusion containers declare), and the
same literal stood in the daemon until 2026-11-10 with dtype="float16" for every served family: a served LLM's
151 936-wide head was priced twice over for a batch nobody sends. CFG doubles the batch only where guidance is in
force and batched: a diffusion loop's denoisers declare it (contract 2.2 `config.guidance_mode`,
`cfg_steps.guidance_mode_of`); an image-AR generation runs its LM on [cond, uncond] when its head guides (its
`guidance_mode` and its formula's neutral scale, amendment 14, `cfg_steps.component_guides`). A speech LM guides by two
sequential batch-1 passes, counted as decode contexts (`lm_facts.decode_sequences`), never as a batch. The dtype is the one execution
resolves: every container declares one (float32 for swin2SR, bfloat16 for TinyLlama, float16 for whisper), some ONLY
in the manifest.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from neurobrix.core.cfg_steps import DIFFUSION_FLOW, component_guides, guidance_mode_of, guided_decode_component
from neurobrix.core.runtime_values import resolve

#: the batch a request that states none is planned with (contract 2.8, an engine setting: one item)
ENGINE_BATCH_SIZE = 1


def request_batch_and_dtype(request: Any, cached_defaults: Mapping[str, Any], manifest: Mapping[str, Any],
                            single: Optional[int], topology: Mapping[str, Any],
                            cache_path: Any) -> Tuple[int, Optional[int], str]:
    """(batch_size, guidance_passes, dtype): the batch from the request (its explicit batch, then its single item,
    then the engine's setting); the guidance passes from the diffusion denoisers' `guidance_mode` (`cfg`: 2), or from
    an image-AR head's guidance decision on the request's then the container's `guidance_scale`; the dtype from the request, then the container's
    defaults, then its manifest."""
    # contract 2.8 (amendment 6): the batch is an engine setting, not a model fact - the request's, else the request's
    # single input item, else ENGINE_BATCH_SIZE; never read from the container or a family file
    batch_size = resolve("batch_size", request, extra=[("the request's single input item", single)],
                         default=ENGINE_BATCH_SIZE)
    flow = topology.get("flow") or {}
    if flow.get("type") == DIFFUSION_FLOW:
        guided = guidance_mode_of(cache_path, topology) == "cfg"
    elif flow.get("type") == "autoregressive_generation" and \
            (flow.get("generation") or {}).get("type") == "autoregressive_image":
        # None is a legitimate answer here: a head whose guidance_mode is not cfg reads no scale
        guidance = resolve("guidance_scale", request, cached_defaults, default=None)
        guided = component_guides(cache_path, guided_decode_component(topology), guidance)
    else:
        guided = False
    guidance_passes = None
    if guided:
        # [uncond, cond]: the two branches the CFG engines concatenate on the batch axis.
        guidance_passes = 2
        batch_size *= guidance_passes
    dtype = resolve("dtype", request,
                    extra=[("the container's runtime/defaults.json dtype", cached_defaults.get("dtype")),
                           ("the container manifest's dtype", manifest.get("dtype"))],
                    why="It sizes every tensor in the plan.")
    return batch_size, guidance_passes, dtype


def served_plan_fields(cached_defaults: Mapping[str, Any], manifest: Mapping[str, Any], topology: Mapping[str, Any],
                       cache_path: Any) -> dict:
    """The same three, as `InputConfig` fields, for a serving session: no request states them and a served request
    carries one item."""
    batch_size, guidance_passes, dtype = request_batch_and_dtype(None, cached_defaults, manifest, 1, topology,
                                                                 cache_path)
    return {"batch_size": batch_size, "guidance_passes": guidance_passes, "dtype": dtype}
