"""The batch Prism plans a request with - one rule for `neurobrix run` and for the daemon.

Contract. In: the request (an argparse namespace, or None for the daemon: a served request states neither), the
container's runtime defaults, `single` (1 when the request carries ONE image, audio or prompt, else
None), its topology and its cache path (where a diffusion denoiser's profile.json is read). Out: (batch_size,
guidance_passes). Refuses, as `container_contract.ContractRefusal`, a diffusion denoiser that declares no
`config.guidance_mode` - never a literal, never a family file.

Why it is a module: `batch_size=2` stood in `run` for every model ("CFG effectively doubles batch" - applied to
upscalers and speech models, which run no guidance, and over the batch_size: 1 diffusion containers declare), and the
same literal stood in the daemon until 2026-11-10 for every served family: a served LLM's
151 936-wide head was priced twice over for a batch nobody sends. CFG doubles the batch only where guidance is in
force and batched: a diffusion loop's denoisers declare it (contract 2.2 `config.guidance_mode`,
`cfg_steps.guidance_mode_of`); an image-AR generation runs its LM on [cond, uncond] when its head guides (its
`guidance_mode` and its formula's neutral scale, amendment 14, `cfg_steps.component_guides`). A speech LM guides by two
sequential batch-1 passes, counted as decode contexts (`lm_facts.decode_sequences`), never as a batch. The dtype is no part of a request: each
component computes in its creator's, as the hardware carries it out (`core/dtype/creator`).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from neurobrix.core.cfg_steps import (
    DIFFUSION_FLOW, component_guides, guidance_mode_of, guidance_passes_of, guided_decode_component)
from neurobrix.core.runtime.lm_facts import answers_in_words
from neurobrix.core.runtime_values import resolve

#: the batch a request that states none is planned with (contract 2.8, an engine setting: one item)
ENGINE_BATCH_SIZE = 1


def request_batch(request: Any, cached_defaults: Mapping[str, Any], single: Optional[int],
                  topology: Mapping[str, Any], cache_path: Any) -> Tuple[int, Optional[int]]:
    """(batch_size, guidance_passes): the batch from the request (its explicit batch, then its single item,
    then the engine's setting); the guidance passes from the diffusion denoisers' `guidance_mode` (`cfg`: 2), or from
    an image-AR head's guidance decision on the request's then the container's `guidance_scale`. An image
    given to a denoiser guided by it adds a pass (`cfg_steps.guidance_passes_of`)."""
    # contract 2.8 (amendment 6): the batch is an engine setting, not a model fact - the request's, else the request's
    # single input item, else ENGINE_BATCH_SIZE; never read from the container or a family file
    batch_size = resolve("batch_size", request, extra=[("the request's single input item", single)],
                         default=ENGINE_BATCH_SIZE)
    req_num_images = getattr(request, "num_images", None)
    if req_num_images is not None and int(req_num_images) > 1:
        batch_size = max(batch_size, int(req_num_images))
    flow = topology.get("flow") or {}
    if flow.get("type") == DIFFUSION_FLOW:
        req_gmode = getattr(request, "guidance_mode", None)
        guided = (guidance_mode_of(cache_path, topology) == "cfg") or (req_gmode == "classifier_free")
    elif flow.get("type") == "autoregressive_generation" and \
            (flow.get("generation") or {}).get("type") == "autoregressive_image" and \
            not answers_in_words(topology, getattr(request, "mode", None)):
        # None is a legitimate answer here: a head whose guidance_mode is not cfg reads no scale
        guidance = resolve("guidance_scale", request, cached_defaults, default=None)
        guided = component_guides(cache_path, guided_decode_component(topology), guidance)
    else:
        guided = False
    guidance_passes = None
    if guided:
        # [uncond, cond]: the branches the CFG engines concatenate on the batch axis.
        guidance_passes = 2
        if flow.get("type") == DIFFUSION_FLOW:
            image = any(getattr(request, name, None) for name in ("input_image", "last_image"))
            scales = None
            from neurobrix.core.guidance_cascade import low_noise_guidance_scale
            resolved_cfg = {}
            if request is not None:
                if getattr(request, "cfg", getattr(request, "guidance_scale", None)) is not None:
                    resolved_cfg["global.guidance_scale"] = getattr(request, "cfg", getattr(request, "guidance_scale", None))
                if getattr(request, "cfg_2", None) is not None:
                    resolved_cfg["global.guidance_scale_2"] = getattr(request, "cfg_2")
            g2 = low_noise_guidance_scale(topology, cached_defaults, resolved_cfg)
            if g2 is not None:
                g1 = resolved_cfg.get("global.guidance_scale", cached_defaults.get("guidance_scale"))
                scales = (g1, g2)
            guidance_passes = guidance_passes_of(cache_path, topology, image, scales=scales)
            req_pag = getattr(request, "pag_scale", None)
            if req_pag is not None and float(req_pag) > 0.0:
                guidance_passes = max(guidance_passes, 3)
            if guidance_passes == 1:
                guidance_passes = None
        if guidance_passes:
            batch_size *= guidance_passes
    return batch_size, guidance_passes


def served_plan_fields(cached_defaults: Mapping[str, Any], topology: Mapping[str, Any], cache_path: Any) -> dict:
    """The same two, as `InputConfig` fields, for a serving session: no request states them and a served request
    carries one item. A request that gives an image is planned again with it (`serving/request_plan`)."""
    batch_size, guidance_passes = request_batch(None, cached_defaults, 1, topology, cache_path)
    return {"batch_size": batch_size, "guidance_passes": guidance_passes}
