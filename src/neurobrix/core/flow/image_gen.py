"""Generative-image leg (P-OMNI-GEN model 2/3) - compiled engine.

Runs INSTEAD of the vlm text decode when the request asks --mode image
and the container declares topology.flow.image_gen (the registry-
emitted contract: condition layout, guidance, scheduler). The leg
mirrors the vendor pipeline op-for-op:

  prompt ids (chat template) + per-scale appended gen spans
  [start, patch x s^2, end] (scales from the contract; gen_mask marks
  patch positions)
    -> words embeds + QUERY-TOKEN CONSTANTS spliced at the gen
       positions (runtime/image_gen_constants.safetensors - static
       learned tensors, an .nbx constant per the conds.pt precedent)
    -> LM ENCODER pass (no AR decode; M-RoPE positions; principal
       hidden out)
    -> LAST scale's gen hiddens -> condition_connector component
       (proj_in -> non-causal qwen2 -> proj_out -> normalize, all
       in-graph) -> prompt_embeds
    -> FlowMatchEuler loop (OUR scheduler factory; shift/steps from
       the contract) with 2-chunk CFG through OUR CFG engine
       (negative = zero embeds, vendor contract) over the
       image_denoiser component (ToClipMLP + pooled IN-GRAPH)
    -> image_vae decode leg -> resolved["global.output_image"]
       (the CLI writes the PNG; the flow never writes files)

The leg's structure (its component roles) is topology.flow.image_gen; every
model value is read at its contract place (`image_gen_facts`): the scheduler
from modules/scheduler/scheduler_config.json, the denoiser's step convention
and the VAE's factors from their profile configs, the step count, guidance
and size from the request or runtime/defaults.json (amendment 14). No model
names, no literals, a missing value refused by name.
The RNG is the generation.seed chain (CLI global.seed override >
defaults.seed > raise), driving latent init deterministically.
"""

import functools

from neurobrix.core.flow.shared_steps import require_contract
import logging
log = logging.getLogger(__name__)


require = functools.partial(require_contract, "image_gen")   # this leg's contract block


def _request_or_default(ctx, resolved, variable: str, key: str, kind):
    """The request's `global.<variable>` when it sets one, else runtime/defaults.json `key` (contract 2.7.4),
    refused by name when neither gives it."""
    from neurobrix.core.config.container_contract import read_fact
    value = resolved.get(f"global.{variable}")
    if value is not None:
        return kind(value)
    return kind(read_fact(ctx.pkg.defaults or {}, key, kind=kind, where="runtime/defaults.json"))


def image_gen_facts(ctx, resolved) -> dict:
    """Everything the image-generation leg reads, each at its contract place (amendment 14): the component roles
    (topology.flow.image_gen.components), the request or default step count, guidance scale, height and width, the
    seed, the declared scheduler, the denoiser's step convention (`denoiser_step_convention`) and the VAE's
    `vae_scale_factor`, `latent_channels`, `scaling_factor` and `shift_factor` (null: no shift)."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    from neurobrix.core.flow.shared_steps import declared_scheduler_config
    from neurobrix.core.runtime.resolution.denoiser_step import denoiser_step_convention
    ig = (ctx.pkg.topology.get("flow") or {}).get("image_gen")
    if not ig:
        raise RuntimeError("ZERO FALLBACK: image-gen leg invoked without topology.flow.image_gen.")
    comps = require(ig, "components", "functional component slots")
    model = ctx.pkg.manifest.get("model_name") or ""
    vae = require(comps, "vae", "image_gen components")
    vae_config, where = component_config(ctx.pkg.cache_path, vae, model)
    # Registry-driven seed (generation.seed -> defaults.json); CLI global.seed overrides. `is None` checks - seed 0
    # is legal.
    seed = resolved.get("global.seed")
    if seed is None:
        seed = (ctx.pkg.defaults or {}).get("seed")
    if seed is None:
        raise RuntimeError("ZERO FALLBACK: no RNG seed - the build must emit generation.seed into defaults.json; "
                           "re-import a current build or pass --set global.seed.")
    denoiser = require(comps, "denoiser", "image_gen components")
    return {
        "connector": require(comps, "connector", "image_gen components"),
        "denoiser": denoiser,
        "vae": vae,
        "steps": _request_or_default(ctx, resolved, "steps", "num_inference_steps", int),
        "guidance_scale": _request_or_default(ctx, resolved, "guidance_scale", "guidance_scale", float),
        "height": _request_or_default(ctx, resolved, "height", "height", int),
        "width": _request_or_default(ctx, resolved, "width", "width", int),
        "seed": int(seed),
        "scheduler_config": declared_scheduler_config(ctx.pkg.cache_path, model),
        "convention": denoiser_step_convention(ctx.pkg.cache_path, denoiser),
        "vae_scale_factor": read_fact(vae_config, "vae_scale_factor", kind=int, where=where),
        "latent_channels": read_fact(vae_config, "latent_channels", kind=int, where=where),
        "scaling_factor": float(read_fact(vae_config, "scaling_factor", kind=float, where=where)),
        "shift_factor": read_fact(vae_config, "shift_factor", kind=float, where=where, nullable=True),
    }


def guided_prediction(uncond, cond, facts: dict):
    """The denoiser's two passes combined by its declared `cfg_formula`, signed by its `output_sign`."""
    from neurobrix.core.cfg_steps import CFGSteps
    from neurobrix.core.runtime.resolution.denoiser_step import signed_prediction
    conv = facts["convention"]
    return signed_prediction(CFGSteps.apply_guidance(cond, uncond, facts["guidance_scale"], conv["cfg_formula"]), conv)


def decoded_latents(latents, facts: dict):
    """The latents the VAE decodes: divided by its `scaling_factor`, shifted by its `shift_factor` when it declares
    one."""
    z = latents / facts["scaling_factor"]
    return z if facts["shift_factor"] is None else z + float(facts["shift_factor"])
