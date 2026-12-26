"""Generative-image leg (P-OMNI-GEN model 2/3) - shared contract & guidance helpers.

Runs INSTEAD of the vlm text decode when the request asks --mode image
and the container declares topology.flow.image_gen (the registry-
emitted contract: condition layout, guidance, scheduler, and optional
reference image editing per Amendment 62).

The leg's structure (its component roles) is topology.flow.image_gen; every
model value is read at its contract place (`image_gen_facts`): the scheduler
from modules/scheduler/scheduler_config.json, the denoiser's step convention
and optional `reference_guidance` from its profile config, the VAE and
optional VAE encoder factors from their profile configs, and the step count,
guidance scales, reference guidance formula, and size from the request or
runtime/defaults.json (amendments 14 and 62). No model names, no literals,
a missing value refused by name.
"""

import functools
import logging
import re
from typing import Any, Callable, Dict, List, Mapping, Optional

from neurobrix.core.flow.shared_steps import require_contract

log = logging.getLogger(__name__)

require = functools.partial(require_contract, "image_gen")   # this leg's contract block
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def _request_or_default(ctx, resolved, variable: str, key: str, kind):
    """The request's `global.<variable>` when it sets one, else runtime/defaults.json `key` (contract 2.7.4),
    refused by name when neither gives it."""
    from neurobrix.core.config.container_contract import read_fact
    value = resolved.get(f"global.{variable}")
    if value is not None:
        return kind(value)
    return kind(read_fact(ctx.pkg.defaults or {}, key, kind=kind, where="runtime/defaults.json"))


def image_gen_facts(ctx, resolved) -> dict:
    """Everything the image-generation leg reads, each at its contract place (amendments 14 and 62): the component roles
    (topology.flow.image_gen.components), the request or default step count, guidance scale, height and width, the
    seed, the declared scheduler, the denoiser's step convention (`denoiser_step_convention`), the VAE's
    `vae_scale_factor` and `latent_scale`, and when editing a reference image (`global.image_gen_reference`), the
    reference denoiser, VAE encoder, `reference_guidance` spec, `image_guidance_scale`, and chosen formula."""
    from neurobrix.core.cfg_steps import reference_guidance_spec
    from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
    from neurobrix.core.flow.shared_steps import declared_scheduler_config
    from neurobrix.core.runtime.resolution.denoiser_step import denoiser_step_convention
    from neurobrix.core.runtime.resolution.latent_statistics import latent_scale
    from neurobrix.core.runtime.run_seed import seed_of
    ig = (ctx.pkg.topology.get("flow") or {}).get("image_gen")
    if not ig:
        raise RuntimeError("ZERO FALLBACK: image-gen leg invoked without topology.flow.image_gen.")
    comps = require(ig, "components", "functional component slots")
    model = ctx.pkg.manifest.get("model_name") or ""
    vae = require(comps, "vae", "image_gen components")
    vae_config, where = component_config(ctx.pkg.cache_path, vae, model)
    has_reference = resolved.get("global.image_gen_reference") is not None
    if has_reference:
        denoiser = require(comps, "denoiser_with_reference", "image_gen components (reference)")
        vae_encoder = require(comps, "vae_encoder", "image_gen components (reference)")
        rg_spec = reference_guidance_spec(ctx.pkg.cache_path, denoiser)
        image_guidance_scale = _request_or_default(ctx, resolved, "image_guidance_scale", "image_guidance_scale", float)
        rg_formula = _request_or_default(ctx, resolved, "reference_guidance", "reference_guidance", str)
        if rg_formula not in rg_spec["formulas"]:
            raise ContractRefusal(
                f"ZERO FALLBACK: reference_guidance={rg_formula!r} is not in declared formulas "
                f"{sorted(rg_spec['formulas'])!r}."
            )
        vae_encoder_latents = latent_scale(ctx.pkg.cache_path, vae_encoder)
    else:
        denoiser = require(comps, "denoiser", "image_gen components")
        vae_encoder = None
        rg_spec = None
        image_guidance_scale = None
        rg_formula = None
        vae_encoder_latents = None
    return {
        "connector": require(comps, "connector", "image_gen components"),
        "denoiser": denoiser,
        "vae": vae,
        "has_reference": has_reference,
        "vae_encoder": vae_encoder,
        "vae_encoder_latents": vae_encoder_latents,
        "reference_guidance": rg_spec,
        "image_guidance_scale": image_guidance_scale,
        "reference_guidance_formula": rg_formula,
        "steps": _request_or_default(ctx, resolved, "num_inference_steps", "num_inference_steps", int),
        "guidance_scale": _request_or_default(ctx, resolved, "guidance_scale", "guidance_scale", float),
        "height": _request_or_default(ctx, resolved, "height", "height", int),
        "width": _request_or_default(ctx, resolved, "width", "width", int),
        "seed": seed_of(resolved),
        "scheduler": declared_scheduler_config(ctx.pkg.cache_path, model),
        "convention": denoiser_step_convention(ctx.pkg.cache_path, denoiser),
        "vae_scale_factor": read_fact(vae_config, "vae_scale_factor", kind=int, where=where),
        "latents": latent_scale(ctx.pkg.cache_path, vae),
    }


def guided_prediction(uncond, cond, facts: dict, step: int, timestep: float):
    """The denoiser's two passes combined by its declared `cfg_formula` at the scale its `guidance_schedule` gives the
    step, signed by its `output_sign`."""
    from neurobrix.core.cfg_steps import CFGSteps, step_guidance_scale
    from neurobrix.core.runtime.resolution.denoiser_step import signed_prediction
    conv = facts["convention"]
    scale = step_guidance_scale(conv["guidance_schedule"], facts["guidance_scale"], step, float(timestep), facts["steps"])
    return signed_prediction(CFGSteps.apply_guidance(cond, uncond, scale, conv["cfg_formula"]), conv)


def guided_reference_prediction(passes: Mapping[str, Any], facts: dict, step: int, timestep: float):
    """The reference denoiser's four passes combined by its declared `reference_guidance` formula (contract 2.2.3,
    Amendment 62), signed by its `output_sign`."""
    from neurobrix.core.cfg_steps import CFGSteps, step_guidance_scale
    from neurobrix.core.runtime.resolution.denoiser_step import signed_prediction
    conv = facts["convention"]
    gt = step_guidance_scale(conv["guidance_schedule"], facts["guidance_scale"], step, float(timestep), facts["steps"])
    gi = float(facts["image_guidance_scale"])
    combined = CFGSteps.apply_reference_guidance(passes, facts["reference_guidance_formula"], gt, gi)
    return signed_prediction(combined, conv)


def prompt_translation_spec(defaults: Mapping[str, Any]) -> Dict[str, Any]:
    """Contract 2.7.4 `runtime/defaults.json :: prompt_translation` (Amendment 62), every key required."""
    from neurobrix.core.config.container_contract import read_fact
    pt = read_fact(defaults or {}, "prompt_translation", where="runtime/defaults.json", kind=dict)
    where = "runtime/defaults.json prompt_translation"
    return {
        "when": read_fact(pt, "when", where=where, kind=str, allowed=("holds_chinese",)),
        "prefix": read_fact(pt, "prefix", where=where, kind=str),
        "max_new_tokens": int(read_fact(pt, "max_new_tokens", where=where, kind=int)),
        "by": read_fact(pt, "by", where=where, kind=str, allowed=("condition_lm",)),
    }


def should_translate_prompt(text: str, spec: Mapping[str, Any]) -> bool:
    """Whether `text` satisfies `prompt_translation.when`."""
    if spec["when"] == "holds_chinese":
        return bool(_CHINESE_RE.search(text or ""))
    raise RuntimeError(f"ZERO FALLBACK: unknown prompt_translation.when={spec['when']!r}.")


def translate_messages_text(messages: List[Dict[str, Any]], spec: Mapping[str, Any],
                            translate_fn: Callable[[str], str]) -> List[Dict[str, Any]]:
    """Return a copy of `messages` with the last user turn's text translated via `translate_fn` when `spec` triggers."""
    out = [dict(m) for m in messages]
    for idx in range(len(out) - 1, -1, -1):
        turn = out[idx]
        if turn.get("role") not in ("user", "HUMAN"):
            continue
        content = turn.get("content")
        if isinstance(content, str):
            if should_translate_prompt(content, spec):
                turn["content"] = translate_fn(f"{spec['prefix']}{content}")
            return out
        if isinstance(content, list):
            new_parts = [dict(part) for part in content]
            changed = False
            for part in new_parts:
                if part.get("type") == "text" and should_translate_prompt(part.get("text", ""), spec):
                    part["text"] = translate_fn(f"{spec['prefix']}{part['text']}")
                    changed = True
            if changed:
                turn["content"] = new_parts
            return out
    return out


def build_image_gen_spans(ids, turn, scales, ptok: int, stok: int, etok: int):
    """Append per-scale `[start, patch x s^2, end]` gen spans to `ids` and `turn.segments()`."""
    gen_ids, gen_pos, segments = list(ids), [], list(turn.segments())
    for s in scales:
        gen_ids.append(stok)
        segments.append(("text", 1, None))
        b0 = len(gen_ids)
        gen_ids.extend([ptok] * (s * s))
        gen_pos.extend(range(b0, b0 + s * s))
        segments.append(("visual", s * s, (1, 1, s * s, 1.0)))
        gen_ids.append(etok)
        segments.append(("text", 1, None))
    return gen_ids, gen_pos, segments
