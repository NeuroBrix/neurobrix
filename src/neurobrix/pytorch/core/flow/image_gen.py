"""Generative-image leg (P-OMNI-GEN model 2/3) - compiled engine.

Runs INSTEAD of the vlm text decode when the request asks --mode image
and the container declares topology.flow.image_gen (the registry-
emitted contract: condition layout, guidance, scheduler, and optional
reference image editing per Amendment 62).

Every model value is read at its contract place (core.flow.image_gen.image_gen_facts):
no model names, no literals (ZERO FALLBACK on missing contract keys).
The initial latents are the next draw of the run's seeded stream, in the
scheduler's declared `noise_dtype`.
"""
import time
from typing import Any, Dict
import torch
from neurobrix.core.flow.base import FlowLeg, image_gen_owned_components
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.pytorch import run_stream
from neurobrix.core.flow.image_gen import (
    guided_prediction, guided_reference_prediction, image_gen_facts, log,
)
from neurobrix.core.runtime.resolution.latent_statistics import decoded_latents, encoded_latents


class ImageGenLeg(FlowLeg):
    """Compiled-engine image-gen leg over the flow.image_gen contract."""

    def _load_query_tokens(self) -> Dict[str, torch.Tensor]:
        """Load the query-token constants from the container asset
        (runtime/image_gen_constants.safetensors). Keys: <prefix>.{s}x{s}."""
        from pathlib import Path
        from neurobrix.pytorch.core.io.direct_safetensors import read_safetensors
        base = Path(self.ctx.pkg.cache_path
                    if hasattr(self.ctx.pkg, "cache_path")
                    else self.ctx.pkg.path)
        asset = base / "runtime" / "image_gen_constants.safetensors"
        if not asset.exists():
            raise RuntimeError(
                "ZERO FALLBACK: runtime/image_gen_constants.safetensors "
                "absent from the container - rebuild with the image_gen "
                "contract (query-token constants).")
        return read_safetensors(asset)

    def _encode_reference(self, facts: dict, device, latents_dtype) -> torch.Tensor:
        """Encode `global.image_gen_reference` through `vae_encoder` (cast once to its compute dtype), apply
        `(z - shift_factor) * scaling_factor`, and return `ref_x` in `latents_dtype`."""
        ref_raw = self.resolved["global.image_gen_reference"]
        enc_dtype = self.ctx.compute_dtype(facts["vae_encoder"])
        ref_t = ref_raw if isinstance(ref_raw, torch.Tensor) else torch.from_numpy(ref_raw)
        ref_in = ref_t.to(dtype=enc_dtype).to(device=device)
        ref_z = self._run(facts["vae_encoder"], sample=ref_in)
        if isinstance(ref_z, (tuple, list)):
            ref_z = ref_z[0]
        ref_x = encoded_latents(ref_z, facts["vae_encoder_latents"])
        return ref_x.to(dtype=latents_dtype)

    def _denoise_image_latents(self, facts, prompt_embeds, neg_embeds, device):
        """Draw the latents from the run's stream and run the declared scheduler with 2-chunk or 4-chunk CFG."""
        from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
        from neurobrix.core.flow.step_cache import StepCache
        from neurobrix.core.runtime.resolution.denoiser_step import model_timestep
        scheduler = SchedulerFactory.create(*facts["scheduler"])
        dtype = self.ctx.compute_dtype(facts["denoiser"])
        steps, vae_scale = facts["steps"], facts["vae_scale_factor"]
        latents_dtype = getattr(torch, scheduler.latents_dtype)
        latents = run_stream.next_normal(
            (1, facts["latents"].channels, facts["height"] // vae_scale, facts["width"] // vae_scale),
            getattr(torch, scheduler.noise_dtype)).to(device=device, dtype=latents_dtype)
        ref_x = self._encode_reference(facts, device, latents_dtype) if bool(facts.get("has_reference")) else None
        do_img_cfg = (
            ref_x is not None
            and facts["image_guidance_scale"] > facts["reference_guidance"]["active_above"]
        )
        img_zero = torch.zeros_like(ref_x) if ref_x is not None else None
        if do_img_cfg:
            txt_batch = torch.cat([neg_embeds, neg_embeds, prompt_embeds, prompt_embeds], dim=0)
            ref_batch = torch.cat([img_zero, ref_x, img_zero, ref_x], dim=0).to(dtype)
            n_passes = 4
            pass_names = facts["reference_guidance"]["passes"]
        else:
            txt_batch = torch.cat([neg_embeds, prompt_embeds], dim=0)
            ref_batch = torch.cat([ref_x, ref_x], dim=0).to(dtype) if ref_x is not None else None
            n_passes = 2
            pass_names = None

        scheduler.set_timesteps(steps)
        sc = StepCache.setup(self.ctx, steps)
        for i, t in enumerate(scheduler.timesteps):
            if sc is not None and sc.should_skip(i):
                guided = sc.prev_pred
            else:
                value, t_dtype = model_timestep(t, facts["convention"])
                call_kwargs = dict(
                    hidden_states=torch.cat([latents] * n_passes, dim=0).to(dtype),
                    timestep=torch.full((n_passes,), value, device=device, dtype=getattr(torch, t_dtype)),
                    encoder_hidden_states=txt_batch,
                    return_dict=False,
                )
                if ref_batch is not None:
                    call_kwargs["ref_hidden_states"] = ref_batch
                noise_pred = self._run(facts["denoiser"], **call_kwargs)
                if isinstance(noise_pred, (tuple, list)):
                    noise_pred = noise_pred[0]
                if do_img_cfg:
                    chunks = noise_pred.chunk(4)
                    guided = guided_reference_prediction(dict(zip(pass_names, chunks)), facts, i, t)
                else:
                    uncond, text = noise_pred.chunk(2)
                    guided = guided_prediction(uncond, text, facts, i, t)
                if sc is not None:
                    sc.observe(guided)
            latents = scheduler.step(guided, latents)
            if (i + 1) % 5 == 0:
                log.debug(f"   [image_gen] step {i + 1}/{steps}")
        if sc is not None:
            sc.report()
        return latents

    def _release_components(self) -> None:
        if not self.ctx.persistent_mode:
            for comp in image_gen_owned_components(self.ctx.pkg.topology.get("flow") or {}):
                self.engine.unload_component_weights(comp)
            release_flow_memory(self.ctx.primary_device)

    def run(self, state: Dict[str, Any]) -> None:
        t0 = time.perf_counter()
        facts = image_gen_facts(self.ctx, self.resolved)
        device = state["device"]
        self._device = device
        log.debug(f"   [image_gen] leg start: {facts['width']}x{facts['height']} steps={facts['steps']} "
                  f"cfg={facts['guidance_scale']} ref={bool(facts.get('has_reference'))} seed={facts['seed']}")
        gen_hidden = state["gen_hidden"]  # [1, s^2, H]
        try:
            prompt_embeds = self._run(facts["connector"], hidden_states=gen_hidden)
            neg_embeds = prompt_embeds * 0  # vendor contract
            latents = self._denoise_image_latents(facts, prompt_embeds, neg_embeds, device)
            z = decoded_latents(latents.float(), facts["latents"])
            image = self._run(facts["vae"], sample=z)
            self.resolved["global.output_image"] = image
            log.debug(f"   [image_gen] image {list(image.shape)} in {time.perf_counter() - t0:.1f}s")
        finally:
            self._release_components()
