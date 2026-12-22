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

Every model value is read at its contract place (core.flow.image_gen.image_gen_facts):
no model names, no literals (ZERO FALLBACK on missing contract keys).
The RNG is the generation.seed chain (CLI global.seed override >
defaults.seed > raise), driving latent init deterministically.
"""
import time
from typing import Any, Dict
import torch
from neurobrix.core.flow.base import FlowLeg
from neurobrix.core.flow.image_gen import decoded_latents, guided_prediction, image_gen_facts, log  # this file's pure names: one object, shared state


class ImageGenLeg(FlowLeg):
    """Compiled-engine image-gen leg over the flow.image_gen contract."""


    def _load_query_tokens(self) -> Dict[str, torch.Tensor]:
        """Load the query-token constants from the container asset
        (runtime/image_gen_constants.safetensors - the conds.pt loading
        precedent). Keys: <prefix>.{s}x{s}."""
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

    # ── the leg ──

    def _denoise_image_latents(self, facts, cond, device):
        """Initialize latents from the shared seeded draw and run the declared scheduler with 2-chunk CFG."""
        from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
        from neurobrix.pytorch.seeded_draw import seeded_gaussian
        from neurobrix.core.flow.step_cache import StepCache
        from neurobrix.core.runtime.resolution.denoiser_step import model_timestep
        scheduler = SchedulerFactory.create(facts["scheduler_config"])
        dtype = self.ctx.compute_dtype(facts["denoiser"])
        steps, vae_scale = facts["steps"], facts["vae_scale_factor"]
        # Latent init through the SHARED seeded frontier (R30): both
        # engines consume the same CPU fp32 array, so they start from
        # bit-identical noise - RNG provenance can never explain a
        # cross-engine divergence.
        latents = torch.from_numpy(seeded_gaussian(
            facts["seed"], (1, facts["latent_channels"], facts["height"] // vae_scale, facts["width"] // vae_scale),
        )).to(device=device, dtype=dtype)
        scheduler.set_timesteps(steps, device=device)
        if scheduler.timesteps is None:
            raise RuntimeError("ZERO FALLBACK: scheduler produced no timesteps.")
        # F1 step cache (drift tier, opt-in) - the shared brick, same
        # config channels as the diffusion flow (registry step_cache /
        # --set global.step_cache_* / NBX_STEP_CACHE_*). The signal is
        # observed on the post-guidance prediction; a skip reuses it
        # while the scheduler still advances the timestep.
        sc = StepCache.setup(self.ctx, steps)
        for i, t in enumerate(scheduler.timesteps):
            if sc is not None and sc.should_skip(i):
                guided = sc.prev_pred
            else:
                noise_pred = self._run(
                    facts["denoiser"], hidden_states=torch.cat([latents, latents], dim=0),
                    timestep=torch.full((2,), float(model_timestep(float(t), facts["convention"])),
                                        device=device, dtype=dtype),
                    encoder_hidden_states=cond, return_dict=False,
                )
                if isinstance(noise_pred, (tuple, list)):
                    noise_pred = noise_pred[0]
                uncond, text = noise_pred.chunk(2)
                guided = guided_prediction(uncond, text, facts)
                if sc is not None:
                    sc.observe(guided)
            latents = scheduler.step(guided.float(), t, latents.float(), return_dict=False).to(dtype)
            if (i + 1) % 5 == 0:
                log.debug(f"   [image_gen] step {i + 1}/{steps}")
        if sc is not None:
            sc.report()
        return latents

    def run(self, state: Dict[str, Any]) -> None:
        t0 = time.perf_counter()
        facts = image_gen_facts(self.ctx, self.resolved)
        device = state["device"]
        self._device = device
        log.debug(f"   [image_gen] leg start: {facts['width']}x{facts['height']} steps={facts['steps']} "
                  f"cfg={facts['guidance_scale']} seed={facts['seed']}")
        # ── 1. connector → prompt embeds ─────────────────────────────
        # The condition ENCODER pass lives in the vlm splice branch
        # (the gen spans + query-token constants ride the six-input
        # splice contract; the graph splices them) - the leg receives
        # the LAST scale's gen hiddens ready for the bridge.
        gen_hidden = state["gen_hidden"]  # [1, s², H]
        prompt_embeds = self._run(facts["connector"], hidden_states=gen_hidden)
        neg_embeds = prompt_embeds * 0  # vendor contract
        cond = torch.cat([neg_embeds, prompt_embeds], dim=0)  # [2, N, H]
        # ── 2. FlowMatchEuler loop + 2-chunk CFG ─────────────────────
        latents = self._denoise_image_latents(facts, cond, device)
        # ── 6. VAE decode ─────────────────────────────────────────────
        z = decoded_latents(latents.float(), facts)
        image = self._run(facts["vae"], sample=z)
        self.resolved["global.output_image"] = image
        log.debug(f"   [image_gen] image {list(image.shape)} in {time.perf_counter() - t0:.1f}s")
