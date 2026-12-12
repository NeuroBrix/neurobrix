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

Every quantity is read from topology.flow.image_gen / pkg.defaults -
no model names, no literals (ZERO FALLBACK on missing contract keys).
The RNG is the generation.seed chain (CLI global.seed override >
defaults.seed > raise), driving latent init deterministically.
"""
import time
from typing import Any, Dict
import torch
from neurobrix.core.flow.base import FlowLeg
from neurobrix.core.flow.image_gen import log, require  # this file's pure names: one object, shared state


class ImageGenLeg(FlowLeg):
    """Compiled-engine image-gen leg over the flow.image_gen contract."""


    def _load_query_tokens(self) -> Dict[str, torch.Tensor]:
        """Load the query-token constants from the container asset
        (runtime/image_gen_constants.safetensors - the conds.pt loading
        precedent). Keys: <prefix>.{s}x{s}."""
        from pathlib import Path
        from safetensors import safe_open
        base = Path(self.ctx.pkg.cache_path
                    if hasattr(self.ctx.pkg, "cache_path")
                    else self.ctx.pkg.path)
        asset = base / "runtime" / "image_gen_constants.safetensors"
        if not asset.exists():
            raise RuntimeError(
                "ZERO FALLBACK: runtime/image_gen_constants.safetensors "
                "absent from the container \u2014 rebuild with the image_gen "
                "contract (query-token constants).")
        out: Dict[str, torch.Tensor] = {}
        with safe_open(str(asset), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out

    # ── the leg ──

    def _resolve_image_gen_cfg(self):
        """Read and validate image_gen topology, dimensions, guidance, and seed."""
        ig = self.ctx.pkg.topology.get("flow", {}).get("image_gen")
        if not ig:
            raise RuntimeError("ZERO FALLBACK: image-gen leg invoked without topology.flow.image_gen.")
        comps = require(ig, "components", "functional component slots")
        c_conn = require(comps, "connector", "image_gen components")
        c_den = require(comps, "denoiser", "image_gen components")
        c_vae = require(comps, "vae", "image_gen components")
        sched_c = require(ig, "scheduler", "scheduler contract")
        # Per-component timestep scale (the
        # _get_component_timestep_scale doctrine): our flow schedulers
        # expose raw [0,1] sigmas; the DiT conditions on sigma*1000.
        ts_scale = float(require(ig, "timestep_scale", "timestep conditioning"))
        vae_c = require(ig, "vae", "vae contract")
        vae_scale = int(require(vae_c, "vae_scale_factor", "vae contract"))
        lat_ch = int(require(vae_c, "latent_channels", "vae contract"))
        vae_scaling = float(require(vae_c, "scaling_factor", "vae contract"))
        vae_shift = float(require(vae_c, "shift_factor", "vae contract"))
        steps = int(self.resolved.get("global.steps") or require(ig, "steps", "guidance contract"))
        gscale = float(self.resolved.get("global.guidance_scale") or require(ig, "guidance_scale", "guidance contract"))
        height = int(self.resolved.get("global.height") or require(ig, "height", "geometry"))
        width = int(self.resolved.get("global.width") or require(ig, "width", "geometry"))
        # Registry-driven seed (generation.seed → defaults.json);
        # CLI global.seed overrides. `is None` checks - seed 0 legal.
        seed_v = self.resolved.get("global.seed")
        if seed_v is None:
            seed_v = self.ctx.pkg.defaults.get("seed")
        if seed_v is None:
            raise RuntimeError("ZERO FALLBACK: no RNG seed \u2014 the build must emit generation.seed into defaults.json; re-import a current build or pass --set global.seed.")
        return c_conn, c_den, c_vae, sched_c, ts_scale, vae_scale, lat_ch, vae_scaling, vae_shift, steps, gscale, height, width, int(seed_v)

    def _denoise_image_latents(self, c_den, sched_c, ts_scale, vae_scale, lat_ch, cond, steps, gscale, height, width, seed, device, dtype):
        """Initialize latents from the shared seeded draw and run FlowMatchEuler with 2-chunk CFG."""
        from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
        from neurobrix.pytorch.seeded_draw import seeded_gaussian
        from neurobrix.core.flow.step_cache import StepCache
        scheduler = SchedulerFactory.create({"_class_name": str(require(sched_c, "type", "scheduler contract")), **{k: v for k, v in sched_c.items() if k != "type"}})
        # Latent init through the SHARED seeded frontier (R30): both
        # engines consume the same CPU fp32 array, so they start from
        # bit-identical noise - RNG provenance can never explain a
        # cross-engine divergence.
        latents = torch.from_numpy(seeded_gaussian(seed, (1, lat_ch, height // vae_scale, width // vae_scale))).to(device=device, dtype=dtype)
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
                    c_den, hidden_states=torch.cat([latents, latents], dim=0).to(dtype),
                    timestep=torch.full((2,), float(t) * ts_scale, device=device, dtype=dtype),
                    encoder_hidden_states=cond, return_dict=False,
                )
                if isinstance(noise_pred, (tuple, list)):
                    noise_pred = noise_pred[0]
                uncond, text = noise_pred.chunk(2)
                guided = uncond + gscale * (text - uncond)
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
        c_conn, c_den, c_vae, sched_c, ts_scale, vae_scale, lat_ch, vae_scaling, vae_shift, steps, gscale, height, width, seed = self._resolve_image_gen_cfg()
        device, dtype = state["device"], state["dtype"]
        self._device = device
        log.debug(f"   [image_gen] leg start: {width}x{height} steps={steps} cfg={gscale} seed={seed}")
        # ── 1. connector → prompt embeds ─────────────────────────────
        # The condition ENCODER pass lives in the vlm splice branch
        # (the gen spans + query-token constants ride the six-input
        # splice contract; the graph splices them) - the leg receives
        # the LAST scale's gen hiddens ready for the bridge.
        gen_hidden = state["gen_hidden"]  # [1, s², H]
        prompt_embeds = self._run(c_conn, hidden_states=gen_hidden)
        neg_embeds = prompt_embeds * 0  # vendor contract
        cond = torch.cat([neg_embeds, prompt_embeds], dim=0)  # [2, N, H]
        # ── 2. FlowMatchEuler loop + 2-chunk CFG ─────────────────────
        latents = self._denoise_image_latents(
            c_den, sched_c, ts_scale, vae_scale, lat_ch, cond, steps, gscale, height, width, seed, device, dtype
        )
        # ── 6. VAE decode ─────────────────────────────────────────────
        z = latents.float() / vae_scaling + vae_shift
        image = self._run(c_vae, sample=z.to(dtype))
        self.resolved["global.output_image"] = image
        log.debug(f"   [image_gen] image {list(image.shape)} in {time.perf_counter() - t0:.1f}s")
