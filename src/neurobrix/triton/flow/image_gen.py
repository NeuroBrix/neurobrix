"""Generative-image leg (P-OMNI-GEN model 2/3) - triton engines (R33-pure).

Mirror of core/flow/image_gen.py over the SAME flow.image_gen contract
and the SAME component graphs - Tensor end-to-end, zero torch (R33).
The two engines share ONE seeded CPU fp32 gaussian frontier
(nbxtensor/random/seeded_draw.py:seeded_gaussian): identical seed, identical
initial latents, so the engines can only diverge through kernel
numerics (R30 by construction).

Structure is the compiled leg's, section for section:

  1. condition_connector run on the LAST scale's gen hiddens (delivered
     by the vlm splice branch) -> prompt_embeds; negative = zero embeds
     (vendor contract).
  2. The declared scheduler's loop (TritonSchedulerFactory over
     modules/scheduler/scheduler_config.json) with 2-chunk CFG over the
     denoiser component; its timestep, guidance formula and prediction
     sign are the denoiser's declared step convention.
  3. image_vae decode leg (the VAE's declared scaling/shift factors) ->
     resolved["global.output_image"] (the CLI writes the PNG; the flow
     never writes files).

Every model value is read at its contract place (core.flow.image_gen.image_gen_facts):
no model names, no literals (ZERO FALLBACK on missing contract keys).
"""

import nbxtensor
import time
from typing import Any, Dict

import numpy as np

from nbxtensor import Tensor
from nbxtensor.random import seeded_gaussian
from neurobrix.triton.flow.speech import SpeechLeg   # the speech leg's plumbing, the same
from neurobrix.core.flow.base import FlowLeg   # the leg's engine, ctx and resolver, both branches
from neurobrix.core.flow.image_gen import decoded_latents, guided_prediction, image_gen_facts
import logging
_log = logging.getLogger(__name__)


class ImageGenLeg(FlowLeg):
    """Triton-engine image-gen leg over the flow.image_gen contract."""

    _dev: int = 0   # bound to the gen-hidden tap's device in run()

    # ── component plumbing (dual-write + run, compiled-leg idiom) ──

    _run = SpeechLeg._run   # the same dual-write + run, the output moved to the leg's device

    def _load_query_tokens_np(self) -> Dict[str, np.ndarray]:
        """Load the query-token constants from the container asset
        (runtime/image_gen_constants.safetensors) as HOST numpy arrays -
        the vlm splice branch pins them onto the LM's device. Keys:
        <prefix>.{s}x{s}."""
        from pathlib import Path
        from safetensors import safe_open
        base = Path(self.ctx.pkg.cache_path
                    if hasattr(self.ctx.pkg, "cache_path")
                    else self.ctx.pkg.path)
        asset = base / "runtime" / "image_gen_constants.safetensors"
        if not asset.exists():
            raise RuntimeError(
                "ZERO FALLBACK: runtime/image_gen_constants.safetensors "
                "absent from the container - rebuild with the image_gen "
                "contract (query-token constants).")
        out: Dict[str, np.ndarray] = {}
        with safe_open(str(asset), framework="np", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out

    # ── the leg ──

    def run(self, state: Dict[str, Any]) -> None:
        facts = image_gen_facts(self.ctx, self.resolved)
        t0 = time.perf_counter()
        gen_hidden: Tensor = state["gen_hidden"]          # [1, s², H]
        dtype = state["dtype"]
        self._dev = int(gen_hidden.device.index)
        steps = facts["steps"]
        _log.debug(f"   [image_gen] leg start: {facts['width']}x{facts['height']} steps={steps} "
                   f"cfg={facts['guidance_scale']} seed={facts['seed']}")

        # ── 1. connector → prompt embeds ─────────────────────────────
        prompt_embeds = self._run(facts["connector"], hidden_states=gen_hidden)
        neg_embeds = prompt_embeds * 0.0                     # vendor contract
        cond = nbxtensor.cat([neg_embeds, prompt_embeds], dim=0)  # [2, N, H]

        # ── 2. FlowMatchEuler loop + 2-chunk CFG ─────────────────────
        from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
        from neurobrix.core.runtime.resolution.denoiser_step import model_timestep
        scheduler = TritonSchedulerFactory.create(facts["scheduler_config"])
        vae_scale, lat_ch = facts["vae_scale_factor"], facts["latent_channels"]
        h_lat, w_lat = facts["height"] // vae_scale, facts["width"] // vae_scale
        # Latent init through the SHARED seeded frontier (R30): both
        # engines consume the same CPU fp32 array - RNG provenance can
        # never explain a cross-engine divergence.
        latents = Tensor.from_numpy(
            seeded_gaussian(facts["seed"], (1, lat_ch, h_lat, w_lat)), device=self._dev)

        scheduler.set_timesteps(steps)
        timesteps = scheduler.timesteps
        if timesteps is None:
            raise RuntimeError(
                "ZERO FALLBACK: scheduler produced no timesteps.")
        # F1 step cache (drift tier, opt-in) - the shared brick, same
        # config channels as the diffusion flow (registry step_cache /
        # --set global.step_cache_* / NBX_STEP_CACHE_*). The signal is
        # observed on the post-guidance prediction; a skip reuses it
        # while the scheduler still advances the timestep. R30 mirror
        # of the compiled leg.
        from neurobrix.triton.flow.step_cache import StepCache
        _sc = StepCache.setup(self.ctx, steps)
        for i, t in enumerate(timesteps):
            t_f = float(t.item()) if isinstance(t, Tensor) else float(t)
            if _sc is not None and _sc.should_skip(i):
                guided = _sc.prev_pred
                latents = scheduler.step(
                    guided.to("float32"), t_f, latents.to("float32"),
                    return_dict=False)
                if (i + 1) % 5 == 0:
                    _log.debug(f"   [image_gen] step {i + 1}/{steps}")
                continue
            lat_h = latents.to(dtype)
            lat_in = nbxtensor.cat([lat_h, lat_h], dim=0)
            t_in = Tensor.from_numpy(
                np.full((2,), model_timestep(t_f, facts["convention"]), dtype=np.float32),
                device=self._dev).to(dtype)
            noise_pred = self._run(
                facts["denoiser"], hidden_states=lat_in,
                timestep=t_in, encoder_hidden_states=cond,
                return_dict=False)
            if isinstance(noise_pred, (tuple, list)):
                noise_pred = noise_pred[0]
            half = int(noise_pred.shape[0]) // 2
            uncond = noise_pred.narrow(0, 0, half).contiguous()
            text = noise_pred.narrow(0, half, half).contiguous()
            guided = guided_prediction(uncond, text, facts)
            if _sc is not None:
                _sc.observe(guided)
            latents = scheduler.step(
                guided.to("float32"), t_f, latents.to("float32"),
                return_dict=False)
            if (i + 1) % 5 == 0:
                _log.debug(f"   [image_gen] step {i + 1}/{steps}")
        if _sc is not None:
            _sc.report()

        # ── 3. VAE decode ─────────────────────────────────────────────
        z = decoded_latents(latents.to("float32"), facts)
        image = self._run(facts["vae"], sample=z.to(dtype))
        self.resolved["global.output_image"] = image
        dt = time.perf_counter() - t0
        _log.debug(f"   [image_gen] image {list(image.shape)} in {dt:.1f}s")
