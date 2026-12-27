"""Generative-image leg (P-OMNI-GEN model 2/3) - triton engines (R33-pure).

Mirror of pytorch/core/flow/image_gen.py over the SAME flow.image_gen contract
and the SAME component graphs - Tensor end-to-end, zero torch (R33).
"""

import logging
import time
from typing import Any, Dict

import nbxtensor
import numpy as np

from nbxtensor import DType, Tensor
from nbxtensor.memory import release_flow_memory
from neurobrix.core.flow.base import FlowLeg, image_gen_owned_components
from neurobrix.core.flow.image_gen import guided_prediction, guided_reference_prediction, image_gen_facts
from neurobrix.core.runtime.resolution.latent_statistics import decoded_latents, encoded_latents
from neurobrix.triton import run_stream
from neurobrix.triton.flow.speech import SpeechLeg

_log = logging.getLogger(__name__)


class ImageGenLeg(FlowLeg):
    """Triton-engine image-gen leg over the flow.image_gen contract."""

    _dev: int = 0
    _run = SpeechLeg._run

    def _load_query_tokens_np(self) -> Dict[str, np.ndarray]:
        """Load the query-token constants from runtime/image_gen_constants.safetensors as HOST numpy arrays."""
        from pathlib import Path
        from safetensors import safe_open
        base = Path(self.ctx.pkg.cache_path if hasattr(self.ctx.pkg, "cache_path") else self.ctx.pkg.path)
        asset = base / "runtime" / "image_gen_constants.safetensors"
        if not asset.exists():
            raise RuntimeError(
                "ZERO FALLBACK: runtime/image_gen_constants.safetensors "
                "absent from the container - rebuild with the image_gen contract (query-token constants).")
        with safe_open(str(asset), framework="np", device="cpu") as f:
            return {k: f.get_tensor(k) for k in f.keys()}

    def _encode_reference(self, facts: dict, latents_dtype) -> Tensor:
        """Encode `global.image_gen_reference` through `vae_encoder` and apply `(z - shift_factor) * scaling_factor`."""
        ref_raw = self.resolved["global.image_gen_reference"]
        enc_dtype = self.ctx.compute_dtype(facts["vae_encoder"])
        ref_t = ref_raw if isinstance(ref_raw, Tensor) else Tensor.from_numpy(np.ascontiguousarray(ref_raw), device=self._dev)
        ref_in = ref_t.to(enc_dtype)
        ref_z = self._run(facts["vae_encoder"], sample=ref_in)
        if isinstance(ref_z, (tuple, list)):
            ref_z = ref_z[0]
        return encoded_latents(ref_z, facts["vae_encoder_latents"]).to(latents_dtype)

    def _denoise_image_latents(self, facts: dict, prompt_embeds: Tensor, neg_embeds: Tensor) -> Tensor:
        """Draw latents from the run's stream and run the declared scheduler with 2-chunk or 4-chunk CFG."""
        from neurobrix.core.runtime.resolution.denoiser_step import model_timestep
        from neurobrix.triton.flow.step_cache import StepCache
        from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
        scheduler = TritonSchedulerFactory.create(*facts["scheduler"])
        steps, vae_scale, lat_ch = facts["steps"], facts["vae_scale_factor"], facts["latents"].channels
        latents_dtype = getattr(DType, scheduler.latents_dtype)
        latents = run_stream.normal(
            (1, lat_ch, facts["height"] // vae_scale, facts["width"] // vae_scale),
            getattr(DType, scheduler.noise_dtype), self._dev,
        ).to(latents_dtype)
        ref_x = self._encode_reference(facts, latents_dtype) if bool(facts.get("has_reference")) else None
        do_img_cfg = ref_x is not None and facts["image_guidance_scale"] > facts["reference_guidance"]["active_above"]
        if do_img_cfg:
            img_zero = ref_x * 0.0
            txt_batch = nbxtensor.cat([neg_embeds, neg_embeds, prompt_embeds, prompt_embeds], dim=0)
            ref_batch = nbxtensor.cat([img_zero, ref_x, img_zero, ref_x], dim=0).to(latents_dtype)
            n_passes, pass_names = 4, facts["reference_guidance"]["passes"]
        else:
            txt_batch = nbxtensor.cat([neg_embeds, prompt_embeds], dim=0)
            ref_batch = nbxtensor.cat([ref_x, ref_x], dim=0).to(latents_dtype) if ref_x is not None else None
            n_passes, pass_names = 2, None
        scheduler.set_timesteps(steps)
        sc = StepCache.setup(self.ctx, steps)
        for i, t in enumerate(scheduler.timesteps):
            if sc is not None and sc.should_skip(i):
                guided = sc.prev_pred
            else:
                value, t_dtype = model_timestep(t, facts["convention"])
                call_kwargs = dict(
                    hidden_states=nbxtensor.cat([latents] * n_passes, dim=0).to(DType.float32),
                    timestep=Tensor.from_numpy(np.full((n_passes,), value, dtype=t_dtype), device=self._dev),
                    encoder_hidden_states=txt_batch, return_dict=False,
                )
                if ref_batch is not None:
                    call_kwargs["ref_hidden_states"] = ref_batch
                noise_pred = self._run(facts["denoiser"], **call_kwargs)
                if isinstance(noise_pred, (tuple, list)):
                    noise_pred = noise_pred[0]
                if do_img_cfg:
                    cs = int(noise_pred.shape[0]) // 4
                    chunks = [noise_pred.narrow(0, k * cs, cs).contiguous() for k in range(4)]
                    guided = guided_reference_prediction(dict(zip(pass_names, chunks)), facts, i, t)
                else:
                    half = int(noise_pred.shape[0]) // 2
                    guided = guided_prediction(noise_pred.narrow(0, 0, half).contiguous(),
                                               noise_pred.narrow(0, half, half).contiguous(), facts, i, t)
                if sc is not None:
                    sc.observe(guided)
            latents = scheduler.step(guided, latents)
        if sc is not None:
            sc.report()
        return latents

    def _release_components(self) -> None:
        if not self.ctx.persistent_mode:
            for comp in image_gen_owned_components(self.ctx.pkg.topology.get("flow") or {}):
                self.engine.unload_component_weights(comp)
            release_flow_memory(self.ctx.primary_device)

    def run(self, state: Dict[str, Any]) -> None:
        facts = image_gen_facts(self.ctx, self.resolved)
        t0 = time.perf_counter()
        gen_hidden: Tensor = state["gen_hidden"]
        self._dev = int(gen_hidden.device.index)
        try:
            prompt_embeds = self._run(facts["connector"], hidden_states=gen_hidden)
            latents = self._denoise_image_latents(facts, prompt_embeds, prompt_embeds * 0.0)
            z = decoded_latents(latents.to("float32"), facts["latents"])
            image = self._run(facts["vae"], sample=z)
            self.resolved["global.output_image"] = image
            _log.debug(f"   [image_gen] image {list(image.shape)} in {time.perf_counter() - t0:.1f}s")
        finally:
            self._release_components()
