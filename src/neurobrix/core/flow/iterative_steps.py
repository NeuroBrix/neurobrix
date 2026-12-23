"""The iterative process's steps both engine branches run alike - written once (Hocine Benkelaya 2026-10-29 22:39: no duplication).

The compiled handler (`core/flow/iterative_process.IterativeProcessHandler`) and the Triton one
(`triton/flow/iterative_process.TritonIterativeProcessHandler`) carried these eight methods twice, body for body. They
name no tensor library: the latents they pack and unpack are the branch's own tensors, reshaped through the methods
both tensor types offer. Torch-free at import (the Triton branch inherits it: R33).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import logging
_log = logging.getLogger(__name__)


def _dump_final_latent(tensor, to_numpy):
    """Write the final post-denoise latent to `NBX_DUMP_FINAL_LATENT=<dir>`, if armed.

    The latent that ENTERS the decoder, dumped at the one boundary where it is
    known and named - the `pre_vae` gate, beside the validator that already
    stands here. Its mirror at the other end of the run is
    `NBX_DUMP_INIT_LATENT`, which writes the noise the denoise starts from.

    It exists because inferring this tensor from the first decode op requires
    assuming a normalisation convention read from the vendor's VAE config, and a
    13 % gap measured under an unverified assumption is not a measurement - it is
    the assumption, wearing a number. With this the comparison is direct.

    Diagnostic, default off. It writes what the flow already computed.
    """
    import os
    d = os.environ.get("NBX_DUMP_FINAL_LATENT")
    if not d or tensor is None:
        return
    import numpy as np
    try:
        arr = to_numpy()
    except Exception as exc:                    # a dump must never break a run
        _log.debug(f"[final-latent] not dumped ({exc})")
        return
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "final_latent.npy")
    np.save(path, np.ascontiguousarray(arr))
    _log.debug(f"[final-latent] {tuple(arr.shape)} {arr.dtype} l2={float(np.linalg.norm(arr)):.4f}"
               f" -> {path}")


class IterativeSteps:
    """The steps of the iterative process both branches share; each handler inherits them."""

    def _prompt_facts_of(self, encoder_name: str):
        """The diffusion prompt facts of a text encoder's tokenizer (modules/<tok>/tokenizer_config.json, contract
        2.3), the one source both branches finalize its embeddings with; None for a component that is no text
        encoder. A text encoder without its tokenizer module is refused by name."""
        from neurobrix.core.module.tokenizer.contract import facts_of, tokenizer_of_text_encoder
        tokenizer_name = tokenizer_of_text_encoder(encoder_name)
        if tokenizer_name is None:
            return None
        model = self.ctx.pkg.manifest.get("model_name")
        return facts_of(self.ctx.modules.get(tokenizer_name),
                        f"{model} text encoder '{encoder_name}' (modules/{tokenizer_name})").diffusion_prompt()

    @staticmethod
    def _text_vars(encoder_name: str):
        """(tokenizer module, input ids variable, attention mask variable) of a text encoder: `text_encoder` reads
        `tokenizer`, `global.input_ids`, `global.attention_mask`; `text_encoder_2` the `_2` of each (contract 2.3,
        one tokenizer per encoder). A component that is no text encoder is refused by name."""
        from neurobrix.core.module.tokenizer.contract import tokenizer_of_text_encoder
        tokenizer_name = tokenizer_of_text_encoder(encoder_name)
        if tokenizer_name is None:
            raise RuntimeError(f"ZERO FALLBACK: '{encoder_name}' is no text encoder (contract 2.3 names "
                               f"text_encoder, text_encoder_<n>): it has no tokenizer and no prompt variables.")
        suffix = tokenizer_name[len("tokenizer"):]
        return tokenizer_name, f"global.input_ids{suffix}", f"global.attention_mask{suffix}"

    def _positive_text_facts(self, encoder_name: str):
        """(prompt facts, mask variable, mask) a text encoder's conditional embedding is finalized with; the mask
        only when the model passes one (`use_attention_mask`). (None, None, None) for a component that is no text
        encoder: nothing of a prompt to finalize."""
        facts = self._prompt_facts_of(encoder_name)
        if facts is None:
            return None, None, None
        mask_var = self._text_vars(encoder_name)[2]
        return facts, mask_var, (self.ctx.variable_resolver.get(mask_var) if facts.use_attention_mask else None)

    def _told_by_images(self) -> Optional[Dict[str, Any]]:
        """The image conditioning of a loop denoiser that is told its images apart from the noise, by their place in
        the time of its latents (contract 2.2 `i2v_latent_conditioning`, style `opensora_mask_video`), else None."""
        if "_images_spec" not in self.__dict__:
            from neurobrix.core.runtime.resolution.i2v_spec import conditioning_spec
            denoisers = ((self.ctx.pkg.topology.get("flow") or {}).get("loop") or {}).get("components") or ()
            spec = conditioning_spec(self.ctx, denoisers[0]) if denoisers else None
            self._images_spec = spec if spec is not None and spec["style"] == "opensora_mask_video" else None
        return self._images_spec

    def _join_image_condition(self, components, build_fn) -> None:
        """Build once, with the branch's `build_fn`, what the loop's first denoiser reads of an image joined onto the
        channels of its noise (`i2v_latent_conditioning`), and keep it for every step: the step without guidance joins
        it itself, the guidance engine reads it under `CONDITION_VAR`. A denoiser that declares none, or that is told
        its images apart from the noise (`_told_by_images`), has none."""
        from neurobrix.core.runtime.resolution.i2v_conditioning import CONDITION_VAR, conditioning_spec
        self._i2v_condition, self._i2v_channel_dim = None, 1
        spec = conditioning_spec(self.ctx, components[0]) if components else None
        if spec is None or self._told_by_images() is not None:
            return
        self._i2v_channel_dim = int(spec["channel_dim"])
        self._i2v_condition = build_fn(self.ctx, spec, int(self.ctx.variable_resolver.get("global.num_frames")))
        if self._i2v_condition is not None:
            self.ctx.variable_resolver.set(CONDITION_VAR, self._i2v_condition)

    def _encode_told_images(self, comp_name: str) -> bool:
        """Run `comp_name`, the encoder of a denoiser told its images by place, once per image the request gives (or on
        the clip of its video), and keep each latent under its place; with no image it does not run. False for any other component, left to run."""
        spec = self._told_by_images()
        if spec is None or comp_name != spec["condition_component"]:
            return False
        from neurobrix.core.runtime.resolution.i2v_spec import PLACES, clip_conditioning
        resolver = self.ctx.variable_resolver
        fed = PLACES[0]                                          # the variable the encoder's input is wired to
        first = resolver.resolved.get(fed)
        given = {place: resolver.resolved.get(PLACES[place]) for place in spec["cond_frame_indices"]}
        self._image_latents, self._clip_facts = {}, None
        self.__dict__.pop("_image_guidance", None)               # an image and a video are not pulled alike
        if any(image is not None and image.shape[2] > 1 for image in given.values()):
            self._clip_facts = clip_conditioning(self.ctx.pkg.cache_path, self.ctx.pkg.topology,
                                                 self.ctx.pkg.manifest.get("model_name"))
        for place, image in given.items():
            if image is None:
                continue
            resolver.set(fed, image)
            self._execute_component(comp_name, "pre_loop", None)
            # its own copy: the encoder's next image is written over its output
            self._image_latents[place] = resolver.get(f"{comp_name}.output_0").clone()
        resolver.resolved.pop(fed, None)
        if first is not None:
            resolver.set(fed, first)
        return True

    def _pack_loop_state(self, state, state_key: str, components, prepare):
        """The latents as the loop's denoiser reads them, folded in patches when it reads tokens, with what `_packing_info`
        keeps to unfold them. A video folded so is given its positions and its image condition by the branch's `prepare`
        (`flux_video_conditioning`); a picture of the same family has its own built path for them."""
        self._packing_info = None
        if self._flux_family and state.dim() == 5:               # [B, C, T, H, W] -> [B, T*(H/p)*(W/p), C*p^2]
            _, channels, frames, height, width = state.shape
            self._packing_info = {"channels": channels, "frames": frames, "height": height, "width": width, "ndim": 5}
            state = self._pack_latents_5d(state)
        elif state.dim() == 4 and self._detect_packing(components) is not None:
            _, channels, height, width = state.shape
            self._packing_info = {"channels": channels, "height": height, "width": width}
            state = self._pack_latents(state)
        else:
            return state
        self.ctx.variable_resolver.set(state_key, state)
        if "frames" in self._packing_info:
            prepare(self.ctx, state, self._packing_info, getattr(self, "_image_latents", None) or {}, self._pack_latents_5d)
        return state

    def _restored_images(self, latents, restore):
        """The denoised latents [B, C, T, H, W] with those of the request's images put back at their places by the
        branch's `restore`, where the creator does before the decoder (`restore_latents`)."""
        spec, given = getattr(self, "_clip_facts", None) or self._told_by_images(), getattr(self, "_image_latents", None)
        return restore(latents, given) if given and spec["restore_latents"] else latents

    def _image_pull(self, comp_name: str, step: int, steps: int):
        """How strongly the request's image pulls on each position of the packed latents at this step (float32), None
        for a request with no image or a denoiser its creator guides by the prompt alone."""
        if not getattr(self, "_image_latents", None):
            return None
        import numpy as np
        from neurobrix.core.cfg_steps import image_guidance_factors, image_guidance_schedule_of
        from neurobrix.core.config.container_contract import read_fact
        if "_image_guidance" not in self.__dict__:
            clip = getattr(self, "_clip_facts", None)
            schedule = (image_guidance_schedule_of(self.ctx.pkg.cache_path, comp_name) if clip is None
                        else clip["image_guidance_schedule"])
            scale = self.ctx.variable_resolver.get("global.image_guidance_scale", default=None)
            if schedule is not None and scale is None:
                scale = read_fact(self.ctx.pkg.defaults or {}, "image_guidance_scale", where="runtime/defaults.json", kind=float)
            self._image_guidance = (schedule, scale)
        schedule, scale = self._image_guidance
        if schedule is None:
            return None
        packing = self._packing_info
        factors = image_guidance_factors(schedule, float(scale), step, steps, packing["frames"])
        return np.repeat(factors, (packing["height"] // 2) * (packing["width"] // 2))

    def _swap_vars(self, values: Dict[str, Any]) -> Dict[str, Any]:
        """Set each variable of `values`; return what they held, for the same call to put back. The negative
        prompt runs the encoder this way; a model that passes no mask has no mask variable in `values`."""
        resolver = self.ctx.variable_resolver
        held = {name: resolver.get(name) for name in values}
        for name, value in values.items():
            resolver.set(name, value)
        return held

    def _progress_label(self) -> str:
        """Name the run in its heartbeat, so a terminal with several renders in
        it says which one is moving."""
        # The name lives in the MANIFEST, not the topology - the topology
        # describes the graph, the manifest describes the artifact.
        for src in ("manifest", "topology"):
            try:
                blob = getattr(self.ctx.pkg, src, None)
                name = (blob or {}).get("model_name") or (blob or {}).get("name")
                if name:
                    return str(name)
            except Exception:
                continue
        return "render"

    def _is_loop_component(self, comp_name: str) -> bool:
        """Check if component is in the main loop."""
        loop_def = self.ctx.pkg.topology.get("flow", {}).get("loop", {})
        return comp_name in loop_def.get("components", [])

    def _setup_dual_denoiser(self, components: List[str], driver: Any) -> Optional[dict]:
        """{high, low, boundary} of a model that switches denoiser along its schedule, None for a model of one denoiser
        (`request_runs.denoiser_experts`): `high` runs the timesteps from `boundary` up, `low` the ones below."""
        from neurobrix.core.runtime.request_runs import denoiser_experts
        experts = denoiser_experts(self.ctx.pkg.topology, self.ctx.pkg.defaults,
                                   [comp for comp in components if self._is_loop_component(comp)])
        if experts is None:
            return None
        high, low, ratio = experts
        return {"high": high, "low": low, "boundary": ratio * driver.num_train_timesteps}

    @staticmethod
    def _pack_latents(latents):
        """
        Pack 4D latents to 3D for Flux-style transformers.

        [B, C, H, W] -> [B, (H/2)*(W/2), C*4]

        Matches diffusers FluxPipeline._pack_latents.
        """
        batch_size, channels, height, width = latents.shape
        latents = latents.view(batch_size, channels, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, (height // 2) * (width // 2), channels * 4)
        return latents

    @staticmethod
    def _unpack_latents(latents, height: int, width: int, channels: int):
        """
        Unpack 3D latents back to 4D spatial form.

        [B, seq, packed_dim] -> [B, C, H, W]

        Matches diffusers FluxPipeline._unpack_latents.
        """
        batch_size = latents.shape[0]
        latents = latents.view(batch_size, height // 2, width // 2, channels, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        latents = latents.reshape(batch_size, channels, height, width)
        return latents

    def _preprocess_inputs(self) -> None:
        """The request's prompt, written in the container's `prompt_template`, as the token ids each text encoder reads
        with its own tokenizer (`_text_vars`; contract 2.3, one tokenizer per encoder). The forward_pass handlers take
        this method too: a flow with no tokenizer, or a request with no prompt, has nothing to tokenize."""
        resolved = self.ctx.variable_resolver.resolved
        prompt = resolved.get("global.prompt", resolved.get("prompt"))
        if prompt is None or "tokenizer" not in self.ctx.modules:
            return

        from neurobrix import branch_door
        from neurobrix.core.module.text.written_prompt import written_prompt
        from neurobrix.core.module.tokenizer.contract import tokenizer_of_text_encoder
        TextProcessor = branch_door.module("core.module.text", "processor").TextProcessor
        text = written_prompt(prompt, self.ctx.pkg.defaults, resolved)

        for encoder in self.ctx.pkg.topology["components"]:
            if tokenizer_of_text_encoder(encoder) is None:
                continue
            tokenizer_name, ids_var, mask_var = self._text_vars(encoder)
            if tokenizer_name not in self.ctx.modules:
                raise RuntimeError(f"ZERO FALLBACK: '{encoder}' reads the prompt through '{tokenizer_name}', and the "
                                   f"container holds no such module.")
            input_ids, attention_mask = TextProcessor(
                tokenizer=self.ctx.modules[tokenizer_name], defaults=self.ctx.pkg.defaults,
                topology=self.ctx.pkg.topology, variable_resolver=self.ctx.variable_resolver,
                tokenizer_name=tokenizer_name,
            ).tokenize_for_diffusion(text, self.ctx.primary_device)
            resolved[ids_var] = input_ids
            if attention_mask is not None:
                resolved[mask_var] = attention_mask

    def _resolve_loop_state(self, state_key: str):
        """Resolve the loop state variable, aliasing to the declared state_tensor when absent."""
        from neurobrix.core.runtime.resolution.list_batched_denoiser import resolve_state_variable_alias
        return resolve_state_variable_alias(self.ctx, state_key)

    def _resolve_encoder_hidden_key(self, enc_name: str) -> str:
        """Resolve the topology-declared hidden-state variable key for a pre-loop text encoder."""
        from neurobrix.core.runtime.resolution.list_batched_denoiser import resolve_encoder_hidden_key
        return resolve_encoder_hidden_key(self.ctx, enc_name)

    def _flow_component_convention(self, comp_name: str):
        """Cached (list_batched_spec, contract 2.2 step convention) for a loop component: the convention is what the
        denoiser declares in its profile config (`denoiser_step_convention`), refused by name when it declares none."""
        cache = getattr(self, "_flow_conv_cache", None)
        if cache is None:
            cache = {}
            self._flow_conv_cache = cache
        if comp_name not in cache:
            from neurobrix.core.runtime.resolution.denoiser_step import denoiser_step_convention
            from neurobrix.core.runtime.resolution.list_batched_denoiser import list_batched_spec
            lspec = list_batched_spec(self.ctx, comp_name) if self._is_loop_component(comp_name) else None
            cache[comp_name] = (lspec, denoiser_step_convention(self.ctx.pkg.cache_path, comp_name))
        return cache[comp_name]

    def _execute_list_batched_step(
        self, comp_name: str, scaled_state, scaled_timestep,
        do_cfg: bool, guidance_scale: float, list_spec: Dict[str, Any], flow_conv: Dict[str, Any],
    ):
        """Stage dot-indexed inputs (x.0 / cap_feats.0 / t), run denoiser pass(es), unpack & apply CFG."""
        from neurobrix import branch_door
        from neurobrix.core.runtime.resolution.list_batched_denoiser import (
            extract_caption_embeddings, unpack_list_batched_output,
        )
        build_list_batched_passes = branch_door.module(
            "core.runtime.resolution", "list_batched_denoiser",
        ).build_list_batched_passes
        caps_cache = getattr(self, "_list_caps_cache", None)
        if caps_cache is None:
            pos_caps, neg_caps = extract_caption_embeddings(self.ctx, do_cfg, comp_name=comp_name, cond_prefix=list_spec.get("cond_prefix"))
            self._list_caps_cache = (pos_caps, neg_caps)
        else:
            pos_caps, neg_caps = caps_cache

        passes = build_list_batched_passes(
            scaled_state, scaled_timestep, pos_caps, neg_caps, list_spec, do_cfg,
        )
        vr = self.ctx.variable_resolver
        pass_outputs = []
        for staged, pass_t in passes:
            staged_keys = []
            try:
                for name, val in staged.items():
                    k_comp = f"{comp_name}.{name}"
                    vr.resolved[k_comp] = val
                    staged_keys.append(k_comp)
                out = self._execute_component(comp_name, "loop", pass_t)
                pass_outputs.append(out)
            finally:
                for k_comp in staged_keys:
                    vr.resolved.pop(k_comp, None)

        return unpack_list_batched_output(
            pass_outputs, list_spec, do_cfg, guidance_scale, flow_conv["cfg_formula"],
        )


    def _step_timestep_and_convention(self, comp_name: str, timestep: float):
        """The denoiser's timestep input from the scheduler's raw `timestep` (its declared dtype, convention and
        scale); returns ((value, dtype), list_spec, flow_conv)."""
        from neurobrix.core.runtime.resolution.denoiser_step import model_timestep
        list_spec, flow_conv = self._flow_component_convention(comp_name)
        return model_timestep(timestep, flow_conv), list_spec, flow_conv

    @staticmethod
    def _step_guidance(flow_conv: Dict[str, Any], guidance_scale: float, step: int, timestep: float, steps: int) -> float:
        """The guidance scale of this step under the denoiser's declared `guidance_schedule`."""
        from neurobrix.core.cfg_steps import step_guidance_scale
        return step_guidance_scale(flow_conv["guidance_schedule"], guidance_scale, step, float(timestep), steps)

    def _run_loop_step_component(
        self, comp_name: str, state_key: str, scaled_state, scaled_timestep,
        do_cfg: bool, guidance_scale: float, list_spec, flow_conv,
        i2v_apply_fn, image_pull=None,
    ):
        """Run one loop component (list-batched, CFG, or standard non-CFG); `image_pull` is `_image_pull`'s."""
        if list_spec is not None:
            return self._execute_list_batched_step(
                comp_name, scaled_state, scaled_timestep, do_cfg, guidance_scale, list_spec, flow_conv,
            )
        if do_cfg and self._is_loop_component(comp_name) and self._cfg_engine:
            return self._cfg_engine.execute_component_with_cfg(
                comp_name, scaled_state, scaled_timestep, guidance_scale, image_pull,
            )
        if getattr(self, "_i2v_condition", None) is not None and self._is_loop_component(comp_name):
            self.ctx.variable_resolver.set(
                state_key, i2v_apply_fn(scaled_state, self._i2v_condition, self._i2v_channel_dim),
            )
        return self._execute_component(comp_name, "loop", scaled_timestep)

    def _kept_prediction(self, comp_name: str, model_output, state):
        """The half of the denoiser's prediction the scheduler steps on: a denoiser that declares twice the channels of
        the latents (`config.out_channels`) predicts a variance after its noise, which no solver here reads."""
        from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
        cache = self.__dict__.setdefault("_out_channels", {})
        if comp_name not in cache:
            config, where = component_config(self.ctx.pkg.cache_path, comp_name)
            cache[comp_name] = read_fact(config, "out_channels", where=where, kind=int)
        axis = 2 if state.dim() == 3 else 1                    # packed latents carry their channels last
        declared, channels, given = cache[comp_name], int(state.shape[axis]), int(model_output.shape[axis])
        if given != declared or declared not in (channels, 2 * channels):
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): '{comp_name}' declares out_channels = {declared} and returns {given} "
                f"channel(s) for latents of {channels}; the scheduler steps on as many channels as the latents have, "
                f"or on the first half of twice as many.")
        return model_output if declared == channels else model_output.narrow(axis, 0, channels)

    @staticmethod
    def _signed_prediction(model_output, flow_conv):
        from neurobrix.core.runtime.resolution.denoiser_step import signed_prediction
        return signed_prediction(model_output, flow_conv)


def required_num_steps(ctx):
    """The step count the request or the container declares; refuses by name, the container named, when neither does."""
    try:
        return ctx.variable_resolver.get("global.num_inference_steps")
    except KeyError:
        from neurobrix.core.runtime_values import MissingRuntimeValue
        raise MissingRuntimeValue(
            f"'num_inference_steps' is required to run this model and nothing declares it: container "
            f"{ctx.pkg.manifest.get('model_name') or '?'!r} has none in runtime/defaults.json and the "
            f"request names none. Declare it in the container, or pass it with the request.") from None
