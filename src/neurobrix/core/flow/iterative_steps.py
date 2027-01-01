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
        self._i2v_condition = build_fn(self.ctx, spec, self._num_frames_for_condition())
        if self._i2v_condition is not None:
            self.ctx.variable_resolver.set(CONDITION_VAR, self._i2v_condition)

    def _num_frames_for_condition(self) -> int:
        """Frame count of the request (`global.num_frames`), else the container's (`runtime/defaults.json`
        `num_frames` via `read_fact`). Refused by name when absent from both."""
        from neurobrix.core.config.container_contract import read_fact
        asked = self.ctx.variable_resolver.get("global.num_frames", default=None)
        if asked is not None:
            return int(asked)
        return read_fact(self.ctx.pkg.defaults or {}, "num_frames", where="runtime/defaults.json", kind=int)

    def _encoder_output_roles(self, comp_name: str) -> Optional[List[str]]:
        """5D axis roles of `comp_name`'s output tensor (or its `vendor_tiling.json` `tail_component`), read from
        the component's `graph.json` symbolic output shape, or None when undeclared or ambiguous."""
        import json
        from pathlib import Path as _Path
        cache = getattr(self.ctx.pkg, "cache_path", None)
        if not cache:
            return None
        comp_dir = _Path(cache) / "components" / comp_name
        final_comp = comp_name
        vt_path = comp_dir / "vendor_tiling.json"
        if vt_path.is_file():
            try:
                vt = json.loads(vt_path.read_text(encoding="utf-8"))
                if isinstance(vt, dict) and isinstance(vt.get("tail_component"), str):
                    final_comp = vt["tail_component"]
            except Exception:
                return None
        gpath = _Path(cache) / "components" / final_comp / "graph.json"
        if not gpath.is_file():
            return None
        try:
            dag = json.loads(gpath.read_text(encoding="utf-8"))
        except Exception:
            return None
        outs = dag.get("output_tensor_ids") or []
        if not outs:
            return None
        dims = (((dag.get("tensors") or {}).get(outs[0]) or {}).get("symbolic_shape") or {}).get("dims") or []
        if len(dims) != 5:
            return None
        symbols = ((dag.get("symbolic_context") or {}).get("symbols") or {})

        def _sym_names(expr) -> set:
            if isinstance(expr, dict):
                if expr.get("type") == "symbol":
                    name = (symbols.get(expr.get("id")) or {}).get("name")
                    return {name} if name else set()
                return _sym_names(expr.get("left")) | _sym_names(expr.get("right"))
            return set()

        roles: List[str] = []
        concrete_slots = 0
        for d in dims:
            if isinstance(d, int):
                roles.append("channels")
                concrete_slots += 1
            else:
                names = _sym_names(d) & {"batch", "time", "height", "width"}
                if len(names) != 1:
                    return None
                roles.append(next(iter(names)))
        if concrete_slots != 1 or sorted(roles) != ["batch", "channels", "height", "time", "width"]:
            return None
        return roles

    def _skips_absent_optional_media(self, comp_name: str) -> bool:
        """True when a pre_loop component is wired in `topology.json` to an optional media input
        (`global.image` / `global.video`) that the request did not provide."""
        topo = self.ctx.pkg.topology
        comps = topo.get("components") or {}
        inputs = (comps.get(comp_name) or {}).get("inputs")
        src_vars = set(inputs.values()) if isinstance(inputs, dict) else set()
        for conn in topo.get("connections") or ():
            if isinstance(conn, dict) and str(conn.get("to") or "").startswith(f"{comp_name}."):
                src_vars.add(conn.get("from"))
        media = src_vars & {"global.image", "global.video"}
        if not media:
            return False
        resolved = self.ctx.variable_resolver.resolved
        return all(resolved.get(var) is None for var in media)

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
            encoded = resolver.get(f"{comp_name}.output_0")
            if len(encoded.shape) != 5:
                raise RuntimeError(
                    f"ZERO FALLBACK: {comp_name} output for image at place {place} must be 5D [B, F, C, H, W], "
                    f"got shape {tuple(encoded.shape)}."
                )
            # Video encoders return [B, F, C, H, W] (frames first); keep [1, C, n, H, W] as its own contiguous copy
            # because the encoder's next image overwrites its output buffer.
            self._image_latents[place] = encoded.permute(0, 2, 1, 3, 4).contiguous().clone()
        if hasattr(resolver.resolved, "pop_temporary"):
            resolver.resolved.pop_temporary(fed, None)
        else:
            resolver.resolved.pop(fed, None)
        if first is not None:
            resolver.set(fed, first)
        return True

    def _pack_loop_state(self, state, state_key: str, components, prepare):
        """The latents as the loop's denoiser reads them, folded in patches when `config.latent_packing`
        declares `packed: true`, with what `_packing_info` keeps to unfold them."""
        self._packing_info = None
        packing = getattr(self, "_latent_packing", None)
        if not packing:
            return state
        p = int(packing["patch_size"])
        if state.dim() == 5:                                     # [B, C, T, H, W] -> [B, T*(H/p)*(W/p), C*p^2]
            _, channels, frames, height, width = state.shape
            self._packing_info = {"channels": channels, "frames": frames, "height": height, "width": width, "ndim": 5, "patch_size": p}
            state = self._pack_latents_5d(state, p)
        elif state.dim() == 4:                                   # [B, C, H, W] -> [B, (H/p)*(W/p), C*p^2]
            _, channels, height, width = state.shape
            self._packing_info = {"channels": channels, "height": height, "width": width, "patch_size": p}
            state = self._pack_latents(state, p)
        else:
            return state
        self.ctx.variable_resolver.set(state_key, state)
        if "frames" in self._packing_info:
            prepare(self.ctx, state, self._packing_info, getattr(self, "_image_latents", None) or {},
                    lambda x: self._pack_latents_5d(x, p))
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
        p = int(packing["patch_size"])
        return np.repeat(factors, (packing["height"] // p) * (packing["width"] // p))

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
        self._purge_dead_resolved("after_loop_init", stage_label="loop_init")
        from neurobrix.core.runtime.request_runs import denoiser_experts
        experts = denoiser_experts(self.ctx.pkg.topology, self.ctx.pkg.defaults,
                                   [comp for comp in components if self._is_loop_component(comp)])
        if experts is None:
            return None
        high, low, ratio = experts
        return {"high": high, "low": low, "boundary": ratio * driver.num_train_timesteps}

    @staticmethod
    def _pack_latents(latents, patch_size: int):
        """Pack 4D latents to 3D patch tokens: [B, C, H, W] -> [B, (H/p)*(W/p), C*p^2]."""
        batch_size, channels, height, width = latents.shape
        p = int(patch_size)
        latents = latents.view(batch_size, channels, height // p, p, width // p, p)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, (height // p) * (width // p), channels * p * p)
        return latents

    @staticmethod
    def _unpack_latents(latents, height: int, width: int, channels: int, patch_size: int):
        """Unpack 3D patch tokens back to 4D spatial latents: [B, seq, C*p^2] -> [B, C, H, W]."""
        batch_size = latents.shape[0]
        p = int(patch_size)
        latents = latents.view(batch_size, height // p, width // p, channels, p, p)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        latents = latents.reshape(batch_size, channels, height, width)
        return latents

    def _preprocess_inputs(self) -> None:
        """The request's prompt, written in the container's `prompt_template`, as the token ids each text encoder reads
        with its own tokenizer (`_text_vars`; contract 2.3, one tokenizer per encoder). The forward_pass handlers take
        this method too: a flow with no tokenizer, or a request with no prompt, has nothing to tokenize."""
        resolved = self.ctx.variable_resolver.resolved
        req_style = resolved.get("global.style")
        if req_style and not getattr(self, "_style_applied", False):
            from neurobrix.core.module.vision.image_guidance import apply_prompt_style
            defaults = getattr(self.ctx.pkg, "defaults", None) or {}
            p_new, n_new = apply_prompt_style(
                str(resolved.get("global.prompt") or resolved.get("prompt") or ""),
                resolved.get("global.negative_prompt"),
                str(req_style), defaults.get("styles"),
            )
            self.ctx.variable_resolver.set("global.prompt", p_new)
            self.ctx.variable_resolver.set("global.negative_prompt", n_new)
            self._style_applied = True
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
        """Resolve the loop state variable, slicing a single-seed batch noise draw from the active run stream when `global.num_images > 1` (C27)."""
        from neurobrix.core.runtime.resolution.list_batched_denoiser import resolve_state_variable_alias
        base = resolve_state_variable_alias(self.ctx, state_key)
        vr = self.ctx.variable_resolver
        n = int(vr.resolved.get("global.num_images") or 1)
        if n <= 1 or base is None:
            return base
        row_shape = (1, *tuple(int(d) for d in base.shape[1:]))
        rows = [base] + [self._draw_run_stream_like(row_shape, base) for _ in range(n - 1)]
        idx = int(vr.resolved.get("global.batch_image_index") or 0)
        chosen = rows[idx]
        vr.set(state_key, chosen)
        sched = self.ctx.modules.get("scheduler")
        if sched is not None:
            sched.batch_slice = (n, idx)
        return chosen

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

        defaults = getattr(self.ctx.pkg, "defaults", None) or {}
        cfg_norm = vr.resolved.get("global.cfg_normalization", defaults.get("cfg_normalization"))
        return unpack_list_batched_output(
            pass_outputs, list_spec, do_cfg, guidance_scale, flow_conv["cfg_formula"],
            cfg_normalization=float(cfg_norm or 0.0),
            from_numpy_fn=self._from_numpy_on_device,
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

    def _is_explicit_input(self, key: str, default_key: str) -> bool:
        vr = self.ctx.variable_resolver
        explicit = getattr(vr, "explicit_keys", None)
        if explicit is not None:
            return key in explicit
        defaults = getattr(self.ctx.pkg, "defaults", None) or {}
        vr_defs = getattr(vr, "defaults", None) or {}
        base_val = vr_defs.get(default_key, defaults.get(default_key))
        if base_val is None:
            return False
        return key in vr.resolved and vr.resolved.get(key) != base_val

    def _prepare_run_overrides(self) -> None:
        """Apply C17/C18 scheduler choice, C10 Flex CFG switch, and C11 PixArt masked_start setup before pre_loop."""
        vr = self.ctx.variable_resolver
        defaults = getattr(self.ctx.pkg, "defaults", None) or {}
        from neurobrix.core.flow.video_start import frame_start_spec
        from neurobrix.core.guidance_cascade import APGState
        self._override_do_cfg = None
        self._apg_state = APGState()
        self._frame_start_clean = None
        self._logged_video_guidance_info = False
        exp_steps = self._is_explicit_input("global.num_inference_steps", "num_inference_steps")
        exp_cfg = self._is_explicit_input("global.guidance_scale", "guidance_scale")
        req_sched = vr.resolved.get("global.scheduler")
        req_shift = vr.resolved.get("global.flow_shift")
        mname = (getattr(self.ctx.pkg, "manifest", None) or {}).get("model_name") or "the container"
        fs = frame_start_spec(self.ctx.pkg.cache_path, self.ctx.pkg.topology)
        if fs is not None and vr.resolved.get("global.image") is not None:
            if req_sched is not None and str(req_sched) != fs.scheduler:
                _log.info("frame_start requires scheduler %r (requested %r ignored).", fs.scheduler, req_sched)
            req_sched = fs.scheduler
            vr.set("global.scheduler", fs.scheduler)
        if req_sched is not None or req_shift is not None:
            from neurobrix.core.module.scheduler.sasolver_iddpm import resolve_scheduler_choice
            cfg_ov, where, d_steps, d_cfg, infos = resolve_scheduler_choice(
                self.ctx.pkg, req_sched, req_shift,
                explicit_steps=exp_steps,
                explicit_cfg=exp_cfg,
            )
            for msg in infos:
                _log.info(msg)
            if cfg_ov is not None and where is not None:
                self._replace_scheduler(cfg_ov, where)
            if d_steps is not None:
                vr.set("global.num_inference_steps", d_steps)
            if d_cfg is not None:
                vr.set("global.guidance_scale", d_cfg)
        guidances = defaults.get("guidances")
        if isinstance(guidances, dict) and guidances.get("default") == "embedded" and isinstance(guidances.get("classifier_free"), dict):
            from neurobrix.core.module.vision.image_guidance import resolve_embedded_or_cfg_guidance
            asked_guidance = dict(vr.resolved)
            if not exp_cfg:
                asked_guidance.pop("global.guidance_scale", None)
            if not exp_steps:
                asked_guidance.pop("global.num_inference_steps", None)
            g_spec = resolve_embedded_or_cfg_guidance(defaults, asked_guidance)
            if g_spec["mode"] == "classifier_free":
                if not exp_cfg and g_spec.get("guidance_scale") is not None:
                    vr.set("global.guidance_scale", float(g_spec["guidance_scale"]))
                if not exp_steps and g_spec.get("num_inference_steps") is not None:
                    vr.set("global.num_inference_steps", int(g_spec["num_inference_steps"]))
                self._override_do_cfg = bool(g_spec["do_cfg"])
                if getattr(self, "_cfg_engine", None) is not None and g_spec.get("guidance_scale") is not None:
                    self._cfg_engine.guidance_scale = float(vr.resolved.get("global.guidance_scale", g_spec["guidance_scale"]))
        self._init_masked_start()
        self._request_has_image = vr.resolved.get("global.image") is not None
        if hasattr(vr, "get"):
            from neurobrix.core.runtime.render_checkpoint import asked_of
            self._request_asked = asked_of(vr, self._checkpoint_image_as_numpy)
        else:
            self._request_asked = None

    def _checkpoint_image_as_numpy(self, image):
        import numpy as np
        if isinstance(image, np.ndarray):
            return image
        if hasattr(self, "_to_numpy_f32"):
            return self._to_numpy_f32(image)
        return np.asarray(image)

    def _has_request_image(self) -> bool:
        if "_request_has_image" in self.__dict__:
            return bool(self._request_has_image)
        vr = getattr(self.ctx, "variable_resolver", None)
        res = getattr(vr, "resolved", None)
        if res is None:
            return False
        if hasattr(res, "has_live"):
            return res.has_live("global.image") and res["global.image"] is not None
        return ("global.image" in res) and (res["global.image"] is not None)

    def _release_flow_memory(self) -> None:
        return None

    def _install_resolved_guard(self, stage: str = "init") -> None:
        from neurobrix.core.flow.residency import PurgeGuardedResolved
        vr = self.ctx.variable_resolver
        plain = vr.resolved.to_plain_dict() if isinstance(vr.resolved, PurgeGuardedResolved) else dict(vr.resolved)
        vr.resolved = PurgeGuardedResolved(plain, stage=stage)

    def _uninstall_resolved_guard(self):
        from neurobrix.core.flow.residency import PurgeGuardedResolved
        vr = self.ctx.variable_resolver
        if isinstance(vr.resolved, PurgeGuardedResolved):
            vr.resolved = vr.resolved.to_plain_dict()
        return vr.resolved

    def _set_resolved_stage(self, stage: str) -> None:
        from neurobrix.core.flow.residency import PurgeGuardedResolved
        res = self.ctx.variable_resolver.resolved
        if isinstance(res, PurgeGuardedResolved):
            res.set_stage(stage)

    def _collect_retention_facts(self):
        from neurobrix.core.flow.residency import component_declared_reads
        from neurobrix.core.flow.video_start import frame_start_spec
        from neurobrix.core.module.tokenizer.contract import tokenizer_of_text_encoder
        from neurobrix.core.runtime.resolution import i2v_spec, vace_spec

        topo = self.ctx.pkg.topology or {}
        flow = topo.get("flow") or {}
        pre_loop = list(flow.get("pre_loop") or ())
        loop_comps = list((flow.get("loop") or {}).get("components") or ())
        cache_path = getattr(self.ctx.pkg, "cache_path", None)

        text_encoder_vars = {}
        for comp in pre_loop:
            tok = tokenizer_of_text_encoder(comp)
            if tok is not None:
                suffix = tok[len("tokenizer"):]
                text_encoder_vars[comp] = (
                    f"global.input_ids{suffix}",
                    f"global.attention_mask{suffix}",
                    f"global.negative_input_ids{suffix}",
                    f"global.negative_attention_mask{suffix}",
                    "global.encoder_attention_mask",
                )

        cond_comps = set()
        if cache_path is not None:
            fs = frame_start_spec(cache_path, topo)
            if fs is not None:
                cond_comps.add(fs.condition_component)
            for lc in loop_comps:
                ispec = i2v_spec.conditioning_spec(self.ctx, lc)
                if ispec and ispec.get("condition_component"):
                    cond_comps.add(ispec["condition_component"])
                vspec = vace_spec.conditioning_spec(self.ctx, lc)
                if vspec and vspec.get("condition_component"):
                    cond_comps.add(vspec["condition_component"])
        for comp in pre_loop:
            if comp in text_encoder_vars:
                continue
            reads = component_declared_reads(topo, comp)
            if comp == "vae_encoder" or bool(reads & {"global.image", "global.last_image", "global.video"}):
                cond_comps.add(comp)

        told_vars = ()
        tspec = self._told_by_images()
        if tspec is not None:
            cond_comps.add(tspec["condition_component"])
            told_vars = tuple(i2v_spec.PLACES[p] for p in tspec["cond_frame_indices"])
        return text_encoder_vars, cond_comps, told_vars

    def _purge_dead_resolved(
        self,
        stage: str,
        *,
        stage_label: str,
        after_pre_loop_component: Optional[str] = None,
        remaining_pre_loop: Optional[List[str]] = None,
    ) -> List[str]:
        from neurobrix.core.flow.residency import iterative_live_keys, purge_dead_resolved_tensors
        vr = getattr(self.ctx, "variable_resolver", None)
        if vr is None:
            return []
        text_encoder_vars, cond_comps, told_vars = self._collect_retention_facts()
        live = iterative_live_keys(
            self.ctx.pkg.topology,
            stage=stage,
            executors=getattr(self.ctx, "executors", None),
            contract=getattr(vr, "contract", None),
            after_pre_loop_component=after_pre_loop_component,
            remaining_pre_loop=remaining_pre_loop,
            text_encoder_vars=text_encoder_vars,
            conditioning_components=cond_comps,
            told_image_vars=told_vars,
        )
        if live is None:
            return []
        exact_live, live_prefixes = live
        purged = purge_dead_resolved_tensors(
            vr.resolved,
            exact_live=exact_live,
            live_prefixes=live_prefixes,
            stage_label=stage_label,
        )
        if purged:
            self._release_flow_memory()
        return purged

    def _clear_loop_conditioning_attrs(self) -> None:
        self._i2v_condition = None
        self._image_latents = None
        self._frame_start_clean = None
        self._masked_start_init_latents = None
        self._masked_start_noise = None
        self._masked_start_unguided_state = None

    def _finish_pre_loop_component(self, comp_name: str, remaining_pre: List[str], *, check_release: bool) -> None:
        from neurobrix.core.flow.residency import released_after_run
        if not check_release or released_after_run(self.ctx.pkg.topology, comp_name):
            self._unload_component(comp_name, force=True)
        self._purge_dead_resolved(
            "after_pre_loop",
            stage_label=f"pre_loop:{comp_name}",
            after_pre_loop_component=comp_name,
            remaining_pre_loop=remaining_pre,
        )

    def _prepare_post_loop_residency(self) -> None:
        self._set_resolved_stage("before_post_loop")
        self._clear_loop_conditioning_attrs()
        self._purge_dead_resolved("before_post_loop", stage_label="before_post_loop")

    def _finish_main_loop(self, progress, ckpt, sc) -> None:
        progress.done()
        if ckpt is not None:
            ckpt.clear()
        if sc is not None:
            sc.report()
        self._restore_run_overrides()

    def _restore_run_overrides(self) -> None:
        """Restore per-request overrides so warm requests stay isolated (#10, #20)."""
        if hasattr(self, "_orig_scheduler"):
            self.ctx.modules["scheduler"] = self._orig_scheduler
            del self._orig_scheduler
        sched = self.ctx.modules.get("scheduler")
        if sched is not None and getattr(sched, "batch_slice", None) is not None:
            sched.batch_slice = None
        self._style_applied = False
        self._override_do_cfg = None
        self._apg_state = None
        self._frame_start_clean = None

    def _reset_request_state(self) -> None:
        """End-of-request cleanup (called ONLY in `execute()` finally, AFTER `_execute_post_loop`) so
        fields still needed by post_loop (`_packing_info`, `_image_latents`, `_masked_start_mode`, ...)
        survive `_finish_main_loop` while warm requests stay strictly isolated."""
        self._restore_run_overrides()
        self._request_has_image = False
        self._request_asked = None
        self._i2v_condition = None
        self._image_latents = None
        self._clip_facts = None
        self.__dict__.pop("_image_guidance", None)
        self._packing_info = None
        self._masked_start_mode = None
        self._masked_start_unguided_state = None
        self._masked_start_mask = None
        self._masked_start_init_latents = None
        self._masked_start_noise = None
        self._masked_start_req_hw = None
        self._masked_start_canvas = None

    def _find_masked_start(self):
        """Return `(masked_start_dict, where)` from the first loop component declaring it, else `(None, "")`."""
        from pathlib import Path
        from neurobrix.core.config.container_contract import component_config, read_fact
        if self.ctx.pkg.cache_path is None:
            return None, ""
        loop_comps = ((self.ctx.pkg.topology.get("flow") or {}).get("loop") or {}).get("components") or ()
        for c in loop_comps:
            if not (Path(self.ctx.pkg.cache_path) / "components" / c / "profile.json").is_file():
                continue
            cfg, comp_where = component_config(self.ctx.pkg.cache_path, c)
            if "masked_start" in cfg:
                cand = read_fact(cfg, "masked_start", where=comp_where, kind=dict)
                return cand, f"{comp_where}.masked_start"
        return None, ""

    def _init_masked_start(self) -> None:
        """Arm C11 PixArt-XL inpaint/reference state with real container `resolution_binning` on `(H, 2*W)`."""
        self._masked_start_mode = None
        self._masked_start_unguided_state = None
        self._masked_start_mask = None
        self._masked_start_init_latents = None
        self._masked_start_noise = None
        self._masked_start_req_hw = None
        vr = self.ctx.variable_resolver
        has_img = (vr.resolved.get("global.image") is not None) or bool(
            vr.resolved.get("global.input_image") or vr.resolved.get("global.image_path")
        )
        has_mask = bool(vr.resolved.get("global.mask_image") or vr.resolved.get("global.mask_path"))
        has_ref = bool(vr.resolved.get("global.reference_image"))
        if not (has_img or has_mask or has_ref):
            return
        from neurobrix.core.config.container_contract import read_fact
        ms_cfg, ms_where = self._find_masked_start()
        if ms_cfg is None:
            return
        from PIL import Image
        from neurobrix.core.module.vision.masked_start_modes import (
            prepare_inpaint_mask, prepare_reference_canvas, resolve_masked_start_mode,
        )
        self._masked_start_mode = resolve_masked_start_mode(
            has_input_image=has_img, has_mask_image=has_mask, has_reference_image=has_ref,
        )
        defaults = getattr(self.ctx.pkg, "defaults", None) or {}
        br = getattr(self.ctx, "binned_request", None)
        if vr.resolved.get("global.requested_height") and vr.resolved.get("global.requested_width"):
            h, w = int(vr.resolved["global.requested_height"]), int(vr.resolved["global.requested_width"])
        elif br is not None and getattr(br, "requested", None) is not None:
            h, w = int(br.requested[0]), int(br.requested[1])
        else:
            raw_h = vr.resolved.get("global.height")
            raw_w = vr.resolved.get("global.width")
            h = int(raw_h) if raw_h else int(read_fact(defaults, "height", where="runtime/defaults.json", kind=int))
            w = int(raw_w) if raw_w else int(read_fact(defaults, "width", where="runtime/defaults.json", kind=int))
        self._masked_start_req_hw = (h, w)
        bucket_fn = self._masked_start_bucket_fn()
        mask_cfg = read_fact(ms_cfg, "mask", where=ms_where, kind=dict)
        thr = float(read_fact(mask_cfg, "threshold", where=f"{ms_where}.mask", kind=(int, float)))
        if self._masked_start_mode == "reference" and isinstance(vr.resolved.get("global.reference_image"), str):
            ref_cfg = read_fact(ms_cfg, "reference", where=ms_where, kind=dict)
            c_col = int(read_fact(ref_cfg, "canvas_color", where=f"{ms_where}.reference", kind=int))
            ref_im = Image.open(vr.resolved["global.reference_image"]).convert("RGB")
            canvas, mask_pil, bhw = prepare_reference_canvas(ref_im, requested_hw=(h, w), bucket_fn=bucket_fn, canvas_color=c_col)
            self._masked_start_mask = prepare_inpaint_mask(mask_pil, bucket_hw=bhw, latent_hw=(bhw[0] // 8, bhw[1] // 8), threshold=thr)
            self._masked_start_canvas = canvas
            self._stage_masked_start_encoder_image(canvas, bhw)
            self._rebind_reference_size(vr, bhw)
        elif self._masked_start_mode == "inpaint" and isinstance(vr.resolved.get("global.mask_image") or vr.resolved.get("global.mask_path"), str):
            bhw = bucket_fn(h, w)
            m_im = Image.open(vr.resolved.get("global.mask_image") or vr.resolved.get("global.mask_path"))
            self._masked_start_mask = prepare_inpaint_mask(m_im, bucket_hw=bhw, latent_hw=(bhw[0] // 8, bhw[1] // 8), threshold=thr)
            img_src = vr.resolved.get("global.input_image") or vr.resolved.get("global.image_path")
            if isinstance(img_src, str):
                self._stage_masked_start_encoder_image(Image.open(img_src).convert("RGB"), bhw)

    def _rebind_reference_size(self, vr, bhw) -> None:
        vr.set("global.height", bhw[0])
        vr.set("global.width", bhw[1])
        for attr in ("defaults", "runtime_defaults"):
            d = getattr(vr, attr, None)
            if isinstance(d, dict):
                d.update(height=bhw[0], width=bhw[1], latent_height=bhw[0] // 8, latent_width=bhw[1] // 8)
        state_key = ((self.ctx.pkg.topology.get("flow") or {}).get("loop") or {}).get("state_variable")
        existing = vr.resolved.get(state_key) if state_key else None
        if existing is not None and hasattr(existing, "shape") and len(existing.shape) == 4 and (int(existing.shape[2]) != bhw[0] // 8 or int(existing.shape[3]) != bhw[1] // 8):
            vr.resolved.pop(state_key, None)

    def _stage_masked_start_encoder_image(self, pil_img, bhw) -> None:
        """Resize `pil_img` to `(bhw[0], bhw[1])` with LANCZOS, normalize to [-1, 1], and stage for `vae_encoder`."""
        import numpy as np
        from PIL import Image
        resized = pil_img.resize((int(bhw[1]), int(bhw[0])), resample=Image.Resampling.LANCZOS)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0) * 2.0 - 1.0
        nchw = np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
        self.ctx.variable_resolver.set("global.image", self._numpy_to_branch_tensor(nchw))

    def _condition_masked_start_latents(self, vae_latent, current_state, driver, strength: float, scale, state_key: str):
        """PixArt-XL `masked_start` conditioning (Amendment 59 C: `steps_less_kept`, save `init_latents` and `noise`)."""
        from neurobrix.core.runtime.resolution.latent_statistics import encoded_latents
        num_steps = len(driver.timesteps)
        init_timestep = min(int(num_steps * float(strength)), num_steps)
        if init_timestep < 1:
            raise RuntimeError(f"ZERO FALLBACK: masked_start strength={strength} leaves 0 steps out of {num_steps}.")
        t_start = max(num_steps - init_timestep, 0)
        driver.set_begin_index(t_start)
        if len(vae_latent.shape) >= 2 and int(vae_latent.shape[1]) == 2 * int(scale.channels):
            c = int(scale.channels)
            vae_latent = vae_latent.narrow(1, 0, c) if hasattr(vae_latent, "narrow") else vae_latent[:, :c]
        scaled = encoded_latents(vae_latent, scale)
        self._masked_start_init_latents = scaled
        self._masked_start_noise = current_state
        out = (current_state * driver.init_noise_sigma) if float(strength) >= 1.0 else driver.add_noise(scaled, current_state)
        self.ctx.variable_resolver.set(state_key, out)
        return out, len(driver.timesteps)

    def _masked_start_bucket_fn(self):
        """Return `(h, w) -> (bucket_h, bucket_w)` using the container's `resolution_binning` table when declared."""
        from neurobrix.core.runtime.resolution.resolution_binning import classify, read_contract
        contract = read_contract(self.ctx.pkg.topology)
        if contract is None:
            return lambda bh, bw: (bh, bw)
        return lambda bh, bw: classify(bh, bw, contract)

    def _step_with_masked_keep(self, driver, model_output, current_state, step_idx: int, num_steps: int):
        """Run `driver.step` and, when PixArt `masked_start` is active, apply `keep: after_each_step` AFTER step (C11)."""
        nxt = driver.step(model_output, current_state)
        nxt = self._restore_frame_start(nxt)
        if getattr(self, "_masked_start_mode", None) is None or getattr(self, "_masked_start_mask", None) is None:
            return nxt
        from neurobrix.core.module.vision.masked_start_modes import blend_masked_latents
        if self._masked_start_mode == "reference":
            self._masked_start_unguided_state = nxt
        init_lat = getattr(self, "_masked_start_init_latents", None)
        if init_lat is None:
            return nxt
        noise = getattr(self, "_masked_start_noise", None)
        target = driver.add_noise(init_lat, noise) if (step_idx < num_steps - 1 and noise is not None) else init_lat
        blended = blend_masked_latents(self._to_numpy_f32(nxt), self._to_numpy_f32(target), self._masked_start_mask)
        out = self._from_numpy_on_device(blended, nxt)
        return self._restore_frame_start(out)

    def _crop_reference_if_needed(self, post_loop: List[str]) -> None:
        """Crop right half of double-width PixArt reference image after decoding (C11)."""
        if getattr(self, "_masked_start_mode", None) != "reference" or not post_loop or self._masked_start_req_hw is None:
            return
        import numpy as np
        from PIL import Image
        from neurobrix.core.module.vision.masked_start_modes import crop_reference_right_half
        key = f"{post_loop[-1]}.output_0"
        t = self.ctx.variable_resolver.resolved.get(key)
        if t is None:
            return
        arr = self._to_numpy_f32(t)
        img_u8 = np.round(np.clip((arr[0].transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, 0, 255)).astype(np.uint8)
        cropped = np.asarray(crop_reference_right_half(Image.fromarray(img_u8), requested_hw=self._masked_start_req_hw), dtype=np.float32)
        out_nchw = ((cropped / 255.0) * 2.0 - 1.0).transpose(2, 0, 1)[None].astype(np.float32)
        self.ctx.variable_resolver.resolved[key] = self._from_numpy_on_device(out_nchw, t)

    @staticmethod
    def _stage_switch_var(vr, name: str, val) -> None:
        key = name if "." in name else f"global.{name}"
        vr.set(key, val)
        if key != name:
            vr.set(name, val)

    def _step_sigma_and_sched(self, vr, defaults):
        import numpy as np
        solver = getattr(self.ctx.modules.get("scheduler"), "solver", None)
        scheds_decl = defaults.get("schedulers")
        default_sched = scheds_decl.get("default") if isinstance(scheds_decl, dict) else None
        sched_name = str(vr.resolved.get("global.scheduler") or default_sched or (getattr(solver, "facts", {}) or {}).get("_class_name", ""))
        sigmas = getattr(solver, "sigmas", None)
        step_i = max(0, int(getattr(solver, "_index", 0))) if solver is not None else 0
        sigma_t = float(np.asarray(sigmas[step_i]).item()) if sigmas is not None and step_i < len(sigmas) else 0.5
        return solver, sched_name, step_i, sigma_t

    def _apply_step_spacing(self, driver, num_steps: int) -> None:
        from neurobrix.core.module.scheduler.base import resolve_step_spacing
        defs = getattr(self.ctx.pkg, "defaults", None) or {}
        _, sched_nm, _, _ = self._step_sigma_and_sched(self.ctx.variable_resolver, defs)
        lq = resolve_step_spacing(defs, self.ctx.variable_resolver.resolved, scheduler_name=sched_nm, num_steps=num_steps)
        if lq is not None:
            driver.set_custom_schedule(lq[0], lq[1])

    def _resolve_step_video_guidance(
        self, defaults, vr, sched_name, scaled_state, sigma_t, guidance_scale, do_cfg, cfg, comp_where, skip_decl, batch,
    ):
        from neurobrix.core.config.container_contract import read_fact
        num_layers = ((read_fact(skip_decl, 'num_layers', where=f'{comp_where}.self_attention_skip', kind=int) if 'num_layers' in skip_decl else read_fact(cfg, 'num_layers', where=comp_where, kind=int)) if isinstance(skip_decl, dict) and skip_decl.get('input') else None)
        from neurobrix.core.module.vision.image_guidance import build_skip_self_attention_mask
        from neurobrix.core.guidance_cascade import APGState, resolve_projected_or_skipped_guidance as resolve_video_guidance
        guidances_decl = defaults.get("guidances")
        is_vg = isinstance(guidances_decl, dict) and (
            vr.resolved.get("global.guidance_type") is not None
            or guidances_decl.get("adaptive_projected") is not None
            or vr.resolved.get("global.stg_scale") is not None
            or vr.resolved.get("global.stg_layers") is not None
        )
        if not is_vg:
            return num_layers, do_cfg, None, None, None, None, False
        emit_info = not getattr(self, "_logged_video_guidance_info", False)
        self._logged_video_guidance_info = True
        vg = resolve_video_guidance(
            defaults, vr.resolved, scheduler_name=sched_name,
            is_i2v=bool(getattr(self, "_request_has_image", False)), num_layers=num_layers, emit_info=emit_info,
        )
        if vg["type"] == "adaptive_projected":
            if float(guidance_scale) == 1.0:
                return num_layers, False, None, None, None, None, True
            if getattr(self, "_apg_state", None) is None:
                self._apg_state = APGState()
            return num_layers, True, None, None, (self._apg_state, scaled_state, sigma_t, sched_name, vg), None, True
        if vg["type"] == "skipped_attention":
            a_scale = float(vg["scale"])
            if a_scale == 0.0:
                return num_layers, float(guidance_scale) != 1.0, None, None, None, None, True
            g_is_one = float(guidance_scale) == 1.0
            stg_spec = {"g_is_one": g_is_one, "unguided_text": vg["unguided_text"], "unguided_mask": vg["unguided_mask"]}
            if not (isinstance(skip_decl, dict) and skip_decl.get("input") and num_layers is not None):
                from neurobrix.core.config.container_contract import ContractRefusal
                raise ContractRefusal(f"ZERO FALLBACK: skipped_attention (scale={a_scale}) requires {comp_where}.self_attention_skip.")
            n_rows = (2 if g_is_one else 3) * batch
            skip_rows = range(batch, 2 * batch) if g_is_one else range(2 * batch, 3 * batch)
            pag_skip_spec = (skip_decl["input"], build_skip_self_attention_mask(n_rows, num_layers, skip_rows, vg["layers"]))
            return num_layers, True, a_scale, pag_skip_spec, None, stg_spec, True
        return num_layers, do_cfg, None, None, None, None, True

    def _prepare_step_guidance(self, comp_name: str, scaled_state, do_cfg: bool, guidance_scale: float, image_pull=None):
        """Resolve per-step C9 PAG, C10 Flex switch, C28 Z-Image cfg_truncation, C30 guidance_interval (root of pkg.defaults)."""
        import numpy as np
        from neurobrix.core.config.container_contract import component_config, read_fact
        from neurobrix.core.module.vision.image_guidance import (
            build_skip_self_attention_mask, guidance_interval_active,
            parse_guidance_interval, resolve_embedded_or_cfg_guidance, resolve_pag_config,
        )
        vr = self.ctx.variable_resolver
        defaults = getattr(self.ctx.pkg, "defaults", None) or {}
        cfg, comp_where = component_config(self.ctx.pkg.cache_path, comp_name)
        batch = int(scaled_state.shape[0])
        solver, sched_name, step_i, sigma_t = self._step_sigma_and_sched(vr, defaults)
        sw = read_fact(cfg, "guidance_embedding_switch", where=comp_where, kind=dict) if "guidance_embedding_switch" in cfg else None
        embed_guidance_flag = None
        if isinstance(sw, dict) and sw.get("input"):
            g_spec = resolve_embedded_or_cfg_guidance(defaults, vr.resolved)
            embed_guidance_flag = int(g_spec["use_guidance_embedding"])
            if g_spec["mode"] == "classifier_free":
                do_cfg = bool(g_spec["do_cfg"])
        cfg_above = read_fact(cfg, "cfg_active_above", where=comp_where, kind=(int, float)) if "cfg_active_above" in cfg else None
        if do_cfg and cfg_above is not None and float(guidance_scale) <= float(cfg_above):
            do_cfg = False
        trunc = vr.resolved.get("global.cfg_truncation", defaults.get("cfg_truncation"))
        if do_cfg and trunc is not None and float(trunc) <= 1.0 and solver is not None:
            ts = getattr(solver, "timesteps", None)
            n_train = max(1.0, float(getattr(solver, "num_train_timesteps", 1000)))
            t_raw = float(ts[step_i]) if ts is not None and step_i < len(ts) else (sigma_t * n_train)
            if (n_train - t_raw) / n_train > float(trunc):
                do_cfg = False
        pag_scale, pag_skip_spec = None, None
        skip_decl = read_fact(cfg, "self_attention_skip", where=comp_where, kind=dict) if "self_attention_skip" in cfg else None
        pag = resolve_pag_config(defaults, vr.resolved, scheduler_name=sched_name) if (isinstance(skip_decl, dict) and skip_decl.get("input")) else None
        gi_decl = defaults.get("guidance_interval")
        req_gi = vr.resolved.get("global.guidance_interval")
        if do_cfg and pag is None and isinstance(gi_decl, dict):
            bounds = parse_guidance_interval(req_gi, gi_decl.get("bounds", (0.0, 1.0)))
            if not guidance_interval_active(sigma_t, bounds, scheduler_name=sched_name, supported_schedulers=gi_decl.get("schedulers")):
                do_cfg = False
        num_layers, do_cfg, pag_scale, pag_skip_spec, apg_ctx, stg_spec, is_video_guidances = self._resolve_step_video_guidance(
            defaults, vr, sched_name, scaled_state, sigma_t, guidance_scale, do_cfg, cfg, comp_where, skip_decl, batch,
        )
        if isinstance(skip_decl, dict) and skip_decl.get("input") and pag_skip_spec is None:
            if do_cfg and pag is not None and not is_video_guidances and sigma_t >= pag["from_time"]:
                pag_scale = float(pag["scale"])
                pag_skip_spec = (skip_decl["input"], build_skip_self_attention_mask(3 * batch, num_layers, range(2 * batch, 3 * batch), pag["layers"]))
            else:
                n_rows = (3 if image_pull is not None else 2) * batch if do_cfg else batch
                zeros = np.zeros((n_rows, num_layers), dtype=np.int64)
                if do_cfg:
                    pag_skip_spec = (skip_decl["input"], zeros)
                else:
                    self._stage_switch_var(vr, skip_decl["input"], self._from_numpy_on_device(zeros, scaled_state))
        if embed_guidance_flag is not None and isinstance(sw, dict) and sw.get("input"):
            n_rows = (3 if (pag_scale is not None or image_pull is not None) else 2) * batch if do_cfg else batch
            self._stage_switch_var(vr, sw["input"], self._from_numpy_on_device(np.full((n_rows,), embed_guidance_flag, dtype=np.int64), scaled_state))
        self._step_apg_ctx = apg_ctx
        self._step_stg_spec = stg_spec
        return do_cfg, pag_scale, pag_skip_spec

    def _run_consistency_if_selected(self, post_loop: List[str], state_key: Optional[str]) -> bool:
        """Execute PixArt-XL consistency_decoder 2-step loop when selected (C12, Amendment 59 D)."""
        if not state_key or not post_loop:
            return False
        defaults = getattr(self.ctx.pkg, "defaults", None) or {}
        vr = self.ctx.variable_resolver
        from neurobrix.core.module.vision.masked_start_modes import consistency_decode_loop, resolve_decoder_choice
        if resolve_decoder_choice(defaults, vr.resolved) != "consistency_decoder":
            return False
        from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
        if "consistency_decoder" not in (self.ctx.pkg.topology.get("components") or {}):
            raise ContractRefusal("ZERO FALLBACK (red line 23): --decoder consistency_decoder requested, but topology declares no consistency_decoder component.")
        import numpy as np
        cfg, where = component_config(self.ctx.pkg.cache_path, "consistency_decoder")
        cd_cfg = read_fact(cfg, "consistency_decode", where=where, kind=dict)
        lat = vr.get(state_key)
        lat_np = self._to_numpy_f32(lat)

        def _unet_fn(sample_np: np.ndarray, t_val: int) -> np.ndarray:
            s_t = self._from_numpy_on_device(sample_np.astype(np.float16), lat)
            t_ts = self._from_numpy_on_device(np.full((sample_np.shape[0],), int(t_val), dtype=np.int64), lat)
            vr.set("consistency_decoder.sample", s_t)
            vr.set("global.sample", s_t)
            vr.set("consistency_decoder.timestep", t_ts)
            vr.set("global.timestep", t_ts)
            self._execute_component("consistency_decoder", "consistency_decode", t_ts)
            return self._to_numpy_f32(vr.resolved.get("consistency_decoder.output_0"))

        img_np = consistency_decode_loop(lat_np, cd_cfg, run_unet=_unet_fn, draw_noise_f16=lambda sh: self._draw_run_stream_f16(sh, lat))
        vr.resolved[f"{post_loop[-1]}.output_0"] = self._from_numpy_on_device(img_np.astype(np.float32), lat)
        self._restore_requested_resolution(post_loop)
        for comp_name in post_loop:
            self._unload_component(comp_name)
        return True

    @staticmethod
    def _short_calibration_probe_steps(comp_steps: List[int]) -> List[int]:
        """Probe step indices for short fp16 diffusion calibration within `comp_steps`."""
        return [comp_steps[0], comp_steps[-1]]

    @staticmethod
    def _snapshot_driver_state(driver: Any) -> Dict[str, Any]:
        """Snapshot mutable scheduler/stepper state without copying device tensors."""
        return driver.snapshot_state() if hasattr(driver, "snapshot_state") else {}

    @staticmethod
    def _restore_driver_state(driver: Any, snap: Dict[str, Any]) -> None:
        """Restore mutable scheduler/stepper state captured by `_snapshot_driver_state`."""
        if snap and hasattr(driver, "restore_state_snapshot"):
            driver.restore_state_snapshot(snap)

    def _snapshot_apg_state(self) -> Dict[str, Any]:
        """Snapshot APG/STG per-step mutable state."""
        apg = getattr(self, "_apg_state", None)
        apg_copy = None
        if apg is not None:
            apg_copy = type(apg).__new__(type(apg))
            for k, v in apg.__dict__.items():
                if hasattr(v, "clone"):
                    setattr(apg_copy, k, v.clone())
                elif hasattr(v, "copy"):
                    setattr(apg_copy, k, v.copy())
                else:
                    setattr(apg_copy, k, v)
        return {
            "apg_state": apg_copy,
            "step_apg_ctx": getattr(self, "_step_apg_ctx", None),
            "step_stg_spec": getattr(self, "_step_stg_spec", None),
        }

    def _restore_apg_state(self, snap: Dict[str, Any]) -> None:
        """Restore APG/STG per-step mutable state captured by `_snapshot_apg_state`."""
        self._apg_state = snap["apg_state"]
        self._step_apg_ctx = snap["step_apg_ctx"]
        self._step_stg_spec = snap["step_stg_spec"]

    def _reload_component_contract(self, comp_name: str) -> None:
        """Reload `comp_name` from its source graph under its current precision contract."""
        reloader = getattr(self.ctx, "reload_component_contract", None)
        if callable(reloader):
            reloader(comp_name)
            return
        executor = self.ctx.executors.get(comp_name)
        if executor is not None and hasattr(executor, "reload_from_source_graph"):
            executor.reload_from_source_graph()

    def _component_uses_short_calibration(self, comp_name: str) -> bool:
        """Whether `comp_name` is currently running under a `short=True` calibration contract."""
        executor = self.ctx.executors.get(comp_name)
        if executor is None or not hasattr(executor, "uses_short_calibration"):
            return False
        return bool(executor.uses_short_calibration())

    def _short_calibration_plan(self, comp_name: str, step_idx: int, driver: Any, dual: Optional[dict]) -> Optional[List[int]]:
        """Probe step indices for `comp_name` if short fp16 calibration applies at `step_idx`, else None."""
        from neurobrix.core.dtype import calibration as _cal
        from neurobrix.core.runtime import precision_contract as _pc
        if not (_cal.request_measures() and not _cal.calibrating()):
            return None
        timesteps = driver.timesteps
        if dual is None:
            comp_steps = list(range(step_idx, len(timesteps)))
        else:
            comp_steps = [
                i for i in range(step_idx, len(timesteps))
                if (dual["high"] if timesteps[i] >= dual["boundary"] else dual["low"]) == comp_name
            ]
        if len(comp_steps) <= 2:
            return None
        executor = self.ctx.executors.get(comp_name)
        if executor is None:
            return None
        cache_path = getattr(self.ctx.pkg, "cache_path", None)
        cdtype = executor.compute_dtype_name() if hasattr(executor, "compute_dtype_name") else str(getattr(executor, "dtype", "") or "")
        if not _pc.measured_by_this_run(cache_path, comp_name, getattr(executor, "dag", None), cdtype):
            return None
        return self._short_calibration_probe_steps(comp_steps)

    def _maybe_short_calibrate_loop_component(
        self, comp_name: str, step_idx: int, num_steps: int, driver: Any, dual: Optional[dict],
        state_key: str, current_state: Any, do_cfg: bool, guidance_scale: float,
        i2v_apply_fn: Any, checked: set,
    ) -> None:
        """Measure a loop component on a short set of timesteps at its first activation when running
        in float16 without a usable calibration record and with more than 2 remaining active steps."""
        if comp_name in checked or not self._is_loop_component(comp_name):
            return
        checked.add(comp_name)
        probe_steps = self._short_calibration_plan(comp_name, step_idx, driver, dual)
        if not probe_steps:
            return
        vr = self.ctx.variable_resolver
        saved_resolved = dict(vr.resolved)
        has_loop_ts, saved_loop_ts = self.ctx.loop_id in vr.loop_state, vr.loop_state.get(self.ctx.loop_id)
        saved_driver, saved_apg = self._snapshot_driver_state(driver), self._snapshot_apg_state()
        try:
            for probe_idx in probe_steps:
                probe_ts = driver.timesteps[probe_idx]
                solver = getattr(driver, "solver", None)
                if solver is not None and hasattr(solver, "set_probe_offset"):
                    solver.set_probe_offset(probe_idx)
                probe_state = current_state.clone() if hasattr(current_state, "clone") else current_state
                scaled_state = driver.scale_model_input(probe_state)
                vr.set(state_key, scaled_state)
                (_t, _t_dtype), _list_spec, _flow_conv = self._step_timestep_and_convention(comp_name, probe_ts)
                scaled_state, scaled_timestep = self._build_step_timestep(
                    comp_name, scaled_state, state_key, driver, _t, _t_dtype, probe_ts)
                vr.loop_state[self.ctx.loop_id] = scaled_timestep
                probe_cfg_scale = self._step_cfg_scale(dual, probe_ts, guidance_scale)
                self._run_loop_step_component(
                    comp_name, state_key, scaled_state, scaled_timestep,
                    self._step_uses_cfg(do_cfg, dual, comp_name, probe_cfg_scale),
                    self._step_guidance(_flow_conv, probe_cfg_scale, probe_idx, probe_ts, num_steps),
                    _list_spec, _flow_conv, i2v_apply_fn, self._image_pull(comp_name, probe_idx, num_steps),
                )
        finally:
            vr.resolved.clear(); vr.resolved.update(saved_resolved)
            if has_loop_ts:
                vr.loop_state[self.ctx.loop_id] = saved_loop_ts
            else:
                vr.loop_state.pop(self.ctx.loop_id, None)
            self._restore_driver_state(driver, saved_driver)
            self._restore_apg_state(saved_apg)
        from neurobrix.core.dtype import calibration as _cal
        if _cal.end_component_measurement(getattr(self.ctx.pkg, "cache_path", None), comp_name, self.ctx.mode, short=True) is not None:
            self._reload_component_contract(comp_name)

    def _retry_non_finite_short_step(
        self,
        comp_name: str,
        step_idx: int,
        timestep: Any,
        state_key: str,
        driver: Any,
        prev_state: Any,
        driver_snap: Dict[str, Any],
        apg_snap: Dict[str, Any],
        model_output: Any,
        next_state: Any,
        is_finite_fn: Any,
        run_step_fn: Any,
        gate_fn: Any,
    ):
        """Safety net for a step run under a `short=True` calibration contract: if `model_output` or
        `next_state` is non-finite, replay the step ONCE on the conservative path under census from
        `prev_state` and restored `driver` state. If finite, merge into the stored record, log an INFO
        line, and reload calibrated; if still non-finite, raise via `gate_fn` unchanged."""
        if is_finite_fn(model_output) and (next_state is None or is_finite_fn(next_state)):
            return model_output, next_state

        from neurobrix.core.dtype import calibration as _cal
        cache_path = getattr(self.ctx.pkg, "cache_path", None)
        executor = self.ctx.executors.get(comp_name)
        raw_dag = executor.source_graph() if (executor is not None and hasattr(executor, "source_graph")) else (getattr(executor, "dag", None) or {})

        self.ctx.variable_resolver.set(state_key, prev_state)
        self._restore_driver_state(driver, driver_snap)
        self._restore_apg_state(apg_snap)

        _cal.enroll(cache_path, comp_name, raw_dag)
        self._reload_component_contract(comp_name)

        retry_output, retry_state = run_step_fn(prev_state)
        if not (is_finite_fn(retry_output) and is_finite_fn(retry_state)):
            _cal.discard_component_measurement(cache_path, comp_name)
            gate_fn(retry_state, step_idx, timestep, comp_name)
            gate_fn(retry_output, step_idx, timestep, comp_name)

        merged = _cal.merge_component_measurement(cache_path, comp_name, self.ctx.mode)
        ts_val = timestep.item() if hasattr(timestep, "item") else timestep
        passes_txt = merged.passes if merged is not None else "?"
        _log.info(
            f"[DtypeEngine] {comp_name}: non-finite step {step_idx + 1} (t={float(ts_val):g}) under short "
            f"calibration recovered on conservative retry; calibration record updated (passes={passes_txt}) "
            f"-> reloading calibrated contract (output may differ from a subsequent warm request)"
        )
        self._reload_component_contract(comp_name)
        return retry_output, retry_state

    def _run_one_loop_component(
        self, comp_name: str, state_key: str, state_in: Any, driver: Any, dual: Optional[dict],
        do_cfg: bool, step_cfg_scale: float, step_idx: int, timestep: Any, num_steps: int,
        i2v_apply_fn: Any,
    ):
        """Scale state, build step timestep, and run one loop component (shared across both branches)."""
        self._set_resolved_stage(f"loop:{comp_name}")
        sc_state = driver.scale_model_input(state_in)
        self.ctx.variable_resolver.set(state_key, sc_state)
        (_t, _t_dtype), _ls, _fc = self._step_timestep_and_convention(comp_name, timestep)
        sc_state, sc_ts = self._build_step_timestep(comp_name, sc_state, state_key, driver, _t, _t_dtype, timestep)
        self.ctx.variable_resolver.loop_state[self.ctx.loop_id] = sc_ts
        out = self._run_loop_step_component(
            comp_name, state_key, sc_state, sc_ts, self._step_uses_cfg(do_cfg, dual, comp_name, step_cfg_scale),
            self._step_guidance(_fc, step_cfg_scale, step_idx, timestep, num_steps),
            _ls, _fc, i2v_apply_fn, self._image_pull(comp_name, step_idx, num_steps))
        return out, sc_ts, _fc

    def _prepare_and_run_loop_component(
        self, comp_name: str, state_key: str, current_state: Any, driver: Any, dual: Optional[dict],
        do_cfg: bool, guidance_scale: float, step_cfg_scale: float, step_idx: int, timestep: Any,
        num_steps: int, i2v_apply_fn: Any, checked: set,
    ):
        """Trigger short fp16 calibration on first activation, snapshot if short-armed, and run the component."""
        self._maybe_short_calibrate_loop_component(
            comp_name, step_idx, num_steps, driver, dual, state_key, current_state,
            do_cfg, guidance_scale, i2v_apply_fn, checked)
        armed = self._is_loop_component(comp_name) and self._component_uses_short_calibration(comp_name)
        snaps = (current_state, self._snapshot_driver_state(driver), self._snapshot_apg_state()) if armed else None
        out, sc_ts, fc = self._run_one_loop_component(
            comp_name, state_key, current_state, driver, dual, do_cfg, step_cfg_scale, step_idx, timestep, num_steps, i2v_apply_fn)
        return snaps, out, sc_ts, fc

    def _run_loop_step_component(
        self, comp_name: str, state_key: str, scaled_state, scaled_timestep,
        do_cfg: bool, guidance_scale: float, list_spec, flow_conv,
        i2v_apply_fn, image_pull=None,
    ):
        """Run one loop component (list-batched, CFG, or standard non-CFG); `image_pull` is `_image_pull`'s."""
        _prep = getattr(self, "_prepare_step_guidance", None)
        step_do_cfg, pag_scale, pag_skip_spec = _prep(comp_name, scaled_state, do_cfg, guidance_scale, image_pull=image_pull) if callable(_prep) else (do_cfg, None, None)
        if list_spec is not None:
            return self._execute_list_batched_step(
                comp_name, scaled_state, scaled_timestep, step_do_cfg, guidance_scale, list_spec, flow_conv,
            )
        if step_do_cfg and self._is_loop_component(comp_name) and self._cfg_engine:
            unguided = getattr(self, "_masked_start_unguided_state", None)
            apg_ctx = getattr(self, "_step_apg_ctx", None)
            stg_spec = getattr(self, "_step_stg_spec", None)
            if pag_scale is None and pag_skip_spec is None and unguided is None and apg_ctx is None and stg_spec is None:
                return self._cfg_engine.execute_component_with_cfg(
                    comp_name, scaled_state, scaled_timestep, guidance_scale, image_pull,
                )
            return self._cfg_engine.execute_component_with_cfg(
                comp_name, scaled_state, scaled_timestep, guidance_scale, image_pull,
                pag_scale=pag_scale, pag_skip_spec=pag_skip_spec, unguided_state=unguided,
                apg_ctx=apg_ctx, stg_spec=stg_spec,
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
        if state.dim() == 3:
            axis = 2                                           # packed latents carry their channels last
        elif state.dim() == 5:
            from neurobrix.core.runtime.resolution.axis_alignment import latent_axis_roles_from_variables
            _vars = getattr(self.ctx.pkg, "variables", None) or getattr(getattr(self.ctx, "variable_resolver", None), "contract", None)
            _roles = latent_axis_roles_from_variables(_vars or {})
            axis = _roles.index("channels") if _roles is not None else 1
        else:
            axis = 1
        declared, channels, given = cache[comp_name], int(state.shape[axis]), int(model_output.shape[axis])
        if given != declared or declared not in (channels, 2 * channels):
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): '{comp_name}' declares out_channels = {declared} and returns {given} "
                f"channel(s) for latents of {channels}; the scheduler steps on as many channels as the latents have, "
                f"or on the first half of twice as many.")
        sched = self.ctx.modules.get("scheduler")
        if declared == 2 * channels and sched is not None and getattr(getattr(sched, "solver", None), "keeps_variance", False):
            return model_output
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
