"""
Iterative Process Flow Handler

ZERO SEMANTIC: Executes diffusion loop from topology.json.
ZERO HARDCODE: All flow configuration from NBX container.

Handles diffusion models with denoising loop:
1. Pre-loop components (text encoders)
2. Main loop (transformer with scheduler)
3. Post-loop components (VAE decoder)
"""

import os
import torch
from typing import Any, Dict, List, Optional, Callable

from neurobrix.core.runtime.debug import DEBUG
from neurobrix.core.memory.manager import release_flow_memory
from neurobrix.pytorch.core.runtime.resolution import i2v_conditioning
from neurobrix.pytorch.core.runtime.resolution import vace_control_conditioning
from neurobrix.pytorch.core.runtime.resolution import packed_video_conditioning
from neurobrix.core.runtime.resolution.packed_latent_spec import latent_packing_spec
from neurobrix.pytorch.core.runtime.resolution.guidance_conditioning import size_text_position_ids
from neurobrix.core.flow.base import FlowHandler, FlowContext, register_flow
from neurobrix.core.runtime.progress import StepProgress
from neurobrix.core.runtime.resolution.negative_pooled_condition import pooled_text_outputs
from neurobrix.core.components.handlers.text_encoder_handler import TextEncoderComponentHandler
from neurobrix.core.flow.iterative_steps import IterativeSteps, _dump_final_latent, required_num_steps   # the steps both branches share
import logging
_log = logging.getLogger(__name__)


def _gate_component_outputs_finite(resolved: Any, comp_name: str) -> None:
    """ZERO FALLBACK: a post-loop component (VAE / decoder) whose output
    holds NaN/Inf cannot produce a valid image - refuse before saving.
    Scans the component's `<name>.output_*` entries in the resolver."""
    for key, val in list(resolved.items()):
        if not str(key).startswith(f"{comp_name}.output"):
            continue
        if not isinstance(val, torch.Tensor) or not val.is_floating_point():
            continue
        if bool(torch.isfinite(val).all()):
            continue
        n_nan = int(torch.isnan(val).sum())
        n_inf = int(torch.isinf(val).sum())
        raise RuntimeError(
            f"ZERO FALLBACK: non-finite output of post-loop component "
            f"'{comp_name}' ({key}): {n_nan} NaN / {n_inf} Inf elements in "
            f"shape={list(val.shape)} dtype={val.dtype}. Refusing to write a "
            f"corrupt image. Set NBX_TRACE_NAN=1 to localise the first "
            f"offending op."
        )


_LOOP_STATE_DIAG = os.environ.get("NBX_LOOP_STATE_DIAG") == "1"


def _gate_loop_state_finite(state: Any, step_idx: int, timestep: Any,
                            comp_name: str) -> None:
    """Always-on NaN/Inf gate on the diffusion loop state.

    One `isfinite` scan per step boundary on the state tensor (catches
    NaN, +inf AND -inf) - never per-op, so it adds no measurable wall.
    A non-finite latent can only decode to garbage; crash with op/step
    context instead of continuing to a silently corrupt output. Replaces
    the former DEBUG-gated print-and-continue (engine audit #2
    2026-07-05, P-ZERO-FALLBACK-SWEEP).
    """
    if _LOOP_STATE_DIAG and isinstance(state, torch.Tensor):
        # NBX_LOOP_STATE_DIAG=1 (default off): the state's statistics after every
        # scheduler step, the differential against the vendor's own callback
        # (Wan T2V rendered a field the vendor does not, 2026-09-21).
        _f = state.detach().float()
        _ts = timestep.item() if hasattr(timestep, "item") else timestep
        _log.debug(f"[LoopState] step {step_idx} t={float(_ts):.1f} mean {_f.mean().item():.4f} "
                   f"std {_f.std().item():.4f} absmax {_f.abs().max().item():.3f} "
                   f"ch-mean[:4] {[round(v, 3) for v in _f.mean(dim=[d for d in range(_f.dim()) if d != 1]).tolist()[:4]]} "
                   f"ch-std[:4] {[round(v, 3) for v in _f.std(dim=[d for d in range(_f.dim()) if d != 1]).tolist()[:4]]}")

    if not isinstance(state, torch.Tensor) or not state.is_floating_point():
        return
    if bool(torch.isfinite(state).all()):
        return
    n_nan = int(torch.isnan(state).sum())
    n_inf = int(torch.isinf(state).sum())
    ts = timestep.item() if hasattr(timestep, "item") else timestep
    raise RuntimeError(
        f"ZERO FALLBACK: non-finite diffusion loop state after scheduler "
        f"step {step_idx + 1} (component '{comp_name}', timestep "
        f"{float(ts):g}): {n_nan} NaN / {n_inf} Inf elements in state "
        f"shape={list(state.shape)} dtype={state.dtype}. Refusing to "
        f"continue to a corrupt output. Set NBX_TRACE_NAN=1 to localise "
        f"the first offending op."
    )


@register_flow("iterative_process")
class IterativeProcessHandler(IterativeSteps, FlowHandler):
    """
    Flow handler for iterative diffusion process.

    Executes the standard diffusion pipeline:
    - pre_loop: Text encoding (with optional CFG negative encoding)
    - loop: Denoising iterations (with optional CFG batching)
    - post_loop: VAE decoding

    ZERO SEMANTIC: No knowledge of "image", "latent", "vae".
    ZERO HARDCODE: All configuration from topology.
    """

    # Instance attribute for packing info (Flux-style models)
    _packing_info: Optional[Dict[str, int]]

    def __init__(
        self,
        ctx: FlowContext,
        execute_component_fn: Callable[[str, str, Optional[torch.Tensor]], Any],
        extract_primary_output_fn: Callable[[str, Any], Any],
        cfg_engine: Optional[Any] = None,
        output_extractor: Optional[Any] = None,
        *,
        unload_weights_fn: Callable[[str], None]
    ):
        """
        Initialize iterative process handler.

        Args:
            ctx: FlowContext with all shared state
            execute_component_fn: Function to execute a component
            extract_primary_output_fn: Function to extract primary output
            cfg_engine: Optional CFGEngine for classifier-free guidance
            output_extractor: Optional OutputExtractor for encoder lookups
            unload_weights_fn: the engine executor's unload of one component (strategy uninstall first)
        """
        super().__init__(ctx)
        self._execute_component = execute_component_fn
        self._extract_primary_output = extract_primary_output_fn
        self._cfg_engine = cfg_engine
        self._output_extractor = output_extractor
        self._packing_info = None
        self._unload_component_weights = unload_weights_fn

    def execute(self) -> Dict[str, Any]:
        """
        Execute iterative_process flow from topology.json.

        1. Preprocess inputs (tokenization if needed)
        2. pre_loop components (once) - with CFG: run for both positive and negative prompts
        3. main loop (N iterations) - with CFG: batch 2, apply guidance formula
        4. post_loop components (once)

        Returns:
            Dict of resolved variables/outputs
        """
        try:
            # 0. Preprocess inputs (prompt style + tokenization)
            self._preprocess_inputs()
            self._install_resolved_guard("prepare")

            flow = self.ctx.pkg.topology.get("flow", {})
            self._prepare_run_overrides()

            # CFG settings from engine (refreshed after per-request overrides)
            do_cfg = self._cfg_engine.is_enabled if self._cfg_engine else False
            guidance_scale = self._cfg_engine.guidance_scale if self._cfg_engine else 1.0
            if getattr(self, "_override_do_cfg", None) is not None:
                do_cfg = bool(self._override_do_cfg)
            ov_gs = self.ctx.variable_resolver.resolved.get("global.guidance_scale")
            if ov_gs is not None:
                guidance_scale = float(ov_gs)

            # 1. Pre-loop execution
            pre_loop = flow.get("pre_loop", [])
            self._execute_pre_loop(pre_loop, do_cfg)
            # The text position ids pair with the text states token for token: sized on the states the pre-loop made.
            size_text_position_ids(self.ctx)

            # 2. Main loop
            loop_def = flow.get("loop", {})
            driver_name = loop_def.get("driver")
            loop_components = loop_def.get("components", [])

            if driver_name and loop_components:
                self._execute_main_loop(driver_name, loop_components, do_cfg, guidance_scale)

            # 3. Post-loop execution
            post_loop = flow.get("post_loop", [])
            self._execute_post_loop(post_loop, loop_components)

            # 4. Return resolved outputs
            self._set_resolved_stage("resolve_all")
            self.ctx.variable_resolver.resolve_all()
            return self._uninstall_resolved_guard()
        finally:
            self._uninstall_resolved_guard()
            self._restore_run_overrides()

    def _execute_pre_loop(self, pre_loop: List[str], do_cfg: bool) -> None:
        """
        Execute pre-loop components.

        For each component:
        1. Execute the component
        2. Finalize embeddings (Sana CHI slicing, etc.) via handler
        3. If CFG and produces encoder states, run negative encoding
        4. Unload weights to free memory

        Args:
            pre_loop: List of pre-loop component names
            do_cfg: Whether CFG is enabled
        """
        for pre_idx, comp_name in enumerate(pre_loop):
            self._set_resolved_stage(f"pre_loop:{comp_name}")
            if not self._encode_told_images(comp_name) and not self._skips_absent_optional_media(comp_name):
                self._execute_component(comp_name, "pre_loop", None)

            # The embedding is finalized before the CFG reads it; a component that reads no prompt has nothing to finalize.
            prompt_facts, mask_var, pos_mask = self._positive_text_facts(comp_name)
            hidden_key = next((f"{comp_name}.{name}" for name in ("last_hidden_state", "output_0")
                               if f"{comp_name}.{name}" in self.ctx.variable_resolver.resolved), None)
            if prompt_facts is not None and hidden_key is not None:
                finalized = TextEncoderComponentHandler.finalize_embeddings(
                    hidden_state=self.ctx.variable_resolver.resolved[hidden_key],
                    attention_mask=pos_mask,
                    prompt=prompt_facts, has_chi_prefix=True
                )
                self.ctx.variable_resolver.set(hidden_key, finalized["hidden_state"])
                if finalized.get("attention_mask") is not None:
                    self.ctx.variable_resolver.set(mask_var, finalized["attention_mask"])

            # CFG: If produces encoder hidden states, run negative encoding
            if do_cfg and self._output_extractor:
                # Every text condition has its negative: the hidden states AND a pooled vector
                # (`resolution.negative_pooled_condition`).
                _pooled = pooled_text_outputs(self.ctx.pkg.topology, comp_name)
                _hidden = self._output_extractor.produces_encoder_hidden_states(comp_name)
                if _hidden or _pooled:
                    self._execute_negative_encoding(comp_name, _pooled, hidden=_hidden)
                    if _LOOP_STATE_DIAG:
                        # The conditioning the loop will guide between: rows of the
                        # positive and negative encodings that are non-zero (a trimmed,
                        # zero-padded T5 sequence has exactly the prompt's rows non-zero).
                        _pos = self.ctx.variable_resolver.get(f"{comp_name}.output_0")
                        _neg = self.ctx.variable_resolver.get(f"{comp_name}.negative_hidden_state")
                        for _lbl, _t in (("pos", _pos), ("neg", _neg)):
                            if isinstance(_t, torch.Tensor):
                                _f = _t.detach().float()
                                _rows = int((_f.abs().sum(dim=-1) > 0).sum().item())
                                _log.debug(f"[CondDiag] {comp_name} {_lbl} shape {tuple(_f.shape)} nonzero rows {_rows} "
                                           f"mean {_f.mean().item():.4f} std {_f.std().item():.4f} absmax {_f.abs().max().item():.3f}")

            if DEBUG:
                for suffix in ("output_0", "last_hidden_state"):
                    key = f"{comp_name}.{suffix}"
                    if key in self.ctx.variable_resolver.resolved:
                        t = self.ctx.variable_resolver.resolved[key]
                        if isinstance(t, torch.Tensor):
                            _log.debug(f"[AUDIT] {key}: shape={list(t.shape)} dtype={t.dtype} "
                                       f"min={t.min().item():.4f} max={t.max().item():.4f} std={t.float().std().item():.4f}")

            # Unload weights immediately. Pre_loop components run once
            # per request, so force-unload even in eager mode to free
            # VRAM for the main loop. Matches the triton path. The schedule is
            # `core/flow/residency`'s - the one Prism prices each component's room by.
            from neurobrix.core.flow.residency import released_after_run
            if released_after_run(self.ctx.pkg.topology, comp_name):
                self._unload_component(comp_name, force=True)
            self._purge_dead_resolved(
                "after_pre_loop",
                stage_label=f"pre_loop:{comp_name}",
                after_pre_loop_component=comp_name,
                remaining_pre_loop=pre_loop[pre_idx + 1:],
            )


    def _execute_negative_encoding(self, text_encoder_name: str, pooled_outputs=(), hidden: bool = True) -> None:
        """
        Execute text encoder for negative/unconditional embedding (CFG).

        Flow control for negative encoding belongs in the handler.
        
        For PixArt-Sigma/Sana, the negative prompt is typically "" (empty string).
        This creates the unconditional embedding that will be concatenated
        with the positive embedding for batch 2 execution.

        Stores result in: text_encoder.negative_hidden_state, and text_encoder.negative_<output>
        for each pooled output in `pooled_outputs` (its positive restored after).
        `hidden` False: the encoder conditions the loop only through pooled outputs.

        Args:
            text_encoder_name: Name of text encoder component
        """

        # Get negative prompt (default: empty string)
        try:
            negative_prompt = self.ctx.variable_resolver.get("global.negative_prompt")
            if negative_prompt is None:
                negative_prompt = ""
        except KeyError:
            negative_prompt = ""

        tokenizer_name, input_ids_var, attention_mask_var = self._text_vars(text_encoder_name)

        tokenizer = self.ctx.modules.get(tokenizer_name)
        if tokenizer is None:
            raise RuntimeError(
                f"ZERO FALLBACK: CFG requires '{tokenizer_name}' module for negative prompt encoding of {text_encoder_name}."
            )

        # Tokenize negative prompt via TextProcessor
        from neurobrix.pytorch.core.module.text.processor import TextProcessor
        tp = TextProcessor(
            tokenizer=tokenizer,
            defaults=self.ctx.pkg.defaults,
            topology=self.ctx.pkg.topology,
            variable_resolver=self.ctx.variable_resolver,
            tokenizer_name=tokenizer_name,
        )
        device = self.ctx.primary_device
        neg_input_ids, neg_attention_mask = tp.tokenize_negative(device, negative_prompt=negative_prompt)
        prompt_facts = self._prompt_facts_of(text_encoder_name)

        # Save the positive embeddings (per-encoder variables)
        pos_hidden_state = self.ctx.variable_resolver.get(self._resolve_encoder_hidden_key(text_encoder_name)) if hidden else None
        pos_pooled = {o: self.ctx.variable_resolver.get(f"{text_encoder_name}.{o}") for o in pooled_outputs}

        # The negative in the encoder's inputs, the prompt's held to put back; a model that passes no text mask
        # (`use_attention_mask` false) has none to swap
        held_inputs = self._swap_vars({input_ids_var: neg_input_ids, **(
            {attention_mask_var: neg_attention_mask} if neg_attention_mask is not None else {})})

        # Execute text encoder for negative
        self._execute_component(text_encoder_name, "cfg_negative", None)

        for o in pooled_outputs:
            self.ctx.variable_resolver.set(f"{text_encoder_name}.negative_{o}",
                                           self.ctx.variable_resolver.get(f"{text_encoder_name}.{o}"))
            self.ctx.variable_resolver.set(f"{text_encoder_name}.{o}", pos_pooled[o])
        if not hidden:
            self._swap_vars(held_inputs)
            return

        # Get negative embedding
        neg_hidden_state = self.ctx.variable_resolver.get(self._resolve_encoder_hidden_key(text_encoder_name))

        finalized = TextEncoderComponentHandler.finalize_embeddings(
            hidden_state=neg_hidden_state,
            attention_mask=neg_attention_mask,  # trim_then_zero_pad trims by it
            prompt=prompt_facts, has_chi_prefix=False,
        )
        neg_hidden_state = finalized["hidden_state"]
        # The mask goes with the embedding it masks: a finalization that changes the
        # sequence's length returns the mask cut or padded the same way
        # (`resolution.negative_text_mask`).
        from neurobrix.core.runtime.resolution.negative_text_mask import finalized_mask
        neg_attention_mask = finalized_mask(neg_attention_mask, finalized)

        # Store negative embedding AND its attention mask (for CFG executor)
        self.ctx.variable_resolver.set(f"{text_encoder_name}.negative_hidden_state", neg_hidden_state)
        self.ctx.variable_resolver.set(f"{text_encoder_name}.negative_attention_mask", neg_attention_mask)

        # Restore original inputs
        self._swap_vars(held_inputs)
        self.ctx.variable_resolver.set(self._resolve_encoder_hidden_key(text_encoder_name), pos_hidden_state)


    def _maybe_condition_vae_latents(self, current_state, state_key, driver, num_steps):
        self._apply_step_spacing(driver, num_steps)
        req_mode = self.ctx.variable_resolver.get("global.mode", default=None)
        from neurobrix.core.flow.latent_conditioning import latent_start, starts_from_noised_latents
        from neurobrix.core.runtime.resolution.latent_statistics import latent_scale
        from neurobrix.pytorch.core.flow.latent_conditioning import condition_latents_from_vae_encoder
        model_name = (getattr(self.ctx.pkg, "manifest", None) or {}).get("model_name")
        from neurobrix.core.flow.video_start import frame_start_spec
        fs = frame_start_spec(self.ctx.pkg.cache_path, self.ctx.pkg.topology)
        if fs is not None and bool(getattr(self, "_request_has_image", False)):
            vae_lat = self.ctx.variable_resolver.resolved.get(f"{fs.condition_component}.output_0")
            if not isinstance(vae_lat, torch.Tensor):
                raise RuntimeError(f"ZERO FALLBACK: frame_start requires resolved {fs.condition_component}.output_0 when global.image is provided.")
            scale = latent_scale(self.ctx.pkg.cache_path, fs.condition_component)
            from neurobrix.pytorch.core.flow.latent_conditioning import align_latent_layout, apply_vae_norm
            expected_shape = (
                (current_state.shape[0], current_state.shape[1], current_state.shape[3], current_state.shape[4])
                if vae_lat.dim() == 4 and len(fs.latent_frames) == 1
                else (current_state.shape[0], current_state.shape[1], len(fs.latent_frames), current_state.shape[3], current_state.shape[4])
            )
            aligned = align_latent_layout(vae_lat, expected_shape, scale.channels)
            clean = apply_vae_norm(aligned.to(device=current_state.device, dtype=current_state.dtype), scale)
            current_state = (current_state * driver.init_noise_sigma).clone()
            for idx_i, f_pos in enumerate(fs.latent_frames):
                src_f = clean[:, :, idx_i:idx_i + 1, :, :] if clean.dim() == 5 else clean.unsqueeze(2)
                current_state[:, :, f_pos:f_pos + 1, :, :] = src_f
            clean_slices = {f_pos: current_state[:, :, f_pos:f_pos + 1, :, :].clone() for f_pos in fs.latent_frames}
            self._frame_start_clean = (fs, clean_slices)
            self.ctx.variable_resolver.set(state_key, current_state)
            return current_state, num_steps
        if getattr(self, "_masked_start_mode", None) not in ("inpaint", "reference") and not starts_from_noised_latents(
                self.ctx.pkg.cache_path, self.ctx.pkg.topology, model_name, req_mode):
            current_state = current_state * driver.init_noise_sigma
            self.ctx.variable_resolver.set(state_key, current_state)
            return current_state, num_steps
        vae_enc, vae_latent, first_step, strength = latent_start(self.ctx.pkg, self.ctx.variable_resolver, req_mode,
                                                       len(driver.timesteps))
        if current_state.dim() == 3 and vae_latent.dim() == 4:
            vae_latent = self._pack_latents(vae_latent, int(self._packing_info["patch_size"]))
        elif current_state.dim() == 3 and vae_latent.dim() == 5:
            vae_latent = self._pack_latents_5d(vae_latent, int(self._packing_info["patch_size"]))
        scale = latent_scale(self.ctx.pkg.cache_path, vae_enc)
        if getattr(self, "_masked_start_mode", None) in ("inpaint", "reference"):
            return self._condition_masked_start_latents(vae_latent, current_state, driver, strength, scale, state_key)
        from neurobrix.core.runtime.resolution.axis_alignment import latent_axis_roles_from_variables
        dst_roles = latent_axis_roles_from_variables(getattr(self.ctx.pkg, "variables", None) or {})
        src_roles = self._encoder_output_roles(vae_enc)
        current_state = condition_latents_from_vae_encoder(
            vae_latent, current_state, driver, first_step, scale, src_roles=src_roles, dst_roles=dst_roles,
        )
        self.ctx.variable_resolver.set(state_key, current_state)
        return current_state, len(driver.timesteps)

    def _bind_vace_control(self, loop_comp0: Optional[str]) -> None:
        spec = vace_control_conditioning.conditioning_spec(self.ctx, loop_comp0) if loop_comp0 else None
        if spec is None:
            return
        def _encode_ref(comp_name: str, ref_arr):
            vr = self.ctx.variable_resolver
            res = vr.resolved
            has_live = res.has_live if hasattr(res, "has_live") else (lambda k: k in res)
            was_purged_img = res.is_purged("global.image") if hasattr(res, "is_purged") else False
            purged_img_stage = res.purged_stage_of("global.image") if hasattr(res, "purged_stage_of") else None
            prev_img = res["global.image"] if has_live("global.image") else None
            prev_out = res[f"{comp_name}.output_0"] if has_live(f"{comp_name}.output_0") else None
            try:
                vr.set("global.image", torch.from_numpy(ref_arr).to(device=self.ctx.primary_device))
                self._execute_component(comp_name)
                return res[f"{comp_name}.output_0"] if has_live(f"{comp_name}.output_0") else None
            finally:
                if prev_img is not None:
                    vr.set("global.image", prev_img)
                else:
                    if hasattr(res, "pop_temporary"):
                        res.pop_temporary("global.image", None)
                    else:
                        res.pop("global.image", None)
                    if was_purged_img and hasattr(res, "purge"):
                        res.purge("global.image", purged_img_stage)
                if prev_out is not None:
                    vr.set(f"{comp_name}.output_0", prev_out)
        ctrl = vace_control_conditioning.build_control(self.ctx, spec, encode_ref_fn=_encode_ref)
        if ctrl is None:
            return
        from neurobrix.core.runtime.resolution.vace_spec import resolve_control_scale
        cscale = resolve_control_scale(self.ctx.variable_resolver.resolved, self.ctx.pkg.defaults,
                                       self.ctx.pkg.manifest.get("model_name") or "the container")
        scale = vace_control_conditioning.build_scale(spec, ctrl.device, ctrl.dtype, cscale)
        for var, val in ((vace_control_conditioning.CONTROL_VAR, ctrl), (vace_control_conditioning.SCALE_VAR, scale)):
            self.ctx.variable_resolver.set(var, val)
            self.ctx.variable_resolver.resolved[var] = val

    def _step_cfg_scale(self, dual: Optional[dict], timestep: Any, guidance_scale: float) -> float:
        g2 = getattr(self._cfg_engine, "guidance_scale_2", None) if self._cfg_engine else None
        return g2 if (dual is not None and g2 is not None and timestep < dual["boundary"]) else guidance_scale

    def _step_uses_cfg(self, do_cfg: bool, dual: Optional[dict], comp_name: str, scale: float) -> bool:
        if not do_cfg or not self._cfg_engine:
            return False
        if dual is None:
            return True
        from neurobrix.core.cfg_steps import component_guides
        return component_guides(self.ctx.pkg.cache_path, comp_name, scale)



    def _advance_loop_state_pt(self, comp_name, state_key, current_state, model_output, driver, dual,
                               do_cfg, step_cfg_scale, step_idx, timestep, num_steps, short_snaps):
        def _pt_is_finite(t):
            return (not isinstance(t, torch.Tensor)) or (not t.is_floating_point()) or bool(torch.isfinite(t).all())
        if short_snaps is None:
            return model_output, self._step_with_masked_keep(driver, model_output, current_state, step_idx, num_steps)
        prev_state, driver_snap, apg_snap = short_snaps
        next_state = None if not _pt_is_finite(model_output) else self._step_with_masked_keep(driver, model_output, current_state, step_idx, num_steps)
        def _retry(state_in):
            r_out, _, r_fc = self._run_one_loop_component(
                comp_name, state_key, state_in, driver, dual, do_cfg, step_cfg_scale, step_idx, timestep, num_steps, i2v_conditioning.apply)
            self.ctx.variable_resolver.set(state_key, state_in)
            r_mo = self._signed_prediction(self._kept_prediction(comp_name, self._extract_primary_output(comp_name, r_out), state_in), r_fc)
            if self.ctx.strategy is not None:
                r_mo = self.ctx.strategy.transfer_model_output(r_mo, state_in)
            return r_mo, self._step_with_masked_keep(driver, r_mo, state_in, step_idx, num_steps)
        return self._retry_non_finite_short_step(
            comp_name, step_idx, timestep, state_key, driver, prev_state, driver_snap, apg_snap,
            model_output, next_state, _pt_is_finite, _retry, _gate_loop_state_finite)

    def _execute_main_loop(
        self,
        driver_name: str,
        components: List[str],
        do_cfg: bool,
        guidance_scale: float
    ) -> None:
        """
        Execute the main iteration loop.

        Args:
            driver_name: Name of driver module (scheduler)
            components: List of loop component names
            do_cfg: Whether CFG is enabled
            guidance_scale: CFG guidance scale
        """
        self._set_resolved_stage("loop_init")
        # Get driver module
        if driver_name not in self.ctx.modules:
            raise RuntimeError(
                f"ZERO FALLBACK: Driver module '{driver_name}' not found.\n"
                f"Available modules: {list(self.ctx.modules.keys())}"
            )
        driver = self.ctx.modules[driver_name]

        # Get control variables
        num_steps = required_num_steps(self.ctx)

        # Get state variable key from topology
        loop_def = self.ctx.pkg.topology.get("flow", {}).get("loop", {})
        state_key = loop_def.get("state_variable")
        if state_key is None:
            raise RuntimeError(
                "ZERO FALLBACK: 'state_variable' not defined in topology.flow.loop."
            )
        # FLUX-video (Open-Sora) declares a non-standard state_variable (global.img)
        # that the builder does not directly allocate; alias it to the allocated 5D
        # latent so the loop state resolves. Gated on the denoiser taking an img_ids
        # input (FLUX-family only) - inert for every other model.
        self._latent_packing = latent_packing_spec(self.ctx.pkg.cache_path, components, self.ctx.pkg.manifest.get('model_name'))
        if self._latent_packing:
            try:
                _st = self.ctx.variable_resolver.get(state_key)
            except Exception:
                _st = None
            if _st is None:
                _latent = self.ctx.variable_resolver.get("global.latents")
                self.ctx.variable_resolver.set(state_key, _latent)

        # drawn in the creator's noise dtype, held in its latents dtype from here to the last step
        current_state = self._resolve_loop_state(state_key).to(getattr(torch, driver.latents_dtype))
        self.ctx.variable_resolver.set(state_key, current_state)

        current_state = self._pack_loop_state(current_state, state_key, components, packed_video_conditioning.prepare)

        self._join_image_condition(components, i2v_conditioning.build_condition)
        loop_comp0 = components[0] if components else None

        # VACE control conditioning (data-driven, R23-gated). The denoiser takes
        # control_hidden_states (96ch latent control) + control_hidden_states_scale
        # (ones(len(vace_layers))) as separate inputs each step. Built ONCE here
        # from the vae_encoder pass (control video latents) and stored as globals
        # the InputResolver binds by the global.<name> fallback. CFG batches the
        # control to batch=2 inside the CFG engine (the scale is batch-invariant).
        self._bind_vace_control(loop_comp0)

        # What the scheduler's shift may read: the packed length of the latents, and the latent frame count when the
        # container names the pointer that holds it (`dynamic_shift_length`).
        frames = driver.shift_frames_pointer
        driver.set_timesteps(
            num_steps, image_seq_len=current_state.shape[1] if current_state.dim() == 3 else None,
            frames=None if frames is None else self.ctx.variable_resolver.resolve_pointer(frames))

        # Diagnostic init injection (NBX_INIT_LATENTS=<pt file with {'init_unit'}>):
        # replace the initial UNIT-scale noise with a captured/vendor draw so
        # same-init cross-stack trajectories are comparable (Allegro 20-step
        # init-lottery diagnosis). Gated, zero overhead when unset.
        import os as _osi
        _inj = _osi.environ.get("NBX_INIT_LATENTS")
        if _inj:
            _blob = torch.load(_inj, map_location="cpu", weights_only=True)
            _u = _blob["init_unit"].to(current_state.device, current_state.dtype)
            assert list(_u.shape) == list(current_state.shape), \
                f"NBX_INIT_LATENTS shape {list(_u.shape)} != state {list(current_state.shape)}"
            current_state = _u
            self.ctx.variable_resolver.set(state_key, current_state)
            _log.debug(f"[InitInject] replaced initial latents from {_inj} "
                       f"(std={current_state.float().std().item():.4f})")

        current_state, num_steps = self._maybe_condition_vae_latents(current_state, state_key, driver, num_steps)
        self._purge_dead_resolved("after_loop_init", stage_label="loop_init")

        # Dual-denoiser (Wan2.2-A14B) boundary switch - one expert per step.
        dual = self._setup_dual_denoiser(components, driver)

        # F1 step cache (delayed-signal whole-output reuse, drift-tier,
        # per-model opt-in via registry defaults - scoping doc "F1").
        _sc = self._setup_step_cache(components, dual, num_steps)

        # Main loop
        # Heartbeat. A 100-step 720p render takes ~14 h on a V100 and printed
        # NOTHING for the whole of it until 2026-09-04 - indistinguishable from
        # a hang, which is the trap this engine has already named elsewhere.
        # Time-gated, so a 20-step image render stays silent and a video render
        # speaks. Shared brick: the compiled and triton loops use the SAME
        # implementation (R30), and it imports no torch (R33).
        _progress = StepProgress(num_steps, label=self._progress_label())

        # Resume point. ON by default (one breaker, no UPS); the time gate
        # inside means a render finishing in seconds never writes at all.
        _ckpt = self._open_checkpoint(num_steps)
        _resume_from = self._checkpoint_resume(_ckpt, state_key, driver)
        if _resume_from:
            current_state = self.ctx.variable_resolver.get(state_key)
        _short_cal_checked = set()
        _loop_stage = f"loop:{components[0]}" if components else "loop"
        for step_idx, timestep in enumerate(driver.timesteps):
            self._set_resolved_stage(_loop_stage)
            if step_idx < _resume_from:
                continue          # already done in the interrupted run
            if DEBUG:
                _log.debug(f"[Loop] Step {step_idx + 1}/{num_steps} (t={timestep:.1f})")

            # Dual-denoiser: run ONLY the active expert this step (high-noise for
            # t >= boundary, low-noise for t < boundary); non-denoiser loop
            # components (if any) always run. Single-denoiser models: unchanged.
            step_components = components
            _step_cfg_scale = self._step_cfg_scale(dual, timestep, guidance_scale)
            if dual is not None:
                _active = dual["high"] if timestep >= dual["boundary"] else dual["low"]
                # Expert lifecycle: the boundary transition is ONE-WAY (diffusion
                # timesteps decrease monotonically), so the moment the low-noise
                # expert takes over, the high-noise expert never runs again in
                # this request - evict its weights so the low expert executes
                # with the retired expert's VRAM freed (the two 14B experts
                # share shard GPUs under pipeline_parallel; co-residency during
                # the low stage OOMed the triton arena at SDPA block 36).
                # Reuses the post_loop _unload_component brick; fires once.
                if (_active == dual["low"] and not dual.get("high_evicted")
                        and dual["high"] in components):
                    self._unload_component(dual["high"], force=True)
                    dual["high_evicted"] = True
                step_components = [c for c in components
                                  if c == _active or not self._is_loop_component(c)]

            for comp_name in step_components:
                if DEBUG and step_idx == 0:
                    self._audit_component_inputs(comp_name)

                # F1 step-cache skip: reuse the previous fully-processed
                # model prediction; the scheduler still advances this
                # timestep normally. Mirrors the driver-step tail.
                if (_sc is not None and self._is_loop_component(comp_name)
                        and _sc.should_skip(step_idx)):
                    model_output = _sc.prev_pred
                    current_state = self._step_with_masked_keep(driver, model_output, current_state, step_idx, num_steps)
                    _gate_loop_state_finite(current_state, step_idx,
                                            timestep, comp_name)
                    self.ctx.variable_resolver.set(state_key, current_state)
                    continue

                _short_snaps, output, scaled_timestep, _flow_conv = self._prepare_and_run_loop_component(
                    comp_name, state_key, current_state, driver, dual, do_cfg, guidance_scale, _step_cfg_scale, step_idx, timestep, num_steps, i2v_conditioning.apply, _short_cal_checked)

                # Update state via driver step
                if output is not None:
                    # Restore original unscaled state
                    self.ctx.variable_resolver.set(state_key, current_state)

                    # Extract primary output
                    model_output = self._extract_primary_output(comp_name, output)

                    model_output = self._kept_prediction(comp_name, model_output, current_state)
                    model_output = self._signed_prediction(model_output, _flow_conv)

                    # DiT velocity-diff capture (NBX_DUMP_DIT): step-0 transformer
                    # inputs + raw velocity, for a matched-input comparison against
                    # the vendored WanTransformer3DModel. Run with --cfg 1.0 so this
                    # is the un-guided single forward (batch 1).
                    import os as _os
                    _dd = _os.environ.get("NBX_DUMP_DIT")
                    _dd_step = int(_os.environ.get("NBX_DUMP_DIT_STEP", "0"))
                    if _dd and step_idx == _dd_step and self._is_loop_component(comp_name):
                        _cap = {"velocity": model_output.detach().cpu()}
                        if isinstance(scaled_timestep, torch.Tensor):
                            _cap["timestep"] = scaled_timestep.detach().cpu()
                        else:
                            _cap["timestep"] = scaled_timestep
                        _ci = self.ctx.pkg.topology.get("components", {}).get(comp_name, {})
                        _conns = self.ctx.pkg.topology.get("connections", [])
                        _res = self.ctx.variable_resolver.resolved
                        # Interface inputs + connection-fed inputs (e.g. I2V
                        # image_latents arrives via a connection only).
                        _in_names = list(_ci.get("interface", {}).get("inputs", []))
                        for _c in _conns:
                            _to = str(_c.get("to", ""))
                            if _to.startswith(f"{comp_name}."):
                                _nm = _to.split(".", 1)[1]
                                if _nm not in _in_names:
                                    _in_names.append(_nm)
                        for _in in _in_names:
                            # Try direct keys, then resolve the topology connection
                            # (e.g. transformer.encoder_hidden_states <- text_encoder.last_hidden_state).
                            _cands = [f"{comp_name}.{_in}", f"global.{_in}"]
                            for _c in _conns:
                                if _c.get("to") == f"{comp_name}.{_in}":
                                    _cands.append(_c.get("from"))
                            for _k in _cands:
                                _v = _res.get(_k)
                                if isinstance(_v, torch.Tensor):
                                    _cap[_in] = _v.detach().cpu()
                                    break
                        # I2V latent-concat condition (20ch) so the exact 36ch
                        # transformer input can be reconstructed offline for the
                        # vendor bit-equal microtest: 36ch = cat([state16, cond20]).
                        _cond = _res.get("global.i2v_condition")
                        if isinstance(_cond, torch.Tensor):
                            _cap["i2v_condition"] = _cond.detach().cpu()
                        torch.save(_cap, _dd)
                        _log.debug(f"[DIT-DUMP] keys={list(_cap.keys())} "
                                   f"velocity std={model_output.float().std().item():.4f} -> {_dd}")

                    # Handle cross-device transfer
                    if self.ctx.strategy is not None:
                        model_output = self.ctx.strategy.transfer_model_output(model_output, current_state)

                    if DEBUG:
                        self._print_step_diagnostics(step_idx, timestep, model_output, current_state)

                    # Step-cache observe runs after finiteness gate / short-calibration retry.

                    _dump_dir = os.environ.get("NBX_DUMP_STEP0")
                    if _dump_dir and step_idx == 0 and isinstance(model_output, torch.Tensor):
                        # NBX_DUMP_STEP0=<dir> (default off): the denoiser's step-0 inputs and
                        # output as .npy - the latent it saw, the timestep, the text states it
                        # was conditioned on, its prediction - so the vendor's own module can be
                        # run on the SAME inputs (P-WAN-DIT-STEP0, 2026-09-21).
                        import numpy as _np
                        os.makedirs(_dump_dir, exist_ok=True)
                        _np.save(os.path.join(_dump_dir, "latent_in.npy"), current_state.detach().float().cpu().numpy())
                        _ts0 = timestep.item() if hasattr(timestep, "item") else timestep
                        _np.save(os.path.join(_dump_dir, "timestep.npy"), _np.asarray([float(_ts0)]))
                        for _k, _v in list(self.ctx.variable_resolver.resolved.items()):
                            if isinstance(_v, torch.Tensor) and str(_k).endswith((".last_hidden_state", ".negative_hidden_state")):
                                _np.save(os.path.join(_dump_dir, str(_k).replace("/", "_") + ".npy"), _v.detach().float().cpu().numpy())
                        _np.save(os.path.join(_dump_dir, "pred.npy"), model_output.detach().float().cpu().numpy())
                    if _LOOP_STATE_DIAG and isinstance(model_output, torch.Tensor):
                        _mo = model_output.detach().float()
                        _axm = [d for d in range(_mo.dim()) if d != 1]
                        _log.debug(f"[LoopPred] step {step_idx} mean {_mo.mean().item():.4f} std {_mo.std().item():.4f} "
                                   f"absmax {_mo.abs().max().item():.3f} shape {tuple(_mo.shape)} "
                                   f"ch-mean[:4] {[round(v, 3) for v in _mo.mean(dim=_axm).tolist()[:4]]} "
                                   f"ch-std[:4] {[round(v, 3) for v in _mo.std(dim=_axm).tolist()[:4]]}")
                    model_output, current_state = self._advance_loop_state_pt(
                        comp_name, state_key, current_state, model_output, driver, dual,
                        do_cfg, _step_cfg_scale, step_idx, timestep, num_steps, _short_snaps)

                    # Lightweight trajectory probe (NBX_TRAJ): per-step latent std,
                    # to compare collapse-vs-recover against the vendor U-curve
                    # (0.99->0.72->1.02). Cheaper than full NBX_DEBUG (one sync/step).
                    import os as _ost
                    if _ost.environ.get("NBX_TRAJ") == "1":
                        _ts = timestep.item() if hasattr(timestep, "item") else timestep
                        _log.debug(f"[TRAJ] step {step_idx+1:2d} t={float(_ts):.1f} "
                                   f"velocity_std={model_output.float().std().item():.4f} "
                                   f"latent_std={current_state.float().std().item():.4f}")
                    # Full per-step latent dump (NBX_DUMP_STEP_LATENTS=<dir>):
                    # step-by-step trajectory diff against a vendor pipeline run
                    # seeded with the IDENTICAL initial latent (callback dump on
                    # the vendor side) - locates the FIRST diverging step.
                    # Diagnosis-only, gated, zero overhead when unset.
                    _dsl = _ost.environ.get("NBX_DUMP_STEP_LATENTS")
                    if _dsl:
                        _ost.makedirs(_dsl, exist_ok=True)
                        _tval = float(timestep.item() if hasattr(timestep, "item")
                                      else timestep)
                        torch.save(
                            {"latent": current_state.detach().cpu(),
                             "velocity": model_output.detach().cpu(),
                             "timestep": _tval},
                            f"{_dsl}/step_{step_idx:03d}.pt")


                    # Always-on state-finiteness gate (one isfinite per
                    # step boundary; raises with step context).
                    _gate_loop_state_finite(current_state, step_idx,
                                            timestep, comp_name)

                    # F1 step-cache signal capture on the final finite processed
                    # prediction (post-split, post-transfer).
                    if _sc is not None and self._is_loop_component(comp_name):
                        _sc.observe(model_output)

                    self.ctx.variable_resolver.set(state_key, current_state)
            self._checkpoint_save(_ckpt, step_idx, num_steps, state_key, driver)
            _progress.step(step_idx)
        self._trim_vace_refs(state_key); self._finish_main_loop(_progress, _ckpt, _sc)

    # ------------------------------------------------------------------
    # F1 step cache - delayed-signal whole-output reuse (drift tier).
    # The brick lives in core/flow/step_cache.py (shared with the
    # image_gen leg); only flow-specific eligibility stays here.
    # R30 mirror: triton/flow/iterative_process.py.
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    def _open_checkpoint(self, num_steps: int):
        """Resume point for this render, or None.

        ON by default: the rack has one breaker and no UPS, and a cut at hour
        thirteen of a fourteen-hour render loses everything. The time gate
        inside keeps it free for renders that finish in seconds.

        The fingerprint is built from whatever identifies THIS run - resuming
        into a different render would produce an output matching neither, so
        anything that changes the result must be in it.
        """
        from neurobrix.core.flow.residency import PurgedResolvedValueError
        from neurobrix.core.runtime.render_checkpoint import RenderCheckpoint, asked_of

        try:
            asked = getattr(self, "_request_asked", None)
            if asked is None:
                asked = asked_of(self.ctx.variable_resolver, self._checkpoint_image_as_numpy)
            return RenderCheckpoint.from_env(
                model=self._progress_label(), num_steps=num_steps, extra={
                    **asked,
                    "engine": "compiled"})
        except PurgedResolvedValueError:
            raise
        except Exception as exc:                       # noqa: BLE001
            _log.warning(f"   [checkpoint] unavailable ({exc}); render continues")
            return None

    def _checkpoint_resume(self, ck, state_key: str, driver):
        """Return the step to start from; 0 when there is nothing to resume."""
        if ck is None:
            return 0
        if os.environ.get("NBX_RENDER_RESUME") != "1":
            # SAVING is on by default and proven harmless: an uninterrupted render with checkpointing enabled is
            # byte-identical to one without it (measured 2026-09-04), so the state is on disk after a cut.
            #
            # RESTORING is asked for with NBX_RENDER_RESUME=1. The contract of this capability is "bit-identical or
            # refused": the loop and the solvers are bit-identical across a cut
            # (tests/unit/flow/test_the_denoising_loop_steps_on_what_its_container_declares.py), a render resumed on a
            # card has not been compared yet, and the loop once stepped the noise of the new run instead of the
            # restored latents (99.7 % of the pixels of a PixArt render differed).
            if ck.path.exists():
                _log.debug(f"   [checkpoint] a resume point exists ({ck.path.name}) "
                           f"but a resumed render has not been compared on a card, so this "
                           f"render starts from step 0. Set NBX_RENDER_RESUME=1 to "
                           f"resume anyway.")
            return 0
        try:
            resumed = ck.load()
        except Exception:                              # noqa: BLE001
            return 0
        if resumed is None:
            return 0
        step, latent, sched = resumed
        try:
            cur = self.ctx.variable_resolver.get(state_key)
            tensor = torch.from_numpy(latent).to(device=cur.device, dtype=cur.dtype)    # one dtype all along the loop
            self.ctx.variable_resolver.set(state_key, tensor)
            driver.restore_state(sched, like=tensor)
        except Exception as exc:                       # noqa: BLE001
            # A checkpoint that cannot be applied is worth nothing, and must
            # never be worth LESS than nothing. `restore_state` mutates the
            # scheduler field by field, so a failure part-way leaves it
            # half-restored - continuing from step 0 with a scheduler that
            # thinks it is at step 13 produces a WRONG image with no error,
            # which is the outcome this engine refuses above all others.
            #
            # So: discard the checkpoint and stop. Re-running is correct;
            # finishing on corrupted solver state is not.
            if ck is not None:
                ck.clear()
            raise RuntimeError(
                f"render checkpoint could not be applied ({exc}). The "
                f"checkpoint has been discarded and the scheduler may be "
                f"partly restored, so this run is stopped rather than "
                f"finished on inconsistent state. Re-run to render from "
                f"step 0."
            ) from exc
        _log.debug(f"   [checkpoint] resuming at step {step}")
        return step

    def _checkpoint_save(self, ck, step_idx: int, num_steps: int,
                         state_key: str, driver) -> None:
        if ck is None or not ck.should_save(step_idx, num_steps):
            return
        try:
            cur = self.ctx.variable_resolver.get(state_key)
            if not isinstance(cur, torch.Tensor):
                return
            sched = driver.checkpoint_state()
            if sched is None:              # a solver that draws noise at each step cannot be continued exactly
                return
            ck.save(step_idx, cur.detach().to("cpu", torch.float32).numpy(), sched)     # exact for every latents dtype
        except Exception as exc:                       # noqa: BLE001
            _log.warning(f"   [checkpoint] save skipped ({exc})")


    def _setup_step_cache(self, components, dual, num_steps):
        """Flow eligibility (v1 scope: single loop component, no
        dual-denoiser) + the shared StepCache brick."""
        if dual is not None:
            return None
        loop_comps = [c for c in components if self._is_loop_component(c)]
        if len(loop_comps) != 1:
            return None
        from neurobrix.core.flow.step_cache import StepCache
        return StepCache.setup(self.ctx, num_steps)

    def _apply_latent_affine(self, state_key: str, decoder_name: str) -> None:
        """latent * std + mean, per channel (dim 1), when the decoder's profile declares
        the statistics - the vendor's own step before `vae.decode` (Wan), torch branch."""
        from neurobrix.core.runtime.resolution.latent_statistics import latent_affine
        affine = latent_affine(self.ctx.pkg.cache_path, decoder_name)
        if affine is None:
            return
        std, mean = affine
        state = self.ctx.variable_resolver.get(state_key)
        if not isinstance(state, torch.Tensor) or state.dim() < 2:
            return
        if state.shape[1] != len(std):
            raise RuntimeError(
                f"ZERO FALLBACK: the latent has {state.shape[1]} channels and the decoder "
                f"declares statistics for {len(std)}: the affine cannot be applied.")
        view = [1, len(std)] + [1] * (state.dim() - 2)
        std_t = torch.tensor(std, dtype=state.dtype, device=state.device).view(*view)
        mean_t = torch.tensor(mean, dtype=state.dtype, device=state.device).view(*view)
        self.ctx.variable_resolver.set(state_key, state * std_t + mean_t)

    def _replace_scheduler(self, cfg_ov: dict, where: str) -> None:
        from neurobrix.core.module.scheduler.solver import solver_of
        from neurobrix.pytorch.core.module.scheduler.stepper import SchedulerStepper
        if not hasattr(self, "_orig_scheduler"):
            self._orig_scheduler = self.ctx.modules.get("scheduler")
        self.ctx.modules["scheduler"] = SchedulerStepper(solver_of(cfg_ov, where))

    @staticmethod
    def _draw_run_stream_f16(shape, like):
        from neurobrix.pytorch import run_stream
        return run_stream.next_normal(tuple(shape), torch.float16).detach().cpu().numpy()

    @staticmethod
    def _draw_run_stream_like(shape, like):
        from neurobrix.pytorch import run_stream
        return run_stream.next_normal(tuple(shape), like.dtype).to(device=like.device)

    def _numpy_to_branch_tensor(self, arr):
        return torch.from_numpy(arr).to(device=getattr(self.ctx, "primary_device", "cpu"))

    @staticmethod
    def _from_numpy_on_device(arr, like):
        return torch.from_numpy(arr).to(device=like.device)

    @staticmethod
    def _to_numpy_f32(t):
        return t.detach().float().cpu().numpy()

    @staticmethod
    def _checkpoint_image_as_numpy(image):
        return torch.as_tensor(image).detach().to("cpu", torch.float32).numpy()

    def _release_flow_memory(self) -> None:
        dev = getattr(self.ctx, "primary_device", None)
        if dev is not None:
            release_flow_memory(dev)

    def _build_step_timestep(self, comp_name, scaled_state, state_key, driver, _t, _t_dtype, timestep):
        from neurobrix.core.flow.video_start import timestep_axes_of
        if timestep_axes_of(self.ctx.pkg.cache_path, comp_name) != ("batch", "time") or scaled_state.dim() != 5:
            return scaled_state, torch.tensor([_t], dtype=getattr(torch, _t_dtype))
        t_mat = torch.full((scaled_state.shape[0], scaled_state.shape[2]), _t, dtype=getattr(torch, _t_dtype))
        fsc = getattr(self, "_frame_start_clean", None)
        if fsc is not None:
            fs_spec, _ = fsc
            for fp in fs_spec.latent_frames:
                t_mat[:, fp] = fs_spec.timestep_of_given
            if fs_spec.noise_scale > 0.0:
                t_norm = float(timestep) / float(driver.solver.num_train_timesteps)
                cloned = scaled_state.clone()
                for fp in fs_spec.latent_frames:
                    sl = cloned[:, :, fp:fp + 1, :, :]
                    cloned[:, :, fp:fp + 1, :, :] = sl + (t_norm * t_norm * fs_spec.noise_scale) * self._draw_run_stream_like(tuple(sl.shape), sl)
                scaled_state = cloned
                self.ctx.variable_resolver.set(state_key, scaled_state)
        return scaled_state, t_mat

    def _restore_frame_start(self, current_state):
        fsc = getattr(self, "_frame_start_clean", None)
        if fsc is None or current_state.dim() != 5:
            return current_state
        out = current_state.clone()
        for fp, cs in fsc[1].items():
            out[:, :, fp:fp + 1, :, :] = cs
        return out

    def _trim_vace_refs(self, state_key):
        n_refs = int(self.ctx.variable_resolver.resolved.get("global.vace_num_refs") or 0)
        if state_key and n_refs > 0:
            st = self.ctx.variable_resolver.get(state_key)
            if isinstance(st, torch.Tensor) and st.dim() == 5 and st.shape[2] > n_refs:
                self.ctx.variable_resolver.set(state_key, st[:, :, n_refs:, :, :].contiguous())

    def _execute_post_loop(self, post_loop: List[str], loop_components: List[str]) -> None:
        """
        Execute post-loop components (e.g., VAE decoder).

        ZERO FALLBACK: Validates latent shape before VAE to catch 5D errors early.

        Args:
            post_loop: List of post-loop component names
            loop_components: List of loop components (to unload first)
        """
        if not post_loop:
            return

        # Release loop + pre_loop component weights to free VRAM for VAE
        # Force-unload even in eager mode - within a single request, non-active
        # components must yield memory. They reload on the next request.
        from neurobrix.core.flow.residency import released_before_post_loop
        for comp_name in released_before_post_loop(self.ctx.pkg.topology, list(loop_components)):
            self._unload_component(comp_name, force=True)

        # Get state variable for validation
        loop_def = self.ctx.pkg.topology.get("flow", {}).get("loop", {})
        state_key = loop_def.get("state_variable")


        # Unpack latents if packing was used (Flux-style)
        if state_key and self._packing_info is not None:
            current_state = self.ctx.variable_resolver.get(state_key)
            if current_state is not None and isinstance(current_state, torch.Tensor) and current_state.dim() == 3:
                pi = self._packing_info
                assert pi is not None  # Type guard for pyright
                if pi.get('ndim') == 5:
                    # FLUX-video: 3D packed -> 5D [B, C, T, H, W]
                    current_state = self._restored_images(
                        self._unpack_latents_5d(current_state, pi['frames'], pi['height'], pi['width'], pi['channels'], int(pi['patch_size'])),
                        packed_video_conditioning.restored)
                else:
                    current_state = self._unpack_latents(
                        current_state, pi['height'], pi['width'], pi['channels'], int(pi['patch_size'])
                    )
                self.ctx.variable_resolver.set(state_key, current_state)

        self._set_resolved_stage("before_post_loop")
        self._clear_loop_conditioning_attrs()
        self._purge_dead_resolved("before_post_loop", stage_label="before_post_loop")

        # Name-driven latent axis alignment (5D): video models do not share
        # one latent layout - Wan is [B,C,T,H,W] end-to-end while CogVideoX
        # denoises in [B,T,C,H,W] and decodes in [B,C,T,H,W]; the vendor
        # pipeline permutes between the loop and the VAE, outside both built
        # components. Derive the permutation from existing contract data
        # (variables.json shape_source roles vs the consumer graph's named
        # symbol axes); identical layouts (Wan) derive None and nothing
        # changes (R23).
        if state_key and post_loop:
            from neurobrix.core.runtime.resolution.axis_alignment import (
                latent_permutation_for)
            executor = self.ctx.executors.get(post_loop[0])
            dag = getattr(executor, "_dag", None) if executor else None
            if dag:
                perm = latent_permutation_for(self.ctx.pkg.variables, dag)
                if perm is not None:
                    current_state = self.ctx.variable_resolver.get(state_key)
                    if (isinstance(current_state, torch.Tensor)
                            and current_state.dim() == len(perm)):
                        self.ctx.variable_resolver.set(
                            state_key,
                            current_state.permute(*perm).contiguous())

        # ZERO FALLBACK: Validate latent shape before VAE
        if state_key:
            from neurobrix.pytorch.core.validators.tensor_validator import TensorValidator
            current_state = self.ctx.variable_resolver.get(state_key)
            if current_state is not None and isinstance(current_state, torch.Tensor):
                # Image: 4D [B, C, H, W], Video: 5D [B, C, T, H, W]
                expected = 5 if current_state.dim() == 5 else 4
                TensorValidator.validate_latent_shape(
                    tensor=current_state,
                    component_name="pre_vae",
                    expected_dims=expected
                )
                _dump_final_latent(
                    current_state,
                    lambda: current_state.detach().to(
                        torch.float32 if current_state.dtype == torch.bfloat16
                        else current_state.dtype).cpu().numpy())

        # The decoder's input space: a VAE trained on a normalised latent declares its
        # statistics, and the vendor maps the latent back per channel before decoding -
        # a step no decode graph can carry (`resolution.latent_statistics`).
        if self._run_consistency_if_selected(post_loop, state_key):
            return
        if state_key and post_loop:
            self._apply_latent_affine(state_key, post_loop[0])

        # Execute post-loop components
        for comp_name in post_loop:
            self._set_resolved_stage(f"post_loop:{comp_name}")
            self._execute_component(comp_name, "post_loop", None)
            # The loop gate proves the LATENT finite; the decoder can still
            # overflow on its own (a DC-AE decoded in fp16 wrote an all-black
            # PNG, 2026-09-04) - refuse a corrupt image at the same
            # boundary, before anything is saved.
            _gate_component_outputs_finite(
                self.ctx.variable_resolver.resolved, comp_name)

        self._restore_requested_resolution(post_loop)

        # Unload post-loop components
        for comp_name in post_loop:
            self._unload_component(comp_name)

    def _restore_requested_resolution(self, post_loop: List[str]) -> None:
        """The vendor's restore after a binned render (`flow.resolution_binning`): the decoder's output,
        decoded at the bin, is resized to cover the requested size and centre-cropped to it -
        diffusers' `resize_and_crop_tensor`, which `PixArtAlphaPipeline.__call__` applies right after
        `vae.decode` to the image and `SanaVideoPipeline.__call__` to the video, frame by frame. The
        plan (which outputs, how they fold to planes, sizes, crop bounds) is the shared torch-free half
        (`resolution.resolution_binning.restore_fold` / `restore_plan`); the compute is this branch's own.
        Every output of the last post-loop component at the bin's extent is restored (one tensor bound
        under several names is restored once); none at that extent is refused."""
        if getattr(self, "_masked_start_mode", None) == "reference":
            self._crop_reference_if_needed(post_loop)
            return
        br = self.ctx.binned_request
        if br is None or not br.contract.restores or not post_loop:
            return
        import torch.nn.functional as F
        from neurobrix.core.runtime.resolution.resolution_binning import (
            output_layout_for_manifest, restore_fold, restore_plan,
        )
        comp = post_loop[-1]
        resolved = self.ctx.variable_resolver.resolved
        output_layout = output_layout_for_manifest(self.ctx.pkg.manifest)
        restored: Dict[int, Any] = {}
        for key in [k for k in resolved if k.startswith(f"{comp}.")]:
            v = resolved[key]
            fold = restore_fold(tuple(v.shape), br.binned, output_layout) if isinstance(v, torch.Tensor) else None
            if fold is None:
                continue
            if id(v) not in restored:
                plan = restore_plan(v.shape[-2], v.shape[-1], br.requested[0], br.requested[1], br.contract)
                out = v
                if plan is not None:
                    folded = (v.permute(*fold.to_planes).contiguous() if fold.to_planes is not None else v).reshape(fold.folded)
                    resized = F.interpolate(folded, size=(plan.resized_h, plan.resized_w), mode=plan.mode,
                                            align_corners=plan.align_corners)
                    del folded
                    cropped = resized[:, :, plan.top:plan.bottom, plan.left:plan.right].contiguous()
                    del resized
                    out = cropped.reshape(fold.unfold_prefix + tuple(cropped.shape[-2:]))
                    del cropped
                    if fold.from_planes is not None:
                        out = out.permute(*fold.from_planes).contiguous()
                restored[id(v)] = out
            resolved[key] = restored[id(v)]
        if not restored:
            raise RuntimeError(
                f"ZERO FALLBACK: resolution binning ran at {br.binned} for a {br.requested} request, but "
                f"'{comp}' produced no output at {br.binned} (an image or a video whose last two axes are the "
                f"bin) to restore: "
                f"{ {k: tuple(v.shape) for k, v in resolved.items() if k.startswith(f'{comp}.') and hasattr(v, 'shape')} }")

    def _unload_component(self, comp_name: str, force: bool = False) -> None:
        """
        Unload component weights and clear memory.

        Args:
            comp_name: Component to unload
            force: If True, unload even in eager mode (used by post_loop
                   to free VRAM for VAE - weights reload on next request).
                   Skipped when persistent_mode is True (serve mode): Prism
                   verified all components fit, keep weights for next request.
        """
        # Serve mode: never unload - keep all weights resident for near-zero latency
        if self.ctx.persistent_mode:
            return

        if not force:
            _plan = self.ctx.plan
            if _plan.loading_mode == "eager" and comp_name not in _plan.transient_components:
                return

        # Through the engine executor's own brick - the strategy's uninstall FIRST (a zero3 ratchet
        # evicts its resident blocks nowhere else), then the executor's unload. Calling
        # `executor.unload_weights()` here left mochi-1-preview's 18 938 MB of resident transformer
        # blocks under the post-loop VAE on a 32 GB V100 (aten.convolution::27, 2026-10-12).
        if comp_name in self.ctx.executors:
            self._unload_component_weights(comp_name)
        release_flow_memory(self.ctx.primary_device)


    def _audit_component_inputs(self, comp_name: str) -> None:
        """Print all component inputs for debugging (DEBUG only)."""
        comp_info = self.ctx.pkg.topology.get("components", {}).get(comp_name, {})
        for inp_name in comp_info.get("interface", {}).get("inputs", []):
            for prefix in (f"{comp_name}.", "global."):
                key = f"{prefix}{inp_name}"
                val = self.ctx.variable_resolver.resolved.get(key)
                if isinstance(val, torch.Tensor):
                    _log.debug(f"[AUDIT] {comp_name} input '{inp_name}' ({key}): "
                               f"shape={list(val.shape)} dtype={val.dtype} "
                               f"min={val.min().item():.4f} max={val.max().item():.4f}")
                    break
                elif val is not None:
                    _log.debug(f"[AUDIT] {comp_name} input '{inp_name}' ({key}): type={type(val).__name__} val={val}")
                    break

    def _print_step_diagnostics(
        self,
        step_idx: int,
        timestep: Any,
        model_output: torch.Tensor,
        current_state: torch.Tensor,
    ) -> None:
        """Print per-step diagnostic stats (DEBUG only)."""
        _t_val = timestep.item() if isinstance(timestep, torch.Tensor) else timestep
        _mo_std = model_output.float().std().item()
        _cs_std = current_state.float().std().item()
        _log.debug(f"[STEP {step_idx+1:2d}] t={_t_val:.4f} | output: [{model_output.min().item():.3f}, "
                   f"{model_output.max().item():.3f}] std={_mo_std:.4f} | state: [{current_state.min().item():.3f}, "
                   f"{current_state.max().item():.3f}] std={_cs_std:.4f}")

        if step_idx == 0 and model_output.dim() == 3:
            _mo = model_output[0].float()
            _seq_len = _mo.shape[0]
            _side = int(_seq_len ** 0.5)
            if _side * _side == _seq_len:
                _mo_grid = _mo.view(_side, _side, -1)
                _grad_h = (_mo_grid[1:, :, :] - _mo_grid[:-1, :, :]).abs().mean().item()
                _grad_w = (_mo_grid[:, 1:, :] - _mo_grid[:, :-1, :]).abs().mean().item()
                _log.debug(f"[SPATIAL] velocity grad_h={_grad_h:.6f} grad_w={_grad_w:.6f} "
                           f"std={_mo_std:.6f} smoothness={_mo_std/_grad_h:.2f}x")
                _cs = current_state[0].float()
                if _cs.shape[0] == _seq_len:
                    _cs_grid = _cs.view(_side, _side, -1)
                    _sg_h = (_cs_grid[1:, :, :] - _cs_grid[:-1, :, :]).abs().mean().item()
                    _log.debug(f"[SPATIAL] state    grad_h={_sg_h:.6f} std={_cs_std:.6f} "
                               f"smoothness={_cs_std/_sg_h:.2f}x")

    @staticmethod
    def _pack_latents_5d(latents: torch.Tensor, patch_size: int) -> torch.Tensor:
        """Pack 5D video latents to 3D patch tokens: [B, C, T, H, W] -> [B, T*(H/p)*(W/p), C*p^2]."""
        b, c, t, h, w = latents.shape
        p = int(patch_size)
        latents = latents.view(b, c, t, h // p, p, w // p, p)
        latents = latents.permute(0, 2, 3, 5, 1, 4, 6)
        latents = latents.reshape(b, t * (h // p) * (w // p), c * p * p)
        return latents

    @staticmethod
    def _unpack_latents_5d(
        latents: torch.Tensor, frames: int, height: int, width: int, channels: int, patch_size: int
    ) -> torch.Tensor:
        """Unpack 3D patch tokens back to 5D video latents: [B, T*(H/p)*(W/p), C*p^2] -> [B, C, T, H, W]."""
        b = latents.shape[0]
        p = int(patch_size)
        hh, ww = height // p, width // p
        latents = latents.view(b, frames, hh, ww, channels, p, p)
        latents = latents.permute(0, 4, 1, 2, 5, 3, 6)
        latents = latents.reshape(b, channels, frames, height, width)
        return latents
