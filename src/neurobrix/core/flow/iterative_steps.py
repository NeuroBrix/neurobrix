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
        """The two experts of a model that switches denoiser along its schedule (Wan2.2-A14B): {high, low, boundary},
        None for a model of one denoiser.

        The container says which it is (`boundary_ratio` of runtime/defaults.json, null for one denoiser) and which
        expert is which (their topology roles): `denoiser` runs the timesteps from `boundary_ratio *
        num_train_timesteps` up, `denoiser_low_noise` the ones below."""
        from neurobrix.core.config.container_contract import ContractRefusal, read_fact
        ratio = read_fact(self.ctx.pkg.defaults, "boundary_ratio", where="runtime/defaults.json", kind=float,
                          nullable=True)
        if ratio is None:
            return None
        meta = self.ctx.pkg.topology.get("components", {})
        of_role: Dict[Any, List[str]] = {}
        for comp in components:
            if self._is_loop_component(comp):
                of_role.setdefault(meta.get(comp, {}).get("role"), []).append(comp)
        experts = [of_role.get(role, []) for role in ("denoiser", "denoiser_low_noise")]
        if any(len(found) != 1 for found in experts):
            raise ContractRefusal(
                f"ZERO FALLBACK (red line 23): runtime/defaults.json declares boundary_ratio = {ratio}, a model of two "
                f"denoisers; its loop must hold one component of role 'denoiser' and one of role "
                f"'denoiser_low_noise', and it holds {of_role}.")
        return {"high": experts[0][0], "low": experts[1][0], "boundary": ratio * driver.num_train_timesteps}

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
        """
        Preprocess user inputs for iterative_process models (and the compiled
        forward_pass handler, which takes this method).

        Delegates to TextProcessor brick for tokenization.
        """
        prompt = None
        for key in ["global.prompt", "prompt"]:
            if key in self.ctx.variable_resolver.resolved:
                prompt = self.ctx.variable_resolver.resolved[key]
                break

        if prompt is None:
            return

        if "tokenizer" not in self.ctx.modules:
            return

        from neurobrix import branch_door
        TextProcessor = branch_door.module("core.module.text", "processor").TextProcessor

        tp = TextProcessor(
            tokenizer=self.ctx.modules["tokenizer"],
            defaults=self.ctx.pkg.defaults,
            topology=self.ctx.pkg.topology,
            variable_resolver=self.ctx.variable_resolver,
        )

        device = self.ctx.primary_device

        try:
            input_ids, attention_mask = tp.tokenize_for_diffusion(prompt, device)

            self.ctx.variable_resolver.resolved["global.input_ids"] = input_ids
            self.ctx.variable_resolver.resolved["input_ids"] = input_ids

            if attention_mask is not None:
                self.ctx.variable_resolver.resolved["global.attention_mask"] = attention_mask
                self.ctx.variable_resolver.resolved["attention_mask"] = attention_mask

        except Exception as e:
            raise RuntimeError(f"Tokenization failed: {e}") from e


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

    def _run_loop_step_component(
        self, comp_name: str, state_key: str, scaled_state, scaled_timestep,
        do_cfg: bool, guidance_scale: float, list_spec, flow_conv,
        i2v_apply_fn,
    ):
        """Run one loop component (list-batched, CFG, or standard non-CFG)."""
        if list_spec is not None:
            return self._execute_list_batched_step(
                comp_name, scaled_state, scaled_timestep, do_cfg, guidance_scale, list_spec, flow_conv,
            )
        if do_cfg and self._is_loop_component(comp_name) and self._cfg_engine:
            return self._cfg_engine.execute_component_with_cfg(
                comp_name, scaled_state, scaled_timestep, guidance_scale,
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
