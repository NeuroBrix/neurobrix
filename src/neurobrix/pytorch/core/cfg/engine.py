import os
"""
CFGEngine \u2014 Unified Classifier-Free Guidance

Consolidates CFGExecutor + CFGStrategy into a single brick.

ZERO HARDCODE: guidance_scale from topology/defaults.
ZERO SEMANTIC: Pure CFG protocol \u2014 no model-specific knowledge.

Interface:
    engine = CFGEngine.from_topology(ctx)
    if engine.is_enabled:
        output = engine.execute_with_cfg(comp_name, state, timestep)
"""

import torch
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, TYPE_CHECKING, Union

from neurobrix.core.runtime.debug import DEBUG
from neurobrix.core.cfg_steps import CFGMode, CFGSteps, guidance_embedding_component   # shared CFG rules
from neurobrix.core.runtime.replan import Restaged
from neurobrix.pytorch.core.dtype.config import get_torch_dtype
from neurobrix.core.runtime.resolution.negative_text_mask import negative_mask_for as _negative_mask_for
from neurobrix.core.runtime.resolution.negative_pooled_condition import negative_swaps as _negative_swaps
from neurobrix.core.runtime.resolution.i2v_conditioning import CONDITION_VAR as _I2V_CONDITION_VAR, condition_channel_dim as _i2v_channel_dim
from neurobrix.pytorch.core.runtime.resolution.i2v_conditioning import apply as _i2v_apply
from neurobrix.pytorch.core.runtime.resolution.vace_control_conditioning import (
    CONTROL_VAR as _VACE_CONTROL_VAR,
)
import logging
_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from neurobrix.core.flow.base import FlowContext


def _resolve_optional_port(variable_resolver: Any, port: str) -> Any:
    """Resolve a connection source port that may legitimately be absent.

    Returns the resolved value, or None when the resolver reports the
    port as not found (KeyError - the documented VariableResolver.get
    absence signal): an optional / not-yet-resolved producer port is a
    legitimate skip for CFG batch expansion. Any OTHER failure
    propagates (ZERO FALLBACK, engine audit #2 2026-07-05 - the former
    blanket `except: continue` could silently skip batching a port the
    denoiser consumes, feeding batch-1 conditioning to a batch-2
    forward).
    """
    try:
        return variable_resolver.get(port)
    except KeyError:
        return None


def _resolve_torch_dtype(dt: Union[torch.dtype, str, Any]) -> torch.dtype:
    """Coerce a dtype coming from Prism into a concrete `torch.dtype`.

    After the 'dtype-as-string above engines' refactor, anything flowing
    from Prism's component allocations is a plain string like
    ``"float16"`` or ``"bfloat16"``. Tensor ops that rely on ``.to(dt)``
    must resolve it first because ``torch.Tensor.to(str)`` treats the
    argument as a *device name*, not a dtype - so ``t.to("float16")``
    raises ``RuntimeError: Invalid device string: 'float16'``.
    """
    if isinstance(dt, torch.dtype):
        return dt
    if isinstance(dt, str):
        return get_torch_dtype(dt.removeprefix("torch."))
    # Anything else (numpy dtype, etc.) gets stringified and re-parsed;
    # unknown carriers raise ValueError from get_torch_dtype naming the value.
    return get_torch_dtype(str(dt).removeprefix("torch."))


# The cascade is torch-free and lives beside the plan's readers (`core/guidance_cascade.py`): Prism reads it on the
# Triton branch, where importing this module would load torch (R33).
from neurobrix.core.guidance_cascade import guidance_cascade  # noqa: E402,F401


class CFGEngine(CFGSteps):
    """
    Unified Classifier-Free Guidance engine.

    Handles:
    - Detection: guidance_scale vs threshold from config cascade
    - Batching: [uncond, cond] concatenation for batch=2 execution
    - Sequential: 2x batch=1 for TP strategies
    - Application: uncond + scale * (cond - uncond)
    - Variable management: save/restore encoder states
    """

    @classmethod
    def from_topology(
        cls,
        ctx: 'FlowContext',
        execute_component_fn: Callable[[str, str], Any],
        extract_primary_output_fn: Callable[[str, Any], Any],
    ) -> 'CFGEngine':
        """
        Create CFGEngine from topology config cascade.

        Priority for guidance_scale:
        1. CLI global.guidance_scale
        2. topology.extracted_values._global.guidance_scale
        3. Family config default

        Detects guidance-embedding models (Flux) and disables batch-2 CFG.
        """
        from neurobrix.core.config import get_family_defaults, get_family_config

        family = ctx.pkg.manifest.get("family")
        if family is None:
            raise RuntimeError(
                "ZERO FALLBACK: 'family' missing in manifest.\n"
                "Model data incomplete. Re-import: neurobrix remove <model> && neurobrix import <org>/<model>"
            )
        try:
            cli = ctx.variable_resolver.get("global.guidance_scale")
        except KeyError:
            cli = None
        guidance_scale, cfg_threshold = guidance_cascade(
            family, ctx.pkg.topology, ctx.pkg.defaults, {"global.guidance_scale": cli})
        if guidance_scale is None:
            from neurobrix.core.runtime_values import MissingRuntimeValue
            raise MissingRuntimeValue(
                f"'guidance_scale' is required to run this model and nothing declares it: container "
                f"{ctx.pkg.manifest.get('model_name') or '?'!r} (family {family!r}) has none in runtime/defaults.json, "
                f"the topology's extracted values or the request. Declare it in the container, or pass it with "
                f"the request.")

        do_cfg = guidance_scale > cfg_threshold

        # Detect guidance-embedding models (Flux-style) - `guidance_embedding_component`
        if do_cfg:
            comp_name = guidance_embedding_component(ctx.pkg.topology)
            if comp_name is not None:
                comp_data = ctx.pkg.topology.get("components", {}).get(comp_name, {})
                comp_inputs = comp_data.get("interface", {}).get("inputs", [])
                # Model uses guidance embedding - inject as tensor, skip batch-2 CFG
                ctx.variable_resolver.set(
                    "global.guidance",
                    torch.tensor([guidance_scale], dtype=torch.float32)
                )
                # Synthesize position IDs if needed
                comp_shapes = comp_data.get("shapes", {})
                _synthesize_position_ids(ctx, comp_inputs, comp_shapes)
                do_cfg = False

        mode = CFGMode.DISABLED if not do_cfg else CFGMode.BATCHED
        if do_cfg and os.environ.get("NBX_CFG_SEQUENTIAL") == "1":
            # Diagnostic door (default off): run cond and uncond as two batch-1 forwards
            # instead of one batch-2 forward - the differential for a denoiser whose batch
            # axis may not survive batch 2 (P-WAN-DIT-STEP0, 2026-09-21: the DiT forward
            # matches the vendor at batch 1 to a cosine of 0.99991; the guided prediction
            # at batch 2 does not).
            mode = CFGMode.SEQUENTIAL

        engine = cls(
            ctx=ctx,
            execute_component_fn=execute_component_fn,
            extract_primary_output_fn=extract_primary_output_fn,
            guidance_scale=guidance_scale,
            mode=mode,
        )

        return engine

    # =========================================================================
    # EXECUTION
    # =========================================================================

    def execute_component_with_cfg(
        self,
        comp_name: str,
        current_state: torch.Tensor,
        timestep: torch.Tensor,
        guidance_scale: float,
        encoder_dtype: Union[torch.dtype, str],
    ) -> Dict[str, torch.Tensor]:
        """Execute component with CFG: the [uncond, cond] batch, in one pass or - when the plan
        splits this component's guidance (`ExecutionPlan.cfg_split_components`) - one pass per
        branch."""
        return self._execute_batched_cfg(
            comp_name, current_state, timestep, guidance_scale, encoder_dtype
        )

    # =========================================================================
    # BATCHED CFG
    # =========================================================================

    def _guidance_pass(self, comp_name: str, batched: Dict[str, Any], batched_timestep, resolved: list,
                       read: list):
        """The loop component's pass over the guidance batch [uncond, cond] staged in the resolver (`batched`: the
        inputs set from it; `resolved`, `read`: the inputs the resolver holds, read as staged), its primary output for
        both branches: in one pass, or - when the plan splits this component's guidance (`ExecutionPlan.
        cfg_split_components`) - one pass per branch, joined where the single pass would have produced them. A re-plan
        after a device out-of-memory in the single pass that splits this component's guidance stages the call again
        branch by branch (`replan.Restaged`): the batch the adopted plan does not price is never run again."""
        def by_branch():
            # Every input staged is the [uncond, cond] concatenation on axis 0, so its halves are the branches' own.
            inputs = dict(batched)
            for _k in resolved:
                inputs[_k] = self._ctx.variable_resolver.resolved.get(_k)
            for _k in read:
                inputs[_k] = self._ctx.variable_resolver.get(_k)
            halves = []
            for branch in range(2):
                for _k, _t in inputs.items():
                    self._ctx.variable_resolver.set(_k, _t.chunk(2, dim=0)[branch])
                self._ctx.variable_resolver.loop_state[self._ctx.loop_id] = batched_timestep.chunk(2, dim=0)[branch]
                output = self._execute_component(comp_name, ("cfg_uncond", "cfg_cond")[branch])
                halves.append(self._extract_primary_output(comp_name, output))
            return torch.cat(halves, dim=0)

        if comp_name in self._split_components():
            return by_branch()
        try:
            output = self._execute_component(comp_name, "loop_cfg_batched",
                                             still=lambda: comp_name not in self._split_components())
        except Restaged:
            return by_branch()
        return self._extract_primary_output(comp_name, output)

    def _execute_batched_cfg(
        self,
        comp_name: str,
        current_state: torch.Tensor,
        timestep: torch.Tensor,
        guidance_scale: float,
        encoder_dtype: Union[torch.dtype, str],
    ) -> Dict[str, torch.Tensor]:
        """Batched CFG: [uncond, cond] in single batch=2 forward pass."""
        encoder_key = self._get_encoder_hidden_states_key()
        if encoder_key is None:
            raise RuntimeError(
                "ZERO FALLBACK: Cannot determine encoder_hidden_states variable.\n"
                "Check topology connections from pre_loop to loop components."
            )

        encoder_comp = encoder_key.split(".")[0]
        negative_key = f"{encoder_comp}.negative_hidden_state"

        pos_hidden = self._ctx.variable_resolver.get(encoder_key)
        neg_hidden = self._ctx.variable_resolver.get(negative_key)

        if neg_hidden is None:
            raise RuntimeError(
                "ZERO FALLBACK: CFG enabled but negative embeddings not found.\n"
                f"Expected '{negative_key}' \u2014 ensure pre_loop ran with CFG negative encoding."
            )

        state_key = self._ctx.pkg.topology.get("flow", {}).get("loop", {}).get("state_variable")
        if state_key is None:
            raise RuntimeError("ZERO FALLBACK: 'state_variable' not defined in topology.flow.loop.")

        # Get mask
        suffix = ""
        if encoder_comp != "text_encoder" and encoder_comp.startswith("text_encoder_"):
            suffix = "_" + encoder_comp.split("text_encoder_")[1]
        mask_var = f"global.attention_mask{suffix}"
        pos_mask = self._ctx.variable_resolver.get(mask_var)
        if pos_mask is None:
            pos_mask = self._ctx.variable_resolver.get("global.attention_mask")

        if pos_hidden.shape[1] != neg_hidden.shape[1]:
            raise RuntimeError(
                f"ZERO FALLBACK: pos/neg seq_len mismatch: pos={pos_hidden.shape[1]}, neg={neg_hidden.shape[1]}."
            )

        # Save originals
        orig_hidden = self._ctx.variable_resolver.get(encoder_key)
        orig_state = current_state
        orig_timestep = self._ctx.variable_resolver.loop_state.get(self._ctx.loop_id)

        # Batch inputs: [uncond, cond]
        batched_hidden = torch.cat([neg_hidden, pos_hidden], dim=0)
        batched_state = torch.cat([current_state, current_state], dim=0)

        # Batch mask
        batched_mask = None
        if pos_mask is not None and pos_mask.shape[-1] == pos_hidden.shape[1]:
            neg_mask = _negative_mask_for(
                self._ctx.variable_resolver.get(f"{encoder_comp}.negative_attention_mask", None),
                neg_hidden, encoder_comp)
            if neg_mask is None:
                neg_mask = torch.ones(neg_hidden.shape[0], neg_hidden.shape[1],
                                     dtype=pos_mask.dtype, device=pos_mask.device)
            elif neg_mask.dtype != pos_mask.dtype:
                neg_mask = neg_mask.to(dtype=pos_mask.dtype)
            batched_mask = torch.cat([neg_mask, pos_mask], dim=0)

        # Cast to encoder dtype. `encoder_dtype` is sourced from Prism's
        # allocation, which after the dtype-as-string refactor can be either
        # a torch.dtype or a str like "float16". torch.Tensor.to(str)
        # interprets strings as *devices*, so we must resolve strings to
        # torch.dtype first or we hit `Invalid device string: 'float16'`.
        encoder_dtype = _resolve_torch_dtype(encoder_dtype)
        if batched_state.dtype != encoder_dtype:
            batched_state = batched_state.to(encoder_dtype)

        # Batch timestep
        if timestep.dim() == 0:
            timestep = timestep.unsqueeze(0)
        # The timestep keeps the scheduler's dtype: the DtypeEngine decides its width at the
        # component's entry (`tensor_resolver.get_input_dtype`); cast here to the state's dtype, a
        # float64 timestep entered a bf16 component as bf16 (777 → 776, Allegro's halo, 2026-10-18).
        batched_timestep = timestep.expand(2)

        # Set batched inputs
        self._ctx.variable_resolver.set(encoder_key, batched_hidden)
        # I2V channel-concat conditioning: concat the per-step-invariant
        # condition (built once by the flow, stored in global.i2v_condition)
        # onto the batched state for the denoiser. Shared across cond/uncond, so
        # apply() repeats it to the batch=2 state. Inert when absent (R23).
        _cond = self._ctx.variable_resolver.resolved.get(_I2V_CONDITION_VAR)
        if isinstance(_cond, torch.Tensor):
            batched_state = _i2v_apply(batched_state, _cond,
                                       _i2v_channel_dim(self._ctx, comp_name))
        self._ctx.variable_resolver.set(state_key, batched_state)

        # VACE control conditioning: control_hidden_states is a SEPARATE denoiser
        # input (not concat onto state) resolved by the global.<name> fallback, so
        # it is NOT in topology.connections and the connection-driven extra-input
        # batching below cannot see it. Repeat the batch-1 control to batch=2 here
        # to match the batched state; the per-layer scale is batch-invariant.
        # Restored after the forward. Inert when absent (R23).
        _vace_ctrl = self._ctx.variable_resolver.resolved.get(_VACE_CONTROL_VAR)
        if isinstance(_vace_ctrl, torch.Tensor) and _vace_ctrl.shape[0] == 1:
            extra_restore_vace = (_VACE_CONTROL_VAR, _vace_ctrl)
            self._ctx.variable_resolver.set(
                _VACE_CONTROL_VAR, torch.cat([_vace_ctrl, _vace_ctrl], dim=0))
        else:
            extra_restore_vace = None

        # Batch every OTHER shared conditioning input the denoiser consumes to
        # batch=2. The text encoder_hidden_states is the [neg, pos] split above;
        # everything else (e.g. Wan-I2V encoder_hidden_states_image from the CLIP
        # image_encoder) is SHARED across cond/uncond - the vendor pipeline passes
        # the SAME tensor to both forward calls, so in batched mode it must be
        # repeated [v, v] to match the batch=2 hidden_states (the denoiser
        # concatenates image+text conditioning and mismatches the batch otherwise).
        # Restored after the batched forward. Inert when there is no such input.
        extra_restore = {}
        _handled_from = {encoder_key, state_key}
        # A text condition beside the hidden states (a pooled vector) has its own negative: [neg, pos],
        # never [pos, pos] (`resolution.negative_pooled_condition`). A shared one stays [v, v].
        _negatives = dict(_negative_swaps(self._ctx.pkg.topology, self._ctx.variable_resolver.resolved,
                                          comp_name, skip=(encoder_key, state_key)))
        for conn in self._ctx.pkg.topology.get("connections", []):
            to_port = conn.get("to", "")
            from_port = conn.get("from", "")
            if not to_port.startswith(f"{comp_name}."):
                continue
            if from_port in _handled_from or from_port.startswith(f"{comp_name}."):
                continue
            to_input = to_port.split(".", 1)[1]
            if to_input in ("timestep", "attention_mask", "encoder_attention_mask"):
                continue
            # Absent optional port → None → skipped by the isinstance
            # below; real resolver failures propagate (ZERO FALLBACK).
            _v = _resolve_optional_port(self._ctx.variable_resolver, from_port)
            if isinstance(_v, torch.Tensor) and _v.dim() >= 1 and _v.shape[0] == 1:
                extra_restore[from_port] = _v
                self._ctx.variable_resolver.set(
                    from_port, torch.cat([_negatives.get(from_port, _v), _v], dim=0))

        if batched_mask is not None:
            self._ctx.variable_resolver.set("global.encoder_attention_mask", batched_mask)
        self._ctx.variable_resolver.loop_state[self._ctx.loop_id] = batched_timestep

        batched = {encoder_key: batched_hidden, state_key: batched_state}
        if batched_mask is not None:
            batched["global.encoder_attention_mask"] = batched_mask
        noise_pred_batched = self._guidance_pass(comp_name, batched, batched_timestep,
                                                 [_VACE_CONTROL_VAR] if extra_restore_vace is not None else [], list(extra_restore))

        # CFG in float32 for stability
        if noise_pred_batched.dtype != torch.float32:
            noise_pred_batched = noise_pred_batched.float()

        # Pre-combine batch=2 capture (NBX_DUMP_CFG_BATCH): the raw transformer
        # output BEFORE the CFG combine, [2, ...] = [uncond; cond]. Lets a
        # per-branch drift-gate distinguish a transformer per-branch divergence
        # from CFG-combine amplification (the combine here is fp32). Gated,
        # zero-overhead when off; R30 mirror in triton/cfg/engine.py.
        import os as _os_cfgb
        _cfgb = _os_cfgb.environ.get("NBX_DUMP_CFG_BATCH")
        if _cfgb:
            torch.save({"noise_pred_batched": noise_pred_batched.detach().cpu()},
                       _cfgb if _cfgb.endswith(".pt") else _cfgb + ".pt")
            _log.debug(f"[CFG-BATCH-DUMP] shape={tuple(noise_pred_batched.shape)} -> {_cfgb}")

        noise_pred_uncond, noise_pred_cond = noise_pred_batched.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

        if DEBUG:
            _log.debug(f"[CFG] guidance={guidance_scale}: uncond={noise_pred_uncond.mean():.4f}, "
                       f"cond={noise_pred_cond.mean():.4f}, final={noise_pred.mean():.4f}")

        # Restore originals
        self._ctx.variable_resolver.set(encoder_key, orig_hidden)
        self._ctx.variable_resolver.set(state_key, orig_state)
        if batched_mask is not None:
            self._ctx.variable_resolver.set("global.encoder_attention_mask", pos_mask)
        self._ctx.variable_resolver.loop_state[self._ctx.loop_id] = orig_timestep
        for _k, _v in extra_restore.items():
            self._ctx.variable_resolver.set(_k, _v)
        if extra_restore_vace is not None:
            self._ctx.variable_resolver.set(*extra_restore_vace)

        return {"output_0": noise_pred}

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _get_encoder_hidden_states_key(self) -> Optional[str]:
        """Get encoder hidden states variable key from topology connections."""
        topology = self._ctx.pkg.topology
        pre_loop = topology.get("flow", {}).get("pre_loop", [])
        loop_components = topology.get("flow", {}).get("loop", {}).get("components", [])

        if not pre_loop or not loop_components:
            return None

        connections = topology.get("connections", [])
        # Pass 1: a pre_loop encoder feeds a loop component's *hidden_state*
        # input directly (text_encoder -> transformer.encoder_hidden_states).
        for conn in connections:
            from_port = conn.get("from", "")
            to_port = conn.get("to", "")
            if "." in from_port and "." in to_port:
                from_comp = from_port.split(".")[0]
                to_comp, to_input = to_port.split(".", 1)
                if from_comp in pre_loop and to_comp in loop_components:
                    # The CFG split-key is the TEXT condition (encoder_hidden_states),
                    # which has a negative. NEVER the image condition
                    # (encoder_hidden_states_image, Wan-I2V) - it is shared across
                    # cond/uncond and has no negative, so picking it would look for a
                    # nonexistent image_encoder.negative_hidden_state.
                    ti = to_input.lower()
                    if "hidden_state" in ti and "image" not in ti:
                        return from_port
        # Pass 1b: a FLUX/MMDiT denoiser NAMES its text-condition input `txt`
        # (not `*hidden_state`), so Pass 1 misses it. Fall back to the OUTPUT
        # side: a pre_loop text-encoder whose `*_hidden_state` output feeds a
        # loop component is the text condition (it has a negative). The pooled
        # vector condition (CLIP pooler_output -> y_vec) has no `hidden_state`
        # in its from-port, so it is excluded here; the image condition is
        # excluded as in Pass 1. Runs only after Pass 1, so models that name the
        # input `encoder_hidden_states` keep their exact Pass-1 match (byte-id).
        for conn in connections:
            from_port = conn.get("from", "")
            to_port = conn.get("to", "")
            if "." in from_port and "." in to_port:
                from_comp = from_port.split(".")[0]
                from_out = from_port.split(".", 1)[1].lower()
                to_comp, to_input = to_port.split(".", 1)
                if from_comp in pre_loop and to_comp in loop_components:
                    ti = to_input.lower()
                    if ("hidden_state" in from_out and "image" not in from_out
                            and "image" not in ti):
                        return from_port
        # Pass 2: GLOBAL-variable indirection. The I2V builds (Wan-I2V) wire the
        # text condition as `global.encoder_hidden_states -> transformer.
        # encoder_hidden_states` (the text_encoder output is finalized into the
        # global by the resolution engine) rather than a direct pre_loop->loop
        # edge. Target the TEXT condition specifically (`encoder_hidden_state`) so
        # the batched-CFG variable is the prompt embedding, NEVER the latent
        # `hidden_states` input that also carries the `hidden_state` substring.
        for conn in connections:
            from_port = conn.get("from", "")
            to_port = conn.get("to", "")
            if "." in from_port and "." in to_port:
                from_comp = from_port.split(".")[0]
                to_comp, to_input = to_port.split(".", 1)
                if from_comp == "global" and to_comp in loop_components:
                    if "encoder_hidden_state" in to_input.lower():
                        return from_port
        return None


def txt_ids_carry_a_sequence_axis(shape) -> bool:
    """Whether the declared text-id width holds a text-sequence axis beyond (t, h, w): four
    channels do (the FLUX.2 convention, L in the last channel); three do not (FLUX.1 / Flex.1:
    the text ids are zeros). Read from the container's declared shape, the same in both engines."""
    return int(shape[-1]) >= 4


def _synthesize_position_ids(ctx: 'FlowContext', comp_inputs: list, comp_shapes: dict) -> None:
    """Synthesize position IDs for guidance-embedding models (Flux-style)."""
    import math

    if "txt_ids" in comp_inputs and "txt_ids" in comp_shapes:
        shape = comp_shapes["txt_ids"]
        txt_ids = torch.zeros(shape, dtype=torch.long)
        # The text ids follow the WIDTH the container declares (the vendor's convention is read
        # from it, never from the model's name): three axes (t, h, w) - FLUX.1 / Flex.1 -
        # are all zeros for every text token (diffusers pipeline_flux.py `encode_prompt`:
        # `text_ids = torch.zeros(prompt_embeds.shape[1], 3)`); a fourth axis is the text
        # sequence coordinate L (diffusers pipeline_flux2_klein.py `_prepare_text_ids`:
        # `cartesian_prod(t, h, w, arange(L))`), written into that last channel. Measured
        # 2026-10-12: writing L into the third channel of Flex.1-alpha's 3-axis ids gave every
        # text token an image-grid rotary (sin table l2 165.9 against the vendor's 131.2) and,
        # on the vendor's own draw at 512x384, red petals where the vendor renders the apple.
        if txt_ids_carry_a_sequence_axis(shape):
            if len(shape) == 3:
                txt_ids[0, :, -1] = torch.arange(shape[1])
            else:
                txt_ids[:, -1] = torch.arange(shape[0])
        ctx.variable_resolver.set("global.txt_ids", txt_ids)

    if "img_ids" in comp_inputs and "img_ids" in comp_shapes:
        img_shape = comp_shapes["img_ids"]
        # Shape can be 2D [positions, dims] or 3D [batch, positions, dims]
        if len(img_shape) == 3:
            n_dims = img_shape[2]
        else:
            n_dims = img_shape[1] if len(img_shape) > 1 else 3

        # The grid IS the request's patch grid (2026-09-25): the FLUX packing turns the
        # latent [B, C, H, W] into [B, (H/2)*(W/2), C*4], so the ids are (H/2) rows by
        # (W/2) columns - never a square rebuilt from the token count: at 512x1536 the
        # old int(sqrt(3072)) = 55 gave 3025 ids against 3072 tokens (Flex.1-alpha, the
        # RoPE multiply: `Cannot broadcast (1, 24, 3584, 128) and (1, 1, 3537, 128)`),
        # and a square request hid it. A request that names no latent size is refused.
        comp_hs_shape = comp_shapes.get("hidden_states", [])
        packing = len(comp_hs_shape) == 3  # 3D hidden_states = Flux-style packing
        latent_h_rt = ctx.variable_resolver.defaults.get("latent_height")
        latent_w_rt = ctx.variable_resolver.defaults.get("latent_width")
        if latent_h_rt is None or latent_w_rt is None or not packing:
            raise RuntimeError(
                "ZERO FALLBACK: the FLUX image position ids need the request's latent "
                f"height and width (got latent_height={latent_h_rt!r}, "
                f"latent_width={latent_w_rt!r}, packing={packing}); a square grid guessed "
                "from the token count is wrong for every non-square request")
        latent_h = int(latent_h_rt) // 2
        latent_w = int(latent_w_rt) // 2

        # Build position grid: [latent_h, latent_w, n_dims]
        # dim 0 = batch_idx (0), dim 1 = row, dim 2 = col, rest = 0
        ids = torch.zeros(latent_h, latent_w, n_dims)
        ids[..., 1] = ids[..., 1] + torch.arange(latent_h)[:, None]
        if n_dims > 2:
            ids[..., 2] = ids[..., 2] + torch.arange(latent_w)[None, :]

        # Reshape to match expected shape
        if len(img_shape) == 3:
            img_ids = ids.reshape(1, -1, n_dims)
        else:
            img_ids = ids.reshape(-1, n_dims)
        ctx.variable_resolver.set("global.img_ids", img_ids)
