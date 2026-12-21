import os
"""
CFGEngine - Unified Classifier-Free Guidance

Consolidates CFGExecutor + CFGStrategy into a single brick.

ZERO HARDCODE: guidance_scale from topology/defaults.
ZERO SEMANTIC: Pure CFG protocol - no model-specific knowledge.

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
from neurobrix.core.runtime.resolution.negative_text_mask import (
    guidance_masks as _guidance_masks, takes_encoder_mask as _takes_encoder_mask)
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
    - Application: the denoiser's declared cfg_formula (contract 2.2, `CFGSteps.apply_guidance`)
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

        # Guidance-embedding models (Flux-style) disable batch-2 CFG; their conditioning
        # (global.guidance, txt_ids, img_ids) is prepared unconditionally in resolution/guidance_conditioning.
        if guidance_embedding_component(ctx.pkg.topology) is not None:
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
                f"Expected '{negative_key}' - ensure pre_loop ran with CFG negative encoding."
            )

        state_key = self._ctx.pkg.topology.get("flow", {}).get("loop", {}).get("state_variable")
        if state_key is None:
            raise RuntimeError("ZERO FALLBACK: 'state_variable' not defined in topology.flow.loop.")

        # Get mask
        suffix = ""
        if encoder_comp != "text_encoder" and encoder_comp.startswith("text_encoder_"):
            suffix = "_" + encoder_comp.split("text_encoder_")[1]
        mask_var = f"global.attention_mask{suffix}"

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

        # Batch mask: [uncond, cond], each row its own embedding's, where the denoiser reads one (refused by name
        # otherwise; `negative_text_mask.guidance_masks`)
        batched_mask, pos_mask = None, None
        if _takes_encoder_mask(self._ctx.pkg.topology, comp_name):
            neg_mask, pos_mask = _guidance_masks(
                self._ctx.variable_resolver.get(mask_var), pos_hidden,
                self._ctx.variable_resolver.get(f"{encoder_comp}.negative_attention_mask", None), neg_hidden,
                encoder_comp, mask_var)
            if neg_mask.dtype != pos_mask.dtype:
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
        noise_pred = self.apply_guidance(noise_pred_cond, noise_pred_uncond, guidance_scale,
                                         self._cfg_formula(comp_name))      # contract 2.2, the denoiser's own

        if DEBUG:
            _log.debug(f"[CFG] guidance={guidance_scale}: uncond={noise_pred_uncond.mean():.4f}, "
                       f"cond={noise_pred_cond.mean():.4f}, final={noise_pred.mean():.4f}")

        self._restore_batched_cfg_state(
            encoder_key, orig_hidden, state_key, orig_state,
            batched_mask, pos_mask, orig_timestep, extra_restore, extra_restore_vace,
        )
        self._ctx.variable_resolver.resolved[f"{comp_name}.output_0"] = noise_pred
        return {"output_0": noise_pred}

    def _restore_batched_cfg_state(
        self, encoder_key, orig_hidden, state_key, orig_state,
        batched_mask, pos_mask, orig_timestep, extra_restore, extra_restore_vace,
    ) -> None:
        vr = self._ctx.variable_resolver
        vr.set(encoder_key, orig_hidden)
        vr.set(state_key, orig_state)
        if batched_mask is not None:
            vr.set("global.encoder_attention_mask", pos_mask)
        vr.loop_state[self._ctx.loop_id] = orig_timestep
        for k, v in extra_restore.items():
            vr.set(k, v)
        if extra_restore_vace is not None:
            vr.set(*extra_restore_vace)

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
