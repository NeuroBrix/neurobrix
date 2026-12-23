"""
TritonCFGEngine - Classifier-Free Guidance for triton mode.

Ported from pytorch/core/cfg/engine.py. Complete separation:
native mode uses torch tensors, triton mode uses NBXTensor throughout.

No torch imports in this file.

Interface:
    engine = TritonCFGEngine.from_topology(ctx)
    if engine.is_enabled:
        output = engine.execute_with_cfg(comp_name, state, timestep)
"""

from typing import Any, Callable, Dict, Optional, TYPE_CHECKING

import nbxtensor as nt
from nbxtensor import DType, Tensor
from neurobrix.core.runtime.debug import DEBUG
from neurobrix.core.cfg_steps import CFGMode, CFGSteps
from neurobrix.core.guidance_cascade import guidance_cascade   # shared CFG rules
from neurobrix.core.runtime.replan import Restaged
from neurobrix.core.runtime.resolution.negative_text_mask import (
    guidance_masks as _guidance_masks, takes_encoder_mask as _takes_encoder_mask)
from neurobrix.core.runtime.resolution.negative_pooled_condition import negative_swaps as _negative_swaps
from neurobrix.triton import flux_video_conditioning as _fluxv
from neurobrix.triton import i2v_conditioning as _i2v
from neurobrix.triton import vace_control_conditioning as _vace
import neurobrix.triton.kernels.torch_interop as _torch_interop
import logging
import os
_log = logging.getLogger(__name__)


def _resolve_optional_port(variable_resolver: Any, port: str) -> Any:
    """Resolve a connection source port that may legitimately be absent.

    R30 mirror of pytorch/core/cfg/engine._resolve_optional_port (own copy - the
    two engines never share compute-path helpers). Returns the resolved
    value, or None when the resolver reports the port as not found
    (KeyError - the documented VariableResolver.get absence signal). Any
    OTHER failure propagates (ZERO FALLBACK, engine audit #2 2026-07-05
    - the former blanket `except: continue` could silently skip batching
    a port the denoiser consumes, feeding batch-1 conditioning to a
    batch-2 forward).
    """
    try:
        return variable_resolver.get(port)
    except KeyError:
        return None

if TYPE_CHECKING:
    from neurobrix.core.flow.base import FlowContext


class TritonCFGEngine(CFGSteps):
    """
    Unified Classifier-Free Guidance engine - triton mode.

    Handles:
    - Detection: the guidance cascade (scale from request or container, two passes under guidance_mode cfg)
    - Batching: [uncond, cond] concatenation for batch=2 execution
    - Sequential: 2x batch=1 for TP strategies
    - Application: the denoiser's declared cfg_formula (contract 2.2, `CFGSteps.apply_guidance`)
    - Variable management: save/restore encoder states

    ZERO TORCH: All tensor ops via NBXTensor.
    """

    @classmethod
    def from_topology(
        cls,
        ctx: 'FlowContext',
        execute_component_fn: Callable[[str, str], Any],
        extract_primary_output_fn: Callable[[str, Any], Any],
    ) -> 'TritonCFGEngine':
        """
        Create TritonCFGEngine from topology config cascade.

        The scale and the decision are the cascade's (`core.guidance_cascade`): the scale from the request, then
        the container's runtime/defaults.json; a diffusion loop runs its two passes when its denoisers'
        contract 2.2 `config.guidance_mode` is `cfg` (`embedded`: the scale is an input of one pass, prepared in
        triton/guidance_conditioning; `none`: one unguided pass).
        """
        vr = ctx.variable_resolver
        try:
            cli = vr.get("global.guidance_scale")
        except KeyError:
            cli = None
        vr = ctx.variable_resolver
        try:
            cli = vr.get("global.guidance_scale")
        except KeyError:
            cli = None
        try:
            cli2 = vr.get("global.guidance_scale_2")
        except KeyError:
            cli2 = None
        vr_res = getattr(vr, "resolved", None) or {}
        vr_defs = getattr(vr, "defaults", None) or {}
        exp_keys = getattr(vr, "explicit_keys", None)
        base_gs = vr_defs.get("guidance_scale", (ctx.pkg.defaults or {}).get("guidance_scale"))
        exp_cfg = ("global.guidance_scale" in exp_keys) if exp_keys is not None else (cli is not None and cli != base_gs)
        resolved_cfg = {
            "global.guidance_scale": cli,
            "global.guidance_scale_2": cli2,
            "global.guidance_mode": vr_res.get("global.guidance_mode"),
            "global.negative_prompt": vr_res.get("global.negative_prompt"),
            "_explicit_cfg": exp_cfg,
        }
        guidance_scale, do_cfg = guidance_cascade(
            ctx.pkg.topology, ctx.pkg.defaults, resolved_cfg, ctx.pkg.cache_path)
        if guidance_scale is None:
            from neurobrix.core.runtime_values import MissingRuntimeValue
            raise MissingRuntimeValue(
                f"'guidance_scale' is required to run this model and nothing declares it: container "
                f"{ctx.pkg.manifest.get('model_name') or '?'!r} has none in runtime/defaults.json and the "
                f"request states none. Declare it in the container, or pass it with the request.")

        guidance_scale_2 = None
        from neurobrix.core.cfg_steps import DIFFUSION_FLOW, guidance_mode_of, guidance_passes_of
        if (ctx.pkg.topology.get("flow") or {}).get("type") == DIFFUSION_FLOW and guidance_mode_of(ctx.pkg.cache_path, ctx.pkg.topology) == "cfg":
            from neurobrix.core.guidance_cascade import low_noise_guidance_scale
            guidance_scale_2 = low_noise_guidance_scale(ctx.pkg.topology, ctx.pkg.defaults, resolved_cfg)
            if guidance_scale_2 is not None:
                do_cfg = guidance_passes_of(
                    ctx.pkg.cache_path, ctx.pkg.topology, False, scales=(guidance_scale, guidance_scale_2)
                ) > 1

        mode = CFGMode.DISABLED if not do_cfg else CFGMode.BATCHED
        if do_cfg and os.environ.get("NBX_CFG_SEQUENTIAL") == "1":
            mode = CFGMode.SEQUENTIAL

        engine = cls(
            ctx=ctx,
            execute_component_fn=execute_component_fn,
            extract_primary_output_fn=extract_primary_output_fn,
            guidance_scale=guidance_scale,
            mode=mode,
            guidance_scale_2=guidance_scale_2,
        )

        return engine

    # =========================================================================
    # EXECUTION
    # =========================================================================

    @staticmethod
    def _cat_channel_dim(a, b):
        import nbxtensor
        return nbxtensor.cat([a, b], dim=1)

    def execute_component_with_cfg(
        self,
        comp_name: str,
        current_state,
        timestep,
        guidance_scale: float,
        image_pull=None, pag_scale: Optional[float] = None, pag_skip_spec=None, unguided_state=None,
    ) -> Dict[str, Tensor]:
        """Execute component with CFG: the [uncond, cond] batch, in one pass or - when the plan
        splits this component's guidance (`ExecutionPlan.cfg_split_components`) - one pass per
        branch. R30 mirror of pytorch/core/cfg/engine.py."""
        # Convert torch.Tensor → NBXTensor at boundary
        current_state = _torch_interop.torch_to_nbx(current_state)
        timestep = _torch_interop.torch_to_nbx(timestep)

        return self._execute_batched_cfg(
            comp_name, current_state, timestep, guidance_scale, image_pull,
            pag_scale=pag_scale, pag_skip_spec=pag_skip_spec, unguided_state=unguided_state,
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
        branch by branch (`replan.Restaged`): the batch the adopted plan does not price is never run again. R30 mirror
        of pytorch/core/cfg/engine.py."""
        def by_branch():
            # Every input staged is the concatenation of the branches on axis 0, so its parts are the branches' own.
            n = batched_timestep.shape[0]
            inputs = dict(batched)
            for _k in resolved:
                inputs[_k] = _torch_interop.torch_to_nbx(self._ctx.variable_resolver.resolved.get(_k))
            for _k in read:
                inputs[_k] = _torch_interop.torch_to_nbx(self._ctx.variable_resolver.get(_k))
            parts = []
            for branch in range(n):
                for _k, _t in inputs.items():
                    self._ctx.variable_resolver.set(_k, _branch_part(_t, branch, n))
                self._ctx.variable_resolver.loop_state[self._ctx.loop_id] = _branch_part(batched_timestep, branch, n)
                output = self._execute_component(comp_name, "cfg_cond" if branch == n - 1 else "cfg_uncond")
                parts.append(self._extract_primary_output(comp_name, output))
            return nt.cat(parts, dim=0)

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
        current_state: Tensor,
        timestep: Tensor,
        guidance_scale: float,
        image_pull=None, pag_scale: Optional[float] = None, pag_skip_spec=None, unguided_state=None,
    ) -> Dict[str, Tensor]:
        """Batched CFG: [uncond, cond] in a single forward pass; with `image_pull` (a denoiser its creator guides by the
        image too, `IterativeSteps._image_pull`) [blank, uncond, cond], blank being uncond told of no image."""
        n = 3 if (image_pull is not None or pag_scale is not None) else 2
        encoder_key = self._get_encoder_hidden_states_key()
        if encoder_key is None:
            raise RuntimeError(
                "ZERO FALLBACK: Cannot determine encoder_hidden_states variable.\n"
                "Check topology connections from pre_loop to loop components."
            )

        encoder_comp = encoder_key.split(".")[0]
        negative_key = f"{encoder_comp}.negative_hidden_state"

        pos_hidden = _torch_interop.torch_to_nbx(self._ctx.variable_resolver.get(encoder_key))
        neg_hidden = _torch_interop.torch_to_nbx(self._ctx.variable_resolver.get(negative_key))

        if neg_hidden is None:
            raise RuntimeError(
                "ZERO FALLBACK: CFG enabled but negative embeddings not found.\n"
                f"Expected '{negative_key}' - ensure pre_loop ran with CFG negative encoding."
            )

        state_key = self._ctx.pkg.topology.get("flow", {}).get("loop", {}).get("state_variable")
        if state_key is None:
            raise RuntimeError("ZERO FALLBACK: 'state_variable' not defined in topology.flow.loop.")

        # Get mask
        mask_var = "global.attention_mask" + encoder_comp.partition("text_encoder")[2]

        if pos_hidden.shape[1] != neg_hidden.shape[1]:
            raise RuntimeError(
                f"ZERO FALLBACK: pos/neg seq_len mismatch: pos={pos_hidden.shape[1]}, neg={neg_hidden.shape[1]}."
            )

        # Save originals
        orig_hidden = _torch_interop.torch_to_nbx(self._ctx.variable_resolver.get(encoder_key))
        orig_state = current_state
        orig_timestep = _torch_interop.torch_to_nbx(self._ctx.variable_resolver.loop_state.get(self._ctx.loop_id))

        # Batch inputs: [uncond, cond] - align dtypes before cat
        if hasattr(neg_hidden, 'dtype') and hasattr(pos_hidden, 'dtype') and neg_hidden.dtype != pos_hidden.dtype:
            neg_hidden = neg_hidden.to(pos_hidden.dtype)
        batched_hidden, batched_state = self._batch_guidance_tensors(
            neg_hidden, pos_hidden, current_state, unguided_state, n, pag_scale, nt.cat) if hasattr(current_state, 'dtype') else (
            nt.cat(([neg_hidden, pos_hidden, pos_hidden] if pag_scale is not None else [neg_hidden] * (n - 1) + [pos_hidden]), dim=0), current_state)

        # Batch mask: [uncond, cond], each row its own embedding's, where the denoiser reads one (refused by name
        # otherwise; `negative_text_mask.guidance_masks`). R30 mirror of pytorch/core/cfg/engine.py.
        batched_mask, pos_mask = None, None
        if _takes_encoder_mask(self._ctx.pkg.topology, comp_name):
            neg_mask, pos_mask = _guidance_masks(
                _torch_interop.torch_to_nbx(self._ctx.variable_resolver.get(mask_var)), pos_hidden,
                _torch_interop.torch_to_nbx(self._ctx.variable_resolver.get(f"{encoder_comp}.negative_attention_mask", None)),
                neg_hidden, encoder_comp, mask_var)
            if neg_mask.dtype != pos_mask.dtype:
                neg_mask = neg_mask.to(pos_mask.dtype)
            import numpy as _np
            _ones_fn = lambda m: Tensor.from_numpy(_np.ones(tuple(int(d) for d in m.shape), dtype=_np.int64), device=m.device.index).to(m.dtype)
            batched_mask = self._batch_guidance_masks(neg_mask, pos_mask, n, pag_scale, nt.cat, _ones_fn)

        # The state enters the denoiser at the dtype the denoiser computes in, whatever its text encoder's
        # (`FlowContext.compute_dtype`). R30 mirror of pytorch/core/cfg/engine.py.
        denoiser_dtype = self._ctx.compute_dtype(comp_name)
        if batched_state.nbx_dtype != denoiser_dtype:
            batched_state = batched_state.to(denoiser_dtype)

        # I2V channel-concat conditioning on the batched (uncond+cond) state: the
        # triton brick repeats the shared per-step-invariant condition to batch=2
        # and channel-concats it (16->36ch for Wan-I2V) before the denoiser. R30
        # mirror of pytorch/core/cfg/engine.py; inert when there is no condition (R23).
        _cond = self._ctx.variable_resolver.resolved.get(_i2v.CONDITION_VAR)
        if isinstance(_cond, Tensor):
            batched_state = _i2v.apply(batched_state, _cond,
                                       _i2v.condition_channel_dim(self._ctx, comp_name))

        # VACE control conditioning: control_hidden_states is a SEPARATE denoiser
        # input resolved by the global.<name> fallback (NOT in topology.connections),
        # so the connection-driven extra-input batching below cannot see it. Repeat
        # the batch-1 control to batch=2 to match the batched state; the per-layer
        # scale is batch-invariant. Restored after the forward. R30 mirror of
        # pytorch/core/cfg/engine.py; inert when absent (R23).
        _vace_ctrl = self._ctx.variable_resolver.resolved.get(_vace.CONTROL_VAR)
        _vace_restore = None
        if isinstance(_vace_ctrl, Tensor) and _vace_ctrl.shape[0] == 1:
            _vace_restore = _vace_ctrl
            self._ctx.variable_resolver.set(
                _vace.CONTROL_VAR, _vace.batch_for_cfg(_vace_ctrl))

        # Batch every OTHER shared conditioning input the denoiser consumes to
        # batch=2 (e.g. Wan-I2V encoder_hidden_states_image from the CLIP image
        # encoder): the vendor passes the SAME image embeds to both cond/uncond,
        # so in batched mode it must be repeated [v, v] to match the batch=2
        # hidden_states (the denoiser concats image+text conditioning and would
        # mismatch the batch otherwise). Restored after. R30 mirror of core CFG.
        extra_restore: Dict[str, Tensor] = {}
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
            # below; real resolver failures (and _ensure_nbx boundary-
            # conversion errors) propagate (ZERO FALLBACK).
            _raw = _resolve_optional_port(self._ctx.variable_resolver, from_port)
            _v = _torch_interop.torch_to_nbx(_raw)
            if isinstance(_v, Tensor) and _v.dim() >= 1 and _v.shape[0] == 1:
                extra_restore[from_port] = _v
                _neg = _torch_interop.torch_to_nbx(_negatives[from_port]) if from_port in _negatives else _v
                _blank = [nt.zeros_like(_v) if from_port == _fluxv.COND_VAR else _neg] * (n - 2)
                self._ctx.variable_resolver.set(from_port, nt.cat([*_blank, _neg, _v], dim=0))

        # Batch timestep
        if timestep.dim() == 0:
            timestep = timestep.unsqueeze(0)
        # The timestep keeps the scheduler's dtype: the TritonDtypeEngine decides its width at the
        # component's entry (`_target_dtype_for_input`); cast here to the state's dtype, a wide
        # timestep entered a bf16 component as bf16 (777 → 776, Allegro's halo, 2026-10-18).
        batched_timestep = timestep.expand(n)

        # Set batched inputs
        self._ctx.variable_resolver.set(encoder_key, batched_hidden)
        self._ctx.variable_resolver.set(state_key, batched_state)
        if batched_mask is not None:
            self._ctx.variable_resolver.set("global.encoder_attention_mask", batched_mask)
        self._ctx.variable_resolver.loop_state[self._ctx.loop_id] = batched_timestep

        batched = {encoder_key: batched_hidden, state_key: batched_state}
        self._stage_pag_skip(batched, pag_skip_spec, lambda a: Tensor.from_numpy(a, device=batched_state.device.index))
        if batched_mask is not None:
            batched["global.encoder_attention_mask"] = batched_mask
        noise_pred_batched = self._guidance_pass(comp_name, batched, batched_timestep,
                                                 [_vace.CONTROL_VAR] if _vace_restore is not None else [], list(extra_restore))

        # CFG in float32 for stability
        if noise_pred_batched.nbx_dtype != DType.float32:
            noise_pred_batched = noise_pred_batched.to(DType.float32)

        # Pre-combine batch=2 capture (NBX_DUMP_CFG_BATCH): raw transformer
        # output BEFORE the CFG combine, [2, ...] = [uncond; cond]. R30 mirror of
        # pytorch/core/cfg/engine.py, saved as numpy .npz (R33 forbids torch.save here).
        # Gated, zero-overhead when off. Distinguishes a per-branch transformer
        # divergence from CFG-combine amplification (the combine here is fp32).
        import os as _os_cfgb
        _cfgb = _os_cfgb.environ.get("NBX_DUMP_CFG_BATCH")
        if _cfgb:
            import numpy as _np_cfgb
            _arr = noise_pred_batched.float().numpy() if hasattr(noise_pred_batched, "numpy") else None
            if _arr is not None:
                _np_cfgb.savez(_cfgb if _cfgb.endswith(".npz") else _cfgb + ".npz",
                               noise_pred_batched=_arr)
                _log.debug(f"[CFG-BATCH-DUMP-TRITON] shape={tuple(noise_pred_batched.shape)} -> {_cfgb}")

        pull = None if image_pull is None else Tensor.from_numpy(
            image_pull.reshape(1, -1, 1), device=noise_pred_batched.device.index)
        _, _, noise_pred = self.combined_passes(
            comp_name, [_branch_part(noise_pred_batched, k, n) for k in range(n)], guidance_scale, pull, pag_scale=pag_scale)

        if DEBUG: _log.debug(f"[CFG] guidance={guidance_scale} (triton)")

        # Restore originals
        self._ctx.variable_resolver.set(encoder_key, orig_hidden)
        self._ctx.variable_resolver.set(state_key, orig_state)
        if batched_mask is not None:
            self._ctx.variable_resolver.set("global.encoder_attention_mask", pos_mask)
        self._ctx.variable_resolver.loop_state[self._ctx.loop_id] = orig_timestep
        for _k, _v in extra_restore.items():
            self._ctx.variable_resolver.set(_k, _v)
        if _vace_restore is not None:
            self._ctx.variable_resolver.set(_vace.CONTROL_VAR, _vace_restore)

        # Persist the post-CFG noise_pred as the component's effective
        # output. Without this, RuntimeExecutor.store_component_outputs
        # (core/runtime/resolution/output_extractor.py:115) has already
        # written the RAW batch=2 transformer forward-pass output into
        # `variable_resolver.resolved[f"{comp_name}.output_0"]` during
        # the batched `_execute_component` call above, and that raw
        # batched tensor will be what any downstream connection
        # (typically `transformer.output_0 -> vae.z` in diffusion
        # topologies) resolves to - propagating the CFG batch all the
        # way to the VAE decoder and yielding `(2*B, C, H, W)` images
        # (Sana: incoherent; PixArt-Alpha/Sigma: silently doubled,
        # saved by uncond/cond convergence at low timesteps but still
        # wrong). Overwriting with `noise_pred` puts the effective
        # batch=1 guidance output in place for post-loop resolution.
        self._ctx.variable_resolver.resolved[f"{comp_name}.output_0"] = noise_pred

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
        for conn in connections:
            from_port = conn.get("from", "")
            to_port = conn.get("to", "")
            if "." in from_port and "." in to_port:
                from_comp = from_port.split(".")[0]
                to_comp, to_input = to_port.split(".", 1)
                if from_comp in pre_loop and to_comp in loop_components:
                    ti = to_input.lower()
                    if "hidden_state" in ti and "image" not in ti:
                        return from_port
        # Pass 1b (R30 mirror of pytorch/core/cfg/engine.py): a FLUX/MMDiT denoiser NAMES
        # its text-condition input `txt` (not `*hidden_state`), so Pass 1 misses
        # it. Fall back to the OUTPUT side: a pre_loop text-encoder whose
        # `*_hidden_state` output feeds a loop component is the text condition.
        # The pooled vector condition (CLIP pooler_output -> y_vec) has no
        # `hidden_state` in its from-port and the image condition is excluded, so
        # only the real text condition is picked. Byte-identical for models that
        # name the input `encoder_hidden_states` (Pass 1 returns first).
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
        # Pass 2 (lockstep with pytorch/core/cfg/engine.py): global.encoder_hidden_state* indirection.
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


# =============================================================================
# MODULE-LEVEL HELPERS
# =============================================================================

def _branch_part(t: Tensor, branch: int, n: int) -> Tensor:
    """Branch `branch` of a tensor holding the `n` guidance branches on axis 0."""
    part = t.shape[0] // n
    return t.narrow(0, branch * part, part)
