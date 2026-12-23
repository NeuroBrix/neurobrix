"""Triton-branch VACE control conditioning (Tensor, R33-pure).

TRITON-side mirror of the compiled brick
`pytorch/core/runtime/resolution/vace_control_conditioning.py`. Same SEMANTICS, but it
lives entirely in the triton branch and computes end-to-end with Tensor - no
torch, no `F.*`, no reach into `core/` compute (Hocine Benkelaya's architecture invariant:
the two branches are separate; this is the R30 mirror).

WanVACE feeds the denoiser two extra inputs each step:
  * control_hidden_states  = cat([inactive_latent(16), reactive_latent(16),
    reshaped_mask(64)], dim=1) - 96 channels.
  * control_hidden_states_scale = ones(len(vace_layers)).

All-generate path (zeros control clip, all-white mask): inactive == reactive ==
encode(0) and the reshaped mask is all-ones, so one vae_encoder pass suffices and
both 16-channel halves are equal. Built once (step-invariant); the triton flow
stores them as globals the InputResolver binds; the triton CFG engine repeats the
control to batch=2 (the scale is batch-invariant).

Allowed imports: Tensor + triton device glue (R33), numpy for host-side
per-channel stats / mask (R34 CPU glue), and the shared registry-flag / profile
readers (data-driven config, not compute).
"""

import nbxtensor
from typing import Any, Optional

import numpy as np

from nbxtensor import DType, Tensor
from neurobrix.core.runtime.resolution.vace_spec import SPEC_KEYS, conditioning_spec  # noqa: F401
from neurobrix.core.runtime.resolution.i2v_spec import vae_latent_stats
from neurobrix.triton.i2v_conditioning import _to_channels_first
import logging
_log = logging.getLogger(__name__)

CONTROL_VAR = "global.control_hidden_states"
SCALE_VAR = "global.control_hidden_states_scale"
MASK_VAR = "global.vace_pixel_mask"


def build_control(ctx: Any, spec: dict, encode_ref_fn: Any = None) -> Optional[Tensor]:
    """Build control_hidden_states = cat([inactive, reactive, mask], dim=1) as the vendor does.

    R30 mirror of the compiled brick: the vae_encoder encoded the CLI's pair (batch 0 =
    ``V * (1 - M)``, batch 1 = ``V * M``); both are normalized as the vendor normalizes and the
    pixel mask ``global.vace_pixel_mask`` is folded into the mask channels on the latent grid
    (image_dsp.vace_fold_mask_np, numpy). Returns None if the vae_encoder output is not yet
    resolved.
    """
    from neurobrix.core.module.vision.image_dsp import vace_fold_mask_np

    cond_comp = spec["condition_component"]
    res = ctx.variable_resolver.resolved
    latent = res.get(f"{cond_comp}.output_0")
    if latent is None:
        latent = res.get(f"{cond_comp}.output")
    if not isinstance(latent, Tensor):
        return None
    pixel_mask = res.get(MASK_VAR)
    if pixel_mask is None:
        raise RuntimeError(f"ZERO FALLBACK: VACE control needs {MASK_VAR}, the pixel mask the CLI builds")

    mean, std, latent_channels = vae_latent_stats(ctx, spec["condition_component"])
    latent = _to_channels_first(latent, latent_channels).float()
    if latent.shape[0] != 2:
        raise RuntimeError(
            f"ZERO FALLBACK: the VACE control encoder must see the (inactive, reactive) pair on its "
            f"batch axis, got batch {latent.shape[0]}")
    dev_idx = latent.device.index
    b, _c, lt, lh, lw = latent.shape

    # Normalize as the vendor: (x - mean) * (1/std). Pre-broadcast the per-channel
    # stats to the full latent shape in numpy so the Tensor elementwise kernels
    # run same-shape (no broadcast dependency) - same discipline as the i2v brick.
    if mean is not None and std is not None:
        shape = (b, latent_channels, lt, lh, lw)
        mean_full = np.ascontiguousarray(
            np.broadcast_to(np.asarray(mean, np.float32).reshape(1, -1, 1, 1, 1), shape))
        inv_std_full = np.ascontiguousarray(
            np.broadcast_to((1.0 / np.asarray(std, np.float32)).reshape(1, -1, 1, 1, 1), shape))
        mean_t = Tensor.from_numpy(mean_full, device=dev_idx)
        latent = (latent - mean_t) * Tensor.from_numpy(inv_std_full, device=dev_idx)

    video_latents = nbxtensor.cat(
        [latent.narrow(0, 0, 1).contiguous(), latent.narrow(0, 1, 1).contiguous()], dim=1)
    pm = pixel_mask.numpy() if isinstance(pixel_mask, Tensor) else np.asarray(pixel_mask)
    mask_t = Tensor.from_numpy(vace_fold_mask_np(pm, lt, lh, lw, int(spec["mask_channels"])), device=dev_idx)
    ref_images = res.get("global.vace_reference_images")
    if ref_images:
        if encode_ref_fn is None:
            raise RuntimeError("ZERO FALLBACK: VACE reference_images require encode_ref_fn to encode each reference frame alone.")
        ref_latents = []
        for ref_arr in ref_images:
            rz = _to_channels_first(encode_ref_fn(cond_comp, ref_arr), latent_channels).float()
            if mean is not None and std is not None:
                rshape = tuple(int(d) for d in rz.shape)
                rm = Tensor.from_numpy(np.ascontiguousarray(np.broadcast_to(np.asarray(mean, np.float32).reshape(1, -1, 1, 1, 1), rshape)), device=dev_idx)
                rs = Tensor.from_numpy(np.ascontiguousarray(np.broadcast_to((1.0 / np.asarray(std, np.float32)).reshape(1, -1, 1, 1, 1), rshape)), device=dev_idx)
                rz = (rz - rm) * rs
            zeros_r = Tensor.from_numpy(np.zeros(tuple(int(d) for d in rz.shape), dtype=np.float32), device=dev_idx)
            ref_latents.append(nbxtensor.cat([rz, zeros_r], dim=1))
        video_latents = nbxtensor.cat(ref_latents + [video_latents], dim=2)
        zero_mask = Tensor.from_numpy(np.zeros((1, int(spec["mask_channels"]), len(ref_latents), lh, lw), dtype=np.float32), device=dev_idx)
        mask_t = nbxtensor.cat([zero_mask, mask_t], dim=2)
    control = nbxtensor.cat([video_latents, mask_t], dim=1)  # [1, 2*z_dim+mask_ch, ...]

    import os as _os
    if _os.environ.get("NBX_DIAG_VACE") == "1":
        _ln = latent.to(DType.float32) if latent.nbx_dtype != DType.float32 else latent
        _ln_np = _ln.numpy()
        _log.debug(f"   [NBX-DIAG-VACE-TRITON] vae_latent shape={list(latent.shape)} "
                   f"norm mean={float(_ln_np.mean()):.3f} std={float(_ln_np.std()):.3f} | "
                   f"control shape={list(control.shape)} "
                   f"(expect C={2 * latent_channels + int(spec['mask_channels'])})")
    return control


def build_scale(spec: dict, dev_idx: int, scale: float) -> Tensor:
    """control_hidden_states_scale = full(len(vace_layers), scale) as Tensor (Amendment 63 section 2)."""
    import os as _os
    # Diagnostic (default-off, zero impact when unset): NBX_VACE_SCALE_ZERO=1
    # forces the per-layer injection scale to zeros, so the vace-block "hints"
    # are not injected into the main hidden - the VACE forward collapses to its
    # pure T2V base (coherent in triton). A differential to localize the triton
    # vace GRAY degeneracy: coherent at scale=0 => bug is in the vace-block
    # hints / injection; still gray => bug is in the main path's response to
    # the vace inputs (e.g. patch-embedding side effect).
    if _os.environ.get("NBX_VACE_SCALE_ZERO") == "1":
        _log.debug("   [NBX-VACE-SCALE] forced to ZEROS (NBX_VACE_SCALE_ZERO=1) - "
                   "vace injection disabled (pure-T2V differential)")
        return Tensor.from_numpy(np.zeros((len(spec["vace_layers"]),), dtype=np.float32), device=dev_idx)
    return Tensor.from_numpy(np.full((len(spec["vace_layers"]),), float(scale), dtype=np.float32), device=dev_idx)


def batch_for_cfg(control: Tensor) -> Tensor:
    """Repeat the batch-1 control to batch=2 for the batched CFG forward.

    Shared across CFG cond/uncond (the vendor passes the SAME tensor to both), so
    in batched mode it is repeated [c, c] to match the batch=2 hidden_states.
    """
    if control.shape[0] == 1:
        return nbxtensor.cat([control, control], dim=0)
    return control
