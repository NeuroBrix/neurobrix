"""List-batched denoiser I/O & flow-matching step convention (NextDiT / Lumina2 / Z-Image).

The PyTorch branch's copy, on torch tensors (the Triton branch has its own).

100 % data-driven — zero model-name branching:
1. `list_batched_spec(ctx, comp_name)` inspects the denoiser graph / topology inputs
   for dot-indexed list slots (`x.0`, `x.1`, ..., `cap_feats.0`, `cap_feats.1`, ...).
   Returns None for every standard batched denoiser (Flux, SD3, SDXL, Wan, Sana, ...).
2. `flow_step_convention(ctx, comp_name, driver, list_spec)` resolves the denoiser
   timestep transform (`invert_model_timestep`: t_model = 1.0 - sigma), velocity sign
   (`velocity_sign`: -1.0 or +1.0), and CFG formula (`pos_plus_scale_diff` vs `standard`)
   from explicit container declarations first, then from the structural NextDiT +
   FlowEuler(invert_sigmas=False) contract.
3. `trim_caption_embedding`, `build_list_batched_passes`, `unpack_list_batched_output`
   handle unbatched `[C, 1, H, W]` state slices, mask-trimmed `[L_i, D]` captions,
   1-slot or 2-slot graphs, with or without CFG, and output reassembly to `[B, C, H, W]`.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import torch

from neurobrix.core.runtime.resolution.list_batched_denoiser import prepare_state_slot  # this file's pure names: one object, shared state


def _repeat_timestep(timestep: Any, count: int, state: Any = None) -> torch.Tensor:
    """A 1D `[count]` timestep tensor from a scalar or `[1]` tensor timestep, or from a number on `state`'s device."""
    if isinstance(timestep, torch.Tensor):
        t1 = timestep.reshape(1) if timestep.dim() == 0 else timestep.reshape(-1)[:1]
        return t1 if count == 1 else t1.repeat(count)
    if isinstance(state, torch.Tensor):
        return torch.full((count,), float(timestep), dtype=torch.float32, device=state.device)
    raise RuntimeError(
        "ZERO FALLBACK: _repeat_timestep requires a tensor timestep or tensor state to determine backend."
    )


def build_list_batched_passes(
    state: Any,
    timestep: Any,
    pos_caps: List[Any],
    neg_caps: Optional[List[Any]],
    spec: Dict[str, Any],
    do_cfg: bool,
) -> List[Tuple[Dict[str, Any], Any]]:
    """Build one or two denoiser call input dicts for a list-batched denoiser.

    Returns a list of `(staged_inputs, pass_timestep)` pairs:
      - slot_count == 2, do_cfg == True:  1 pass with slot 0 = pos, slot 1 = neg
      - slot_count == 2, do_cfg == False: 1 pass with slot 0 = slot 1 = pos
      - slot_count == 1, do_cfg == False: 1 pass with slot 0 = pos
      - slot_count == 1, do_cfg == True:  2 passes (pass 0 = pos, pass 1 = neg)
    """
    state_prefix = spec["state_prefix"]
    cond_prefix = spec.get("cond_prefix")
    slot_count = int(spec["slot_count"])
    frame_axis = spec.get("frame_axis")
    ts_input = spec.get("timestep_input")

    if len(state.shape) < 4:
        raise RuntimeError(
            f"ZERO FALLBACK: list-batched denoiser expects 4D batched state [B, C, H, W], got {tuple(state.shape)}."
        )
    batch = int(state.shape[0])
    if batch != 1:
        raise RuntimeError(
            f"ZERO FALLBACK: list-batched denoiser currently supports batch=1, got batch={batch}."
        )

    state_item = prepare_state_slot(state.narrow(0, 0, 1).squeeze(0), frame_axis)
    pos_cap = pos_caps[0] if pos_caps else None
    neg_cap = neg_caps[0] if (do_cfg and neg_caps) else None

    def _pack_slots(caps_for_slots: List[Any]) -> Tuple[Dict[str, Any], Any]:
        pass_t = _repeat_timestep(timestep, slot_count, state=state)
        staged: Dict[str, Any] = {}
        for idx in range(slot_count):
            staged[f"{state_prefix}.{idx}"] = state_item
            if cond_prefix is not None and caps_for_slots[idx] is not None:
                staged[f"{cond_prefix}.{idx}"] = caps_for_slots[idx]
        if ts_input:
            staged[ts_input] = pass_t
        return staged, pass_t

    if do_cfg:
        if slot_count >= 2:
            slots = [pos_cap, neg_cap] + [pos_cap] * (slot_count - 2)
            return [_pack_slots(slots)]
        # slot_count == 1 -> sequential CFG (pos pass, then neg pass)
        return [_pack_slots([pos_cap]), _pack_slots([neg_cap])]

    # Non-CFG: duplicate slot 0 into any extra slots required by a multi-slot graph
    return [_pack_slots([pos_cap] * slot_count)]
