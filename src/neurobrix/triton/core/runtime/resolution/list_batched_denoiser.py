"""List-batched denoiser I/O & flow-matching step convention (NextDiT / Lumina2 / Z-Image).

Pure, torch-free brick (R33): works identically on torch.Tensor (compiled branch)
and NBXTensor (Triton branch) through their shared tensor methods (`narrow`,
`unsqueeze`, `squeeze`, `contiguous`, `__neg__`, `__mul__`, `__add__`, `__sub__`).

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
from neurobrix.core.runtime.resolution.list_batched_denoiser import nbx_device_arg, prepare_state_slot  # this file's pure names: one object, shared state


def is_nbx_tensor(t: Any) -> bool:
    from nbxtensor import Tensor
    return isinstance(t, Tensor)


def _nbx_from_numpy(arr: Any, reference_tensor: Any) -> Any:
    """Construct a Tensor on `reference_tensor`'s device without importing torch."""
    dev = nbx_device_arg(reference_tensor)
    cls = type(reference_tensor)
    if hasattr(cls, "from_numpy"):
        return cls.from_numpy(arr, device=dev)
    from nbxtensor import Tensor
    return Tensor.from_numpy(arr, device=dev)


def _repeat_timestep(timestep: Any, count: int, state: Any = None) -> Any:
    """Produce a 1D `[count]` timestep tensor from a scalar or `[1]` tensor."""
    if is_nbx_tensor(timestep):
        t1 = (
            timestep.unsqueeze(0)
            if len(timestep.shape) == 0
            else (timestep if int(timestep.shape[0]) == 1 else timestep.narrow(0, 0, 1))
        )
        if count == 1:
            return t1
        if hasattr(t1, "repeat"):
            return t1.repeat(count)
        import numpy as np
        arr = np.repeat(np.asarray(t1.numpy(), dtype=np.float32).reshape(1), count)
        return _nbx_from_numpy(arr, timestep)

    if hasattr(timestep, "reshape") and hasattr(timestep, "repeat"):
        t1 = timestep.reshape(1) if len(timestep.shape) == 0 else timestep.reshape(-1)[:1]
        return t1 if count == 1 else t1.repeat(count)

    if is_nbx_tensor(state):
        import numpy as np
        arr = np.full((count,), float(timestep), dtype=np.float32)
        return _nbx_from_numpy(arr, state)

    if hasattr(state, "new_full"):
        if hasattr(state, "new_empty"):
            return state.new_empty(0).float().new_full((count,), float(timestep))
        return state.new_full((count,), float(timestep))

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


def _mask_to_bool_numpy(mask_row: Any) -> Any:
    """Convert a 1D mask (NBXTensor or numpy/sequence) to a 1D bool ndarray."""
    import numpy as np
    from nbxtensor import Tensor
    arr = mask_row.numpy() if isinstance(mask_row, Tensor) else np.asarray(mask_row)
    return np.asarray(arr).astype(bool).reshape(-1)


def _mask_active_span(mask_row: Any) -> Tuple[int, int, bool]:
    """Return (start, length, is_contiguous) of non-zero entries in a 1D mask."""
    arr_bool = _mask_to_bool_numpy(mask_row)
    nz = [int(i) for i, v in enumerate(arr_bool) if v]
    if not nz:
        return 0, 0, True
    start, end = nz[0], nz[-1] + 1
    return start, end - start, (end - start == len(nz))


def trim_caption_embedding(emb: Any, mask: Optional[Any] = None) -> List[Any]:
    """Convert batched `[B, L_pad, D]` (or unbatched `[L_pad, D]`) embeddings into a
    list of unbatched `[L_i, D]` NBXTensors with padding tokens stripped via `mask`."""
    if emb is None:
        return []
    if len(emb.shape) == 2:
        items = [emb]
        masks = [mask] if mask is not None else [None]
    else:
        batch = int(emb.shape[0])
        items = [emb.narrow(0, i, 1).squeeze(0) for i in range(batch)]
        if mask is not None and len(getattr(mask, "shape", ())) >= 2:
            if hasattr(mask, "narrow"):
                masks = [mask.narrow(0, i, 1).squeeze(0) for i in range(batch)]
            else:
                masks = [mask[i] for i in range(batch)]
        else:
            masks = [mask for _ in range(batch)]

    trimmed: List[Any] = []
    for row, m in zip(items, masks):
        if m is None:
            trimmed.append(row.contiguous())
            continue
        start, length, contiguous = _mask_active_span(m)
        if not contiguous:
            raise RuntimeError(
                "ZERO FALLBACK: non-contiguous attention_mask cannot be trimmed with narrow() on Tensor."
            )
        if length == 0:
            trimmed.append(row.narrow(0, 0, 1).contiguous())
        else:
            trimmed.append(row.narrow(0, start, length).contiguous())
    return trimmed
