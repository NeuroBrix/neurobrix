"""Pure-Python specification and coordinate-grid builders for guidance-embedding denoisers.

Handles txt_ids / img_ids coordinate grids and guidance-embedding component lookup
(FLUX.1 / Flex.1 / FLUX.2 style denoisers). Zero torch or nbxtensor dependency.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurobrix.core.cfg_steps import guidance_embedding_component


def txt_ids_carry_a_sequence_axis(shape: Any) -> bool:
    """Whether the declared text-id width holds a text-sequence axis beyond (t, h, w).

    Four channels carry L in the last channel (FLUX.2 convention); three channels are
    all zeros for every text token (FLUX.1 / Flex.1 convention).
    """
    return int(shape[-1]) >= 4


def resolve_guidance_embedding_spec(topology: Dict[str, Any]) -> Optional[Tuple[str, List[str], Dict[str, Any]]]:
    """Return (comp_name, comp_inputs, comp_shapes) for a guidance-embedding denoiser, else None."""
    comp_name = guidance_embedding_component(topology)
    if comp_name is None:
        return None
    comp_data = topology.get("components", {}).get(comp_name, {})
    comp_inputs = comp_data.get("interface", {}).get("inputs", []) or []
    comp_shapes = comp_data.get("shapes", {}) or {}
    return comp_name, comp_inputs, comp_shapes


def build_txt_ids_array(shape: Any) -> np.ndarray:
    """Build the int64 txt_ids coordinate array for a declared txt_ids shape."""
    arr = np.zeros(tuple(int(d) for d in shape), dtype=np.int64)
    if txt_ids_carry_a_sequence_axis(shape):
        if len(shape) == 3:
            arr[0, :, -1] = np.arange(int(shape[1]), dtype=np.int64)
        else:
            arr[:, -1] = np.arange(int(shape[0]), dtype=np.int64)
    return arr


def build_img_ids_array(
    img_shape: Any,
    comp_shapes: Dict[str, Any],
    latent_h_rt: Any,
    latent_w_rt: Any,
) -> np.ndarray:
    """Build the float32 img_ids coordinate grid matching the request latent patch grid."""
    if len(img_shape) == 3:
        n_dims = int(img_shape[2])
    else:
        n_dims = int(img_shape[1]) if len(img_shape) > 1 else 3

    comp_hs_shape = comp_shapes.get("hidden_states", [])
    packing = len(comp_hs_shape) == 3
    if latent_h_rt is None or latent_w_rt is None or not packing:
        raise RuntimeError(
            "ZERO FALLBACK: the FLUX image position ids need the request latent "
            f"height and width (got latent_height={latent_h_rt!r}, "
            f"latent_width={latent_w_rt!r}, packing={packing}); a square grid guessed "
            "from the token count is wrong for every non-square request"
        )
    latent_h = int(latent_h_rt) // 2
    latent_w = int(latent_w_rt) // 2

    ids = np.zeros((latent_h, latent_w, n_dims), dtype=np.float32)
    for row in range(latent_h):
        ids[row, :, 1] = row
    if n_dims > 2:
        for col in range(latent_w):
            ids[:, col, 2] = col

    if len(img_shape) == 3:
        return ids.reshape(1, -1, n_dims)
    return ids.reshape(-1, n_dims)
