"""Pure-Python specification and coordinate-grid builders for guidance-embedding denoisers.

Handles txt_ids / img_ids coordinate grids and guidance-embedding component lookup
from the container's `config.latent_packing` contract. Zero torch or nbxtensor dependency.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.cfg_steps import guidance_embedding_component
from neurobrix.core.runtime.resolution.packed_latent_spec import POS_ID_LAYOUTS, latent_packing_spec

# The denoiser input that carries the text states the text position ids pair with, token for token
# (diffusers `FluxTransformer2DModel.forward(encoder_hidden_states, txt_ids, ...)`).
TEXT_STATES_INPUT = "encoder_hidden_states"


def txt_ids_carry_a_sequence_axis(packing: Optional[Dict[str, Any]]) -> bool:
    """Whether the declared `config.latent_packing.pos_id_layout` carries a text-sequence axis."""
    layout = packing.get("pos_id_layout") if isinstance(packing, dict) else None
    if layout not in POS_ID_LAYOUTS:
        raise RuntimeError(
            f"ZERO FALLBACK: config.latent_packing.pos_id_layout must be in {POS_ID_LAYOUTS}, got {layout!r}."
        )
    return layout == "txt_ids_4ch_sequence"


def resolve_guidance_embedding_spec(topology: Dict[str, Any]) -> Optional[Tuple[str, List[str], Dict[str, Any]]]:
    """Return (comp_name, comp_inputs, comp_shapes) for a guidance-embedding denoiser, else None."""
    comp_name = guidance_embedding_component(topology)
    if comp_name is None:
        return None
    comp_data = topology.get("components", {}).get(comp_name, {})
    comp_inputs = comp_data.get("interface", {}).get("inputs", []) or []
    comp_shapes = comp_data.get("shapes", {}) or {}
    return comp_name, comp_inputs, comp_shapes


def guidance_latent_packing(pkg: Any) -> Optional[Dict[str, Any]]:
    """The `config.latent_packing` of the package's guidance-embedding denoiser, None when it declares none."""
    spec = resolve_guidance_embedding_spec(pkg.topology)
    if spec is None:
        return None
    return latent_packing_spec(pkg.cache_path, [spec[0]], pkg.manifest.get("model_name"))


def build_txt_ids_array(shape: Any, packing: Optional[Dict[str, Any]]) -> np.ndarray:
    """Build the int64 txt_ids coordinate array for a txt_ids shape and latent_packing contract."""
    arr = np.zeros(tuple(int(d) for d in shape), dtype=np.int64)
    if txt_ids_carry_a_sequence_axis(packing):
        if len(shape) == 3:
            arr[:, :, -1] = np.arange(int(shape[1]), dtype=np.int64)
        else:
            arr[:, -1] = np.arange(int(shape[0]), dtype=np.int64)
    return arr


def text_states_sources(topology: Dict[str, Any], comp_name: str) -> List[str]:
    """The variables `topology.connections` binds to `<comp_name>.encoder_hidden_states`, in their order."""
    target = f"{comp_name}.{TEXT_STATES_INPUT}"
    sources = [str(c["from"]) for c in topology.get("connections") or [] if c.get("to") == target and c.get("from")]
    if not sources:
        raise RuntimeError(
            f"ZERO FALLBACK: topology.connections binds nothing to '{target}': the text position ids "
            "of a guidance-embedding denoiser are sized on the text states it reads."
        )
    return sources


def txt_ids_shape(declared_rank: int, states_shape: Sequence[int], packing: Optional[Dict[str, Any]]) -> Tuple[int, ...]:
    """The txt_ids shape for text states of shape [B, L, H]: [L, n] at rank 2, [B, L, n] at rank 3.

    n is the width `config.latent_packing.pos_id_layout` declares (3 or 4); L is the run's text length, never the
    build-time stimulus of `topology.components.<c>.shapes`."""
    n_dims = 4 if txt_ids_carry_a_sequence_axis(packing) else 3
    if len(states_shape) != 3:
        raise RuntimeError(
            f"ZERO FALLBACK: the text states a guidance-embedding denoiser reads are [B, L, H], got shape {list(states_shape)}."
        )
    batch, seq = int(states_shape[0]), int(states_shape[1])
    if declared_rank == 2:
        return (seq, n_dims)
    if declared_rank == 3:
        return (batch, seq, n_dims)
    raise RuntimeError(f"ZERO FALLBACK: the denoiser's txt_ids input has rank 2 or 3, got rank {declared_rank}.")


def text_position_ids(topology: Dict[str, Any], packing: Optional[Dict[str, Any]], resolver: Any) -> Optional[np.ndarray]:
    """After the pre-loop: the txt_ids array of a guidance-embedding denoiser, sized on the text states it reads.

    None when the topology declares no guidance-embedding denoiser or it takes no txt_ids. The topology gives the
    connection and the input's rank only; the length is the states' own (`resolver` holds the pre-loop outputs)."""
    spec = resolve_guidance_embedding_spec(topology)
    if spec is None or "txt_ids" not in spec[1]:
        return None
    comp_name, _inputs, comp_shapes = spec
    if "txt_ids" not in comp_shapes:
        raise RuntimeError(f"ZERO FALLBACK: topology.components.{comp_name}.shapes names no txt_ids: its rank is unknown.")
    sources = text_states_sources(topology, comp_name)
    states = next((v for v in (resolver.get(s, default=None) for s in sources) if v is not None), None)
    if states is None:
        raise RuntimeError(
            f"ZERO FALLBACK: none of {sources} (bound to {comp_name}.{TEXT_STATES_INPUT}) is resolved after the "
            "pre-loop: the text position ids need the text states' length."
        )
    shape = txt_ids_shape(len(comp_shapes["txt_ids"]), tuple(states.shape), packing)
    return build_txt_ids_array(shape, packing)


def img_ids_shape(declared_shape: Sequence[int], tokens: int) -> Tuple[int, ...]:
    """The img_ids shape for `tokens` packed image tokens: [tokens, n] at rank 2, [1, tokens, n] at rank 3.

    Rank and width n are the denoiser input's own; the length is the request's, never the build's. The run builds its
    ids with it (`build_img_ids_array`) and the plan binds the graph with it (`FlowBindings.packed_denoiser_inputs`)."""
    if len(declared_shape) == 3:
        return (1, int(tokens), int(declared_shape[2]))
    return (int(tokens), int(declared_shape[1]) if len(declared_shape) > 1 else 3)


def packed_position_ids_shapes(
    declared: Dict[str, Sequence[int]],
    tokens: int,
    states_shape: Optional[Sequence[int]],
    packing: Optional[Dict[str, Any]],
) -> Dict[str, List[int]]:
    """{`img_ids` / `txt_ids`: shape} of the position ids the run synthesizes for a denoiser of a packed 4D latent,
    among its `declared` inputs {name: build shape}: one image id per packed token, one text id per token of the text
    states `states_shape` ([B, L, H]). A denoiser that takes neither gets none."""
    out: Dict[str, List[int]] = {}
    if "img_ids" in declared:
        out["img_ids"] = list(img_ids_shape(declared["img_ids"], tokens))
    if "txt_ids" in declared:
        if states_shape is None:
            raise RuntimeError(
                f"ZERO FALLBACK: the denoiser takes txt_ids and no pre-loop text encoder gives the length of its "
                f"{TEXT_STATES_INPUT!r}: the text position ids are sized on the text states, never on the build's."
            )
        out["txt_ids"] = list(txt_ids_shape(len(declared["txt_ids"]), states_shape, packing))
    return out


def build_img_ids_array(
    img_shape: Any,
    packing: Optional[Dict[str, Any]],
    latent_h_rt: Any,
    latent_w_rt: Any,
) -> np.ndarray:
    """Build the float32 img_ids coordinate grid matching the request latent patch grid."""
    is_packed = isinstance(packing, dict) and bool(packing.get("packed"))
    if latent_h_rt is None or latent_w_rt is None or not is_packed:
        raise RuntimeError(
            "ZERO FALLBACK: packed image position ids need the request latent "
            f"height and width and config.latent_packing.packed=true (got latent_height={latent_h_rt!r}, "
            f"latent_width={latent_w_rt!r}, packing={packing!r}); a square grid guessed "
            "from the token count is wrong for every non-square request"
        )
    patch_size = int(packing["patch_size"])
    latent_h = int(latent_h_rt) // patch_size
    latent_w = int(latent_w_rt) // patch_size
    shape = img_ids_shape(img_shape, latent_h * latent_w)
    n_dims = shape[-1]

    ids = np.zeros((latent_h, latent_w, n_dims), dtype=np.float32)
    for row in range(latent_h):
        ids[row, :, 1] = row
    if n_dims > 2:
        for col in range(latent_w):
            ids[:, col, 2] = col

    return ids.reshape(shape)
