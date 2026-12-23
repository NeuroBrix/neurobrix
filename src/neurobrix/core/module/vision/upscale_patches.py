"""The patches an upscaler's creator always runs its network over (contract 2.5 `patches`, amendment 11): the image
completed at the bottom and the right to a multiple of `size` and surrounded by `padding` pixels, both by repeating
the last pixel (`edge`), cut into tiles of `size + 2 * padding`, each tile's output stripped of its scaled margin and
put back side by side (ai-forever/Real-ESRGAN@362a0316 RealESRGAN/utils.py L41-133, model.py L60-87). It is the
model's computation, not a memory tiling: the margin is shorter than the network's field, so the result depends on it.

Pure numpy on host arrays, one copy for both engines; each branch's flow hands it a callable that runs one patch."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np


def patches_of(cache_path: Path) -> Optional[dict]:
    """The container's `patches` fact when it is an upscaler (`modules/processor/preprocessor_config.json` of type
    `upscaler_image`, read by `input_processor.upscale_facts`), else None: a container of another kind runs whole."""
    import json
    cp = Path(cache_path) / "modules" / "processor" / "preprocessor_config.json"
    if not cp.is_file() or (json.loads(cp.read_text(encoding="utf-8")) or {}).get("type") != "upscaler_image":
        return None
    from neurobrix.core.module.vision.input_processor import upscale_facts
    return upscale_facts(cache_path)["patches"]


def patch_side(patches: dict) -> int:
    """The side of the patch the network receives: the creator's tile and its margin on both sides."""
    return patches["size"] + 2 * patches["padding"]


def split(x: np.ndarray, size: int, padding: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """[1, C, H, W] to the creator's patches [N, C, size + 2 * padding, same], row by row, and (rows, cols, H, W)."""
    _, _, h, w = x.shape
    ext = np.pad(x[0], ((0, 0), (0, (size - h % size) % size), (0, (size - w % size) % size)), mode="edge")
    padded = np.pad(ext, ((0, 0), (padding, padding), (padding, padding)), mode="edge")
    rows, cols = ext.shape[1] // size, ext.shape[2] // size
    side = patch_side({"size": size, "padding": padding})
    tiles = [padded[:, r * size:r * size + side, c * size:c * size + side]
             for r in range(rows) for c in range(cols)]
    return np.ascontiguousarray(np.stack(tiles)), (rows, cols, h, w)


def stitch(outs: np.ndarray, layout: Tuple[int, int, int, int], size: int, padding: int, scale: int) -> np.ndarray:
    """The patches' outputs [N, C, (size + 2 * padding) * scale, same] back to [1, C, H * scale, W * scale]."""
    rows, cols, h, w = layout
    s, m = size * scale, padding * scale
    if outs.shape[0] != rows * cols or outs.shape[-1] != s + 2 * m or outs.shape[-2] != s + 2 * m:
        raise RuntimeError(f"ZERO FALLBACK: {outs.shape[0]} patch outputs of {tuple(outs.shape[-2:])} do not match "
                           f"{rows}x{cols} patches of {s + 2 * m} at scale {scale}.")
    image = np.zeros((outs.shape[1], rows * s, cols * s), dtype=outs.dtype)
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        image[:, r * s:(r + 1) * s, c * s:(c + 1) * s] = outs[i][:, m:m + s, m:m + s]
    return image[None, :, :h * scale, :w * scale]


def run_over_patches(x: np.ndarray, patches: dict, scale: int, run: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """The creator's patched run of `x` [1, C, H, W]: `run` takes one patch [1, C, P, P] and returns its output."""
    tiles, layout = split(x, patches["size"], patches["padding"])
    outs = np.concatenate([np.asarray(run(tiles[i:i + 1]), dtype=np.float32) for i in range(tiles.shape[0])])
    return stitch(outs, layout, patches["size"], patches["padding"], scale)
