"""Upscaler tiling and patches (contract 2.5 `patches` and `tiling`, Lot C C24):
- `patches` (ai-forever/Real-ESRGAN): fixed edge-padded patches (`size`, `padding`, `pad_size`).
- `crop_margin` (xinntao/Real-ESRGAN, XPixelGroup/HAT): overlapping tiles with margin stripped on stitch.
- `average_overlap` (SwinIR, Swin2SR, DRCT): overlapping tiles averaged on stitch.

Pure numpy on host arrays, one copy for both engines; each branch hands it a callable that runs one tile."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

TILE_MODES = ("patches", "crop_margin", "average_overlap")


def patches_of(cache_path: Path) -> Optional[dict]:
    """The container's `patches` fact when it is an upscaler, else None."""
    import json
    cp = Path(cache_path) / "modules" / "processor" / "preprocessor_config.json"
    if not cp.is_file() or (json.loads(cp.read_text(encoding="utf-8")) or {}).get("type") != "upscaler_image":
        return None
    from neurobrix.core.module.vision.input_processor import upscale_facts
    return upscale_facts(cache_path)["patches"]


def tiling_of(cache_path: Path) -> Optional[dict]:
    """Optional container `tiling` contract fact (`{mode, default_pad, window_size}`) for C24."""
    import json
    cp = Path(cache_path) / "modules" / "processor" / "preprocessor_config.json"
    if not cp.is_file():
        return None
    cfg = json.loads(cp.read_text(encoding="utf-8")) or {}
    if cfg.get("type") != "upscaler_image":
        return None
    tiling = cfg.get("tiling")
    return dict(tiling) if isinstance(tiling, Mapping) else None


def resolve_tile_spec(cache_path: Path, resolved: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Resolve active tiling/patching spec from container facts (Amendment 66, section 2.5.3) and request overrides."""
    asked = resolved or {}
    patches = patches_of(cache_path)
    if patches is not None:
        size = int(asked["global.patches_size"]) if asked.get("global.patches_size") is not None else int(patches["size"])
        padding = int(asked["global.padding"]) if asked.get("global.padding") is not None else int(patches["padding"])
        pad_size = int(asked["global.pad_size"]) if asked.get("global.pad_size") is not None else int(patches.get("pad_size", 0))
        if size < 1 or padding < 0 or pad_size < 0:
            raise ValueError(f"Invalid patch parameters: size={size}, padding={padding}, pad_size={pad_size}")
        return {"mode": "patches", "size": size, "padding": padding, "pad_size": pad_size, "pad_mode": patches.get("pad_mode", "edge")}

    tile_req = asked.get("global.tile")
    if tile_req is None or int(tile_req) == 0:
        return None
    tile = int(tile_req)
    if tile < 1:
        raise ValueError(f"tile must be >= 0, got {tile}")
    tiling = tiling_of(cache_path)
    if tiling is None:
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal("ZERO FALLBACK (red line 23): container declares no `tiling` block in preprocessor_config.json.")
    from neurobrix.core.config.container_contract import read_fact
    where = "modules/processor/preprocessor_config.json tiling"
    join = read_fact(tiling, "join", where=where, kind=str, allowed=("crop", "average"))
    mult = read_fact(tiling, "multiple_of", where=where, kind=int)
    if mult < 1:
        raise ValueError(f"{where} multiple_of must be >= 1, got {mult}")
    default_margin = read_fact(tiling, "margin", where=where, kind=int)
    pre_pad = read_fact(tiling, "pre_pad", where=where, kind=int, nullable=True)
    if join == "crop":
        if tile % mult != 0:
            raise ValueError(f"tile ({tile}) must be a multiple of multiple_of ({mult}).")
        pad = int(asked["global.tile_pad"]) if asked.get("global.tile_pad") is not None else default_margin
        if pad < 0:
            raise ValueError(f"tile_pad (margin) must be >= 0, got {pad}")
        if pad % mult != 0:
            raise ValueError(f"margin ({pad}) must be a multiple of multiple_of ({mult}) for join='crop'.")
        return {"mode": "crop", "tile": tile, "tile_pad": pad, "multiple_of": mult, "pre_pad": pre_pad}
    overlap = int(asked["global.tile_overlap"]) if asked.get("global.tile_overlap") is not None else default_margin
    if overlap < 0 or overlap >= tile:
        raise ValueError(f"tile_overlap (margin={overlap}) must be in [0, tile={tile}).")
    return {"mode": "average", "tile": tile, "tile_overlap": overlap, "multiple_of": mult, "pre_pad": pre_pad}


def patch_side(patches: dict) -> int:
    """The side of the patch the network receives: the creator's tile and its margin on both sides."""
    return patches["size"] + 2 * patches["padding"]


def planned_tile_hw(spec: Mapping[str, Any], photo_hw: Optional[Tuple[int, int]]) -> Tuple[int, int]:
    """Exact (H, W) fed to the upscaler network for Prism pricing under `spec`."""
    mode = spec.get("mode", "patches")
    if mode == "patches":
        side = int(spec["size"]) + 2 * int(spec["padding"])
        return side, side
    if mode in ("crop", "crop_margin"):
        side = int(spec["tile"]) + 2 * int(spec["tile_pad"])
        return (min(photo_hw[0], side), min(photo_hw[1], side)) if photo_hw else (side, side)
    side = int(spec["tile"])
    if photo_hw:
        eff = min(side, photo_hw[0], photo_hw[1])
        return eff, eff
    return side, side


def split(x: np.ndarray, size: int, padding: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """[1, C, H, W] to the creator's patches [N, C, size + 2 * padding, same], row by row, and (rows, cols, H, W)."""
    _, _, h, w = x.shape
    ext = np.pad(x[0], ((0, 0), (0, (size - h % size) % size), (0, (size - w % size) % size)), mode="edge")
    padded = np.pad(ext, ((0, 0), (padding, padding), (padding, padding)), mode="edge")
    rows, cols = ext.shape[1] // size, ext.shape[2] // size
    side = patch_side({"size": size, "padding": padding})
    tiles = [padded[:, r * size : r * size + side, c * size : c * size + side]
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
        image[:, r * s : (r + 1) * s, c * s : (c + 1) * s] = outs[i][:, m : m + s, m : m + s]
    return image[None, :, : h * scale, : w * scale]


def run_crop_margin_tiles(
    x: np.ndarray, tile: int, tile_pad: int, scale: int, run: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Real-ESRGAN & HAT tile loop (realesrgan/utils.py L140-192, hat/models/hat_model.py L40-110)."""
    batch, ch, height, width = x.shape
    out = np.zeros((batch, ch, height * scale, width * scale), dtype=np.float32)
    tiles_x = math.ceil(width / tile)
    tiles_y = math.ceil(height / tile)
    for y in range(tiles_y):
        for x_i in range(tiles_x):
            ofs_x, ofs_y = x_i * tile, y * tile
            in_sx, in_ex = ofs_x, min(ofs_x + tile, width)
            in_sy, in_ey = ofs_y, min(ofs_y + tile, height)
            in_sx_p, in_ex_p = max(in_sx - tile_pad, 0), min(in_ex + tile_pad, width)
            in_sy_p, in_ey_p = max(in_sy - tile_pad, 0), min(in_ey + tile_pad, height)
            patch = np.ascontiguousarray(x[:, :, in_sy_p:in_ey_p, in_sx_p:in_ex_p])
            out_patch = np.asarray(run(patch), dtype=np.float32)
            ox_s, ox_e = in_sx * scale, in_ex * scale
            oy_s, oy_e = in_sy * scale, in_ey * scale
            tx_s, tx_e = (in_sx - in_sx_p) * scale, (in_ex - in_sx_p) * scale
            ty_s, ty_e = (in_sy - in_sy_p) * scale, (in_ey - in_sy_p) * scale
            out[:, :, oy_s:oy_e, ox_s:ox_e] = out_patch[:, :, ty_s:ty_e, tx_s:tx_e]
    return out


def run_average_overlap_tiles(
    x: np.ndarray, tile: int, tile_overlap: int, scale: int, run: Callable[[np.ndarray], np.ndarray],
    multiple_of: int = 1,
) -> np.ndarray:
    """SwinIR, Swin2SR, and DRCT overlapping tile loop with overlap averaging (2.5.3, main_test_swinir.py L262-304)."""
    b, c, h, w = x.shape
    eff_tile = min(tile, h, w)
    if multiple_of > 1 and eff_tile % multiple_of != 0:
        raise ValueError(f"effective tile ({eff_tile} = min({tile}, {h}, {w})) must be a multiple of multiple_of ({multiple_of}).")
    if tile_overlap >= eff_tile:
        raise ValueError(f"margin ({tile_overlap}) must be < effective tile ({eff_tile}).")
    stride = eff_tile - tile_overlap
    h_idx_list = list(range(0, h - eff_tile, stride)) + [max(0, h - eff_tile)]
    w_idx_list = list(range(0, w - eff_tile, stride)) + [max(0, w - eff_tile)]
    acc = np.zeros((b, c, h * scale, w * scale), dtype=np.float32)
    weight = np.zeros_like(acc)
    for hi in h_idx_list:
        for wi in w_idx_list:
            in_patch = np.ascontiguousarray(x[..., hi : hi + eff_tile, wi : wi + eff_tile])
            out_patch = np.asarray(run(in_patch), dtype=np.float32)
            acc[..., hi * scale : (hi + eff_tile) * scale, wi * scale : (wi + eff_tile) * scale] += out_patch
            weight[..., hi * scale : (hi + eff_tile) * scale, wi * scale : (wi + eff_tile) * scale] += 1.0
    return acc / weight


def run_over_patches(x: np.ndarray, patches: dict, scale: int, run: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Dispatch to `patches` (ai-forever), `crop` (Real-ESRGAN/HAT), or `average` (SwinIR/Swin2SR/DRCT), section 2.5.3."""
    mode = patches.get("mode", "patches")
    if mode in ("crop", "crop_margin"):
        return run_crop_margin_tiles(x, int(patches["tile"]), int(patches["tile_pad"]), scale, run)
    if mode in ("average", "average_overlap"):
        return run_average_overlap_tiles(
            x, int(patches["tile"]), int(patches["tile_overlap"]), scale, run,
            multiple_of=int(patches.get("multiple_of") or 1),
        )
    size = int(patches["size"])
    if int(scale) == 2 and size % 2 != 0:
        raise ValueError(f"patches size ({size}) must be even at scale 2 (ai-forever RealESRGAN).")
    tiles, layout = split(x, size, int(patches["padding"]))
    outs = np.concatenate([np.asarray(run(tiles[i : i + 1]), dtype=np.float32) for i in range(tiles.shape[0])])
    return stitch(outs, layout, size, int(patches["padding"]), scale)
