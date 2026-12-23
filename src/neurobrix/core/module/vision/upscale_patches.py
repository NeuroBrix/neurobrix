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
    """Resolve active tiling/patching spec from container facts and request overrides (C24)."""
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
    mode = str(tiling.get("mode", ""))
    if mode not in ("crop_margin", "average_overlap"):
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): unsupported tiling mode {mode!r} (expected crop_margin or average_overlap).")
    win = tiling.get("window_size")
    if win is not None and int(win) > 0 and tile % int(win) != 0:
        raise ValueError(f"tile ({tile}) must be a multiple of window_size ({int(win)}).")
    from neurobrix.core.config.container_contract import read_fact
    where = "modules/processor/preprocessor_config.json tiling"
    if mode == "crop_margin":
        pad = (int(asked["global.tile_pad"]) if asked.get("global.tile_pad") is not None
               else read_fact(tiling, "default_pad", where=where, kind=int))
        if pad < 0:
            raise ValueError(f"tile_pad must be >= 0, got {pad}")
        return {"mode": "crop_margin", "tile": tile, "tile_pad": pad, "window_size": int(win) if win else 0}
    overlap = (int(asked["global.tile_overlap"]) if asked.get("global.tile_overlap") is not None
               else read_fact(tiling, "default_overlap", where=where, kind=int))
    if overlap < 0 or overlap >= tile:
        raise ValueError(f"tile_overlap ({overlap}) must be in [0, tile={tile}).")
    return {"mode": "average_overlap", "tile": tile, "tile_overlap": overlap, "window_size": int(win) if win else 0}


def patch_side(patches: dict) -> int:
    """The side of the patch the network receives: the creator's tile and its margin on both sides."""
    return patches["size"] + 2 * patches["padding"]


def planned_tile_hw(spec: Mapping[str, Any], photo_hw: Optional[Tuple[int, int]]) -> Tuple[int, int]:
    """Exact (H, W) fed to the upscaler network for Prism pricing under `spec`."""
    mode = spec.get("mode", "patches")
    if mode == "patches":
        side = int(spec["size"]) + 2 * int(spec["padding"])
        return side, side
    if mode == "crop_margin":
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
    x: np.ndarray, tile: int, tile_overlap: int, scale: int, run: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """SwinIR, Swin2SR, and DRCT overlapping tile loop with overlap averaging (main_test_swinir.py L262-304)."""
    b, c, h, w = x.shape
    eff_tile = min(tile, h, w)
    stride = max(1, eff_tile - tile_overlap)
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
    """Dispatch to `patches` (ai-forever), `crop_margin` (Real-ESRGAN/HAT), or `average_overlap` (SwinIR/Swin2SR/DRCT)."""
    mode = patches.get("mode", "patches")
    if mode == "crop_margin":
        return run_crop_margin_tiles(x, int(patches["tile"]), int(patches["tile_pad"]), scale, run)
    if mode == "average_overlap":
        return run_average_overlap_tiles(x, int(patches["tile"]), int(patches["tile_overlap"]), scale, run)
    tiles, layout = split(x, int(patches["size"]), int(patches["padding"]))
    outs = np.concatenate([np.asarray(run(tiles[i : i + 1]), dtype=np.float32) for i in range(tiles.shape[0])])
    return stitch(outs, layout, int(patches["size"]), int(patches["padding"]), scale)
