"""Shared VACE control input builder (Amendment 63 section 1: source_clip, mask, first/last image, text-only).

Torch-free (R33/R34): shared by the CLI cold path (`cli/commands/run.py`) and the serving warm path
(`serving/engine.py`), producing host-side float32 numpy arrays for both PyTorch and Triton branches.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.module.vision.image_dsp import vace_control_pair_np
from neurobrix.core.module.vision.photo import read_photo
from neurobrix.core.module.vision.video_frames import decode_frames, frame_count, read_frames
from neurobrix.core.runtime.resolution.container_size import vae_scale_factor, vae_temporal_ratio
from neurobrix.core.runtime.resolution.vace_spec import declaration as vace_declaration
from neurobrix.core.runtime.resolution.vace_spec import source_clip_spec

#: Image file extensions recognized as a single-frame mask (extended across all frames of the clip).
_STILL_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


def is_still_image_path(path: Any) -> bool:
    """True when `path` is a still image rather than a video file."""
    p = Path(str(path))
    if p.suffix.lower() in _STILL_IMAGE_EXTS:
        return True
    try:
        from PIL import Image
        with Image.open(p) as img:
            return not getattr(img, "is_animated", False)
    except Exception:
        return False


def _denoiser_spatial_patch(cache_path: Any, denoiser: str, model: str) -> int:
    """Spatial patch size of the VACE denoiser from its `profile.json` (`config.patch_size`), refused if absent."""
    where = f"{model} components/{denoiser}/profile.json config"
    cfg = read_fact(read_member(Path(cache_path) / "components" / denoiser / "profile.json"), "config",
                    where=where, kind=dict)
    patch = read_fact(cfg, "patch_size", where=where, kind=list)
    if len(patch) < 3 or int(patch[-1]) != int(patch[-2]) or int(patch[-1]) <= 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where}.patch_size = {patch!r}; expected [pt, ph, pw] "
                              f"with equal positive spatial patch size.")
    return int(patch[-1])


def vace_source_clip_geometry(
    h: int,
    w: int,
    n_frames: int,
    area: int,
    max_tokens: int,
    t_stride: int,
    s_stride: int,
) -> Tuple[int, int, int]:
    """(out_h, out_w, out_frames) for a VACE source clip (Amendment 63, `wan/utils/vace_processor.py:187-205`)."""
    if n_frames < 1:
        raise ValueError(f"VACE source_clip: clip holds {n_frames} frames (need >= 1)")
    if h < s_stride or w < s_stride:
        raise ValueError(f"VACE source_clip: clip size {h}x{w} is smaller than cell stride {s_stride}")
    z = min(float(max_tokens), float(area) / float(s_stride * s_stride), float((h // s_stride) * (w // s_stride)))
    if z < 1.0:
        raise ValueError(f"VACE source_clip: degenerate spatial budget z={z} for {h}x{w} area={area}")
    f = min((n_frames - 1) // t_stride + 1, int(max_tokens / z))
    if f < 1:
        raise ValueError(f"VACE source_clip: degenerate temporal budget f={f} for max_tokens={max_tokens} z={z}")
    z = min(z, float(int(max_tokens / f)))
    oh = max(1, round(math.sqrt(z * h / w)))
    ow = max(1, int(z / oh))
    return s_stride * oh, s_stride * ow, t_stride * (f - 1) + 1


def spread_to_last_indices(n_frames: int, fps: float, out_frames: int) -> List[int]:
    """`out_frames` frame indices from `[0, frame_timestamps[-1].mean()]` in float64 (Amendment 63, P:189,212-215)."""
    if n_frames < 1 or out_frames < 1:
        raise ValueError(f"spread_to_last needs positive counts (got n_frames={n_frames}, out_frames={out_frames})")
    if fps <= 0:
        raise ValueError(f"spread_to_last needs positive fps (got {fps!r})")
    rate = np.float64(fps)
    starts = np.arange(n_frames, dtype=np.float64) / rate
    ends = np.arange(1, n_frames + 1, dtype=np.float64) / rate
    ts = np.stack([starts, ends], axis=1)
    last_mid = float(ts[-1].mean())
    targets = np.linspace(0.0, last_mid, out_frames)
    indices: List[int] = []
    for t in targets:
        matches = np.nonzero((ts[:, 0] <= t) & (t <= ts[:, 1]))[0]
        indices.append(int(matches[0]) if len(matches) else n_frames - 1)
    return indices


def _fit_source_clip_frame(frame_rgb_u8: np.ndarray, out_h: int, out_w: int, fit: Mapping[str, Any]) -> np.ndarray:
    """Fit one `[H, W, 3]` uint8 RGB frame to `[out_h, out_w, 3]` float32 in `[-1, 1]` (Amendment 63, P:131-150)."""
    if fit.get("antialias") is False:
        raise ContractRefusal("ZERO FALLBACK: VACE source_clip fit.antialias=False is unsupported.")
    if fit.get("align_corners") is True:
        raise ContractRefusal("ZERO FALLBACK: VACE source_clip fit.align_corners=True is unsupported.")
    resample_name = fit.get("resample")
    from PIL import Image
    _resamples = {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR, "linear": Image.BILINEAR}
    if resample_name not in _resamples:
        raise ContractRefusal(
            f"ZERO FALLBACK: unknown VACE source_clip fit.resample {resample_name!r}; "
            f"expected one of {sorted(_resamples)}."
        )
    h, w = frame_rgb_u8.shape[:2]
    if (h, w) == (out_h, out_w):
        return frame_rgb_u8.astype(np.float32) / 127.5 - 1.0
    img = Image.fromarray(frame_rgb_u8)
    s = max(out_w / w, out_h / h)
    rh, rw = round(s * h), round(s * w)
    img = img.resize((rw, rh), _resamples[resample_name])
    top = (rh - out_h) // 2
    left = (rw - out_w) // 2
    img = img.crop((left, top, left + out_w, top + out_h))
    return np.asarray(img, dtype=np.float32) / 127.5 - 1.0


def _video_header_info(video_path: Any) -> Tuple[int, int, int, float]:
    """Return `(height, width, frame_count, fps)` after display-matrix rotation via ffmpeg."""
    try:
        stream = decode_frames(str(video_path))
        meta = next(stream)
        stream.close()
        count = frame_count(str(video_path))
    except Exception as exc:
        raise RuntimeError(f"ZERO FALLBACK: could not decode video {str(video_path)!r} ({exc})") from exc
    width, height = meta["size"]
    fps = float(meta.get("fps") or 0.0)
    if count <= 0 or fps <= 0:
        raise RuntimeError(f"ZERO FALLBACK: {str(video_path)!r} holds {count} frames at {fps} fps.")
    return int(height), int(width), int(count), fps


def _resolve_vace_video_layout(
    cache_path: Any,
    denoiser: str,
    spec: Mapping[str, Any],
    defaults: Optional[Mapping[str, Any]],
    model: str,
    video_path: Any,
    mask_path: Any,
) -> Tuple[int, int, int, int, float, bool, Mapping[str, Any]]:
    sc = source_clip_spec(spec, model)
    d = defaults or {}
    default_h = int(read_fact(d, "height", where=f"{model} runtime/defaults.json", kind=int))
    default_w = int(read_fact(d, "width", where=f"{model} runtime/defaults.json", kind=int))
    t_stride = vae_temporal_ratio(cache_path)
    vae_s = vae_scale_factor(cache_path)
    if t_stride is None or vae_s is None:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {model} VACE source_clip requires VAE "
                              f"temporal_compression_ratio and vae_scale_factor.")
    s_stride = int(vae_s) * _denoiser_spatial_patch(cache_path, denoiser, model)
    h, w, n_video, fps = _video_header_info(video_path)
    mask_is_still = bool(mask_path) and is_still_image_path(mask_path)
    n_eff = n_video if (not mask_path or mask_is_still) else min(n_video, frame_count(str(mask_path)))
    out_h, out_w, out_frames = vace_source_clip_geometry(
        h, w, n_eff, default_h * default_w, int(sc["max_tokens"]), int(t_stride), s_stride)
    return out_h, out_w, out_frames, n_eff, fps, mask_is_still, sc


def vace_video_geometry(
    cache_path: Any,
    topology: Mapping[str, Any],
    defaults: Optional[Mapping[str, Any]],
    video_path: Any,
    mask_path: Any = None,
    model: str = "the container",
) -> Optional[Tuple[int, int, int]]:
    """Resolved `(out_h, out_w, out_frames)` for a VACE `--video` request, or None when container is not VACE."""
    decl = vace_declaration(cache_path, topology, model)
    if decl is None or not video_path:
        return None
    denoiser, spec = decl
    out_h, out_w, out_frames, _, _, _, _ = _resolve_vace_video_layout(
        cache_path, denoiser, spec, defaults, model, video_path, mask_path)
    return out_h, out_w, out_frames


def _load_vace_video_and_mask(
    cache_path: Any,
    denoiser: str,
    spec: Mapping[str, Any],
    defaults: Mapping[str, Any],
    model: str,
    video_path: Any,
    mask_path: Any,
) -> Tuple[np.ndarray, np.ndarray, int, int, int, float]:
    """Decode & fit VACE source video (and optional mask video or still image) per Amendment 63."""
    out_h, out_w, out_frames, n_eff, fps, mask_is_still, sc = _resolve_vace_video_layout(
        cache_path, denoiser, spec, defaults, model, video_path, mask_path)
    fit = sc["fit"]
    mask_spec = sc["mask"]
    taken = spread_to_last_indices(n_eff, fps, out_frames)
    raw_frames = read_frames(str(video_path), taken)
    fitted = np.stack([_fit_source_clip_frame(fr, out_h, out_w, fit) for fr in raw_frames], axis=0)  # [T, H, W, 3]
    clip = np.ascontiguousarray(fitted.transpose(3, 0, 1, 2)[None])  # [1, 3, T, H, W]

    if not mask_path:
        mask = np.ones((1, 1, out_frames, out_h, out_w), dtype=np.float32)
    else:
        ch = int(mask_spec["channel"])
        if mask_is_still:
            pil_mask = read_photo(str(mask_path), bool(fit["exif_transpose"]))
            m_fit = _fit_source_clip_frame(np.asarray(pil_mask, dtype=np.uint8), out_h, out_w, fit)
            m_2d = np.clip((m_fit[:, :, ch] + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)
            mask = np.ascontiguousarray(np.broadcast_to(m_2d[None, None, None], (1, 1, out_frames, out_h, out_w)))
        else:
            raw_m = read_frames(str(mask_path), taken)
            m_frames = np.stack([
                np.clip((_fit_source_clip_frame(fr, out_h, out_w, fit)[:, :, ch] + 1.0) / 2.0, 0.0, 1.0)
                for fr in raw_m
            ], axis=0).astype(np.float32)  # [T, H, W]
            mask = np.ascontiguousarray(m_frames[None, None])  # [1, 1, T, H, W]
    return clip, mask, out_h, out_w, out_frames, float(mask_spec["threshold"])


def prepare_vace_inputs(
    cache_path: Any,
    topology: Mapping[str, Any],
    defaults: Optional[Mapping[str, Any]],
    model: str,
    inputs: dict,
    *,
    height: Optional[int],
    width: Optional[int],
    num_frames: Optional[int],
    video_path: Any = None,
    mask_path: Any = None,
) -> Optional[str]:
    """Build `global.image` (the `[2, 3, T, H, W]` inactive/reactive pair) and `global.vace_pixel_mask`
    (`[1, 1, T, H, W]`, greyscale preserved) for a VACE container. Returns a short description or None if not VACE."""
    decl = vace_declaration(cache_path, topology, model)
    if decl is None:
        return None
    denoiser, spec = decl
    if video_path:
        clip, mask, out_h, out_w, out_frames, threshold = _load_vace_video_and_mask(
            cache_path, denoiser, spec, defaults or {}, model, video_path, mask_path)
        pair, out_mask = vace_control_pair_np(clip, 0, out_frames, out_h, out_w, mask=mask, threshold=threshold)
        inputs.update({
            "global.image": pair,
            "global.vace_pixel_mask": out_mask,
            "global.height": out_h,
            "global.width": out_w,
            "global.num_frames": out_frames,
        })
        return "video+mask" if mask_path else "video all-active"

    return _prepare_vace_still_or_text(inputs, height=height, width=width, num_frames=num_frames)


def _prepare_vace_still_or_text(inputs: dict, *, height: Optional[int], width: Optional[int],
                                num_frames: Optional[int]) -> str:
    first_clip, last_clip = inputs.get("global.image"), inputs.pop("global.last_image", None)
    for label, arr in (("control", first_clip), ("last-image", last_clip)):
        if arr is not None and not isinstance(arr, np.ndarray):
            raise RuntimeError(f"ZERO FALLBACK: the VACE {label} clip must be a numpy array, got {type(arr)}")
    h = int(inputs.get("global.height") or height or 0)
    w = int(inputs.get("global.width") or width or 0)
    t = int(num_frames or (first_clip.shape[2] if first_clip is not None else 0)
            or (last_clip.shape[2] if last_clip is not None else 0))
    if h <= 0 or w <= 0 or t <= 0:
        raise RuntimeError(f"ZERO FALLBACK: VACE control needs resolved height, width and num_frames (got {h}, {w}, {t})")
    if first_clip is None and last_clip is None:
        pair, out_mask = vace_control_pair_np(None, 0, t, h, w)
        desc = "all-generate"
    else:
        combined = np.zeros((1, 3, t, h, w), dtype=np.float32)
        keep_indices: List[int] = []
        if first_clip is not None:
            combined[:, :, 0] = first_clip[:, :, 0]
            keep_indices.append(0)
        if last_clip is not None:
            combined[:, :, -1] = last_clip[:, :, 0]
            keep_indices.append(-1)
        pair, out_mask = vace_control_pair_np(combined, 0, t, h, w, keep_indices=keep_indices)
        desc = f"image frames kept {keep_indices}"
    inputs.update({"global.image": pair, "global.vace_pixel_mask": out_mask, "global.height": h, "global.width": w})
    return desc
