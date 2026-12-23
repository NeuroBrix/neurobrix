"""Upscaler I/O, outscale (cv2.INTER_LANCZOS4), transparency/grayscale/16-bit preservation, video & folder batching.

Matches xinntao/Real-ESRGAN@a4abfb29 (`realesrgan/utils.py` L194-254, `inference_realesrgan.py`, `inference_realesrgan_video.py`).
Pure Python + numpy + OpenCV + FFmpeg subprocess, zero Torch, shared by both branches."""
from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


@dataclass(frozen=True)
class UpscaleImageMeta:
    height: int
    width: int
    is_gray: bool
    has_alpha: bool
    bit_depth: int          # 8 or 16 (creator threshold: raw max > 256 -> 16-bit)
    source_ext: str



def image_needs_advanced_io(image_path: str | Path) -> bool:
    """Return True when an image file is 16-bit, grayscale, or has an alpha channel."""
    p = Path(image_path)
    if not p.is_file():
        return False
    try:
        import cv2
        raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return False
        return bool(raw.dtype == np.uint16 or raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] in (1, 2, 4)))
    except ImportError:
        from PIL import Image
        with Image.open(p) as im:
            return im.mode not in ("RGB",)

def read_upscale_source(image_path: str | Path, *, exif_transpose: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], UpscaleImageMeta]:
    """Load an image preserving alpha, grayscale, and 16-bit depth (Real-ESRGAN `realesrgan/utils.py` L194-215).

    Returns `(rgb_float01 [H, W, 3], alpha_float01 [H, W] or None, UpscaleImageMeta)`."""
    import cv2
    p = Path(image_path)
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    if exif_transpose and raw.dtype == np.uint8:
        from PIL import Image, ImageOps
        with Image.open(p) as im:
            orient = im.getexif().get(274, 1)
            if orient != 1:
                transposed = ImageOps.exif_transpose(im)
                if transposed is not None:
                    if transposed.mode == "CMYK":
                        transposed = transposed.convert("RGB")
                    elif transposed.mode == "P":
                        transposed = transposed.convert("RGBA" if "transparency" in transposed.info else "RGB")
                    raw = np.asarray(transposed)
                    if raw.ndim == 3 and raw.shape[2] == 3:
                        raw = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
                    elif raw.ndim == 3 and raw.shape[2] == 4:
                        raw = cv2.cvtColor(raw, cv2.COLOR_RGBA2BGRA)
    bit_depth = 16 if (raw.dtype == np.uint16 and float(np.max(raw)) > 256.0) else 8
    max_range = 65535.0 if bit_depth == 16 else 255.0
    arr = raw.astype(np.float32) / np.float32(max_range)
    is_gray = arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1)
    has_alpha = arr.ndim == 3 and arr.shape[2] in (2, 4)
    alpha: Optional[np.ndarray] = None
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 1:
        rgb = np.repeat(arr, 3, axis=-1)
    elif arr.shape[2] == 2:
        is_gray = True
        rgb = np.stack([arr[:, :, 0]] * 3, axis=-1)
        alpha = arr[:, :, 1]
    elif arr.shape[2] == 4:
        rgb = arr[:, :, [2, 1, 0]]  # BGRA -> RGB
        alpha = arr[:, :, 3]
    else:
        rgb = arr[:, :, [2, 1, 0]]  # BGR -> RGB
    meta = UpscaleImageMeta(
        height=int(rgb.shape[0]), width=int(rgb.shape[1]),
        is_gray=is_gray, has_alpha=has_alpha, bit_depth=bit_depth,
        source_ext=p.suffix.lower().lstrip(".") or "png",
    )
    return np.ascontiguousarray(rgb), (np.ascontiguousarray(alpha) if alpha is not None else None), meta


def apply_outscale_lanczos4(img: np.ndarray, *, target_w: int, target_h: int) -> np.ndarray:
    """Resize `img` ([H, W, C] or [H, W]) using OpenCV's 8-point `cv2.INTER_LANCZOS4` (C21, Real-ESRGAN L252)."""
    import cv2
    if img.shape[0] == target_h and img.shape[1] == target_w:
        return img
    return cv2.resize(img, (int(target_w), int(target_h)), interpolation=cv2.INTER_LANCZOS4)


def upscale_alpha_channel(
    alpha_01: np.ndarray,
    *,
    run_rgb_01: Callable[[np.ndarray], np.ndarray],
    net_scale: int,
    alpha_upsampler: str = "realesrgan",
) -> np.ndarray:
    """Upscale an alpha plane [H, W] in [0, 1] by the network (`realesrgan`) or bicubic resize (`bicubic`)."""
    import cv2
    mode = alpha_upsampler.strip().lower()
    if mode not in ("realesrgan", "bicubic"):
        raise ValueError(f"Unsupported alpha_upsampler {alpha_upsampler!r} (expected 'realesrgan' or 'bicubic').")
    if mode == "bicubic":
        h, w = alpha_01.shape[:2]
        return np.clip(cv2.resize(alpha_01, (w * net_scale, h * net_scale), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    alpha_rgb = np.stack([alpha_01, alpha_01, alpha_01], axis=-1)
    out_rgb = np.clip(run_rgb_01(alpha_rgb), 0.0, 1.0)
    return cv2.cvtColor(out_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)


def finalize_upscale_image(
    rgb_01: np.ndarray,
    alpha_01: Optional[np.ndarray],
    meta: UpscaleImageMeta,
    *,
    net_scale: int,
    outscale: Optional[float] = None,
    ext: str = "auto",
    output_processor=None,
) -> Tuple[np.ndarray, str]:
    """Combine RGB + optional alpha, convert via contract 2.7 rounding, apply `outscale` (LANCZOS4, truncated int),
    restore gray & 16-bit, resolve extension (C21+C22)."""
    import cv2
    rgb = np.clip(rgb_01, 0.0, 1.0)
    alpha = np.clip(alpha_01, 0.0, 1.0) if alpha_01 is not None else None
    if outscale is not None and float(outscale) <= 0:
        raise ValueError(f"outscale must be > 0, got {outscale}")

    max_range = 65535.0 if meta.bit_depth == 16 else 255.0
    dtype = np.uint16 if meta.bit_depth == 16 else np.uint8

    def _to_int(arr01: np.ndarray) -> np.ndarray:
        if output_processor is not None:
            return output_processor.to_integers(arr01, meta.bit_depth)
        return np.round(np.clip(arr01, 0.0, 1.0) * max_range).astype(dtype)

    if meta.is_gray:
        gray = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
        if alpha is not None:
            out = _to_int(np.stack([gray, gray, gray, alpha], axis=-1))
        else:
            out = _to_int(gray)
    elif alpha is not None:
        out = _to_int(np.concatenate([rgb, alpha[:, :, None]], axis=-1))
    else:
        out = _to_int(rgb)

    if outscale is not None and abs(float(outscale) - float(net_scale)) > 1e-6:
        tw, th = int(meta.width * float(outscale)), int(meta.height * float(outscale))
        out = apply_outscale_lanczos4(out, target_w=tw, target_h=th)

    req_ext = (ext or "auto").strip().lower().lstrip(".")
    resolved_ext = "" if req_ext == "auto" else req_ext
    if resolved_ext in ("jpg", "jpeg") and alpha is not None:
        log.info("Output format jpg does not support transparency; switching to png.")
        resolved_ext = "png"
    return out, resolved_ext


def save_upscale_image(arr: np.ndarray, output_path: str | Path) -> Path:
    """Save RGB/RGBA/gray uint8 or uint16 array with OpenCV preserving bit depth and alpha."""
    import cv2
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        to_write = arr
    elif arr.shape[2] == 3:
        to_write = arr[:, :, [2, 1, 0]]
    elif arr.shape[2] == 4:
        to_write = arr[:, :, [2, 1, 0, 3]]
    else:
        to_write = arr
    if not cv2.imwrite(str(out_p), to_write):
        raise RuntimeError(f"Failed to write upscaled image to {out_p}")
    return out_p


def collect_folder_images(folder: str | Path) -> List[Path]:
    """Sorted list of image files in `folder` for C23 folder batch upscaling."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {folder}")
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)


def _resolve_video_fps(cap, video_path, fps: Optional[float]) -> float:
    import cv2
    if fps is not None:
        val = float(fps)
        if val <= 0.0:
            cap.release()
            raise ValueError(f"fps must be > 0, got {fps}")
        return val
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 0.0:
        cap.release()
        raise ValueError(f"Could not determine FPS of video {video_path}; pass --fps explicitly.")
    return src_fps


def upscale_video_file(
    video_path: str | Path,
    output_path: str | Path,
    *,
    upscale_frame_rgb: Callable[[np.ndarray], np.ndarray],
    fps: Optional[float] = None,
) -> Path:
    """Upscale a video frame-by-frame via FFmpeg, preserving original audio stream when present (C23)."""
    import cv2
    from neurobrix.core.components.ffmpeg import ffmpeg_library
    ffmpeg = ffmpeg_library().get_ffmpeg_exe()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    out_fps = _resolve_video_fps(cap, video_path, fps)
    out_p = Path(output_path)
    if not out_p.suffix:
        out_p = out_p.with_suffix(".mp4")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_out = Path(tmp) / "video_only.mp4"
        writer = None
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                up_rgb = upscale_frame_rgb(frame_bgr[:, :, [2, 1, 0]])
                up_bgr = up_rgb[:, :, [2, 1, 0]]
                if writer is None:
                    h, w = up_bgr.shape[:2]
                    writer = subprocess.Popen(
                        [ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                         "-s", f"{w}x{h}", "-r", f"{out_fps}", "-i", "-",
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(raw_out)],
                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                writer.stdin.write(np.ascontiguousarray(up_bgr, dtype=np.uint8).tobytes())
        finally:
            cap.release()
            if writer is not None:
                writer.stdin.close()
                rc = writer.wait()
                if rc != 0:
                    raise RuntimeError(f"FFmpeg video encode failed (exit {rc}).")
        if not raw_out.exists():
            raise RuntimeError(f"Video {video_path} had no readable frames.")
        # Mux original audio stream (if present) into output_path without -shortest (B11)
        mux = subprocess.run(
            [ffmpeg, "-y", "-i", str(raw_out), "-i", str(video_path),
             "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy", str(out_p)],
            capture_output=True, text=True,
        )
        if mux.returncode != 0:
            raise RuntimeError(f"FFmpeg audio mux failed: {mux.stderr}")
    return out_p
