"""Shared Torch-free upscaler execution pipeline (C13, C21, C22, C23, C24).

Used by both `pytorch/cli/commands/upscale.py` and `triton/cli/commands/upscale.py`,
as well as HTTP upscaler serving. Handles:
- single image (with alpha, grayscale, 16-bit, --outscale, --ext, --face-enhance),
- folder batch (one output file per input image, preserving stem),
- video file (FFmpeg decode/encode + audio copy + --fps).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.module.vision.face_restore import face_components_of, restore_faces_paste_back
from neurobrix.core.module.vision.input_processor import upscale_array, upscale_facts
from neurobrix.core.module.vision.upscale_io import (
    apply_outscale_lanczos4,
    collect_folder_images,
    finalize_upscale_image,
    read_upscale_source,
    save_upscale_image,
    upscale_alpha_channel,
    upscale_video_file,
)
from neurobrix.core.module.vision.upscale_patches import planned_tile_hw, resolve_tile_spec

log = logging.getLogger("neurobrix.upscale_pipeline")

VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"})

_TILE_KEYS = (
    "tile",
    "tile_pad",
    "tile_overlap",
    "pre_pad",
    "patches_size",
    "padding",
    "pad_size",
)


def extract_upscale_options(args: Any) -> Dict[str, Any]:
    """Read upscaler CLI/HTTP options from an argparse Namespace or mapping."""
    get = args.get if isinstance(args, Mapping) else lambda k, d=None: getattr(args, k, d)
    keys = (*_TILE_KEYS, "outscale", "alpha_upsampler", "ext", "face_enhance", "fps", "input_video")
    return {k: get(k, None) for k in keys if get(k, None) is not None}


def extract_tile_overrides(options: Mapping[str, Any]) -> Dict[str, Any]:
    """Collect non-None tiling overrides mapped to `global.<key>`."""
    return {f"global.{k}": options[k] for k in _TILE_KEYS if options.get(k) is not None}


def compute_upscale_plan_hw(
    in_h: int, in_w: int, cache_path: Path, options: Mapping[str, Any],
) -> Tuple[int, int]:
    """Return `(plan_h, plan_w)` for Prism given tiling spec and overrides (C24)."""
    spec = resolve_tile_spec(cache_path, extract_tile_overrides(options))
    return planned_tile_hw(spec, (in_h, in_w)) if spec is not None else (in_h, in_w)


def _denorm_and_crop(raw_nchw: np.ndarray, origin: Any, net_scale: int) -> np.ndarray:
    """Convert raw model output `[1, 3, H, W]` to cropped `[H_out, W_out, 3]` float32 `[0, 1]`."""
    arr = np.asarray(raw_nchw, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    hwc = np.transpose(arr, (1, 2, 0))
    if float(hwc.min()) < -0.1:
        hwc = (hwc + 1.0) * 0.5
    border = int(getattr(origin, "border", 0)) * net_scale
    out_h = int(origin.h) * net_scale
    out_w = int(origin.w) * net_scale
    hwc = hwc[border:border + out_h, border:border + out_w, :]
    return np.clip(hwc, 0.0, 1.0)


def upscale_rgb_array(
    rgb_01: np.ndarray,
    cache_path: Path,
    net_scale: int,
    run_fn: Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
    options: Mapping[str, Any],
    topology: Optional[Mapping[str, Any]] = None,
    face_callbacks: Optional[Tuple[Callable[[np.ndarray], Sequence[np.ndarray]], Callable[[np.ndarray], np.ndarray]]] = None,
) -> np.ndarray:
    """Run upscaler on one RGB float32 `[0, 1]` image with optional face-enhance."""
    facts = upscale_facts(cache_path)
    nchw, origin = upscale_array((np.clip(rgb_01, 0.0, 1.0) * 255.0).astype(np.float32), facts)
    raw = run_fn(nchw, extract_tile_overrides(options))
    out_rgb = _denorm_and_crop(raw, origin, net_scale)
    if options.get("face_enhance"):
        if face_callbacks is not None and topology is not None:
            face_components_of(topology)
            out_rgb = restore_faces_paste_back(
                out_rgb, detect_landmarks=face_callbacks[0], restore_face_512=face_callbacks[1],
            )
        else:
            log.info("--face-enhance ignored: container declares no face enhancement components.")
    return out_rgb


def _resolve_output_with_ext(output_path: Path, resolved_ext: str) -> Path:
    if not resolved_ext:
        return output_path
    want = "." + resolved_ext.lstrip(".")
    if output_path.suffix.lower() != want.lower():
        return output_path.with_suffix(want)
    return output_path


def upscale_single_file(
    input_path: Path,
    output_path: Path,
    cache_path: Path,
    net_scale: int,
    run_fn: Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
    options: Mapping[str, Any],
    topology: Optional[Mapping[str, Any]] = None,
    face_callbacks: Optional[Tuple[Callable[[np.ndarray], Sequence[np.ndarray]], Callable[[np.ndarray], np.ndarray]]] = None,
) -> Path:
    """Upscale one image file preserving alpha, grayscale, 16-bit depth, --outscale, and --ext (C21, C22)."""
    rgb_01, alpha_01, meta = read_upscale_source(input_path, exif_transpose=bool(upscale_facts(cache_path)["exif_transpose"]))
    out_rgb = upscale_rgb_array(rgb_01, cache_path, net_scale, run_fn, options, topology, face_callbacks)
    out_alpha = None
    if alpha_01 is not None:
        out_alpha = upscale_alpha_channel(
            alpha_01,
            run_rgb_01=lambda a3: upscale_rgb_array(
                a3, cache_path, net_scale, run_fn, {**options, "face_enhance": False}, topology,
            ),
            net_scale=net_scale,
            alpha_upsampler=str(options.get("alpha_upsampler") or "realesrgan"),
        )
    outscale = float(options["outscale"]) if options.get("outscale") is not None else None
    arr, resolved_ext = finalize_upscale_image(
        out_rgb, out_alpha, meta, net_scale=net_scale, outscale=outscale, ext=str(options.get("ext") or "auto"),
    )
    final_path = _resolve_output_with_ext(output_path, resolved_ext)
    return save_upscale_image(arr, final_path)


def run_upscale_path(
    input_path: Path,
    output_path: Path,
    cache_path: Path,
    net_scale: int,
    run_fn: Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
    options: Mapping[str, Any],
    topology: Optional[Mapping[str, Any]] = None,
    face_callbacks: Optional[Tuple[Callable[[np.ndarray], Sequence[np.ndarray]], Callable[[np.ndarray], np.ndarray]]] = None,
) -> List[Path]:
    """Dispatch single image, folder batch, or video file upscaling (C21, C22, C23)."""
    if input_path.is_dir():
        images = collect_folder_images(input_path)
        output_path.mkdir(parents=True, exist_ok=True)
        return [
            upscale_single_file(img, output_path / img.name, cache_path, net_scale, run_fn, options, topology, face_callbacks)
            for img in images
        ]
    if input_path.suffix.lower() in VIDEO_EXTENSIONS or options.get("input_video"):
        outscale = float(options["outscale"]) if options.get("outscale") is not None else None
        def _frame(rgb_u8: np.ndarray) -> np.ndarray:
            rgb_f = rgb_u8.astype(np.float32) / 255.0
            up = upscale_rgb_array(rgb_f, cache_path, net_scale, run_fn, options, topology, face_callbacks)
            if outscale is not None and abs(outscale - float(net_scale)) > 1e-6:
                tw = int(round(rgb_u8.shape[1] * outscale))
                th = int(round(rgb_u8.shape[0] * outscale))
                up = np.clip(apply_outscale_lanczos4(up, target_w=tw, target_h=th), 0.0, 1.0)
            return np.round(up * 255.0).astype(np.uint8)
        out_vid = upscale_video_file(
            input_path, output_path, upscale_frame_rgb=_frame,
            fps=float(options["fps"]) if options.get("fps") is not None else None,
        )
        return [out_vid]
    return [upscale_single_file(input_path, output_path, cache_path, net_scale, run_fn, options, topology, face_callbacks)]


def probe_upscale_input(input_path_str: str, cache_path: Path):
    """Load one representative frame/image for Prism sizing (image, folder, or video)."""
    from neurobrix.core.module.vision.input_processor import load_upscale_image
    in_p = Path(input_path_str)
    if in_p.is_dir():
        return load_upscale_image(str(collect_folder_images(in_p)[0]), cache_path)
    if in_p.suffix.lower() in VIDEO_EXTENSIONS:
        import cv2
        cap = cv2.VideoCapture(str(in_p))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Could not read first frame from video {input_path_str}")
        return upscale_array(fr[:, :, ::-1].astype("float32"), upscale_facts(cache_path))
    return load_upscale_image(input_path_str, cache_path)


def container_upscale_scale(cache_path: Path, topology: Mapping[str, Any]) -> int:
    """Read declared integer `config.upscale` from the upscaler component profile (red line 23: zero silent default)."""
    from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
    comps = list((topology.get("components") or {}).keys())
    for comp in comps:
        try:
            cfg, where = component_config(cache_path, comp)
        except Exception:
            continue
        if isinstance(cfg, Mapping) and "upscale" in cfg:
            return int(read_fact(cfg, "upscale", where=where, kind=int))
    raise ContractRefusal("ZERO FALLBACK (red line 23): no upscaler component declares `config.upscale` in profile.json.")


def make_face_callbacks(executor: Any, topology: Mapping[str, Any]):
    """Build `(detect_landmarks, restore_face_512)` executing container-declared face_enhance components (C13)."""
    if not isinstance((topology.get("flow") or {}).get("face_enhance"), Mapping):
        return None
    det_name, rest_name = face_components_of(topology)
    def _to_np(val):
        return val.detach().cpu().numpy() if hasattr(val, "detach") else val.numpy()
    def _detect(img_rgb_01: np.ndarray):
        out = executor.execute({f"{det_name}.input": np.ascontiguousarray(img_rgb_01.transpose(2, 0, 1)[None])})
        lm = _to_np(next(iter(out.values())))
        return [lm[i] for i in range(lm.shape[0])] if lm.ndim == 3 else ([lm] if lm.size == 10 else [])
    def _restore(face_512: np.ndarray) -> np.ndarray:
        nchw = np.ascontiguousarray((face_512.transpose(2, 0, 1)[None] * 2.0 - 1.0).astype(np.float32))
        out = executor.execute({f"{rest_name}.input": nchw})
        arr = _to_np(next(iter(out.values())))[0].transpose(1, 2, 0)
        return np.clip((arr + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    return _detect, _restore
