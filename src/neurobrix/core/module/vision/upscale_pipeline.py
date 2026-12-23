"""Shared Torch-free upscaler execution pipeline (C13, C21, C22, C23, C24).

Used by both `pytorch/cli/commands/upscale.py` and `triton/cli/commands/upscale.py`,
as well as HTTP upscaler serving. Handles:
- single image (with alpha, grayscale, 16-bit, --outscale, --ext),
- folder batch (one output file per input image, preserving stem),
- video file (FFmpeg decode/encode + audio copy + --fps).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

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


def tensor_to_numpy_f32(val: Any) -> np.ndarray:
    """Convert PyTorch Tensor (including bf16/fp16), Triton nbxtensor.Tensor, or numpy array to float32 numpy (B2, D9)."""
    if hasattr(val, "cpu"):
        return val.detach().float().cpu().numpy()
    if hasattr(val, "float") and hasattr(val, "numpy"):
        return val.float().numpy()
    if hasattr(val, "numpy"):
        return np.asarray(val.numpy(), dtype=np.float32)
    return np.asarray(val, dtype=np.float32)


def extract_upscaler_output_np(res: Any, executor: Any, pkg: Any) -> np.ndarray:
    """Extract the upscaler network output via `executor.get_final_output` (never `next(iter(res.values()))`, B1/B2/D9)."""
    val = executor.get_final_output(res) if (executor is not None and hasattr(executor, "get_final_output")) else None
    if val is None and isinstance(res, Mapping):
        order = ((getattr(pkg, "topology", None) or {}).get("flow") or {}).get("order") or ()
        for comp in reversed(list(order)):
            for k, v in res.items():
                if str(k).startswith(f"{comp}."):
                    val = v
                    break
            if val is not None:
                break
        if val is None:
            non_global = [v for k, v in res.items() if not str(k).startswith("global.")]
            val = non_global[-1] if non_global else list(res.values())[-1]
    elif val is None:
        val = res
    return tensor_to_numpy_f32(val)


def extract_upscale_options(args: Any) -> Dict[str, Any]:
    """Read upscaler CLI/HTTP options from an argparse Namespace or mapping."""
    get = args.get if isinstance(args, Mapping) else lambda k, d=None: getattr(args, k, d)
    keys = (*_TILE_KEYS, "outscale", "alpha_upsampler", "ext", "fps", "input_video", "face_enhance", "seed")
    return {k: get(k, None) for k in keys if get(k, None) is not None}


def extract_tile_overrides(options: Mapping[str, Any]) -> Dict[str, Any]:
    """Collect non-None tiling overrides mapped to `global.<key>`."""
    return {f"global.{k}": options[k] for k in _TILE_KEYS if options.get(k) is not None}


def probe_video_hw(video_path: str) -> Optional[Tuple[int, int]]:
    """Return `(height, width)` of the first frame of a video file, or None."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    try:
        ok, fr = cap.read()
        if not ok or fr is None:
            return None
        return (int(fr.shape[0]), int(fr.shape[1]))
    finally:
        cap.release()


def compute_upscale_plan_hw(
    in_h: int, in_w: int, cache_path: Path, options: Mapping[str, Any],
) -> Tuple[int, int]:
    """Return `(plan_h, plan_w)` for Prism given tiling spec and overrides (C24)."""
    from neurobrix.core.module.vision.upscale_patches import tiling_of
    spec = resolve_tile_spec(cache_path, extract_tile_overrides(options))
    if spec is not None:
        return planned_tile_hw(spec, (in_h, in_w))
    tiling_cfg = tiling_of(cache_path) or {}
    facts = upscale_facts(cache_path)
    window_model = bool(facts.get("do_pad")) or int(tiling_cfg.get("multiple_of") or 1) > 1
    if options.get("pre_pad") is not None and window_model and tiling_cfg.get("pre_pad") is None:
        pre_pad = 0
    else:
        pre_pad_val = options.get("pre_pad") if options.get("pre_pad") is not None else tiling_cfg.get("pre_pad")
        pre_pad = int(pre_pad_val) if pre_pad_val is not None else 0
    return (in_h + max(pre_pad, 0), in_w + max(pre_pad, 0))


def _output_processor_of(cache_path: Path):
    import json
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.output_processor import OutputProcessor
    dp = Path(cache_path) / "runtime" / "defaults.json"
    if not dp.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {dp} is missing (required for output_processing / output_range).")
    defaults = json.loads(dp.read_text(encoding="utf-8")) or {}
    return OutputProcessor.from_defaults(defaults, str(dp))


def _denorm_and_crop(raw_nchw: np.ndarray, origin: Any, net_scale: int, output_processor=None) -> np.ndarray:
    """Convert raw model output `[1, 3, H, W]` to cropped `[H_out, W_out, 3]` float32 `[0, 1]` using contract 2.7."""
    arr = np.asarray(raw_nchw, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    hwc = np.transpose(arr, (1, 2, 0))
    border = int(getattr(origin, "border", 0)) * net_scale
    out_h = int(origin.h) * net_scale
    out_w = int(origin.w) * net_scale
    hwc = hwc[border:border + out_h, border:border + out_w, :]
    if output_processor is not None:
        return output_processor.process_array(hwc)
    return np.clip(hwc, 0.0, 1.0)


def upscale_rgb_array(
    rgb_01: np.ndarray,
    cache_path: Path,
    net_scale: int,
    run_fn: Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
    options: Mapping[str, Any],
    topology: Optional[Mapping[str, Any]] = None,
    output_processor=None,
) -> np.ndarray:
    """Run upscaler on one RGB float32 `[0, 1]` image with pre_pad/pad_size (B7)."""
    from neurobrix.core.module.vision.upscale_patches import tiling_of
    facts = dict(upscale_facts(cache_path))
    tiling_cfg = tiling_of(cache_path) or {}
    window_model = bool(facts.get("do_pad")) or int(tiling_cfg.get("multiple_of") or 1) > 1
    if options.get("pre_pad") is not None and window_model and tiling_cfg.get("pre_pad") is None:
        log.info("--pre-pad=%s ignored: container uses window alignment, not pre_pad.", options["pre_pad"])
        pre_pad = 0
    else:
        pre_pad_val = options.get("pre_pad") if options.get("pre_pad") is not None else tiling_cfg.get("pre_pad")
        pre_pad = int(pre_pad_val) if pre_pad_val is not None else 0
    if pre_pad < 0:
        raise ValueError(f"pre_pad must be >= 0, got {pre_pad}")
    if options.get("pad_size") is not None:
        ps = int(options["pad_size"])
        if ps < 0:
            raise ValueError(f"pad_size must be >= 0, got {ps}")
        if facts.get("patches") is not None:
            facts["border_pad"] = ps
        else:
            log.info("--pad-size=%d ignored: container declares no patches/border_pad.", ps)
    if options.get("tile") is not None and facts.get("patches") is not None and not tiling_cfg:
        log.info("--tile=%s ignored: container uses patches, not tiling.", options["tile"])
    op = output_processor if output_processor is not None else _output_processor_of(cache_path)
    nchw, origin = upscale_array((np.clip(rgb_01, 0.0, 1.0) * 255.0).astype(np.float32), facts)
    if pre_pad > 0:
        nchw = np.ascontiguousarray(np.pad(nchw, ((0, 0), (0, 0), (0, pre_pad), (0, pre_pad)), mode="reflect"))
    raw = run_fn(nchw, extract_tile_overrides(options))
    return _denorm_and_crop(raw, origin, net_scale, output_processor=op)


def _resolve_output_with_ext(output_path: Path, resolved_ext: str) -> Path:
    if not resolved_ext:
        return output_path
    want = "." + resolved_ext.lstrip(".")
    if output_path.suffix.lower() != want.lower():
        return output_path.with_suffix(want)
    return output_path



def _rgb_to_bgr_preserve_alpha(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 4:
        return np.ascontiguousarray(np.concatenate([arr[:, :, 2::-1], arr[:, :, 3:4]], axis=2))
    return np.ascontiguousarray(arr[:, :, ::-1])


def _face_enhance_active(topology: Optional[Mapping[str, Any]], options: Mapping[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]]]:
    if not topology:
        return False, None
    from neurobrix.core.module.vision.face_restoration import parse_face_enhancement_spec
    fe = parse_face_enhancement_spec(topology)
    req = options.get("face_enhance")
    if fe is None:
        if req:
            log.info("Note: --face-enhance ignored (container declares no flow.face_enhancement).")
        return False, None
    return (bool(fe["default"]) if req is None else bool(req)), fe


def _maybe_enhance_faces(
    orig_bgr: np.ndarray,
    bg_rgb: np.ndarray,
    eff_outscale: float,
    cache_path: Path,
    topology: Optional[Mapping[str, Any]],
    options: Mapping[str, Any],
    face_session: Any = None,
) -> np.ndarray:
    active, _ = _face_enhance_active(topology, options)
    if not active:
        return bg_rgb
    bg_bgr = _rgb_to_bgr_preserve_alpha(bg_rgb)
    if face_session is not None:
        return _rgb_to_bgr_preserve_alpha(face_session.enhance(orig_bgr, bg_bgr, eff_outscale))
    from neurobrix.core.module.vision.face_restoration import run_face_enhancement_companion
    out_bgr = run_face_enhancement_companion(
        orig_bgr, bg_bgr, eff_outscale, cache_path, topology,
        requested=options.get("face_enhance"),
        mode=str(options.get("mode") or "compiled"),
        hardware_id=options.get("hardware_id"),
        seed=options.get("seed"),
        container_resolver=options.get("_face_container_resolver"),
        run_container_fn=options.get("_face_run_container_fn"),
    )
    return _rgb_to_bgr_preserve_alpha(out_bgr)

def upscale_single_file(
    input_path: Path,
    output_path: Path,
    cache_path: Path,
    net_scale: int,
    run_fn: Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
    options: Mapping[str, Any],
    topology: Optional[Mapping[str, Any]] = None,
    face_session: Any = None,
) -> Path:
    """Upscale one image file preserving alpha, grayscale, 16-bit depth, --outscale, and --ext (C21, C22)."""
    if options.get("fps") is not None:
        log.info("--fps=%s ignored: input is an image, not a video.", options["fps"])
    op = _output_processor_of(cache_path)
    rgb_01, alpha_01, meta = read_upscale_source(input_path, exif_transpose=bool(upscale_facts(cache_path)["exif_transpose"]))
    out_rgb = upscale_rgb_array(rgb_01, cache_path, net_scale, run_fn, options, topology, output_processor=op)
    out_alpha = None
    if alpha_01 is not None:
        out_alpha = upscale_alpha_channel(
            alpha_01,
            run_rgb_01=lambda a3: upscale_rgb_array(a3, cache_path, net_scale, run_fn, options, topology, output_processor=op),
            net_scale=net_scale,
            alpha_upsampler=str(options.get("alpha_upsampler") or "realesrgan"),
        )
    outscale = float(options["outscale"]) if options.get("outscale") is not None else None
    req_ext = str(options["ext"]) if options.get("ext") is not None else "auto"
    arr, resolved_ext = finalize_upscale_image(
        out_rgb, out_alpha, meta, net_scale=net_scale, outscale=outscale, ext=req_ext, output_processor=op,
    )
    if topology is not None and _face_enhance_active(topology, options)[0]:
        import cv2
        orig_bgr = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
        eff_scale = outscale if outscale is not None else float(net_scale)
        arr = _maybe_enhance_faces(orig_bgr, arr, eff_scale, cache_path, topology, options, face_session=face_session)
    if not resolved_ext:
        if output_path.suffix:
            final_path = output_path.with_suffix(".png") if (out_alpha is not None and output_path.suffix.lower() in (".jpg", ".jpeg")) else output_path
        else:
            final_path = _resolve_output_with_ext(output_path, "png" if out_alpha is not None else meta.source_ext)
    else:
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
) -> List[Path]:
    """Dispatch single image, folder batch, or video file upscaling (C21, C22, C23)."""
    def _open_face_session():
        from contextlib import nullcontext
        active, fe = _face_enhance_active(topology, options)
        if not active or fe is None or options.get("_face_run_container_fn") is not None:
            return nullcontext(None)
        from neurobrix.core.module.vision.face_restoration import FaceEnhancementSession
        from neurobrix.core.module.vision.vace_prepare_chain import resolve_companion_container
        resolver = options.get("_face_container_resolver") or resolve_companion_container
        cpath = resolver(fe["container"], cache_path)
        return FaceEnhancementSession(
            cpath, mode=str(options.get("mode") or "compiled"),
            hardware_id=options.get("hardware_id"), seed=options.get("seed"),
        )

    if input_path.is_dir():
        images = collect_folder_images(input_path)
        if not images:
            raise ValueError(f"No supported image files found in folder: {input_path}")
        output_path.mkdir(parents=True, exist_ok=True)
        with _open_face_session() as f_sess:
            return [
                upscale_single_file(img, output_path / img.name, cache_path, net_scale, run_fn, options, topology, face_session=f_sess)
                for img in images
            ]
    if input_path.suffix.lower() in VIDEO_EXTENSIONS or options.get("input_video"):
        outscale = float(options["outscale"]) if options.get("outscale") is not None else None
        if outscale is not None and outscale <= 0:
            raise ValueError(f"outscale must be > 0, got {outscale}")
        op = _output_processor_of(cache_path)
        with _open_face_session() as f_sess:
            def _frame(rgb_u8: np.ndarray) -> np.ndarray:
                rgb_f = rgb_u8.astype(np.float32) / 255.0
                up = upscale_rgb_array(rgb_f, cache_path, net_scale, run_fn, options, topology, output_processor=op)
                out_u8 = op.to_integers(up, 8) if op is not None else np.round(np.clip(up, 0.0, 1.0) * 255.0).astype(np.uint8)
                if outscale is not None and abs(outscale - float(net_scale)) > 1e-6:
                    tw = int(rgb_u8.shape[1] * outscale)
                    th = int(rgb_u8.shape[0] * outscale)
                    out_u8 = apply_outscale_lanczos4(out_u8, target_w=tw, target_h=th)
                if topology is not None and _face_enhance_active(topology, options)[0]:
                    eff_scale = outscale if outscale is not None else float(net_scale)
                    out_u8 = _maybe_enhance_faces(rgb_u8[:, :, ::-1].copy(), out_u8, eff_scale, cache_path, topology, options, face_session=f_sess)
                return out_u8
            out_vid = upscale_video_file(
                input_path, output_path, upscale_frame_rgb=_frame,
                fps=float(options["fps"]) if options.get("fps") is not None else None,
            )
            return [out_vid]
    return [upscale_single_file(input_path, output_path, cache_path, net_scale, run_fn, options, topology)]


def probe_upscale_input(input_path_str: str, cache_path: Path):
    """Load one representative frame/image for Prism sizing (image, folder, or video)."""
    from neurobrix.core.module.vision.input_processor import load_upscale_image
    in_p = Path(input_path_str)
    if in_p.is_dir():
        imgs = collect_folder_images(in_p)
        if not imgs:
            raise ValueError(f"No supported image files found in folder: {in_p}")
        return load_upscale_image(str(imgs[0]), cache_path)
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

