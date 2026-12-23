"""Shared torch-free image/video preparation brick (Amendment 69, contract f1cd0a09).

Implements `flow.preparation` (5 fits, 5 gives) and `computes: opencv_bgr_to_grey` for both PyTorch
and Triton branches, plus pure-NumPy NMS shared with `flow.face_restoration`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.module.vision.vace_inputs import is_still_image_path

def _cv2():
    import cv2
    return cv2


_CV2_INTERP_NAMES: Dict[str, str] = {
    "opencv_lanczos4": "INTER_LANCZOS4",
    "lanczos4": "INTER_LANCZOS4",
    "opencv_area": "INTER_AREA",
    "area": "INTER_AREA",
    "opencv_cubic": "INTER_CUBIC",
    "cubic": "INTER_CUBIC",
    "opencv_linear": "INTER_LINEAR",
    "linear": "INTER_LINEAR",
}

_FIT_REQUIRED: Dict[str, Tuple[str, ...]] = {
    "short_side": ("side", "at_most", "multiple", "larger", "smaller"),
    "cover": ("height", "width", "multiple", "resample", "resized_on"),
    "pad_to_multiple": ("multiple", "mode"),
    "letterbox": ("height", "width", "value", "resample"),
    "box": ("height", "width", "padding", "resample", "without_a_box"),
}

_GIVES_REQUIRED: Dict[str, Tuple[str, ...]] = {
    "depth_map": ("back_on", "larger", "smaller", "rounding"),
    "line_map": ("rounding",),
    "flow_wheel": ("wheel", "epsilon", "beyond_the_longest", "rounding", "first_picture_twice"),
    "boxes": ("strides", "score_threshold", "nms_threshold", "areas_hold_their_edge", "kept_score", "kept_class"),
    "skeleton": ("split_ratio", "visible", "colour_order", "body", "face", "hands", "larger", "smaller"),
}


def cv2_interp(name: Any, *, where: str = "flow.preparation") -> int:
    """Resolve an OpenCV interpolation name from the contract, refusing unknown names."""
    if not isinstance(name, str) or name not in _CV2_INTERP_NAMES:
        raise ContractRefusal(
            f"ZERO FALLBACK: unknown interpolation {name!r} in {where}; expected one of {sorted(_CV2_INTERP_NAMES)}."
        )
    return getattr(_cv2(), _CV2_INTERP_NAMES[name])


def round_to_u8(arr: np.ndarray, rounding: Any, *, where: str = "flow.preparation") -> np.ndarray:
    """Convert a [0, 255] float array to uint8 using contract `rounding` ('floor' or 'nearest_even')."""
    clipped = np.clip(arr, 0.0, 255.0)
    if rounding == "floor":
        return np.floor(clipped).astype(np.uint8)
    if rounding == "nearest_even":
        return np.rint(clipped).astype(np.uint8)
    raise ContractRefusal(
        f"ZERO FALLBACK: unknown rounding {rounding!r} in {where}; expected 'floor' or 'nearest_even'."
    )


def require_keys(obj: Mapping[str, Any], keys: Sequence[str], *, where: str) -> None:
    for k in keys:
        if k not in obj:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): missing required key '{k}' in {where}.")


def parse_preparation_spec(topology: Mapping[str, Any], model: str = "the container") -> Dict[str, Any]:
    """Validate and return `topology.flow.preparation` per Amendment 69 (contract f1cd0a09)."""
    flow = topology.get("flow") if isinstance(topology, Mapping) else None
    if not isinstance(flow, Mapping) or not isinstance(flow.get("preparation"), Mapping):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {model} topology.flow.preparation is required.")
    prep = dict(flow["preparation"])
    where = f"{model} topology.flow.preparation"
    require_keys(prep, ("pictures", "channel_order", "fit", "divide", "mean", "std", "gives"), where=where)
    if prep["pictures"] not in (1, 2):
        raise ContractRefusal(f"ZERO FALLBACK: {where}.pictures must be 1 or 2, got {prep['pictures']!r}.")
    if prep["channel_order"] not in ("rgb", "bgr"):
        raise ContractRefusal(f"ZERO FALLBACK: {where}.channel_order must be 'rgb' or 'bgr', got {prep['channel_order']!r}.")
    if not isinstance(prep["fit"], list):
        raise ContractRefusal(f"ZERO FALLBACK: {where}.fit must be a list.")
    for idx, step in enumerate(prep["fit"]):
        if not isinstance(step, Mapping) or "method" not in step:
            raise ContractRefusal(f"ZERO FALLBACK: {where}.fit[{idx}] must be a mapping with 'method'.")
        method = step["method"]
        if method not in _FIT_REQUIRED:
            raise ContractRefusal(
                f"ZERO FALLBACK: unknown {where}.fit[{idx}].method {method!r}; expected one of {sorted(_FIT_REQUIRED)}."
            )
        require_keys(step, _FIT_REQUIRED[method], where=f"{where}.fit[{idx}] ({method})")
    gives = prep["gives"]
    if not isinstance(gives, Mapping) or "method" not in gives:
        raise ContractRefusal(f"ZERO FALLBACK: {where}.gives must be a mapping with 'method'.")
    gmethod = gives["method"]
    if gmethod not in _GIVES_REQUIRED:
        raise ContractRefusal(
            f"ZERO FALLBACK: unknown {where}.gives.method {gmethod!r}; expected one of {sorted(_GIVES_REQUIRED)}."
        )
    require_keys(gives, _GIVES_REQUIRED[gmethod], where=f"{where}.gives ({gmethod})")
    return prep


def parse_prepared_by(spec: Mapping[str, Any], model: str = "the container") -> Dict[str, Dict[str, Any]]:
    """Return `vace_control_conditioning.prepared_by` mapping (empty dict if not declared)."""
    raw = spec.get("prepared_by")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK: {model} vace_control_conditioning.prepared_by must be a mapping.")
    out: Dict[str, Dict[str, Any]] = {}
    for task, entry in raw.items():
        if not isinstance(entry, Mapping):
            raise ContractRefusal(f"ZERO FALLBACK: {model} prepared_by.{task} must be a mapping.")
        where = f"{model} prepared_by.{task}"
        require_keys(entry, ("containers", "draws", "computes"), where=where)
        has_containers = bool(entry["containers"])
        has_computes = entry["computes"] is not None
        if has_containers == has_computes:
            raise ContractRefusal(f"ZERO FALLBACK: {where} must set exactly one of 'containers' or 'computes'.")
        out[str(task)] = {
            "containers": list(entry["containers"]) if has_containers else [],
            "draws": list(entry["draws"]) if entry["draws"] is not None else None,
            "computes": str(entry["computes"]) if has_computes else None,
        }
    return out


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    nms_thr: float,
    *,
    areas_hold_their_edge: bool,
) -> List[int]:
    """Pure-NumPy greedy NMS (strictly drops boxes with IoU > nms_thr; stable descending sort)."""
    if len(scores) == 0:
        return []
    edge = 1.0 if areas_hold_their_edge else 0.0
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + edge) * np.maximum(0.0, y2 - y1 + edge)
    order = np.argsort(-scores, kind="mergesort")
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.maximum(0.0, xx2 - xx1 + edge)
        h = np.maximum(0.0, yy2 - yy1 + edge)
        inter = w * h
        denom = areas[i] + areas[rest] - inter
        ovr = np.where(denom > 0.0, inter / denom, 0.0)
        order = rest[ovr <= nms_thr]
    return keep


def compute_opencv_bgr_to_grey(frames_rgb: Sequence[np.ndarray]) -> List[np.ndarray]:
    """No-network `opencv_bgr_to_grey`: applies OpenCV BGR2GRAY to RGB frames (annotators/gray.py:14)."""
    out: List[np.ndarray] = []
    for fr in frames_rgb:
        gray = _cv2().cvtColor(np.asarray(fr, dtype=np.uint8), _cv2().COLOR_BGR2GRAY)
        out.append(np.repeat(gray[:, :, None], 3, axis=2))
    return out


def read_preparation_media(path: Any) -> Tuple[List[np.ndarray], Optional[float], bool]:
    """Read an image (PIL RGB without EXIF rotation) or video (OpenCV BGR->RGB + fps)."""
    p = Path(str(path))
    if not p.is_file():
        raise FileNotFoundError(f"Preparation input not found: {p}")
    if is_still_image_path(p):
        from PIL import Image
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return [arr], None, False
    cap = _cv2().VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"ZERO FALLBACK: OpenCV could not open video {str(p)!r}.")
    fps = float(cap.get(_cv2().CAP_PROP_FPS) or 0.0)
    frames: List[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(_cv2().cvtColor(bgr, _cv2().COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"ZERO FALLBACK: video {str(p)!r} holds 0 readable frames.")
    return frames, (fps if fps > 0.0 else None), True


def write_preparation_media(
    frames_rgb: Sequence[np.ndarray],
    output_path: Any,
    *,
    fps: Optional[float],
    is_video: bool,
) -> Path:
    """Write prepared RGB uint8 frames as a 3-byte image or an H.264 video (quality 8, input fps)."""
    out = Path(str(output_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    if not is_video:
        from PIL import Image
        Image.fromarray(np.asarray(frames_rgb[0], dtype=np.uint8), mode="RGB").save(out)
        return out
    import imageio_ffmpeg
    h, w = frames_rgb[0].shape[:2]
    rate = float(fps) if (fps is not None and fps > 0.0) else 16.0
    writer = imageio_ffmpeg.write_frames(
        str(out), (w, h), fps=rate, codec="libx264", quality=8, macro_block_size=1,
    )
    writer.send(None)
    try:
        for fr in frames_rgb:
            writer.send(np.ascontiguousarray(fr, dtype=np.uint8))
    finally:
        writer.close()
    return out


# ---------------------------------------------------------------------------
# Fit helpers (5 contract methods)
# ---------------------------------------------------------------------------

def _fit_short_side(img: np.ndarray, step: Mapping[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = img.shape[:2]
    side = step["side"]
    at_most = step["at_most"]
    mult = float(step["multiple"])
    if side is not None:
        target = float(side)
    else:
        target = float(min(int(at_most), min(h, w))) if at_most is not None else float(min(h, w))
    k = target / float(min(h, w))
    out_h = int(np.round(float(h) * k / mult)) * int(mult)
    out_w = int(np.round(float(w) * k / mult)) * int(mult)
    interp = cv2_interp(step["larger"] if k > 1.0 else step["smaller"], where="fit.short_side")
    resized = _cv2().resize(img, (out_w, out_h), interpolation=interp)
    return resized, {"short_side_k": k, "work_hw": (out_h, out_w)}


def _fit_cover(img: np.ndarray, step: Mapping[str, Any], divide: Optional[float]) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = img.shape[:2]
    th, tw, mult = float(step["height"]), float(step["width"]), int(step["multiple"])
    s = max(th / float(h), tw / float(w))

    def _side(n: int, target: float) -> int:
        y = int(np.round(n * s / mult)) * mult
        return int(math.ceil(n * s / mult)) * mult if y < target else y

    out_h, out_w = _side(h, th), _side(w, tw)
    interp = cv2_interp(step["resample"], where="fit.cover")
    resized_on = step["resized_on"]
    if resized_on == "floats":
        src = img.astype(np.float64) / float(divide) if divide is not None else img.astype(np.float64)
        out = _cv2().resize(src, (out_w, out_h), interpolation=interp)
        return out, {"already_divided": divide is not None, "work_hw": (out_h, out_w)}
    if resized_on == "bytes":
        out = _cv2().resize(img, (out_w, out_h), interpolation=interp)
        return out, {"already_divided": False, "work_hw": (out_h, out_w)}
    raise ContractRefusal(f"ZERO FALLBACK: unknown fit.cover.resized_on {resized_on!r}; expected 'bytes' or 'floats'.")


def _fit_pad_to_multiple(img: np.ndarray, step: Mapping[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = img.shape[:2]
    mult = int(step["multiple"])
    mode = step["mode"]
    if mode != "replicate":
        raise ContractRefusal(f"ZERO FALLBACK: unknown fit.pad_to_multiple.mode {mode!r}; expected 'replicate'.")
    ph, pw = (-h) % mult, (-w) % mult
    top, bottom = ph // 2, ph - ph // 2
    left, right = pw // 2, pw - pw // 2
    padded = _cv2().copyMakeBorder(img, top, bottom, left, right, borderType=_cv2().BORDER_REPLICATE)
    return padded, {"pad_hw": (top, bottom, left, right), "work_hw": padded.shape[:2]}


def _fit_letterbox(img: np.ndarray, step: Mapping[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = img.shape[:2]
    th, tw = int(step["height"]), int(step["width"])
    val = int(step["value"])
    r = min(float(th) / float(h), float(tw) / float(w))
    nh, nw = int(h * r), int(w * r)
    interp = cv2_interp(step["resample"], where="fit.letterbox")
    resized = _cv2().resize(img, (nw, nh), interpolation=interp).astype(np.uint8)
    canvas = np.full((th, tw, 3), val, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, {"letterbox_ratio": r, "letterbox_hw": (th, tw)}


def _bbox_xyxy2cs(bbox: np.ndarray, padding: float) -> Tuple[np.ndarray, np.ndarray]:
    dt = np.float64 if bbox.dtype == np.float64 else np.float32
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=dt)
    scale = np.array([(x2 - x1) * padding, (y2 - y1) * padding], dtype=dt)
    return center, scale


def _get_3rd_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = a - b
    return b + np.array([-direction[1], direction[0]], dtype=np.float32)


def _top_down_affine(img: np.ndarray, center: np.ndarray, scale: np.ndarray, out_w: int, out_h: int, interp: int) -> Tuple[np.ndarray, np.ndarray]:
    dt = np.float64 if scale.dtype == np.float64 else np.float32
    w, h = float(scale[0]), float(scale[1])
    aspect = float(out_w) / float(out_h)
    if w > aspect * h:
        scale = np.array([w, w / aspect], dtype=dt)
    else:
        scale = np.array([h * aspect, h], dtype=dt)
    src_dir = np.array([0.0, scale[0] * -0.5], dtype=np.float32)
    dst_dir = np.array([0.0, float(out_w) * -0.5], dtype=np.float32)
    src = np.zeros((3, 2), dtype=np.float32)
    src[0], src[1] = center, center + src_dir
    src[2] = _get_3rd_point(src[0], src[1])
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = [out_w * 0.5, out_h * 0.5]
    dst[1] = dst[0] + dst_dir
    dst[2] = _get_3rd_point(dst[0], dst[1])
    mat = _cv2().getAffineTransform(src, dst)
    warped = _cv2().warpAffine(img, mat, (int(out_w), int(out_h)), flags=interp)
    return warped, scale


def _fit_boxes(img: np.ndarray, step: Mapping[str, Any], boxes: Optional[np.ndarray]) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    h, w = img.shape[:2]
    out_h, out_w = int(step["height"]), int(step["width"])
    padding = float(step["padding"])
    interp = cv2_interp(step["resample"], where="fit.box")
    if boxes is None or len(boxes) == 0:
        if step["without_a_box"] != "whole_picture":
            raise ContractRefusal(
                f"ZERO FALLBACK: unknown fit.box.without_a_box {step['without_a_box']!r}; expected 'whole_picture'."
            )
        active_boxes = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    else:
        active_boxes = np.asarray(boxes, dtype=np.float32)
    crops: List[np.ndarray] = []
    centers: List[np.ndarray] = []
    scales: List[np.ndarray] = []
    for bb in active_boxes:
        c, s = _bbox_xyxy2cs(bb, padding)
        crop, adj_s = _top_down_affine(img, c, s, out_w, out_h, interp)
        crops.append(crop)
        centers.append(c)
        scales.append(adj_s)
    return crops, {"box_centers": centers, "box_scales": scales, "box_input_wh": (out_w, out_h), "work_hw": (h, w)}


def _normalize_image(arr: np.ndarray, prep: Mapping[str, Any], *, already_divided: bool) -> np.ndarray:
    x = arr.astype(np.float32)
    if not already_divided and prep["divide"] is not None:
        x = x / np.float32(prep["divide"])
    if prep["mean"] is not None:
        x = x - np.asarray(prep["mean"], dtype=np.float32).reshape(1, 1, 3)
    if prep["std"] is not None:
        x = x / np.asarray(prep["std"], dtype=np.float32).reshape(1, 1, 3)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def prepare_frame_tensors(
    frame_rgb: np.ndarray,
    prep: Mapping[str, Any],
    *,
    boxes: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Run `channel_order` + `fit[]` + `divide`/`mean`/`std` on one RGB uint8 frame.

    Returns `(list_of_NCHW_float32_tensors, meta)`. Multi-crop (`fit.box`) produces one tensor per box.
    """
    orig_h, orig_w = frame_rgb.shape[:2]
    img = frame_rgb[..., ::-1].copy() if prep["channel_order"] == "bgr" else np.asarray(frame_rgb, dtype=np.uint8).copy()
    meta: Dict[str, Any] = {"orig_hw": (orig_h, orig_w), "work_hw": (orig_h, orig_w), "already_divided": False}
    crops: Optional[List[np.ndarray]] = None
    for step in prep["fit"]:
        method = step["method"]
        if method == "short_side":
            img, m = _fit_short_side(img, step)
            meta.update(m)
        elif method == "cover":
            img, m = _fit_cover(img, step, prep["divide"])
            meta.update(m)
        elif method == "pad_to_multiple":
            img, m = _fit_pad_to_multiple(img, step)
            meta.update(m)
        elif method == "letterbox":
            img, m = _fit_letterbox(img, step)
            meta.update(m)
        elif method == "box":
            crops, m = _fit_boxes(img, step, boxes)
            meta.update(m)
    items = crops if crops is not None else [img]
    tensors = [_normalize_image(item, prep, already_divided=bool(meta["already_divided"])) for item in items]
    return tensors, meta


# ---------------------------------------------------------------------------
# Gives helpers (5 contract methods)
# ---------------------------------------------------------------------------

def resize_linear_align_corners(arr_2d: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Exact bilinear resize with `align_corners=True` matching torch.nn.functional.interpolate."""
    src = np.asarray(arr_2d, dtype=np.float32)
    in_h, in_w = src.shape
    if (in_h, in_w) == (out_h, out_w):
        return src.copy()
    ys = np.linspace(0.0, float(in_h - 1), out_h, dtype=np.float64) if out_h > 1 else np.zeros(1, dtype=np.float64)
    xs = np.linspace(0.0, float(in_w - 1), out_w, dtype=np.float64) if out_w > 1 else np.zeros(1, dtype=np.float64)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0).astype(np.float32)[:, None]
    wx = (xs - x0).astype(np.float32)[None, :]
    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _decode_depth_map(raw: np.ndarray, gives: Mapping[str, Any], meta: Mapping[str, Any]) -> np.ndarray:
    d = np.asarray(raw, dtype=np.float32)
    while d.ndim > 2:
        d = d[0]
    orig_h, orig_w = meta["orig_hw"]
    back_on = gives["back_on"]
    if back_on == "floats":
        f_name = gives["larger"] if (orig_h * orig_w > d.shape[0] * d.shape[1]) else gives["smaller"]
        if f_name == "linear_align_corners":
            d = resize_linear_align_corners(d, orig_h, orig_w)
        else:
            d = _cv2().resize(d, (orig_w, orig_h), interpolation=cv2_interp(f_name, where="gives.depth_map"))
        d = d - float(d.min())
        mx = float(d.max())
        if mx > 0.0:
            d = d / mx
        u8 = round_to_u8(d * 255.0, gives["rounding"], where="gives.depth_map")
        return np.repeat(u8[:, :, None], 3, axis=2)
    if back_on == "bytes":
        d = d - float(d.min())
        mx = float(d.max())
        if mx > 0.0:
            d = d / mx
        u8 = round_to_u8(d * 255.0, gives["rounding"], where="gives.depth_map")
        rgb = np.repeat(u8[:, :, None], 3, axis=2)
        k_fwd = float(meta.get("short_side_k", 1.0))
        f_name = gives["larger"] if k_fwd > 1.0 else gives["smaller"]
        return _cv2().resize(rgb, (orig_w, orig_h), interpolation=cv2_interp(f_name, where="gives.depth_map"))
    raise ContractRefusal(f"ZERO FALLBACK: unknown gives.depth_map.back_on {back_on!r}; expected 'bytes' or 'floats'.")


def _decode_line_map(raw: np.ndarray, gives: Mapping[str, Any]) -> np.ndarray:
    y = np.asarray(raw, dtype=np.float32)
    while y.ndim > 2:
        y = y[0]
    u8 = round_to_u8(y * 255.0, gives["rounding"], where="gives.line_map")
    return np.repeat(u8[:, :, None], 3, axis=2)


def _make_colorwheel(wheel: Sequence[int]) -> np.ndarray:
    ry, yg, gc, cb, bm, mr = (int(v) for v in wheel)
    ncols = ry + yg + gc + cb + bm + mr
    cw = np.zeros((ncols, 3), dtype=np.float64)
    col = 0
    cw[0:ry, 0] = 255
    cw[0:ry, 1] = np.floor(255 * np.arange(0, ry) / ry)
    col += ry
    cw[col:col + yg, 0] = 255 - np.floor(255 * np.arange(0, yg) / yg)
    cw[col:col + yg, 1] = 255
    col += yg
    cw[col:col + gc, 1] = 255
    cw[col:col + gc, 2] = np.floor(255 * np.arange(0, gc) / gc)
    col += gc
    cw[col:col + cb, 1] = 255 - np.floor(255 * np.arange(0, cb) / cb)
    cw[col:col + cb, 2] = 255
    col += cb
    cw[col:col + bm, 2] = 255
    cw[col:col + bm, 0] = np.floor(255 * np.arange(0, bm) / bm)
    col += bm
    cw[col:col + mr, 2] = 255 - np.floor(255 * np.arange(0, mr) / mr)
    cw[col:col + mr, 0] = 255
    return cw


def _decode_flow_wheel(raw: np.ndarray, gives: Mapping[str, Any]) -> np.ndarray:
    fl = np.asarray(raw, dtype=np.float64)
    if fl.ndim == 4:
        fl = fl[0]
    if fl.shape[0] == 2 and fl.shape[2] != 2:
        fl = fl.transpose(1, 2, 0)
    u, v = fl[:, :, 0], fl[:, :, 1]
    rad = np.sqrt(np.square(u) + np.square(v))
    rad_max = float(np.max(rad))
    eps = float(gives["epsilon"])
    u = u / (rad_max + eps)
    v = v / (rad_max + eps)
    cw = _make_colorwheel(gives["wheel"])
    ncols = cw.shape[0]
    rad = np.sqrt(np.square(u) + np.square(v))
    a = np.arctan2(-v, -u) / np.pi
    fk = (a + 1.0) / 2.0 * (ncols - 1)
    k0 = np.floor(fk).astype(np.int32)
    k1 = k0 + 1
    k1[k1 == ncols] = 0
    f = fk - k0
    beyond = float(gives["beyond_the_longest"])
    out = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.uint8)
    for i in range(3):
        tmp = cw[:, i]
        col = (1.0 - f) * (tmp[k0] / 255.0) + f * (tmp[k1] / 255.0)
        idx = rad <= 1.0
        col[idx] = 1.0 - rad[idx] * (1.0 - col[idx])
        col[~idx] = col[~idx] * beyond
        out[:, :, i] = round_to_u8(255.0 * col, gives["rounding"], where="gives.flow_wheel")
    return out


def _decode_boxes(raw: np.ndarray, gives: Mapping[str, Any], meta: Mapping[str, Any]) -> np.ndarray:
    preds = np.asarray(raw, dtype=np.float32).copy()
    if preds.ndim == 2:
        preds = preds[None]
    th, tw = meta["letterbox_hw"]
    strides = [int(s) for s in gives["strides"]]
    grids, exp_strides = [], []
    for stride in strides:
        hs, ws = th // stride, tw // stride
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        g = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
        grids.append(g)
        exp_strides.append(np.full((1, g.shape[1], 1), stride, dtype=np.float32))
    grids_cat = np.concatenate(grids, axis=1)
    strides_cat = np.concatenate(exp_strides, axis=1)
    preds[..., :2] = (preds[..., :2] + grids_cat) * strides_cat
    preds[..., 2:4] = np.exp(preds[..., 2:4]) * strides_cat
    p0 = preds[0]
    boxes = p0[:, :4]
    scores = p0[:, 4:5] * p0[:, 5:]
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    xyxy /= float(meta["letterbox_ratio"])
    score_thr = float(gives["score_threshold"])
    nms_thr = float(gives["nms_threshold"])
    edge = bool(gives["areas_hold_their_edge"])
    dets: List[np.ndarray] = []
    for cls_ind in range(scores.shape[1]):
        cs = scores[:, cls_ind]
        mask = cs > score_thr
        if not np.any(mask):
            continue
        vb, vs = xyxy[mask], cs[mask]
        keep = nms_boxes(vb, vs, nms_thr, areas_hold_their_edge=edge)
        if keep:
            dets.append(np.concatenate([vb[keep], vs[keep, None], np.full((len(keep), 1), cls_ind)], axis=1))
    if not dets:
        return np.zeros((0, 4), dtype=np.float32)
    all_dets = np.concatenate(dets, axis=0)
    kept = (all_dets[:, 4] > float(gives["kept_score"])) & (all_dets[:, 5] == int(gives["kept_class"]))
    return np.ascontiguousarray(all_dets[kept, :4], dtype=np.float32)


def _hsv_to_rgb_255(h: float) -> Tuple[float, float, float]:
    h6 = (h % 1.0) * 6.0
    i = int(math.floor(h6))
    f = h6 - i
    q, t = 1.0 - f, f
    rgb = [(1.0, t, 0.0), (q, 1.0, 0.0), (0.0, 1.0, t), (0.0, q, 1.0), (t, 0.0, 1.0), (1.0, 0.0, q)][i % 6]
    return (rgb[0] * 255.0, rgb[1] * 255.0, rgb[2] * 255.0)


def _draw_body(canvas: np.ndarray, body_pts: np.ndarray, body_sub: np.ndarray, body_cfg: Mapping[str, Any]) -> np.ndarray:
    work_h, work_w = canvas.shape[:2]
    nums, n_body = body_sub.shape
    sw = int(body_cfg["stick_width"])
    colours = body_cfg["colours"]
    for i, limb in enumerate(body_cfg["limbs"]):
        for n in range(nums):
            idx_pair = body_sub[n, [int(limb[0]), int(limb[1])]]
            if -1 in idx_pair:
                continue
            ys = body_pts[idx_pair, 0] * float(work_w)
            xs = body_pts[idx_pair, 1] * float(work_h)
            length = float(((xs[0] - xs[1]) ** 2 + (ys[0] - ys[1]) ** 2) ** 0.5)
            angle = math.degrees(math.atan2(xs[0] - xs[1], ys[0] - ys[1]))
            poly = _cv2().ellipse2Poly((int(np.mean(ys)), int(np.mean(xs))), (int(length / 2), sw), int(angle), 0, 360, 1)
            _cv2().fillConvexPoly(canvas, poly, [int(c) for c in colours[i]])
    canvas = (canvas * float(body_cfg["dimmed"])).astype(np.uint8)
    rad = int(body_cfg["radius"])
    for i in range(n_body):
        for n in range(nums):
            idx = int(body_sub[n, i])
            if idx == -1:
                continue
            x, y = int(body_pts[idx, 0] * work_w), int(body_pts[idx, 1] * work_h)
            _cv2().circle(canvas, (x, y), rad, [int(c) for c in colours[i]], thickness=-1)
    return canvas


def _draw_hands_and_face(canvas: np.ndarray, raw_xy: np.ndarray, gives: Mapping[str, Any], draw_set: set) -> None:
    work_h, work_w = canvas.shape[:2]
    eps = 0.01
    if "hands" in draw_set:
        hcfg = gives["hands"]
        edges, lw, hrad = hcfg["edges"], int(hcfg["line_width"]), int(hcfg["radius"])
        hcol = tuple(int(c) for c in hcfg["colour"])
        (l0, l1), (r0, r1) = hcfg["points"]
        hands = np.vstack([raw_xy[:, int(l0):int(l1) + 1], raw_xy[:, int(r0):int(r1) + 1]])
        for peaks in hands:
            for ie, e in enumerate(edges):
                x1, y1 = int(peaks[e[0], 0] * work_w), int(peaks[e[0], 1] * work_h)
                x2, y2 = int(peaks[e[1], 0] * work_w), int(peaks[e[1], 1] * work_h)
                if x1 > eps and y1 > eps and x2 > eps and y2 > eps:
                    _cv2().line(canvas, (x1, y1), (x2, y2), _hsv_to_rgb_255(ie / float(len(edges))), thickness=lw)
            for kp in peaks:
                x, y = int(kp[0] * work_w), int(kp[1] * work_h)
                if x > eps and y > eps:
                    _cv2().circle(canvas, (x, y), hrad, hcol, thickness=-1)
    if "face" in draw_set:
        fcfg = gives["face"]
        f0, f1 = int(fcfg["points"][0]), int(fcfg["points"][1])
        fcol, frad = tuple(int(c) for c in fcfg["colour"]), int(fcfg["radius"])
        for lmks in raw_xy[:, f0:f1 + 1]:
            for lmk in lmks:
                x, y = int(lmk[0] * work_w), int(lmk[1] * work_h)
                if x > eps and y > eps:
                    _cv2().circle(canvas, (x, y), frad, fcol, thickness=-1)


def _decode_skeleton(
    raw_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    gives: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    draws: Optional[Sequence[str]] = None,
) -> np.ndarray:
    split_ratio, visible = float(gives["split_ratio"]), float(gives["visible"])
    in_w, in_h = meta["box_input_wh"]
    model_size = np.array([float(in_w), float(in_h)], dtype=np.float32)
    centers, scales = meta["box_centers"], meta["box_scales"]
    all_kpts, all_scores = [], []
    for idx, (sx, sy) in enumerate(raw_pairs):
        sx_a, sy_a = np.asarray(sx, dtype=np.float32), np.asarray(sy, dtype=np.float32)
        if sx_a.ndim == 2:
            sx_a, sy_a = sx_a[None], sy_a[None]
        locs = np.stack((np.argmax(sx_a, axis=-1), np.argmax(sy_a, axis=-1)), axis=-1).astype(np.float32)
        vals = np.minimum(np.amax(sx_a, axis=-1), np.amax(sy_a, axis=-1))
        locs[vals <= 0.0] = -1.0
        kpts = (locs / split_ratio) / model_size * scales[idx] + centers[idx] - scales[idx] / 2.0
        all_kpts.append(kpts[0])
        all_scores.append(vals[0])
    k_arr = np.asarray(all_kpts)
    info = np.concatenate((k_arr, np.asarray(all_scores, dtype=k_arr.dtype)[..., None]), axis=-1)
    body_cfg = gives["body"]
    n0, n1 = int(body_cfg["neck_of"][0]), int(body_cfg["neck_of"][1])
    neck = np.mean(info[:, [n0, n1]], axis=1)
    neck[:, 2:4] = np.logical_and(info[:, n0, 2:4] > visible, info[:, n1, 2:4] > visible).astype(np.float32)
    body_info = np.stack([neck if pt == "neck" else info[:, int(pt)] for pt in body_cfg["points"]], axis=1)
    work_h, work_w = meta["work_hw"]
    nums, n_body = body_info.shape[0], body_info.shape[1]
    body_xy = body_info[..., :2].copy()
    body_xy[..., 0] /= float(work_w)
    body_xy[..., 1] /= float(work_h)
    body_sub = np.where(body_info[..., 2] > visible, np.arange(nums * n_body).reshape(nums, n_body), -1)
    raw_xy = info[..., :2].copy()
    raw_xy[..., 0] /= float(work_w)
    raw_xy[..., 1] /= float(work_h)
    raw_xy[info[..., 2] < visible] = -1.0
    draw_set = set(draws) if draws is not None else {"body", "face", "hands"}
    canvas = np.zeros((work_h, work_w, 3), dtype=np.uint8)
    if "body" in draw_set:
        canvas = _draw_body(canvas, body_xy.reshape(nums * n_body, 2), body_sub, body_cfg)
    _draw_hands_and_face(canvas, raw_xy, gives, draw_set)
    if gives["colour_order"] == "bgr":
        canvas = canvas[..., ::-1].copy()
    orig_h, orig_w = meta["orig_hw"]
    f_name = gives["larger"] if (orig_h * orig_w > work_h * work_w) else gives["smaller"]
    return _cv2().resize(canvas, (orig_w, orig_h), interpolation=cv2_interp(f_name, where="gives.skeleton"))

def decode_preparation_result(
    raw_outputs: Any,
    prep: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    draws: Optional[Sequence[str]] = None,
) -> Any:
    """Decode one frame's network output(s) according to `prep['gives']`."""
    gives = prep["gives"]
    method = gives["method"]
    if method == "depth_map":
        return _decode_depth_map(raw_outputs, gives, meta)
    if method == "line_map":
        return _decode_line_map(raw_outputs, gives)
    if method == "flow_wheel":
        return _decode_flow_wheel(raw_outputs, gives)
    if method == "boxes":
        return _decode_boxes(raw_outputs, gives, meta)
    if method == "skeleton":
        return _decode_skeleton(raw_outputs, gives, meta, draws=draws)
    raise ContractRefusal(f"ZERO FALLBACK: unknown gives.method {method!r}.")


def run_preparation_sequence(
    frames_rgb: Sequence[np.ndarray],
    prep: Mapping[str, Any],
    run_network,
    *,
    boxes_per_frame: Optional[Sequence[np.ndarray]] = None,
    draws: Optional[Sequence[str]] = None,
) -> List[Any]:
    """Execute `flow.preparation` over a sequence of RGB frames using `run_network(list_of_tensors)`."""
    n = len(frames_rgb)
    if prep["pictures"] == 2:
        if n < 2:
            raise ValueError(
                f"ZERO FALLBACK: flow.preparation with pictures=2 (optical flow) requires a video with at least "
                f"2 frames (got {n})."
            )
        results: List[Any] = []
        for idx in range(n - 1):
            t1, meta = prepare_frame_tensors(frames_rgb[idx], prep)
            t2, _ = prepare_frame_tensors(frames_rgb[idx + 1], prep)
            raw = run_network([t1[0], t2[0]])
            results.append(decode_preparation_result(raw, prep, meta, draws=draws))
        if prep["gives"].get("first_picture_twice") and results:
            results = [results[0].copy()] + results
        return results

    results = []
    for idx, fr in enumerate(frames_rgb):
        frame_boxes = boxes_per_frame[idx] if boxes_per_frame is not None else None
        tensors, meta = prepare_frame_tensors(fr, prep, boxes=frame_boxes)
        if prep["gives"]["method"] == "skeleton":
            raw_pairs = [run_network([t]) for t in tensors]
            results.append(decode_preparation_result(raw_pairs, prep, meta, draws=draws))
        else:
            raw = run_network([tensors[0]])
            results.append(decode_preparation_result(raw, prep, meta, draws=draws))
    return results
