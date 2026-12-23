"""Shared torch-free face restoration brick (Amendment 69, contract f1cd0a09).

Implements `flow.face_restoration` (V2 steps A-G + 3 V3 fixes) and `flow.face_enhancement`
for both PyTorch and Triton branches with zero Torch / torchvision dependency.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

def _cv2():
    import cv2
    return cv2
import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision.picture_preparation import cv2_interp, nms_boxes, require_keys, round_to_u8

_log = logging.getLogger(__name__)


_STEP_REQUIRED: Dict[str, Tuple[str, ...]] = {
    "detection": (
        "component", "channel_order", "mean", "min_sizes", "steps", "clip", "variance",
        "score_threshold", "nms_threshold", "areas_hold_their_edge", "min_eye_distance",
    ),
    "alignment": ("size", "landmarks", "transform", "resample", "border_value"),
    "restoration": ("component", "channel_order", "mean", "std", "noise", "output_range", "rounding"),
    "parsing": (
        "component", "size", "channel_order", "mean", "std", "resample",
        "class_values", "blur_kernel", "blur_sigma", "blur_passes", "cleared_border",
    ),
    "paste": ("background_resample", "center_offset", "resample", "rounding"),
}


def parse_face_restoration_spec(topology: Mapping[str, Any], model: str = "the container") -> Dict[str, Any]:
    """Validate and return `topology.flow.face_restoration` per Amendment 69 (contract f1cd0a09)."""
    flow = topology.get("flow") if isinstance(topology, Mapping) else None
    if not isinstance(flow, Mapping) or not isinstance(flow.get("face_restoration"), Mapping):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {model} topology.flow.face_restoration is required.")
    spec = dict(flow["face_restoration"])
    where = f"{model} topology.flow.face_restoration"
    for step, req in _STEP_REQUIRED.items():
        if not isinstance(spec.get(step), Mapping):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): missing required block '{step}' in {where}.")
        require_keys(spec[step], req, where=f"{where}.{step}")
    if spec["restoration"]["noise"] not in (None, "standard_normal"):
        raise ContractRefusal(
            f"ZERO FALLBACK: unknown {where}.restoration.noise {spec['restoration']['noise']!r}; "
            f"expected 'standard_normal' or None."
        )
    return spec


def parse_face_enhancement_spec(
    topology: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Return `topology.flow.face_enhancement` (`{container, default}`), or None when undeclared."""
    flow = topology.get("flow") if isinstance(topology, Mapping) else None
    if not isinstance(flow, Mapping) or flow.get("face_enhancement") is None:
        return None
    fe = flow["face_enhancement"]
    where = "topology.flow.face_enhancement"
    if not isinstance(fe, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK: {where} must be a mapping.")
    require_keys(fe, ("container", "default"), where=where)
    if not isinstance(fe["container"], str) or not fe["container"]:
        raise ContractRefusal(f"ZERO FALLBACK: {where}.container must be a non-empty string.")
    if not isinstance(fe["default"], bool):
        raise ContractRefusal(f"ZERO FALLBACK: {where}.default must be a boolean.")
    return {"container": fe["container"], "default": fe["default"]}


# ---------------------------------------------------------------------------
# V2 Steps A - G (+ 3 V3 fixes)
# ---------------------------------------------------------------------------

def prepare_detection_bgr(im: np.ndarray) -> np.ndarray:
    """Step A: normalize 16-bit (/65535*255, no rounding), promote 2D grey to 3ch, strip alpha."""
    arr = np.asarray(im)
    if arr.size > 0 and (arr.dtype == np.uint16 or float(arr.max()) > 256.0):
        src = arr.astype(np.float64) / 65535.0 * 255.0
    else:
        src = arr
    if src.ndim == 2:
        return np.repeat(src[:, :, None], 3, axis=2)
    return src[:, :, :3]


def encode_detection_input(src_bgr: np.ndarray, det_cfg: Mapping[str, Any]) -> np.ndarray:
    """Step B input: BGR (or RGB) float32 NCHW minus `detection.mean` (no division)."""
    img = src_bgr[..., ::-1] if det_cfg["channel_order"] == "rgb" else src_bgr
    mean = np.asarray(det_cfg["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    t = img.astype(np.float32).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(t - mean, dtype=np.float32)


def decode_face_detections(
    loc: np.ndarray,
    conf: np.ndarray,
    lm: np.ndarray,
    h: int,
    w: int,
    det_cfg: Mapping[str, Any],
) -> List[np.ndarray]:
    """Step B output: priors, decode boxes & 5 landmarks, strict > score_thr, NMS (> nms_thr), eye distance."""
    loc_a = np.asarray(loc, dtype=np.float32)
    conf_a = np.asarray(conf, dtype=np.float32)
    lm_a = np.asarray(lm, dtype=np.float32)
    if loc_a.ndim == 3:
        loc_a, conf_a, lm_a = loc_a[0], conf_a[0], lm_a[0]
    priors: List[List[float]] = []
    for step, sizes in zip(det_cfg["steps"], det_cfg["min_sizes"]):
        s_step = int(step)
        for i in range(math.ceil(h / s_step)):
            for j in range(math.ceil(w / s_step)):
                for sz in sizes:
                    priors.append([(j + 0.5) * s_step / w, (i + 0.5) * s_step / h, float(sz) / w, float(sz) / h])
    pri = np.asarray(priors, dtype=np.float32)
    if det_cfg["clip"]:
        pri = np.clip(pri, 0.0, 1.0)
    v0, v1 = float(det_cfg["variance"][0]), float(det_cfg["variance"][1])
    c = pri[:, :2] + loc_a[:, :2] * v0 * pri[:, 2:]
    wh = pri[:, 2:] * np.exp(loc_a[:, 2:] * v1)
    lo = c - wh / 2.0
    boxes = np.concatenate([lo, lo + wh], axis=1) * np.array([w, h, w, h], dtype=np.float32)
    pts = np.concatenate(
        [pri[:, :2] + lm_a[:, k:k + 2] * v0 * pri[:, 2:] for k in range(0, 10, 2)], axis=1
    ) * np.array([w, h] * 5, dtype=np.float32)
    scores = conf_a[:, 1]
    keep_mask = scores > float(det_cfg["score_threshold"])
    if not np.any(keep_mask):
        return []
    boxes, pts, scores = boxes[keep_mask], pts[keep_mask], scores[keep_mask]
    alive = nms_boxes(
        boxes, scores, float(det_cfg["nms_threshold"]),
        areas_hold_their_edge=bool(det_cfg["areas_hold_their_edge"]),
    )
    faces = pts[alive].reshape(-1, 5, 2)
    min_eye = float(det_cfg["min_eye_distance"])
    return [p for p in faces if float(np.linalg.norm(p[0] - p[1])) >= min_eye]


def align_face(src_bgr: np.ndarray, pts5: np.ndarray, align_cfg: Mapping[str, Any]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Step C: similarity LMEDS alignment; V3 fix #3 returns (None, None) with warning if M is None."""
    if align_cfg["transform"] != "similarity_lmeds":
        raise ContractRefusal(
            f"ZERO FALLBACK: unknown alignment.transform {align_cfg['transform']!r}; expected 'similarity_lmeds'."
        )
    size = int(align_cfg["size"])
    dst = np.asarray(align_cfg["landmarks"], dtype=np.float32) * (float(size) / 512.0)
    M, _ = _cv2().estimateAffinePartial2D(np.asarray(pts5, dtype=np.float32), dst, method=_cv2().LMEDS)
    if M is None:
        _log.warning("face_restoration: _cv2().estimateAffinePartial2D failed (degenerate landmarks); skipping face.")
        return None, None
    interp = cv2_interp(align_cfg["resample"], where="face_restoration.alignment")
    bv = tuple(float(v) for v in align_cfg["border_value"])
    crop = _cv2().warpAffine(
        src_bgr, M, (size, size), flags=interp, borderMode=_cv2().BORDER_CONSTANT, borderValue=bv,
    )
    return M, crop


def encode_normalized_face(crop_bgr: np.ndarray, cfg: Mapping[str, Any]) -> np.ndarray:
    """Step D / F input: /255, channel_order ('rgb' swaps BGR->RGB), (x - mean) / std -> float32 NCHW."""
    arr = (np.asarray(crop_bgr, dtype=np.float64) / 255.0).astype(np.float32)
    if cfg["channel_order"] == "rgb":
        arr = arr[:, :, ::-1].copy()
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean) / std
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[None], dtype=np.float32)


def decode_restored_face(raw_rgb: np.ndarray, rest_cfg: Mapping[str, Any]) -> np.ndarray:
    """Step D output: clamp to output_range, scale to [0, 255], round (`nearest_even`), RGB->BGR uint8."""
    y = np.asarray(raw_rgb, dtype=np.float32)
    if y.ndim == 4:
        y = y[0]
    lo, hi = float(rest_cfg["output_range"][0]), float(rest_cfg["output_range"][1])
    scaled = (np.clip(y, lo, hi) - lo) / (hi - lo) * 255.0
    u8 = round_to_u8(scaled, rest_cfg["rounding"], where="face_restoration.restoration")
    hwc = u8.transpose(1, 2, 0)
    return np.ascontiguousarray(hwc[:, :, ::-1] if rest_cfg["channel_order"] == "rgb" else hwc)


def build_face_mask(parse_logits: np.ndarray, parse_cfg: Mapping[str, Any]) -> np.ndarray:
    """Step F: argmax -> class_values (float64) -> GaussianBlur x blur_passes -> clear border -> /255."""
    logits = np.asarray(parse_logits, dtype=np.float32)
    if logits.ndim == 4:
        logits = logits[0]
    cls = np.argmax(logits, axis=0)
    lut = np.asarray(parse_cfg["class_values"], dtype=np.float64)
    m = lut[cls]
    bk = int(parse_cfg["blur_kernel"])
    bs = float(parse_cfg["blur_sigma"])
    for _ in range(int(parse_cfg["blur_passes"])):
        m = _cv2().GaussianBlur(m, (bk, bk), bs)
    cb = int(parse_cfg["cleared_border"])
    if cb > 0:
        m[:cb, :] = 0.0
        m[-cb:, :] = 0.0
        m[:, :cb] = 0.0
        m[:, -cb:] = 0.0
    return m / 255.0


def paste_restored_faces(
    orig_im: np.ndarray,
    bg_im: np.ndarray,
    outscale: float,
    restored_items: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    paste_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Steps E & G + V3 fixes #1 (16-bit * 257) and #2 (greyscale 3ch background)."""
    orig_h, orig_w = orig_im.shape[:2]
    target_h, target_w = int(orig_h * outscale), int(orig_w * outscale)
    back = np.asarray(bg_im)
    if back.shape[:2] != (target_h, target_w):
        bg_interp = cv2_interp(paste_cfg["background_resample"], where="face_restoration.paste")
        back = _cv2().resize(back, (target_w, target_h), interpolation=bg_interp)
    # V3 fix #2: greyscale background -> 3 equal channels
    if back.ndim == 2:
        back = np.repeat(back[:, :, None], 3, axis=2)
    is_16bit = (orig_im.dtype == np.uint16) or (back.size > 0 and float(back.max()) > 256.0)
    back_f = back.astype(np.float64)
    warp_interp = cv2_interp(paste_cfg["resample"], where="face_restoration.paste") if restored_items else 0
    offset = float(paste_cfg["center_offset"])

    for M, face_bgr_u8, mask_f in restored_items:
        inv_M = _cv2().invertAffineTransform(M) * float(outscale)
        if float(outscale) > 1.0:
            inv_M[:, 2] += offset * float(outscale)
        # Warp on uint8 (matches facexlib 0.3.0 bit-for-bit); V3 fix #1 scales 16-bit (* 257) after warp
        put_u8 = _cv2().warpAffine(face_bgr_u8, inv_M, (target_w, target_h), flags=warp_interp)
        put = put_u8.astype(np.float64) * 257.0 if is_16bit else put_u8.astype(np.float64)
        m_w = _cv2().warpAffine(mask_f, inv_M, (target_w, target_h), flags=warp_interp)[:, :, None]
        mix = m_w * put + (1.0 - m_w) * back_f[:, :, :3]
        back_f = np.concatenate([mix, back_f[:, :, 3:]], axis=2) if back_f.shape[2] == 4 else mix

    rounding = paste_cfg["rounding"]
    hi = 65535.0 if is_16bit else 255.0
    clipped = np.clip(back_f, 0.0, hi)
    if rounding == "floor":
        return np.floor(clipped).astype(np.uint16 if is_16bit else np.uint8)
    if rounding == "nearest_even":
        return np.rint(clipped).astype(np.uint16 if is_16bit else np.uint8)
    raise ContractRefusal(
        f"ZERO FALLBACK: unknown paste.rounding {rounding!r}; expected 'floor' or 'nearest_even'."
    )


def run_face_restoration_pipeline(
    orig_im: np.ndarray,
    bg_im: np.ndarray,
    outscale: float,
    spec: Mapping[str, Any],
    *,
    run_detector: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    run_restorer: Callable[[np.ndarray, List[np.ndarray]], np.ndarray],
    run_parser: Callable[[np.ndarray], np.ndarray],
    seed: Optional[int] = None,
    noise_drawer: Optional[Callable[[], List[np.ndarray]]] = None,
) -> np.ndarray:
    """Run full V2 steps A-G (+ 3 V3 fixes) using branch-supplied detector, restorer, and parser callables."""
    src_bgr = prepare_detection_bgr(orig_im)
    det_in = encode_detection_input(src_bgr, spec["detection"])
    loc, conf, lm = run_detector(det_in)
    faces = decode_face_detections(loc, conf, lm, src_bgr.shape[0], src_bgr.shape[1], spec["detection"])
    if not faces:
        return paste_restored_faces(orig_im, bg_im, outscale, [], spec["paste"])

    rng = np.random.default_rng(seed)
    restored_items: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for pts5 in faces:
        M, crop = align_face(src_bgr, pts5, spec["alignment"])
        if M is None or crop is None:
            continue
        if spec["restoration"]["noise"] is None:
            noises = []
        elif noise_drawer is not None:
            noises = noise_drawer()
        else:
            raise ContractRefusal("ZERO FALLBACK: face_restoration requires a noise_drawer built from the restorer graph.")
        rest_in = encode_normalized_face(crop, spec["restoration"])
        rest_out = run_restorer(rest_in, noises)
        face_bgr = decode_restored_face(rest_out, spec["restoration"])
        parse_in = encode_normalized_face(face_bgr, spec["parsing"])
        parse_out = run_parser(parse_in)
        mask_f = build_face_mask(parse_out, spec["parsing"])
        restored_items.append((M, face_bgr, mask_f))

    return paste_restored_faces(orig_im, bg_im, outscale, restored_items, spec["paste"])


class FaceEnhancementSession:
    """Open a `face_restoration` companion container ONCE per request (video/folder), keeping one continuous
    `run_stream` seed across frames (Amendment 73 B), and unloading ONCE on exit."""

    def __init__(
        self,
        container_path: Any,
        *,
        mode: str = "compiled",
        hardware_id: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.container_path = container_path
        self.mode = mode
        self.hardware_id = hardware_id
        self.seed = seed
        self._container = None
        self._pkg = None
        self._executor = None
        self._primary_device = None
        self._resolved_seed = None
        self._session_gen = None
        self._frame_index = 0

    def __enter__(self) -> "FaceEnhancementSession":
        return self

    def _ensure_open(self, orig_im: np.ndarray) -> None:
        if self._executor is not None:
            return
        from neurobrix import branch_door
        from neurobrix.core.module.vision.vace_prepare_chain import open_companion_executor
        from neurobrix.core.runtime.run_seed import run_seed
        plan_hw = (int(orig_im.shape[0]), int(orig_im.shape[1])) if orig_im.ndim >= 2 else (None, None)
        self._container, self._pkg, self._executor, self._primary_device = open_companion_executor(
            self.container_path, plan_hw, mode=self.mode, hardware_id=self.hardware_id,
        )
        asked = {"global.seed": int(self.seed)} if self.seed is not None else {}
        self._resolved_seed = run_seed(asked, getattr(self._pkg, "defaults", None) or {})
        if self._resolved_seed is not None:
            brick = "flow" if self.mode in ("triton", "triton_sequential") else "core.flow"
            make_gen = branch_door.names(brick, "face_restoration", "make_face_session_generator", mode=self.mode)[0]
            self._session_gen = make_gen(int(self._resolved_seed))

    def enhance(self, orig_im: np.ndarray, bg_im: np.ndarray, outscale: float) -> np.ndarray:
        self._ensure_open(orig_im)
        inputs: Dict[str, Any] = {
            "global.orig_image": orig_im,
            "global.background_image": bg_im,
            "global.outscale": float(outscale),
        }
        if self._resolved_seed is not None:
            inputs["global.seed"] = int(self._resolved_seed)
        if self._session_gen is not None:
            inputs["global.face_session_generator"] = self._session_gen
        self._frame_index += 1
        out = self._executor.execute(inputs)
        if "global.restored_image" not in out:
            raise RuntimeError("ZERO FALLBACK: face_restoration container produced no global.restored_image.")
        return out["global.restored_image"]

    def __exit__(self, exc_type, exc, tb) -> None:
        ex, dev, ran = self._executor, self._primary_device, self._frame_index > 0
        self._executor = self._pkg = self._container = None
        if ex is not None or dev is not None or ran:
            from neurobrix.core.module.vision.vace_prepare_chain import close_companion_executor
            close_companion_executor(ex, self.mode, dev)


def _run_one_restorer_container(
    container_path: Any,
    inputs: Dict[str, Any],
    *,
    mode: str = "compiled",
    hardware_id: Optional[str] = None,
) -> np.ndarray:
    """Load one `face_restoration` container through the real companion runner and return its restored image."""
    from neurobrix.core.module.vision.vace_prepare_chain import run_companion_container

    out = run_companion_container(container_path, inputs, mode=mode, hardware_id=hardware_id)
    if "global.restored_image" not in out:
        raise RuntimeError("ZERO FALLBACK: face_restoration container produced no global.restored_image.")
    return out["global.restored_image"]


def run_face_enhancement_companion(
    orig_im: np.ndarray,
    bg_im: np.ndarray,
    outscale: float,
    upscaler_cache_path: Any,
    upscaler_topology: Mapping[str, Any],
    *,
    requested: Optional[bool],
    mode: str = "compiled",
    hardware_id: Optional[str] = None,
    seed: Optional[int] = None,
    container_resolver: Optional[Callable[[str, Any], Any]] = None,
    run_container_fn: Optional[Callable[..., np.ndarray]] = None,
) -> np.ndarray:
    """Apply `flow.face_enhancement` when requested (strictly opt-in; zero load when off; OOM propagates)."""
    fe = parse_face_enhancement_spec(upscaler_topology)
    if fe is None:
        return bg_im
    active = fe["default"] if requested is None else bool(requested)
    if not active:
        return bg_im
    from neurobrix.core.module.vision.vace_prepare_chain import resolve_companion_container
    resolver = container_resolver or resolve_companion_container
    runner = run_container_fn or _run_one_restorer_container
    cpath = resolver(fe["container"], upscaler_cache_path)
    inputs: Dict[str, Any] = {
        "global.orig_image": orig_im,
        "global.background_image": bg_im,
        "global.outscale": float(outscale),
    }
    if seed is not None:
        inputs["global.seed"] = int(seed)
    return runner(cpath, inputs, mode=mode, hardware_id=hardware_id)
