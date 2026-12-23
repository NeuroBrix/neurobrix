"""Face restoration orchestration for upscalers (`--face-enhance`, C13, xinntao/Real-ESRGAN + GFPGAN v1.3).

Pure numpy + OpenCV, zero Torch, shared by both branches. Reads declared components from container topology
(`face_detector`, `face_restorer`) and refuses by name when absent."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence, Tuple

import numpy as np

# Standard 5-point 512x512 FFHQ/GFPGAN alignment template (facexlib / GFPGAN)
_TEMPLATE_512 = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
     [201.26117, 371.41043], [313.08905, 371.15118]],
    dtype=np.float32,
)


def face_components_of(topology: Mapping[str, Any]) -> Tuple[str, str]:
    """Return `(detector_component, restorer_component)` declared by the container, or refuse by name."""
    from neurobrix.core.config.container_contract import ContractRefusal
    comps = topology.get("components") if isinstance(topology.get("components"), Mapping) else {}
    flow = topology.get("flow") if isinstance(topology.get("flow"), Mapping) else {}
    face_cfg = flow.get("face_enhance") if isinstance(flow.get("face_enhance"), Mapping) else None
    if face_cfg is None:
        raise ContractRefusal("ZERO FALLBACK (red line 23): topology.json declares no `flow.face_enhance` components.")
    det = face_cfg.get("detector")
    rest = face_cfg.get("restorer")
    if not det or det not in comps or not rest or rest not in comps:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): flow.face_enhance components {face_cfg!r} missing from topology.components.")
    return str(det), str(rest)


def restore_faces_paste_back(
    bg_rgb_01: np.ndarray,
    *,
    detect_landmarks: Callable[[np.ndarray], Sequence[np.ndarray]],
    restore_face_512: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Detect faces, align to 512x512, restore via `restore_face_512`, and paste back onto `bg_rgb_01` [H, W, 3]."""
    import cv2
    out = bg_rgb_01.astype(np.float32).copy()
    h, w = out.shape[:2]
    landmarks_list = detect_landmarks(out)
    for lm5 in landmarks_list:
        pts = np.asarray(lm5, dtype=np.float32).reshape(5, 2)
        affine, _ = cv2.estimateAffinePartial2D(pts, _TEMPLATE_512, method=cv2.LMEDS)
        if affine is None:
            continue
        cropped = cv2.warpAffine(out, affine, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.5, 0.5, 0.5))
        restored = np.clip(np.asarray(restore_face_512(cropped), dtype=np.float32), 0.0, 1.0)
        inv_affine = cv2.invertAffineTransform(affine)
        inv_face = cv2.warpAffine(restored, inv_affine, (w, h), flags=cv2.INTER_LINEAR)
        mask = np.ones((512, 512), dtype=np.float32)
        inv_mask = cv2.warpAffine(mask, inv_affine, (w, h), flags=cv2.INTER_LINEAR)
        inv_mask = cv2.erode(inv_mask, np.ones((2, 2), np.uint8), iterations=1)
        inv_mask = cv2.GaussianBlur(inv_mask, (5, 5), 0)[..., None]
        out = inv_mask * inv_face + (1.0 - inv_mask) * out
    return np.clip(out, 0.0, 1.0)
