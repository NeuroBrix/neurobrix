"""Vendor-free numpy image DSP core (R34) - shared by compiled AND triton.

Every function takes a file path plus data-driven parameters, and returns
a contiguous float32 numpy array in the model's expected layout. NO torch,
NO transformers image processors, NO torchvision - the engine boundary
(torch.Tensor for compiled, NBXTensor for triton) is applied by the caller.

PIL usage note (R34): PIL decodes the file (boundary I/O) AND performs the
resize/crop resampling, because the creators of the type below resize
with PIL. All arithmetic beyond resampling (scale, normalize, transpose,
pad) is numpy.

Preprocessing type implemented here:
  i2v_vae_condition - the video I2V conditioning contract (vendor
      VideoProcessor.preprocess semantics): fitted to the run
      height/width the caller resolved, as the container declares
      (`condition_image_fit`: crop none|center|fill_center, then resample
      lanczos|bicubic in PIL or an antialiased linear in numpy),
      normalize to [-1, 1], single conditioning frame
      [1, 3, 1, H, W]; optionally zero-padded to [1, 3, T, H, W] for
      temporal-VAE denoisers (Wan-I2V class).
The image or the video a model answers about, and the view an image encoder reads, are prepared in `visual.py`.
"""

from typing import Optional

import numpy as np

from neurobrix.core.module.vision.photo import read_photo
from neurobrix.core.module.vision.video_frames import decode_frames, frame_count, read_frames


def _center_crop_box(h: int, w: int, th: int, tw: int):
    """The window of an h x w image at the target's aspect th / tw, centred (rhymes-ai Allegro
    `data_process.center_crop_th_tw`: the long side cut, the offsets rounded as Python rounds)."""
    tr = th / tw
    nh, nw = (int(w * tr), w) if h / w > tr else (h, int(h / tr))
    i, j = int(round((h - nh) / 2.0)), int(round((w - nw) / 2.0))
    return i, j, nh, nw


def _linear_weights(n_in: int, n_out: int, align_corners: bool) -> np.ndarray:
    """[n_out, n_in] weights of a separable linear resample with antialiasing - a triangle filter
    widened by the downscale factor, each row normalised (the antialiased bilinear of
    `torch.nn.functional.interpolate(..., antialias=True)`; `align_corners` scales by
    (n_in - 1) / (n_out - 1))."""
    scale = (n_in - 1) / (n_out - 1) if align_corners and n_out > 1 else n_in / n_out
    support, inv = (scale, 1.0 / scale) if scale >= 1.0 else (1.0, 1.0)
    out = np.zeros((n_out, n_in), dtype=np.float64)
    for i in range(n_out):
        c = scale * (i + 0.5)
        lo, hi = max(int(c - support + 0.5), 0), min(int(c + support + 0.5), n_in)
        wgt = np.maximum(0.0, 1.0 - np.abs((np.arange(lo, hi) - c + 0.5) * inv))
        out[i, lo:hi] = wgt / wgt.sum()
    return out


#: what a `condition_image_fit` declaration may say (the vae_encoder's container flag): whether the photo is turned
#: upright, the crop and the resample always, the two linear options with the linear resample only
_FIT_KEYS = {"exif_transpose": (True, False), "crop": ("none", "center", "fill_center"),
             "intermediate": ("round", "floor"), "resample": ("lanczos", "bicubic", "linear", "nearest"),
             "antialias": (True,),
             "align_corners": (True, False)}
_LINEAR_OPTIONS = ("antialias", "align_corners")
#: the resamples PIL performs (the vendor preprocessors' own kernels, VaeImageProcessor's PIL resize)
_PIL_FILTERS = {"lanczos": "LANCZOS", "bicubic": "BICUBIC", "linear": "BILINEAR"}


def _check_fit(fit) -> None:
    """Refuse, by name, a `condition_image_fit` this DSP does not reproduce: an unknown key or value, a missing
    exif_transpose/crop/resample (or linear option), a linear option on a PIL resample, a resample before a centre crop."""
    if not isinstance(fit, dict):
        raise RuntimeError("ZERO FALLBACK: condition_image_fit is required: the conditioning image's crop and "
                           "resample are its container's (vae_encoder), never this DSP's choice")
    for k, v in fit.items():
        if k != "source" and (k not in _FIT_KEYS or v not in _FIT_KEYS[k]):
            raise RuntimeError(f"ZERO FALLBACK: condition_image_fit.{k} = {v!r} is not a fit this engine "
                               f"reproduces ({_FIT_KEYS})")
    linear = fit.get("resample") == "linear"
    pil_linear = linear and fit.get("crop") == "fill_center" and "align_corners" not in fit
    req_linear = ("antialias",) if pil_linear else (_LINEAR_OPTIONS if linear else ())
    missing = sorted(k for k in ("exif_transpose", "crop", "resample") + req_linear if k not in fit)
    if missing:
        raise RuntimeError(f"ZERO FALLBACK: condition_image_fit declares no {missing}")
    stray = [k for k in _LINEAR_OPTIONS if k in fit and not linear]
    if stray:
        raise RuntimeError(f"ZERO FALLBACK: condition_image_fit.{stray} are options of the linear resample, not of "
                           f"{fit['resample']!r} (a PIL filter)")
    if "intermediate" in fit and fit["crop"] != "fill_center":
        raise RuntimeError(f"ZERO FALLBACK: condition_image_fit.intermediate = {fit['intermediate']!r} is only "
                           f"valid with crop = 'fill_center', not {fit['crop']!r}")
    if fit["crop"] == "fill_center" and linear and not pil_linear:
        raise RuntimeError("ZERO FALLBACK: condition_image_fit.crop = 'fill_center' with resample = 'linear' "
                           "resamples on 8-bit PIL (antialias: true, no align_corners)")
    if fit["resample"] == "nearest" and fit["crop"] != "none":
        raise RuntimeError(f"ZERO FALLBACK: condition_image_fit.crop = {fit['crop']!r} with the nearest resample: the vendor "
                           "this engine reproduces takes the nearest pixels of the whole image")
    if fit["crop"] == "center" and [k for k in fit if k in ("crop", "resample")][0] == "resample":
        raise RuntimeError("ZERO FALLBACK: condition_image_fit resamples before its centre crop (the key order is "
                           "the order of operations): no vendor this engine reproduces does; it crops, then resamples")


def _nearest(n_in: int, n_out: int) -> np.ndarray:
    """The pixel each of `n_out` positions takes among `n_in`: `torch.nn.functional.interpolate` without a mode, whose
    scale is a float32 (in whole numbers another pixel is taken at 3 % of the sizes)."""
    scale = np.float32(n_in) / np.float32(n_out)
    return np.minimum(np.floor(np.arange(n_out, dtype=np.float32) * scale).astype(np.int64), n_in - 1)


def picture_np(path: str, height: int, width: int, fit: dict, keep_size: bool) -> np.ndarray:
    """The picture an image is started from, [1, 3, H, W] float32 in [-1, 1]: with `keep_size` its own pixels, cut at its
    top left to height x width, else the whole of it fitted as the container declares (`fit`)."""
    _check_fit(fit)
    img = read_photo(path, fit["exif_transpose"])
    if keep_size:
        fitted = np.asarray(img, dtype=np.float32)[:height, :width] / 127.5 - 1.0
    else:
        fitted = _fit_condition(img, int(height), int(width), fit)
    return np.ascontiguousarray(fitted.transpose(2, 0, 1))[np.newaxis]


def _filled(img, h: int, w: int, pil_filter: str, intermediate: str = "round"):
    """The image resampled until it fills h x w, then cut at its centre (`round` = hpcaitech/Open-Sora@7ad6a96a
    `opensora/datasets/utils.py:275-291`, `floor` = inclusionAI/Ming@f542163f `bailingmm_utils.py:591-595`)."""
    from PIL import Image
    rh, rw = h / img.height, w / img.width
    if intermediate == "floor":
        high, wide = (h, int(img.width * h / img.height)) if rh > rw else (int(img.height * w / img.width), w)
    else:
        high, wide = (h, round(img.width * rh)) if rh > rw else (round(img.height * rw), w)
    img = img.resize((wide, high), getattr(Image, pil_filter))
    top, left = round((high - h) / 2.0), round((wide - w) / 2.0)
    return img.crop((left, top, left + w, top + h))


def fit_pil_condition(img, height: int, width: int, fit: dict) -> np.ndarray:
    """Fit an already-loaded PIL RGB image as `fit` (`condition_image_fit`) declares, returning [1, 3, H, W] float32 in [-1, 1]."""
    fitted = _fit_condition(img.convert("RGB"), int(height), int(width), fit)
    return np.ascontiguousarray(fitted.transpose(2, 0, 1))[np.newaxis]


def _fit_condition(img, h: int, w: int, fit: dict) -> np.ndarray:
    """The conditioning image fitted as the vendor's own preprocessing declares (`fit`, the container's
    `condition_image_fit`), in its order: a centre crop to the target's aspect first when declared (Allegro-TI2V),
    then the declared resample to h x w - PIL's LANCZOS / BICUBIC / BILINEAR (VaeImageProcessor's resize,
    CogVideoX / Wan / Ming), or the antialiased linear in numpy (Allegro's `F.interpolate`). `fill_center` resamples
    first, until the image fills h x w, then cuts its centre (Open-Sora / Ming). HWC float32 in [-1, 1]."""
    _check_fit(fit)
    if fit["crop"] == "fill_center":
        img = _filled(img, h, w, _PIL_FILTERS[fit["resample"]], fit.get("intermediate", "round"))
        if fit["resample"] == "linear":
            return ((np.asarray(img, dtype=np.float32) / np.float32(255.0)) - np.float32(0.5)) * np.float32(2.0)
    if fit["crop"] == "center":
        i, j, nh, nw = _center_crop_box(img.height, img.width, h, w)
        img = img.crop((j, i, j + nw, i + nh))
    if fit["resample"] == "linear":
        a = np.asarray(img, dtype=np.float64)
        ac = bool(fit["align_corners"])
        a = np.einsum("oh,hwc->owc", _linear_weights(a.shape[0], h, ac),
                      np.einsum("pw,hwc->hpc", _linear_weights(a.shape[1], w, ac), a))
        return (a / 127.5 - 1.0).astype(np.float32)
    if fit["resample"] == "nearest":
        a = np.asarray(img, dtype=np.float32)
        return a[_nearest(a.shape[0], h)][:, _nearest(a.shape[1], w)] / 127.5 - 1.0
    from PIL import Image
    if (img.width, img.height) != (w, h):
        img = img.resize((w, h), getattr(Image, _PIL_FILTERS[fit["resample"]]))
    return np.asarray(img, dtype=np.float32) / 127.5 - 1.0


def i2v_vae_condition_np(
    image_path: str,
    height: Optional[int] = None,
    width: Optional[int] = None,
    pad_to_num_frames: int = 0,
    fit: Optional[dict] = None,
) -> np.ndarray:
    """I2V VAE-conditioning clip. [1,3,1,H,W] float32 in [-1,1]; when
    `pad_to_num_frames` > 1, zero-padded on the temporal axis to
    [1,3,T,H,W] (frame0 = image, rest = zeros - Wan-I2V temporal-VAE
    contract, data-driven via the caller's registry flag). The image is
    fitted to the caller's height x width (the run's size, which the
    caller resolved: never the image's own) as the container declares
    (`fit`, the vae_encoder's `condition_image_fit`: crop none|center|fill_center,
    resample lanczos|bicubic|linear, in the vendor's order)."""
    if not height or not width:
        raise RuntimeError(f"ZERO FALLBACK: i2v_vae_condition needs the run's height and width (given {height!r} x "
                           f"{width!r}): the caller resolves them from the container's size policy; the image's own "
                           f"size is not the run's")
    h, w = int(height), int(width)
    _check_fit(fit)
    arr = _fit_condition(read_photo(image_path, fit["exif_transpose"]), h, w, fit)                  # HWC
    clip = np.ascontiguousarray(
        arr.transpose(2, 0, 1))[np.newaxis, :, np.newaxis]       # 1,3,1,H,W
    t = int(pad_to_num_frames or 0)
    if t > 1:
        out = np.zeros((1, 3, t, h, w), dtype=np.float32)
        out[:, :, 0] = clip[:, :, 0]
        return out
    return np.ascontiguousarray(clip)


#: The clips the VACE control encoder encodes in one pass, stacked on its batch axis in this order
#: (vendor WanVACEPipeline.prepare_video_latents): the part kept, the part to generate. The plan
#: sizes the encoder at this batch (pytorch/prism/flow_bindings).
VACE_CONTROL_CLIPS = ("inactive", "reactive")


def vace_control_pair_np(clip: Optional[np.ndarray], keep_frames: int, num_frames: int,
                         height: int, width: int, *, mask: Optional[np.ndarray] = None,
                         keep_indices: Optional[list] = None, threshold: float = 0.5):
    """The VACE control encoder's input and its pixel mask (vendor WanVACEPipeline, Amendment 63).

    Splits V into ``inactive = V * (1 - B)`` and ``reactive = V * B`` where ``B = (M > threshold)``
    (a local thresholded copy, `wan/vace.py:149`), while returning the UN-THRESHOLDED pixel mask M
    so `vace_fold_mask_np` keeps greyscale mask levels (`wan/vace.py:234-235,372-374`).
    """
    if clip is None:
        v = np.zeros((1, 3, num_frames, height, width), dtype=np.float32)
        keep_frames = 0
    else:
        v = np.asarray(clip, dtype=np.float32)
        if v.ndim != 5 or v.shape[0] != 1:
            raise ValueError(f"VACE control: the clip must be [1, 3, T, H, W], got {tuple(v.shape)}")
    t = v.shape[2]
    if mask is not None:
        m = np.asarray(mask, dtype=np.float32)
        expected = (1, 1) + tuple(v.shape[2:])
        if tuple(m.shape) != expected:
            raise ValueError(f"VACE control: mask must be {expected}, got {tuple(m.shape)}")
        binary = (m > float(threshold)).astype(np.float32)
    else:
        m = np.ones((1, 1) + tuple(v.shape[2:]), dtype=np.float32)
        if keep_indices is not None:
            for idx in keep_indices:
                m[:, :, idx] = 0.0
        else:
            if not 0 <= keep_frames <= t:
                raise ValueError(f"VACE control: {keep_frames} kept frames in a {t}-frame clip")
            m[:, :, :keep_frames] = 0.0
        binary = m
    clips = {"inactive": v * (1.0 - binary), "reactive": v * binary}
    pair = np.concatenate([clips[name] for name in VACE_CONTROL_CLIPS], axis=0)
    return np.ascontiguousarray(pair), np.ascontiguousarray(m)


def vace_fold_mask_np(mask: np.ndarray, latent_t: int, latent_h: int, latent_w: int,
                      mask_channels: int) -> np.ndarray:
    """Fold a pixel mask [1, 1, T, H, W] into the VACE mask channels [1, C, T', H', W'].

    Vendor WanVACEPipeline.prepare_masks: the spatial VAE factor (s x s pixels per latent cell)
    moves into the channel axis - view(T, H', s, W', s).permute(2, 4, 0, 1, 3) - and the time
    axis is resampled T -> T' with ``nearest-exact`` (source index floor((i + 0.5) * T / T')).
    The spatial factor is read from the shapes (H / H'), never assumed; its square must be the
    container's declared mask width.
    """
    m = np.asarray(mask, dtype=np.float32)
    _, _, t, h, w = m.shape
    sh, sw = h // latent_h, w // latent_w
    if sh * latent_h != h or sw * latent_w != w or sh != sw or sh * sw != mask_channels:
        raise ValueError(
            f"VACE mask fold: pixels {h}x{w} over latent {latent_h}x{latent_w} is not a square "
            f"factor whose square is the declared {mask_channels} mask channels")
    f = m[0, 0].reshape(t, latent_h, sh, latent_w, sw).transpose(2, 4, 0, 1, 3)
    f = f.reshape(sh * sw, t, latent_h, latent_w)
    src = np.minimum(np.floor((np.arange(latent_t) + 0.5) * (t / latent_t)).astype(np.int64), t - 1)
    return np.ascontiguousarray(f[:, src][None])


#: the one fit of a given video's frames this DSP reproduces (contract 2.2 `clip_latent_conditioning.fit`)
CLIP_FIT = {"exif_transpose": False, "crop": "fill_center", "crop_start": "floor", "resample": "linear", "antialias": False,
            "align_corners": False}


def _linear_ends(n_in: int, n_out: int):
    """(lower index, upper index, weight of the upper one) of each output of a linear resample without antialiasing,
    float32, as `torch.nn.functional.interpolate(mode="bilinear", align_corners=False)` places them."""
    at = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * np.float32(n_in / n_out) - np.float32(0.5), 0)
    low = np.minimum(np.floor(at).astype(np.int64), n_in - 1)
    return low, np.minimum(low + 1, n_in - 1), at - low.astype(np.float32)


def _fitted_frame(frame: np.ndarray, h: int, w: int) -> np.ndarray:
    """A frame [H, W, 3] uint8 resampled until it fills h x w, then cut at its centre, HWC float32 in [-1, 1]
    (hpcaitech/Open-Sora@7ad6a96a `opensora/datasets/video_transforms.py:107-124,181-194`)."""
    rh, rw = h / frame.shape[0], w / frame.shape[1]
    high, wide = (h, round(frame.shape[1] * rh)) if rh > rw else (round(frame.shape[0] * rw), w)
    a = frame.astype(np.float32) / np.float32(255)
    if (high, wide) != a.shape[:2]:
        (top, bottom, down), (left, right, across) = _linear_ends(a.shape[0], high), _linear_ends(a.shape[1], wide)
        across, down = across[None, :, None], down[:, None, None]
        a = a[:, left] * (1 - across) + a[:, right] * across
        a = a[top] * (1 - down) + a[bottom] * down
    i, j = (high - h) // 2, (wide - w) // 2
    return (a[i:i + h, j:j + w] - np.float32(0.5)) / np.float32(0.5)


def told_frames_np(video_path: str, place: int, count: int, height: int, width: int, fit: dict) -> np.ndarray:
    """The first `count` frames of a video (`place` 0) or its last ones (-1), each fitted to height x width as the
    container declares (`fit`), [1, 3, count, H, W] float32 in [-1, 1]. A video of fewer frames is refused by name."""
    if dict(fit) != CLIP_FIT:
        raise RuntimeError(f"ZERO FALLBACK: clip_latent_conditioning.fit = {fit!r} is not a fit this engine reproduces "
                           f"({CLIP_FIT})")
    total = frame_count(video_path)
    if total < count:
        raise RuntimeError(f"ZERO FALLBACK: the video {str(video_path)!r} has {total} frames and {count} are read of it: "
                           f"give a video of at least {count} frames.")
    first = 0 if place == 0 else total - count
    clip = [_fitted_frame(frame, int(height), int(width)) 
            for frame in read_frames(video_path, range(first, first + count), turned=False)]
    return np.ascontiguousarray(np.stack(clip).transpose(3, 0, 1, 2)[None])


def v2v_vae_condition_np(
    video_path: str,
    *,
    height: int,
    width: int,
    num_frames: Optional[int] = None,
    fit: Optional[dict] = None,
) -> np.ndarray:
    """Stream a source video into a normalized [1, 3, T, H, W] float32 clip in [-1, 1] for v2v conditioning.

    Decoded by ffmpeg (`video_frames`), subsampling on the fly so full-resolution frames are never buffered in RAM, applying
    the container's `condition_image_fit` via `_fit_condition`, and refusing by name when the clip has fewer
    frames than requested.
    """
    if not height or not width:
        raise RuntimeError(
            f"ZERO FALLBACK: v2v_vae_condition needs the run's height and width (given {height!r} x {width!r})."
        )
    _check_fit(fit)
    from PIL import Image
    try:
        total = frame_count(video_path)
    except Exception as exc:
        raise RuntimeError(f"ZERO FALLBACK: could not decode video {video_path!r} ({exc})") from exc
    if total <= 0:
        raise RuntimeError(f"ZERO FALLBACK: video {video_path!r} yielded 0 frames.")
    target_t = int(num_frames) if num_frames else total
    if total < target_t:
        raise RuntimeError(
            f"ZERO FALLBACK: input video {video_path!r} has {total} frame(s), fewer than the requested "
            f"{target_t} frame(s)."
        )
    h, w = int(height), int(width)
    indices = np.linspace(0, total - 1, target_t).round().astype(int).tolist()
    needed = set(indices)
    sampled = {}
    try:
        frames = decode_frames(video_path, needed, turned=bool(fit['exif_transpose']))
        next(frames)                                                      # what the file says of itself: not read here
        for idx, frame in frames:
            sampled[idx] = _fit_condition(Image.fromarray(frame, mode="RGB"), h, w, fit)
        arrs = [sampled[i] for i in indices]
    except Exception as exc:
        raise RuntimeError(f"ZERO FALLBACK: could not decode video {video_path!r} ({exc})") from exc
    clip = np.stack(arrs, axis=0).transpose(3, 0, 1, 2)[None, ...]
    return np.ascontiguousarray(clip, dtype=np.float32)


