"""PixArt-XL image-conditioned modes (C11 inpainting & double-width reference canvas) and second decoder (C12
ConsistencyDecoderVAE 2-step loop), matching Amendment 59 parts C & D + QA precisions (`LECTURE_58r2_59_60.md`).

Pure Python + numpy + PIL, zero Torch, shared by both branches."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---- C11: PixArt-XL inpainting & reference double-width canvas (Amendment 59 C) ----

def resolve_pixart_image_mode(
    *,
    has_input_image: bool,
    has_mask_image: bool,
    has_reference_image: bool,
) -> str:
    """Decide PixArt image path per Amendment 59 C precision #2:
    - image AND mask -> 'inpaint'
    - reference_image WITHOUT mask -> 'reference'
    - plain image WITHOUT mask -> explicit error naming both --mask-image and --reference-image."""
    if has_reference_image and not has_mask_image:
        return "reference"
    if has_input_image and has_mask_image:
        return "inpaint"
    if has_input_image and not has_mask_image:
        raise ValueError(
            "An image input for masked_start requires either --mask-image (for inpainting) "
            "or --reference-image (for reference-guided generation)."
        )
    if has_mask_image and not has_input_image:
        raise ValueError("--mask-image requires --input-image.")
    return "text_to_image"


def prepare_pixart_mask(
    mask_img,
    *,
    bucket_hw: Tuple[int, int],
    latent_hw: Tuple[int, int],
    threshold: float = 0.5,
) -> np.ndarray:
    """Fit mask to BUCKET (`lanczos`) -> grayscale -> threshold `0.5` -> `nearest` to latent size (Amendment 59 C #3).

    Returns float32 `[1, 1, latent_h, latent_w]` with 1.0 = repaint (white), 0.0 = keep (black)."""
    from PIL import Image
    if isinstance(mask_img, np.ndarray):
        mask_img = Image.fromarray(mask_img)
    bh, bw = int(bucket_hw[0]), int(bucket_hw[1])
    lh, lw = int(latent_hw[0]), int(latent_hw[1])
    resized = mask_img.resize((bw, bh), resample=Image.Resampling.LANCZOS).convert("L")
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 >= float(threshold)).astype(np.float32)
    bin_img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L")
    lat_mask = np.asarray(bin_img.resize((lw, lh), resample=Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    lat_mask = (lat_mask >= 0.5).astype(np.float32)
    return lat_mask[None, None, :, :]


def prepare_pixart_reference_canvas(
    ref_img,
    *,
    requested_hw: Tuple[int, int],
    bucket_fn: Callable[[int, int], Tuple[int, int]],
    canvas_color: int = 255,
) -> Tuple[Any, Any, Tuple[int, int]]:
    """Build double-width reference canvas FIRST, then bucket `(H, 2*W)` (Amendment 59 C #1, pipeline_pixart_reference.py:893-907).

    Returns `(canvas_rgb_pil, mask_l_pil, bucket_hw)` where left half is black (keep) and right half is white (generate)."""
    from PIL import Image
    req_h, req_w = int(requested_hw[0]), int(requested_hw[1])
    double_w = req_w * 2
    bucket_h, bucket_w = bucket_fn(req_h, double_w)
    canvas = Image.new("RGB", (double_w, req_h), (int(canvas_color),) * 3)
    if isinstance(ref_img, np.ndarray):
        ref_img = Image.fromarray(ref_img)
    ref_rgb = ref_img.convert("RGB")
    canvas.paste(ref_rgb, (0, 0))
    mask = Image.new("L", (double_w, req_h), 255)
    mask.paste(Image.new("L", (req_w, req_h), 0), (0, 0))
    canvas_fit = canvas.resize((bucket_w, bucket_h), resample=Image.Resampling.LANCZOS)
    return canvas_fit, mask, (bucket_h, bucket_w)


def crop_pixart_reference_right_half(image_rgb, *, requested_hw: Tuple[int, int]):
    """Resize decoded reference canvas back to `(H, 2*W)` and return its right half `(H, W)`."""
    from PIL import Image
    req_h, req_w = int(requested_hw[0]), int(requested_hw[1])
    if isinstance(image_rgb, np.ndarray):
        image_rgb = Image.fromarray(image_rgb)
    full = image_rgb.resize((req_w * 2, req_h), resample=Image.Resampling.LANCZOS)
    return full.crop((req_w, 0, req_w * 2, req_h))


def blend_masked_latents(
    latents: np.ndarray,
    init_latents: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    return (1.0 - mask) * init_latents + mask * latents


# ---- C12: ConsistencyDecoderVAE 2-step decoder (Amendment 59 D, diffusers@64e6f041) ----

def resolve_decoder_choice(defaults: Mapping[str, Any], asked: Mapping[str, Any]) -> str:
    """Select decoder component from `generation.decoders` (`default`, `choices`), refusing unknown choices by name."""
    decs = defaults.get("decoders") if isinstance(defaults.get("decoders"), Mapping) else None
    req = asked.get("global.decoder")
    if decs is None:
        if req is not None:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal("ZERO FALLBACK (red line 23): container declares no `generation.decoders` choices.")
        return "vae"
    choices = [str(c) for c in (decs.get("choices") or ())]
    chosen = str(req) if req is not None else str(decs["default"])
    if chosen not in choices:
        raise ValueError(f"Unknown --decoder {chosen!r}; declared choices: {choices}.")
    return chosen


def squared_cosine_alphas_cumprod(num_train_timesteps: int = 1024, offset: float = 0.008, max_beta: float = 0.999) -> np.ndarray:
    """Exact `betas_for_alpha_bar` (`squaredcos_cap_v2`) used by `ConsistencyDecoderScheduler`."""
    def alpha_bar(t: float) -> float:
        return math.cos((t + offset) / (1.0 + offset) * math.pi / 2.0) ** 2
    betas = np.empty(num_train_timesteps, dtype=np.float64)
    for i in range(num_train_timesteps):
        t1, t2 = i / num_train_timesteps, (i + 1) / num_train_timesteps
        betas[i] = min(1.0 - alpha_bar(t2) / alpha_bar(t1), max_beta)
    return np.cumprod(1.0 - betas)


def consistency_decode_loop(
    latents: np.ndarray,
    config: Mapping[str, Any],
    *,
    run_unet: Callable[[np.ndarray, int], np.ndarray],
    draw_noise_f16: Callable[[Tuple[int, ...]], np.ndarray],
) -> np.ndarray:
    """Exact 2-step `ConsistencyDecoderVAE` loop (`diffusers@64e6f041`, Amendment 59 D).

    `latents`: `[B, 4, h, w]` (scale `0.18215` NOT undone). Noise is drawn in `float16` after denoising."""
    mean = np.asarray(config["latents_mean"], dtype=np.float32).reshape(1, -1, 1, 1)
    std = np.asarray(config["latents_std"], dtype=np.float32).reshape(1, -1, 1, 1)
    upsample = int(config["upsample"])
    timesteps = [int(t) for t in config["timesteps"]]
    betas_cfg = config["betas"]
    alphas_cumprod = squared_cosine_alphas_cumprod(
        int(config["num_train_timesteps"]),
        float(betas_cfg["offset"]),
        float(betas_cfg["max"]),
    )
    sigma_data = float(config["sigma_data"])
    sample_ch = int(config["sample_channels"])

    # 1. Normalize (without undoing 0.18215) and 8x nearest upsample
    z = (latents.astype(np.float32) - mean) / std
    z_up = np.repeat(np.repeat(z, upsample, axis=2), upsample, axis=3)
    b, _, H, W = z_up.shape

    # 2. Initial float16 noise scaled by s[t0]
    a0 = float(alphas_cumprod[timesteps[0]])
    s0 = math.sqrt(1.0 - a0)
    x = draw_noise_f16((b, sample_ch, H, W)).astype(np.float32) * np.float32(s0)

    x0 = x
    for idx, t in enumerate(timesteps):
        a = float(alphas_cumprod[t])
        c, s = math.sqrt(a), math.sqrt(1.0 - a)
        r = s / c
        sd2 = sigma_data * sigma_data
        denom = math.sqrt(r * r + sd2)
        c_skip = (sd2 / (r * r + sd2)) / c
        c_out = (r * sigma_data) / denom
        c_in = (1.0 / denom) / c

        model_in = np.concatenate([x * np.float32(c_in), z_up], axis=1)
        out = np.asarray(run_unet(model_in, t), dtype=np.float32)[:, :sample_ch, :, :]
        x0 = np.float32(c_out) * out + np.float32(c_skip) * x
        if idx + 1 < len(timesteps):
            a_next = float(alphas_cumprod[timesteps[idx + 1]])
            c_next, s_next = math.sqrt(a_next), math.sqrt(1.0 - a_next)
            noise = draw_noise_f16((b, sample_ch, H, W)).astype(np.float32)
            x = np.float32(c_next) * x0 + np.float32(s_next) * noise
    return x0
