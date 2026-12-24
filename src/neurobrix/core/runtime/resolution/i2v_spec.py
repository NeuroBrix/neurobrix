"""The image-to-video conditioning facts both branches read (core/runtime/resolution/i2v_conditioning for the
PyTorch branch, triton/i2v_conditioning for Triton): the denoiser's declared conditioning and the VAE profile, no
tensor. Torch-free."""
from typing import Any, Mapping, NamedTuple, Optional

#: contract 2.2 `config.i2v_latent_conditioning`: every key declared, none supplied by the engine
SPEC_KEYS = ("style", "condition_component", "channel_dim", "cond_frame_indices", "mask_channels", "image_required",
             "restore_latents")
#: `opensora_mask_video`: the condition is an input of its own (`cond`), never joined onto the noise
STYLES = ("wan", "cogvideox", "state_video_mask", "opensora_mask_video")
#: the places an image can take in the time of the latents, and the input of the request that gives it
PLACES = {0: "global.image", -1: "global.last_image"}
#: the places of the images a request gives, for a denoiser told all of them in one clip behind a mask
GIVEN_PLACES = "global.image_places"
#: how a request says the place of the video it gives, and that place in the latents
VIDEO_PLACES = {"start": 0, "end": -1}
#: contract 2.2 `config.clip_latent_conditioning` (amendment 51): every key declared, none supplied by the engine
CLIP_KINDS = {"places": list, "frames": list, "latent_frames": list, "restore_latents": bool,
              "image_guidance_schedule": str, "fit": dict}


class ToldClip(NamedTuple):
    """The part of a given video a denoiser is told: the variable it enters by, its frames, the latent frames they fill
    and how each is fitted to the size of the video asked for."""
    variable: str
    place: int
    frames: int
    latent_frames: int
    fit: Mapping[str, Any]


def conditioning_spec(ctx: Any, loop_comp: str) -> Optional[dict]:
    """The denoiser's `config.i2v_latent_conditioning` (contract 2.2, `components/<denoiser>/profile.json`), or None
    when it declares none: the key belongs to the image-to-video denoisers alone. A declared spec carries the seven
    keys, the style in its closed set; a missing one is refused by name (the style "wan", the encoder name, the
    mask channels 4, the channel axis 1 or 2 and the first frame [0] stood here as defaults; the `layout` alias is
    gone with them)."""
    from neurobrix.core.config.container_contract import read_fact
    config, where = _profile_config(ctx, loop_comp)
    if "i2v_latent_conditioning" not in config:
        return None
    spec = read_fact(config, "i2v_latent_conditioning", where=where, kind=dict)
    w = f"{where}.i2v_latent_conditioning"
    read_fact(spec, "style", where=w, kind=str, allowed=STYLES)
    read_fact(spec, "condition_component", where=w, kind=str)
    read_fact(spec, "channel_dim", where=w, kind=int)
    read_fact(spec, "cond_frame_indices", where=w, kind=list)
    read_fact(spec, "mask_channels", where=w, kind=int)
    read_fact(spec, "image_required", where=w, kind=bool)
    read_fact(spec, "restore_latents", where=w, kind=bool)
    return dict(spec)


def _declared(cache_path: Any, topology: Any, model: str) -> list:
    """(image conditioning, its place) of each denoiser of the loop that declares one (contract 2.2)."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    found = []
    for denoiser in topology["flow"].get("loop", {}).get("components", ()):
        config, where = component_config(cache_path, denoiser, model)
        if "i2v_latent_conditioning" in config:
            found.append((read_fact(config, "i2v_latent_conditioning", where=where, kind=dict),
                          f"{where}.i2v_latent_conditioning"))
    return found


def image_required(cache_path: Any, topology: Any, model: str) -> bool:
    """Whether the model makes no video without an image (contract 2.2 `config.i2v_latent_conditioning.image_required`,
    written wherever the block is)."""
    from neurobrix.core.config.container_contract import read_fact
    return any([read_fact(block, "image_required", where=where, kind=bool)
                for block, where in _declared(cache_path, topology, model)])


def takes_a_last_image(cache_path: Any, topology: Any, model: str) -> bool:
    """Whether a denoiser of the loop can be told the last image of its video (`cond_frame_indices` holds -1,
    or VACE control conditioning)."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.runtime.resolution.vace_spec import declaration
    return (any([-1 in read_fact(block, "cond_frame_indices", where=where, kind=list)
                 for block, where in _declared(cache_path, topology, model)])
            or declaration(cache_path, topology, model) is not None)


def told_apart_from_the_noise(cache_path: Any, topology: Any, model: str) -> bool:
    """Whether a denoiser of the loop reads its images through an input of their own (style `opensora_mask_video`): a
    noise made from a video is then no condition of it."""
    from neurobrix.core.config.container_contract import read_fact
    return any([read_fact(block, "style", where=where, kind=str, allowed=STYLES) == "opensora_mask_video"
                for block, where in _declared(cache_path, topology, model)])


def _clip_block(config: Mapping[str, Any], where: str) -> Optional[dict]:
    """`config.clip_latent_conditioning` with its keys read by kind, None where the denoiser declares none."""
    from neurobrix.core.cfg_steps import CLIP_GUIDANCE_SCHEDULES
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    if "clip_latent_conditioning" not in config:
        return None
    block, place = read_fact(config, "clip_latent_conditioning", where=where, kind=dict), f"{where}.clip_latent_conditioning"
    clip = {key: read_fact(block, key, where=place, kind=kind) for key, kind in CLIP_KINDS.items()}
    read_fact(block, "image_guidance_schedule", where=place, kind=str, allowed=CLIP_GUIDANCE_SCHEDULES)
    if len(clip["frames"]) != len(clip["latent_frames"]) or not clip["frames"] or not clip["places"]:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {place} gives {clip['frames']} frames for "
                              f"{clip['latent_frames']} latent frames at {clip['places']}; each length fills its own count.")
    return clip


def clip_conditioning(cache_path: Any, topology: Any, model: str) -> Optional[dict]:
    """What the loop's denoiser is told of a video given with the request, None for a model that starts from none."""
    from neurobrix.core.config.container_contract import component_config
    for denoiser in topology["flow"].get("loop", {}).get("components", ()):
        clip = _clip_block(*component_config(cache_path, denoiser, model))
        if clip is not None:
            return clip
    return None


def told_clip(cache_path: Any, topology: Any, model: str, at: Optional[str], frames: Optional[int],
              num_frames: Optional[int]) -> Optional[ToldClip]:
    """The part of its video a request tells the model: `at` ("start", "end") and `frames` as it asks them, each the
    creator's first without a choice. None for a model that is told no video. Refused by name: a place or a length the
    creator does not have, and a video asked for (`num_frames`) of fewer latent frames than the clip fills."""
    clip = clip_conditioning(cache_path, topology, model)
    if clip is None:
        return None
    offered = [name for name, place in VIDEO_PLACES.items() if place in clip["places"]]
    place = clip["places"][0] if at is None else VIDEO_PLACES.get(at)
    if place not in clip["places"]:
        raise RuntimeError(f"ZERO FALLBACK: --video-at {at}: {model} is told a video at its {' or '.join(offered)}.")
    length = clip["frames"][0] if frames is None else int(frames)
    if length not in clip["frames"]:
        raise RuntimeError(f"ZERO FALLBACK: --video-frames {length}: {model} is told "
                           f"{' or '.join(str(n) for n in clip['frames'])} frames of a video.")
    filled = int(clip["latent_frames"][clip["frames"].index(length)])
    from neurobrix.core.runtime.resolution.container_size import vae_temporal_ratio as ratio_of
    ratio = ratio_of(cache_path)
    if num_frames is not None and ratio and (int(num_frames) - 1) // ratio + 1 < filled:
        raise RuntimeError(f"ZERO FALLBACK: {length} frames of the given video fill {filled} latent frames and a video of "
                           f"{num_frames} frames has {(int(num_frames) - 1) // ratio + 1}: ask for at least --num-frames "
                           f"{(filled - 1) * ratio + 1}.")
    return ToldClip(PLACES[place], place, length, filled, clip["fit"])


def frames_told_of(request: Any, cache_path: Any, topology: Any, model: str, num_frames: Optional[int]) -> Optional[int]:
    """The frames the denoiser is told of the video `request` gives, None when it gives none or the model is told none."""
    if not getattr(request, "video", None):
        return None
    told = told_clip(cache_path, topology, model, getattr(request, "video_at", None), getattr(request, "video_frames", None),
                     num_frames)
    return None if told is None else told.frames


def takes_an_image(cache_path: Any, topology: Any, model: str) -> bool:
    """Whether a denoiser of the loop is conditioned by an image: by its latents, by a control (`vace_spec`), or by `frame_start`."""
    from neurobrix.core.flow.video_start import frame_start_spec
    from neurobrix.core.runtime.resolution.vace_spec import declaration
    return bool(_declared(cache_path, topology, model)) or declaration(cache_path, topology, model) is not None or frame_start_spec(cache_path, topology) is not None


def condition_channel_dim(ctx: Any, loop_comp: str) -> int:
    """The channel axis the condition is concatenated on, the declared spec's (`channel_dim`); asked only where a
    condition exists, so a denoiser without the spec is refused by name, never given an axis."""
    spec = conditioning_spec(ctx, loop_comp)
    if spec is None:
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): a conditioning image reaches {loop_comp}, which declares "
                              f"no config.i2v_latent_conditioning (contract 2.2).")
    return int(spec["channel_dim"])


def _profile_config(ctx: Any, component: str) -> tuple:
    """(`component`'s profile config, its place for a refusal); a component without its profile is refused by name."""
    from neurobrix.core.config.container_contract import component_config
    return component_config(ctx.pkg.cache_path, component, ctx.pkg.manifest.get("model_name") or "")


def vae_temporal_ratio(ctx: Any, component: str) -> int:
    """Pixel frames per latent frame of the VAE `component` (contract 2.2 `config.temporal_compression_ratio`, the
    video VAEs), refused by name when undeclared: the fallback to the vendor's `vae_scale_factor[0]` and the top-level
    reading are gone with the container layouts that needed them."""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    config, where = _profile_config(ctx, component)
    ratio = int(read_fact(config, "temporal_compression_ratio", where=where, kind=int))
    if ratio <= 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'temporal_compression_ratio' = {ratio}; the "
                              f"contract requires a positive count of pixel frames per latent frame.")
    return ratio


def vae_latent_stats(ctx: Any, component: str) -> tuple:
    """(latents_mean, latents_std, latent_channels) of the VAE `component` (contract 2.2): the per-channel statistics
    the vendor applies after encoding, `latent = (latent - mean) * (1/std)`, null where the creator declares none,
    and the latent width, required. No count is taken from the mean's length and none is supplied (16 stood here)."""
    from neurobrix.core.config.container_contract import read_fact
    config, where = _profile_config(ctx, component)
    mean = read_fact(config, "latents_mean", where=where, kind=list, nullable=True)
    std = read_fact(config, "latents_std", where=where, kind=list, nullable=True)
    return mean, std, int(read_fact(config, "latent_channels", where=where, kind=int))
