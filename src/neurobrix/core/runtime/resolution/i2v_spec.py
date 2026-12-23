"""The image-to-video conditioning facts both branches read (core/runtime/resolution/i2v_conditioning for the
PyTorch branch, triton/i2v_conditioning for Triton): the denoiser's declared conditioning and the VAE profile, no
tensor. Torch-free."""
from typing import Any, Optional

#: contract 2.2 `config.i2v_latent_conditioning`: every key declared, none supplied by the engine
SPEC_KEYS = ("style", "condition_component", "channel_dim", "cond_frame_indices", "mask_channels", "image_required",
             "restore_latents")
#: `opensora_mask_video`: the condition is an input of its own (`cond`), never joined onto the noise
STYLES = ("wan", "cogvideox", "state_video_mask", "opensora_mask_video")
#: the places an image can take in the time of the latents, and the input of the request that gives it
PLACES = {0: "global.image", -1: "global.last_image"}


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
    for denoiser in (((topology or {}).get("flow") or {}).get("loop") or {}).get("components") or ():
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


def takes_an_image(cache_path: Any, topology: Any, model: str) -> bool:
    """Whether a denoiser of the loop is conditioned by an image: by its latents, or by a control (`vace_spec`)."""
    from neurobrix.core.runtime.resolution.vace_spec import declaration
    return bool(_declared(cache_path, topology, model)) or declaration(cache_path, topology, model) is not None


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
