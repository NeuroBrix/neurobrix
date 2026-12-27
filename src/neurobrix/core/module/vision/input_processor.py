"""The images of a request, prepared as the container declares, as the ``global.*`` inputs of its flow.

Data-driven (R34): the container says which preparation applies; an upscaler's image, the image or the video a model
answers about (`visual.py`) and the conditioning image of a video model (`image_dsp`) share this one door for the CLI
and for serving. Every value is host-side numpy; the executor puts it in the engine's container (R33: no torch here)."""

import json
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
from neurobrix.core.module.vision import image_dsp
from neurobrix.core.module.vision.photo import photo_size, read_photo
from neurobrix.core.module.vision.visual import clip_view_np, read_visual, read_visuals
from neurobrix.core.flow.picture_start import picture_start
from neurobrix.core.runtime.resolution.i2v_spec import GIVEN_PLACES, PLACES, clip_conditioning, told_clip
from neurobrix.core.runtime.resolution.vace_spec import declaration as vace_declaration


def find_upscale_input_variable(topology: dict) -> str:
    """Return the unique ``global.*`` connection source feeding the graph.

    R34: the input variable name is never hardcoded - it is whatever
    the container's topology declares (e.g. ``global.pixel_values``).
    Shared by the CLI cold path (``cli/commands/upscale.py``) and the
    serving warm path via :func:`prepare_image_inputs`.
    """
    sources = []
    for conn in topology.get("connections", []):
        src = conn.get("from", "")
        if src.startswith("global."):
            sources.append(src)
    uniq = sorted(set(sources))
    if not uniq:
        raise RuntimeError(
            "No `global.*` input connection found in topology. "
            "The container does not declare a user-facing image input."
        )
    if len(uniq) > 1:
        raise RuntimeError(
            f"Expected exactly one global input connection, found "
            f"{uniq}. Upscalers take a single image input."
        )
    return uniq[0]


class UpscaleOrigin(NamedTuple):
    """Where the upscaler's input image sits in what the network received: its size and the border its creator
    added on the four sides. The output is cut back to it, times the model's scale (`upscale_crop`)."""
    h: int
    w: int
    border: int


#: contract 2.5 `pad_mode` for `upscaler_image` (amendment 11)
UPSCALE_PAD_MODES = ("symmetric", "reflect")


def upscale_facts(cache_path: Path) -> dict:
    """The upscaler's preprocessing facts, read from `modules/processor/preprocessor_config.json` by the container
    contract (2.5, amendment 11), refused by name when absent: the rescale, the alignment pad (its size, its mode,
    whether an aligned image still gets a window), the border the creator adds before anything else, and the patches
    the creator always runs the network over (null: the whole image)."""
    cp = Path(cache_path) / "modules" / "processor" / "preprocessor_config.json"
    where = "modules/processor/preprocessor_config.json"
    if not cp.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} is absent; an upscaler carries its "
                              f"preprocessing facts there (contract 2.5). Rebuild the container.")
    cfg = json.loads(cp.read_text(encoding="utf-8"))
    read_fact(cfg, "type", where=where, kind=str, allowed=("upscaler_image",))
    f = {"exif_transpose": read_fact(cfg, "exif_transpose", where=where, kind=bool),
         "do_rescale": read_fact(cfg, "do_rescale", where=where, kind=bool),
         "do_pad": read_fact(cfg, "do_pad", where=where, kind=bool),
         "border_pad": read_fact(cfg, "border_pad", where=where, kind=int),
         "patches": read_fact(cfg, "patches", where=where, kind=dict, nullable=True)}
    if f["border_pad"] < 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'border_pad' = {f['border_pad']} is < 0.")
    if f["do_rescale"]:
        f["rescale_factor"] = read_fact(cfg, "rescale_factor", where=where, kind=float)
    if f["do_pad"]:
        f["pad_size"] = read_fact(cfg, "pad_size", where=where, kind=int)
        f["pad_mode"] = read_fact(cfg, "pad_mode", where=where, kind=str, allowed=UPSCALE_PAD_MODES)
        f["pad_when_aligned"] = read_fact(cfg, "pad_when_aligned", where=where, kind=bool)
        if f["pad_size"] < 1:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'pad_size' = {f['pad_size']} is < 1.")
    if f["patches"] is not None:
        pw = f"{where} patches"
        f["patches"] = {"size": read_fact(f["patches"], "size", where=pw, kind=int),
                        "padding": read_fact(f["patches"], "padding", where=pw, kind=int),
                        "pad_mode": read_fact(f["patches"], "pad_mode", where=pw, kind=str, allowed=("edge",))}
    return f


def _align_pad(n: int, size: int, when_aligned: bool) -> int:
    """Rows (or columns) added after `n` to reach a multiple of `size`: SwinIR and Swin2SR add a whole window even
    to an aligned image (`(n // size + 1) * size - n`), HAT and DRCT add nothing then."""
    return (n // size + 1) * size - n if when_aligned else (size - n % size) % size


def _pads(h: int, w: int, facts: dict) -> Tuple[int, int, int]:
    """(border, rows, columns) the creator adds to an image of `h` x `w`: the border on its four sides, then the rows at
    the bottom and the columns at the right that align the bordered image."""
    b = facts["border_pad"]
    if not facts["do_pad"]:
        return b, 0, 0
    return (b, *(_align_pad(n + 2 * b, facts["pad_size"], facts["pad_when_aligned"]) for n in (h, w)))


def upscale_input_size(cache_path: Path, photo_hw: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """The (height, width) an upscaler's network receives for a photo of `photo_hw`, by the pads `upscale_array` adds:
    the creator's patch or requested tile, margin included, where tiled, else the padded photo."""
    from neurobrix.core.module.vision.upscale_patches import planned_tile_hw, resolve_tile_spec
    facts = upscale_facts(cache_path)
    tile_spec = resolve_tile_spec(cache_path)
    if tile_spec is not None:
        return planned_tile_hw(tile_spec, photo_hw)
    if photo_hw is None:
        return None
    b, rows, columns = _pads(*photo_hw, facts)
    return photo_hw[0] + 2 * b + rows, photo_hw[1] + 2 * b + columns


def upscale_array(rgb: np.ndarray, facts: dict) -> Tuple[np.ndarray, UpscaleOrigin]:
    """An RGB uint8 image [H, W, 3] to the network's NCHW float32 input by the creator's steps: rescale, the border
    on the four sides (repeated mirror, `symmetric`), then the alignment pad at the bottom and the right."""
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    arr = rgb.astype(np.float32)
    if facts["do_rescale"]:
        arr = arr * np.float32(facts["rescale_factor"])
    b, rows, columns = _pads(h, w, facts)
    if b:
        arr = np.pad(arr, ((b, b), (b, b), (0, 0)), mode="symmetric")
    if rows or columns:
        arr = np.pad(arr, ((0, rows), (0, columns), (0, 0)), mode=facts["pad_mode"])
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), UpscaleOrigin(h, w, b)


def load_upscale_image(image_path: str, cache_path: Path) -> Tuple[np.ndarray, UpscaleOrigin]:
    """The photo, then `upscale_array` by the container's facts (`upscale_facts`); a creator's patches are run by the
    forward_pass flow (`upscale_patches.py`). Returns the NCHW float32 array and
    where the image sits in it; the executor puts the array in the engine's container (R33: no torch here). Shared by
    `nbx upscale`, `run` and the serving warm path: one preprocessing, every entry point."""
    facts = upscale_facts(cache_path)
    return upscale_array(np.asarray(read_photo(image_path, facts["exif_transpose"])), facts)


def _reads_images(topology: dict) -> Optional[dict]:
    """The `flow.vlm` block of a model that answers about an image or a video, None for any other."""
    return ((topology or {}).get("flow") or {}).get("vlm")


def is_upscaler(cache_path: Path) -> bool:
    """Whether the container is an upscaler (manifest family=upscaler): its one input is the photo it enlarges."""
    manifest_file = Path(cache_path) / "manifest.json"
    return manifest_file.exists() and json.loads(manifest_file.read_text(encoding="utf-8")).get("family") == "upscaler"


def is_conditioning_image(topology: dict, cache_path: Path) -> bool:
    """Whether an image this container is handed is an I2V conditioning image (`global.image`): neither an upscaler's
    input (manifest family=upscaler) nor what a vision-language model answers about - the branch order of
    :func:`prepare_image_inputs`."""
    return not is_upscaler(cache_path) and not _reads_images(topology)


def conditioning_image_size(cache_path: Path, image_path: str, height: Optional[int],
                            width: Optional[int]) -> Tuple[int, int]:
    """The (height, width) a run with this conditioning image (or video) generates at, and it is fitted to: the
    container's size policy (runtime/defaults.json, `core.runtime.size_policy.resolve_size`) over the request's
    size and the image's own (height, width) - the one reader every door asks (cli run, its plan, the daemon,
    the executor)."""
    from neurobrix.core.runtime.size_policy import condition_image_fit_of, resolve_size
    from neurobrix.core.module.vision.video_frames import is_a_video, video_size
    p = Path(cache_path) / "runtime" / "defaults.json"
    defaults = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    topology = read_member(Path(cache_path) / "topology.json")
    fit = condition_image_fit_of(topology, str(cache_path))
    turned = read_fact(fit, "exif_transpose", where=f"{cache_path} condition_image_fit", kind=bool)
    if is_a_video(image_path):
        clip = clip_conditioning(cache_path, topology, str(cache_path))
        image_hw = video_size(image_path, turned=clip is None or clip["fit"]["exif_transpose"])
    else:
        image_hw = photo_size(image_path, turned)
    start = picture_start(cache_path, topology, str(cache_path))
    if start is not None:
        height, width = start.size(image_hw, height, width)
    return resolve_size(defaults, image_hw, height, width, where=str(p))


def input_photo_size(cache_path: Path, image_path: str) -> Tuple[int, int]:
    """The (height, width) of a photo an upscaler reads or a model answers about, turned as its creator turns it."""
    where = "modules/processor/preprocessor_config.json"
    return photo_size(image_path, read_fact(read_member(Path(cache_path) / where), "exif_transpose", where=where, kind=bool))


def _visual_variable(vlm: dict) -> str:
    """The variable of the flow that carries the image or the video (contract 2.6)."""
    return read_fact(vlm, "image_variable", where="topology.json flow.vlm", kind=str)


def prepare_video_inputs(topology: dict, model_name: Optional[str], video_path: str, cache_path: Path,
                         detail: Optional[dict] = None) -> dict:
    """The video a model answers about, under the variable its container names; `detail`: how finely the request asks it
    (`visual_detail.asked_detail`)."""
    vlm = _reads_images(topology)
    if not vlm:
        raise RuntimeError(f"ZERO FALLBACK: {model_name or cache_path} answers about no video (its container declares no "
                           f"flow.vlm).")
    return {_visual_variable(vlm): read_visual(cache_path, "video", video_path, detail)}


def image_gen_detail(topology: dict, mode: Optional[str], detail: Optional[dict]) -> Optional[dict]:
    """For `--mode image` on a container declaring `flow.image_gen.input_pixels` (Amendment 62), pass that pixel budget
    to the vision processor unless the request explicitly overrode `--image-min-pixels` / `--image-max-pixels`."""
    if mode != "image":
        return detail
    ig = (topology.get("flow") or {}).get("image_gen")
    if not isinstance(ig, dict) or ig.get("input_pixels") is None:
        return detail
    return {**(detail or {}), "_image_gen_input_pixels": int(ig["input_pixels"])}


def prepare_image_gen_reference(topology: dict, model_name: Optional[str], cache_path: Path, image_path: str) -> dict:
    """Prepare the reference image for `flow.image_gen.reference` (Amendment 62):
    RGB -> `pre_resize` -> `resolution_binning` bin -> `condition_image_fit` -> [1, 3, H, W] float32 in [-1, 1]."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.module.vision.visual import pre_resized_image
    from neurobrix.core.runtime.resolution.resolution_binning import classify, read_contract
    from neurobrix.core.runtime.size_policy import condition_image_fit_of
    ig = (topology.get("flow") or {}).get("image_gen") or {}
    ref = ig.get("reference")
    if not isinstance(ref, dict):
        return {}
    where = "topology.json flow.image_gen.reference"
    read_fact(ref, "picture", where=where, kind=str, allowed=("first",))
    read_fact(ref, "seen_by_condition_lm", where=where, kind=bool)
    read_fact(ref, "size", where=where, kind=str, allowed=("from_reference",))
    pre = pre_resized_image(cache_path, image_path)
    binning = read_contract(topology)
    if binning is None or not binning.bins:
        raise RuntimeError("ZERO FALLBACK: flow.image_gen.reference requires flow.resolution_binning.bins.")
    bin_h, bin_w = classify(pre.height, pre.width, binning)
    fit = condition_image_fit_of(topology, model_name or str(cache_path))
    ref_np = image_dsp.fit_pil_condition(pre, bin_h, bin_w, fit)
    return {"global.image_gen_reference": ref_np, "global.height": int(bin_h), "global.width": int(bin_w)}


def conversation_visuals(topology: dict, cache_path: Path, messages, detail: Optional[dict] = None, *,
                         mode: Optional[str] = None, model_name: Optional[str] = None) -> dict:
    """The images and the videos the turns of a conversation hold, in order, under the variable its container names; empty
    for a request that states no turn, or whose turns show nothing."""
    from neurobrix.core.flow.conversation import SEEN, media_of
    shown = media_of(messages or (), *SEEN)
    if not shown:
        return {}
    eff_detail = image_gen_detail(topology, mode, detail)
    out = {_visual_variable(_reads_images(topology)): read_visuals(cache_path, [(part["type"], part["path"]) for part in shown], eff_detail)}
    if mode == "image":
        first_img = next((part["path"] for part in shown if part["type"] == "image"), None)
        if first_img is not None:
            out.update(prepare_image_gen_reference(topology, model_name, cache_path, first_img))
    return out


def _conditioning_image(topology: dict, model_name: Optional[str], cache_path: Path, path: str, place: int, height: int,
                        width: int, pad_to: int, fit: dict) -> np.ndarray:
    """The image a video starts (`place` 0) or ends (-1) on, [1, 3, T, H, W] with zeros behind it up to `pad_to` frames;
    of a video given for it, a model told a video reads the first or the last frame."""
    from neurobrix.core.module.vision.video_frames import is_a_video
    clip = clip_conditioning(cache_path, topology, model_name)
    if clip is not None and is_a_video(path):
        return image_dsp.told_frames_np(path, place, 1, height, width, clip["fit"])
    return image_dsp.i2v_vae_condition_np(path, height=height, width=width, pad_to_num_frames=pad_to, fit=fit)


def _told_video(topology: dict, model_name: Optional[str], cache_path: Path, video_path: str, at: Optional[str],
                frames: Optional[int], height: int, width: int, num_frames: Optional[int], fit: dict) -> dict:
    """The video a request starts from: the part the model is told, under the variable of its place, else the whole
    video over the frames asked for."""
    from neurobrix.core.flow.video_start import video_start
    told = told_clip(cache_path, topology, model_name, at, frames, num_frames)
    if told is None:
        vs = video_start(cache_path, topology, model_name or str(cache_path))
        eff_frames = None if vs is not None else num_frames
        clip = image_dsp.v2v_vae_condition_np(video_path, height=height, width=width, num_frames=eff_frames, fit=fit)
        return {PLACES[0]: clip, "global.num_frames": int(clip.shape[2])} if vs is not None else {PLACES[0]: clip}
    return {told.variable: image_dsp.told_frames_np(video_path, told.place, told.frames, height, width, told.fit)}


def prepare_image_inputs(topology: dict, model_name: Optional[str],
                         image_path: Optional[str], cache_path: Path, *,
                         height: Optional[int] = None,
                         width: Optional[int] = None,
                         size_asked: Optional[bool] = None,
                         num_frames: Optional[int] = None,
                         last_image_path: Optional[str] = None,
                         video_path: Optional[str] = None,
                         video_at: Optional[str] = None,
                         video_frames: Optional[int] = None,
                         detail: Optional[dict] = None,
                         mode: Optional[str] = None) -> dict:
    """Image file → the ``global.*`` inputs dict, data-driven from the build.

    Single source of truth shared by the CLI cold path
    (``cli/commands/run.py``) and the serving warm path
    (``serving/engine.py``) - the output_dispatch pattern.

    The preprocessing TYPE is data-driven from the build:
    family=upscaler (read from the container manifest) takes the SR
    contract - the topology's unique input variable fed with the
    rescaled/padded NCHW float image (the ``nbx upscale`` cold-path
    preparation; before this branch existed the warm path fell
    through to the video contract and the upscaler family broke on
    serve warm, both engines - S3_FINDING_SERVE_UPSCALER_WARM,
    2026-08-26). A container with a ``topology.flow.vlm`` block
    answers about the image: it travels whole (`visual.Visual`)
    under the variable the block names; otherwise the video
    contract applies: ``global.image`` (and ``global.last_image``,
    `last_image_path`, for a model told the last image of its video;
    `image_path` may then be None; `video_path`, of which a model told
    a video reads `video_frames` frames at its `video_at`) = I2V VAE-conditioning clip
    [1,3,T,H,W] in [-1,1] (T>1 zero-padded only when the topology's
    flow declares ``pad_image_to_num_frames`` - Wan-I2V
    temporal-VAE class), and ``global.pixel_values`` = the CLIP view
    of the SAME image when the topology feeds an image encoder
    ``global.pixel_values`` (``modules/processor/preprocessor_config.json``).
    A model that starts from a picture (`picture_start`) is given it as
    ``global.image`` [1,3,H,W]; `size_asked`: whether the REQUEST names a
    size, for a caller that hands the size it resolved (None: the size
    handed is the request's own); `detail`: how finely a model that
    answers about the image is asked to read it.
    Every value is an array; the executor puts it in the engine's
    container and the runtime resolver owns placement.
    """
    if is_upscaler(cache_path):
        tensor, orig_hw = load_upscale_image(image_path, cache_path)
        # The private key travels WITH the inputs so the warm path can crop the output to exactly orig x scale; callers
        # pop it before the runtime sees the dict.
        return {find_upscale_input_variable(topology): tensor, "_upscale_orig_hw": orig_hw}

    if video_path and vace_declaration(cache_path, topology, model_name) is not None:
        return {}                            # a clip edited under a mask is built with it (`vace_inputs`)
    if video_path and (image_path or last_image_path):
        raise RuntimeError("ZERO FALLBACK: --video and --input-image or --last-image cannot be combined in the same run; "
                           "pass the video or the images.")
    inputs: dict = {}
    vlm = _reads_images(topology)
    if vlm:
        eff_detail = image_gen_detail(topology, mode, detail)
        inputs[_visual_variable(vlm)] = read_visual(cache_path, "image", image_path, eff_detail)
        if mode == "image" and image_path:
            inputs.update(prepare_image_gen_reference(topology, model_name, cache_path, image_path))
    else:
        # A clip zero-padded to the run's frames when the creator pads it (contract 2.6 flow.pad_image_to_num_frames,
        # the I2V video models); a run without frames has no temporal axis to pad.
        pad_nf = 0
        if num_frames is not None:
            if read_fact(topology.get("flow") or {}, "pad_image_to_num_frames",
                         where=f"{model_name or cache_path} topology.json flow", kind=bool):
                pad_nf = int(num_frames)
        # The vendor's own fit of the conditioning image, the container's (crop none|center, resample
        # lanczos|bicubic|linear, in the vendor's order), refused by name when undeclared (`size_policy`).
        from neurobrix.core.runtime.size_policy import condition_image_fit_of
        fit = condition_image_fit_of(topology, model_name)
        # The size the run generates at, from the container's size policy (`size_policy.resolve_size`), never the
        # image's own: handed only the request's, a 512 image met 480x720 noise (CogVideoX-5b-I2V 'Expected size
        # 60 but got size 64', Wan2.1-VACE 'cannot broadcast 21504 against 32760', Allegro-TI2V). The resolved
        # size rides with the inputs, so the executor generates at the size the image was fitted to.
        size_asked = bool(height or width) if size_asked is None else size_asked
        height, width = conditioning_image_size(cache_path, image_path or last_image_path or video_path, height, width)
        inputs["global.height"], inputs["global.width"] = height, width
        if picture_start(cache_path, topology, model_name) is not None:
            return {**inputs, PLACES[0]: image_dsp.picture_np(image_path, height, width, fit, keep_size=not size_asked)}
        if video_path:
            inputs.update(_told_video(topology, model_name, cache_path, video_path, video_at, video_frames, height, width,
                                      num_frames, fit))
            return inputs
        given = {place: _conditioning_image(topology, model_name, cache_path, path, place, height, width, pad_nf, fit)
                 for place, path in ((0, image_path), (-1, last_image_path)) if path}
        if pad_nf > 1 and given:             # all the images in one clip, encoded once, each at its frame
            clip = np.zeros_like(next(iter(given.values())))
            for place, image in given.items():
                clip[:, :, place] = image[:, :, 0]
            inputs.update({PLACES[0]: clip, GIVEN_PLACES: tuple(given)})
        else:
            inputs.update({PLACES[place]: image for place, image in given.items()})
        # The image view of an image encoder the topology feeds (`global.pixel_values`), through the container's
        # one preprocessor (contract 2.5, amendment 17); fed by the wiring, never by which files are present.
        if any(c.get("from") == "global.pixel_values" for c in topology.get("connections") or []):
            inputs["global.pixel_values"] = clip_view_np(cache_path, image_path)
    return inputs
