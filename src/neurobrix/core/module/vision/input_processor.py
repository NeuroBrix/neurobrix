"""
Universal image input preprocessing (compiled mode).

DATA-DRIVEN mirror of `core.module.audio.input_processor.AudioInputProcessor`:
the preprocessing type is a topology/config-declared string, the DSP is the
vendor-free numpy core `image_dsp` (shared with the triton path, R34), and
the executor puts the arrays in the engine's container (R33: no torch here).
ZERO FALLBACK: an unknown preprocessing type raises, never guesses.
ZERO model-specific branches: the type string is the only discriminator.

Supported preprocessing types:
  i2v_vae_condition - video I2V conditioning clip [1,3,T,H,W] in [-1,1]
  clip_centercrop   - CLIP view [1,3,cs,cs] from the embedded
                      modules/image_processor/preprocessor_config.json
  native_patch_grid - dynamic-resolution flattened patch grid
                      (GLM-4.1V / Qwen-VL class); returns a dict
                      {"pixel_values": [n_patches, C*Tp*P*P] float32,
                       "image_grid_thw": [1, 3] int64} (vendor
                      model_input_names, landed with GLM-4.1V)
  minicpm_adaptive_slice - LLaVA-UHD adaptive-slice NaViT contract
                      (MiniCPM-o class, landed with MiniCPM-o-4_5);
                      returns a dict matching the built vpm graph's
                      input names {"all_pixel_values": [1, N, C*p*p]
                      float32, "patch_attention_mask": [1, 1, N] bool,
                      "tgt_sizes": [[gh, gw]] int32}
"""

import json
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np

from neurobrix.core.module.vision import image_dsp


class ImageInputProcessor:
    """Routes to the correct image preprocessor based on declared type."""

    SUPPORTED = ("i2v_vae_condition", "clip_centercrop", "pad_square_resize", "native_patch_grid",
                 "native_patch_grid_video", "minicpm_adaptive_slice", "longest_edge_patch_grid",
                 "patch_pos_grid", "Gemma4ImageProcessor", "Qwen2VLImageProcessorFast")
    DICT_DSP = {
        "minicpm_adaptive_slice": image_dsp.minicpm_adaptive_slice_np,
        "longest_edge_patch_grid": image_dsp.longest_edge_patch_grid_np,
        "patch_pos_grid": image_dsp.patch_pos_grid_np,
        "Gemma4ImageProcessor": image_dsp.patch_pos_grid_np,
    }
    ARRAY_DSP = {
        "clip_centercrop": image_dsp.clip_centercrop_np,
        "pad_square_resize": image_dsp.pad_square_resize_np,
    }

    @staticmethod
    def process(
        preprocessing_type: str,
        image_path: str,
        *,
        height: Optional[int] = None,
        width: Optional[int] = None,
        pad_to_num_frames: int = 0,
        preprocessor_config: Optional[dict] = None,
        fps: Optional[float] = None,
        fit: Optional[dict] = None,
    ):
        """Preprocess an image file into model input tensor(s).

        Returns a float32 array for single-tensor types (i2v_vae_condition,
        clip_centercrop - the values of the former inline CLI block), or a
        dict of named arrays for multi-tensor types (native_patch_grid →
        pixel_values + image_grid_thw, vendor model_input_names). Arrays
        are the input boundary's container: the executor puts them in the
        engine's own (torch on the ATen branch, NBXTensor on the Triton
        branch - R33: no torch here) and the resolver owns placement.
        """
        if preprocessing_type not in ImageInputProcessor.SUPPORTED:
            raise RuntimeError(
                f"ZERO FALLBACK: Unknown image preprocessing type "
                f"'{preprocessing_type}'.\n"
                f"Supported: {', '.join(ImageInputProcessor.SUPPORTED)}. "
                f"(New preprocessing types land with their consumer models.)"
            )
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        if preprocessing_type in ImageInputProcessor.DICT_DSP:
            if not isinstance(preprocessor_config, dict):
                raise RuntimeError(
                    f"ZERO FALLBACK: {preprocessing_type} requires topology.flow.vlm.preprocessing dict."
                )
            out = ImageInputProcessor.DICT_DSP[preprocessing_type](str(image_path), preprocessor_config)
            return {k: np.ascontiguousarray(v) for k, v in out.items()}

        if preprocessing_type in ("native_patch_grid", "Qwen2VLImageProcessorFast"):
            if not isinstance(preprocessor_config, dict):
                raise RuntimeError(
                    "ZERO FALLBACK: native_patch_grid requires the model's "
                    "preprocessing config (dict) - registry/topology "
                    "preprocessing block or the embedded "
                    "preprocessor_config.json contents."
                )
            flat, grid = image_dsp.native_patch_grid_np(
                str(image_path), preprocessor_config)
            return {
                "pixel_values": np.ascontiguousarray(flat),
                "image_grid_thw": np.ascontiguousarray(grid),
            }

        if preprocessing_type == "native_patch_grid_video":
            if not isinstance(preprocessor_config, dict):
                raise RuntimeError(
                    "ZERO FALLBACK: native_patch_grid_video requires the "
                    "model's preprocessing config (dict) - registry/topology "
                    "preprocessing block."
                )
            flat, grid, second_per_grid = image_dsp.native_patch_grid_video_np(
                str(image_path), preprocessor_config, fps=fps)
            return {
                "pixel_values_videos": np.ascontiguousarray(flat),
                "video_grid_thw": np.ascontiguousarray(grid),
                "video_second_per_grid": np.asarray([second_per_grid], dtype=np.float32),
            }

        if preprocessing_type == "i2v_vae_condition":
            arr = image_dsp.i2v_vae_condition_np(
                str(image_path), height=height, width=width,
                pad_to_num_frames=pad_to_num_frames, fit=fit)
        else:
            if not isinstance(preprocessor_config, dict):
                raise RuntimeError(
                    f"ZERO FALLBACK: {preprocessing_type} requires the embedded "
                    "preprocessor_config.json or topology.flow.vlm.preprocessing dict."
                )
            arr = ImageInputProcessor.ARRAY_DSP[preprocessing_type](
                str(image_path), preprocessor_config)

        return np.ascontiguousarray(arr)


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
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    cp = Path(cache_path) / "modules" / "processor" / "preprocessor_config.json"
    where = "modules/processor/preprocessor_config.json"
    if not cp.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} is absent; an upscaler carries its "
                              f"preprocessing facts there (contract 2.5). Rebuild the container.")
    cfg = json.loads(cp.read_text(encoding="utf-8"))
    read_fact(cfg, "type", where=where, kind=str, allowed=("upscaler_image",))
    f = {"do_rescale": read_fact(cfg, "do_rescale", where=where, kind=bool),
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


def upscale_array(rgb: np.ndarray, facts: dict) -> Tuple[np.ndarray, UpscaleOrigin]:
    """An RGB uint8 image [H, W, 3] to the network's NCHW float32 input by the creator's steps: rescale, the border
    on the four sides (repeated mirror, `symmetric`), then the alignment pad at the bottom and the right."""
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    arr = rgb.astype(np.float32)
    if facts["do_rescale"]:
        arr = arr * np.float32(facts["rescale_factor"])
    b = facts["border_pad"]
    if b:
        arr = np.pad(arr, ((b, b), (b, b), (0, 0)), mode="symmetric")
    if facts["do_pad"]:
        ph = _align_pad(arr.shape[0], facts["pad_size"], facts["pad_when_aligned"])
        pw = _align_pad(arr.shape[1], facts["pad_size"], facts["pad_when_aligned"])
        if ph or pw:
            arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode=facts["pad_mode"])
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), UpscaleOrigin(h, w, b)


def load_upscale_image(image_path: str, cache_path: Path) -> Tuple[np.ndarray, UpscaleOrigin]:
    """PIL load, then `upscale_array` by the container's facts (`upscale_facts`); a creator's patches are run by the
    forward_pass flow (`upscale_patches.py`). Returns the NCHW float32 array and
    where the image sits in it; the executor puts the array in the engine's container (R33: no torch here). Shared by
    `nbx upscale`, `run` and the serving warm path: one preprocessing, every entry point."""
    from PIL import Image
    facts = upscale_facts(cache_path)
    return upscale_array(np.asarray(Image.open(image_path).convert("RGB")), facts)


def is_conditioning_image(topology: dict, cache_path: Path) -> bool:
    """Whether an image this container is handed is an I2V conditioning image (`global.image`): not an
    upscaler's input (manifest family=upscaler) and not a VLM's (topology.flow.vlm declares its own
    preprocessing) - the branch order of :func:`prepare_image_inputs`."""
    import json
    manifest_file = Path(cache_path) / "manifest.json"
    if manifest_file.exists() and (json.loads(manifest_file.read_text(encoding="utf-8")) or {}).get("family") == "upscaler":
        return False
    vlm_blk = ((topology or {}).get("flow", {}) or {}).get("vlm") or {}
    vlm_prep = vlm_blk.get("preprocessing")
    has_vlm_prep = bool(
        ((vlm_prep.get("type") or vlm_prep.get("image_processor_type")) if isinstance(vlm_prep, dict) else vlm_prep)
        or (vlm_blk.get("input") or {}).get("preprocessing")
    )
    return not has_vlm_prep


def conditioning_image_size(cache_path: Path, image_path: str, height: Optional[int],
                            width: Optional[int]) -> Tuple[int, int]:
    """The (height, width) a run with this conditioning image generates at, and the image is fitted to: the
    container's size policy (runtime/defaults.json, `core.runtime.size_policy.resolve_size`) over the request's
    size and the image's own (height, width) - the one reader every door asks (cli run, its plan, the daemon,
    the executor)."""
    import json
    from PIL import Image
    from neurobrix.core.runtime.size_policy import resolve_size
    p = Path(cache_path) / "runtime" / "defaults.json"
    defaults = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    with Image.open(image_path) as im:
        image_hw = (int(im.height), int(im.width))
    return resolve_size(defaults, image_hw, height, width, where=str(p))


def prepare_image_inputs(topology: dict, model_name: Optional[str],
                         image_path: str, cache_path: Path, *,
                         height: Optional[int] = None,
                         width: Optional[int] = None,
                         num_frames: Optional[int] = None) -> dict:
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
    2026-08-26). A ``topology.flow.vlm`` block declares its own
    preprocessing (dynamic-resolution VLM); otherwise the video
    contract applies: ``global.image`` = I2V VAE-conditioning clip
    [1,3,T,H,W] in [-1,1] (T>1 zero-padded only when the topology's
    flow declares ``pad_image_to_num_frames`` - Wan-I2V
    temporal-VAE class), and ``global.pixel_values`` = the CLIP view
    of the SAME image when the topology feeds an image encoder
    ``global.pixel_values`` (``modules/processor/preprocessor_config.json``).
    Every value is an array; the executor puts it in the engine's
    container and the runtime resolver owns placement.
    """
    import json

    manifest_file = cache_path / "manifest.json"
    if manifest_file.exists():
        family = (json.loads(manifest_file.read_text(encoding="utf-8")) or {}).get("family")
        if family == "upscaler":
            tensor, orig_hw = load_upscale_image(image_path, cache_path)
            # The private key travels WITH the inputs so the warm path
            # can crop the output to exactly orig x scale; callers pop
            # it before the runtime sees the dict.
            return {find_upscale_input_variable(topology): tensor,
                    "_upscale_orig_hw": orig_hw}

    inputs: dict = {}
    vlm_blk = (topology.get("flow", {}) or {}).get("vlm") or {}
    vlm_input, vlm_prep = vlm_blk.get("input", {}), vlm_blk.get("preprocessing") or {}
    prep_type = (
        (vlm_prep.get("type") or vlm_prep.get("image_processor_type"))
        if isinstance(vlm_prep, dict) else None
    ) or vlm_input.get("preprocessing")
    if prep_type:
        prep_cfg = {}
        proc_json = Path(cache_path) / "modules" / "processor" / "processor_config.json"
        if proc_json.exists():
            _pdoc = json.loads(proc_json.read_text(encoding="utf-8")) or {}
            if isinstance(_pdoc.get("image_processor"), dict):
                prep_cfg.update(_pdoc["image_processor"])
        if isinstance(vlm_prep, dict):
            prep_cfg.update(vlm_prep)
        if prep_type == "longest_edge_patch_grid" and "merge_size" not in prep_cfg and vlm_blk.get("spatial_merge_size"):
            prep_cfg["merge_size"] = vlm_blk["spatial_merge_size"]
        vis = ImageInputProcessor.process(prep_type, image_path, preprocessor_config=prep_cfg)
        if isinstance(vis, dict):
            for k, v in vis.items():
                inputs[f"global.{k}"] = v
        else:
            inputs[vlm_input.get("image_variable",
                                 "global.pixel_values")] = vis
    else:
        # A clip zero-padded to the run's frames when the creator pads it (contract 2.6 flow.pad_image_to_num_frames,
        # the I2V video models); a run without frames has no temporal axis to pad.
        pad_nf = 0
        if num_frames is not None:
            from neurobrix.core.config.container_contract import read_fact
            if read_fact(topology.get("flow") or {}, "pad_image_to_num_frames",
                         where=f"{model_name or cache_path} topology.json flow", kind=bool):
                pad_nf = int(num_frames)
        # The vendor's own fit of the conditioning image, the container's (crop none|center, resample
        # lanczos|bicubic|linear, in the vendor's order), refused by name when undeclared (`size_policy`).
        from neurobrix.core.runtime.size_policy import condition_image_fit_of
        fit = condition_image_fit_of(topology, model_name or str(cache_path))
        # The size the run generates at, from the container's size policy (`size_policy.resolve_size`), never the
        # image's own: handed only the request's, a 512 image met 480x720 noise (CogVideoX-5b-I2V 'Expected size
        # 60 but got size 64', Wan2.1-VACE 'cannot broadcast 21504 against 32760', Allegro-TI2V). The resolved
        # size rides with the inputs, so the executor generates at the size the image was fitted to.
        height, width = conditioning_image_size(cache_path, image_path, height, width)
        inputs["global.height"], inputs["global.width"] = height, width
        inputs["global.image"] = ImageInputProcessor.process(
            "i2v_vae_condition", image_path,
            height=height, width=width, pad_to_num_frames=pad_nf, fit=fit)
        # The image view of an image encoder the topology feeds (`global.pixel_values`), through the container's
        # one preprocessor (contract 2.5, amendment 17); fed by the wiring, never by which files are present.
        if any(c.get("from") == "global.pixel_values" for c in topology.get("connections") or []):
            from neurobrix.core.config.container_contract import read_member
            inputs["global.pixel_values"] = ImageInputProcessor.process(
                "clip_centercrop", image_path,
                preprocessor_config=read_member(cache_path / "modules" / "processor" / "preprocessor_config.json"))
    return inputs
