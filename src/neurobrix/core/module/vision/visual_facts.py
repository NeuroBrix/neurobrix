"""How a model that answers about an image or a video prepares it: every setting of its creator, read from the
container's `modules/processor/preprocessor_config.json` (contract 2.5) - the root block for an image, its `video`
block for a video. Nothing passes from one block to the other, and a setting the block's `type` needs is refused by its
name when it is absent, mistyped or outside its closed set.

Pure Python (no tensor): both branches read the same facts."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact, read_member

MEMBER = "modules/processor/preprocessor_config.json"
PIL_FILTERS = (0, 1, 2, 3, 4, 5)
OPENCV_CUBIC = "opencv_cubic"
#: torchvision's antialiased bicubic: `transforms.v2` works on integers when it is handed 8-bit pixels, the first
#: `transforms` on float32 whatever it is handed, rounded back to 8 bits when it was handed those
TORCHVISION_V1, TORCHVISION_V2 = "torchvision_v1_bicubic", "torchvision_v2_bicubic"
#: contract 2.5 `resample`: the function the creator resizes with
RESIZE_TOOLS = (*PIL_FILTERS, OPENCV_CUBIC, TORCHVISION_V1, TORCHVISION_V2)

#: type of a visual front end -> the counts it reads, then its flags (contract 2.5)
_GRID = (("patch_size", "temporal_patch_size", "merge_size", "min_pixels", "max_pixels"),
         ("do_resize", "pixel_budget_counts_frames"))
_READS = {
    "native_patch_grid": _GRID,
    "native_patch_grid_video": _GRID,
    "patch_pos_grid": (("patch_size", "pooling_kernel_size", "max_soft_tokens"), ("do_resize", "merge_pooled_patches")),
    "longest_edge_patch_grid": (("patch_size", "merge_size"), ("do_resize",)),
    "fixed_square_vlm": (("image_size", "min_size", "image_seq_length"), ("do_resize",)),
    "minicpm_adaptive_slice": (("patch_size", "scale_resolution", "max_slice_nums", "image_seq_length"),
                               ("use_image_id",)),
}
IMAGE_TYPES = tuple(t for t in _READS if t != "native_patch_grid_video")
VIDEO_TYPES = ("native_patch_grid_video", "patch_pos_grid", "minicpm_adaptive_slice")

#: video.frame_sampling -> the counts it reads beside `fps`, which every word that starts with `fps_` reads
FRAME_SAMPLINGS = {
    "fps_linspace": ("min_frames", "max_frames"),
    "fps_arange": ("min_frames", "max_frames"),
    "fps_floor_linspace": ("min_frames", "max_frames"),
    "fps_interval_middle": ("min_frames", "max_frames"),
    "fps_interval_edges": ("min_frames", "max_frames"),
    "fps_interval_random": ("min_frames", "max_frames"),
    "fps_ceil_unique": ("max_duration",),
    "uniform_count": ("num_frames",),
    "per_second": ("max_frames",),
}
#: the ways of taking one frame of each equal part of a video, whose creator lets a request choose among them
INTERVALS = ("fps_interval_middle", "fps_interval_edges", "fps_interval_random")
#: the names `video.frame_layout` writes a group's instant with
INSTANTS = ("{seconds", "{whole_seconds", "{mm", "{ss")


def _three(block: Mapping[str, Any], key: str, where: str) -> list:
    value = read_fact(block, key, where=where, kind=list)
    if len(value) != 3 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {value}; it is one number per channel, "
                              f"red, green and blue.")
    return value


def visual_block(cache_path, sense: str) -> Optional[Dict[str, Any]]:
    """The block a visual `sense` ("image", "video") is prepared by, or None for a video its creator does not take
    (`video: null`)."""
    member = read_member(Path(cache_path) / MEMBER)
    return member if sense == "image" else read_fact(member, "video", where=MEMBER, kind=dict, nullable=True)


def front_end(cache_path) -> str:
    """The word that names how this container prepares what it reads (`type`)."""
    return read_fact(read_member(Path(cache_path) / MEMBER), "type", where=MEMBER, kind=str)


#: The settings one call of a creator's program takes for all it is shown, where a video is its frames given as images: the
#: images beside a video are cut and numbered as its frames are.
_OF_ONE_CALL = {"minicpm_adaptive_slice": ("max_slice_nums", "use_image_id")}


def visual_facts(cache_path, sense: str, beside_a_video: bool = False) -> Dict[str, Any]:
    """Every setting an image or a video of this container is prepared by; `beside_a_video`: the conversation shows one."""
    block = visual_block(cache_path, sense)
    if block is None:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {MEMBER} 'video' is null: its creator takes no video.")
    where = MEMBER if sense == "image" else f"{MEMBER} video"
    kind = read_fact(block, "type", where=where, kind=str, allowed=IMAGE_TYPES if sense == "image" else VIDEO_TYPES)
    counts, flags = _READS[kind]
    facts: Dict[str, Any] = {"type": kind, "where": where}
    facts.update({key: read_count(block, key, where) for key in counts})
    facts.update({key: read_fact(block, key, where=where, kind=bool) for key in flags})
    facts.update(_pixel_facts(block, where))
    if kind == "patch_pos_grid":
        facts["max_soft_tokens_choices"] = _budgets(block, where)
    if kind.startswith("native_patch_grid"):
        facts["pre_resize"] = _pre_resize(block, sense, where)
    if kind == "longest_edge_patch_grid":
        size = read_fact(block, "size", where=where, kind=dict)
        facts["longest_edge"] = read_count(size, "longest_edge", f"{where} size")
        facts["longest_edge_rounding"] = read_fact(block, "longest_edge_rounding", where=where, kind=str,
                                                   allowed=("nearest_even", "floor"))
    # the colour under a transparent image, or around a squared one: a creator who lays none has no such key
    if kind in ("longest_edge_patch_grid", "fixed_square_vlm") or "background_color" in block:
        facts["background_color"] = [int(v) for v in _three(block, "background_color", where)]
    # what the creator writes after the closing token: a creator whose chat template writes it has no such key
    if "text_after" in block:
        facts["text_after"] = read_fact(block, "text_after", where=where, kind=str)
    facts["exif_transpose"] = read_fact(block, "exif_transpose", where=where, kind=bool)
    if sense == "image":
        if beside_a_video and kind in _OF_ONE_CALL:
            of_the_video = visual_facts(cache_path, "video")
            facts.update({key: of_the_video[key] for key in _OF_ONE_CALL[kind]})
        return facts
    return {**facts, **_frame_facts(block, where)}


def clip_view_facts(cache_path) -> Dict[str, Any]:
    """Every setting the view a CLIP image encoder reads is prepared by (`type` "clip_centercrop"): its size is the
    container's `size` {height, width}, the image resized to it whatever its own proportions."""
    block = read_member(Path(cache_path) / MEMBER)
    read_fact(block, "type", where=MEMBER, kind=str, allowed=("clip_centercrop",))
    facts = {key: read_fact(block, key, where=MEMBER, kind=bool) for key in ("exif_transpose", "do_resize")}
    size = read_fact(block, "size", where=MEMBER, kind=dict)
    return {**facts, **{key: read_count(size, key, f"{MEMBER} size") for key in ("height", "width")},
            **_pixel_facts(block, MEMBER)}


def image_places(cache_path) -> int:
    """The places an image of this container takes in the prompt at most, where its creator states a number (per image,
    or per slice with their number); 0 where the image's own size decides."""
    kind = front_end(cache_path)
    if kind not in ("patch_pos_grid", "fixed_square_vlm", "minicpm_adaptive_slice"):
        return 0
    facts = visual_facts(cache_path, "image")
    if kind == "patch_pos_grid":
        return facts["max_soft_tokens"]
    return facts["image_seq_length"] * (1 + facts.get("max_slice_nums", 0))


def _pixel_facts(block: Mapping[str, Any], where: str) -> Dict[str, Any]:
    """The function an image is resized with, and the arithmetic of its pixels."""
    facts: Dict[str, Any] = {key: read_fact(block, key, where=where, kind=bool) for key in ("do_rescale", "do_normalize")}
    facts["resample"] = read_fact(block, "resample", where=where, kind=(int, str), allowed=RESIZE_TOOLS)
    if facts["do_rescale"]:
        facts["rescale_factor"] = float(read_fact(block, "rescale_factor", where=where, kind=float))
    if facts["do_normalize"]:
        facts.update({key: _three(block, key, where) for key in ("image_mean", "image_std")})
        if 0 in facts["image_std"]:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'image_std' = {facts['image_std']}; it divides.")
    return facts


def _budgets(block: Mapping[str, Any], where: str) -> list:
    """The budgets of tokens the creator lets a request choose among."""
    choices = read_fact(block, "max_soft_tokens_choices", where=where, kind=list)
    if not choices or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in choices):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'max_soft_tokens_choices' = {choices}; it is the list of "
                              f"the budgets a request may ask.")
    return choices


def _samplings(block: Mapping[str, Any], word: str, where: str) -> Dict[str, str]:
    """{the creator's name of a way of taking frames: its word} a request may choose among, `word` one of them."""
    choices = read_fact(block, "frame_sampling_choices", where=where, kind=dict)
    if word not in choices.values() or len(set(choices.values())) < 2 or not set(choices.values()) <= set(INTERVALS):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'frame_sampling_choices' = {choices}; it names "
                              f"'{word}' and another of {', '.join(INTERVALS)}.")
    return choices


def _pre_resize(block: Mapping[str, Any], sense: str, where: str) -> Optional[Dict[str, int]]:
    """The first of the two resizes of a creator that makes two, None for one that makes one."""
    first = read_fact(block, "pre_resize", where=where, kind=dict, nullable=True)
    if first is None:
        return None
    where = f"{where} pre_resize"
    keys = ("factor", "min_pixels", "max_pixels") + (("total_pixels",) if sense == "video" else ())
    return {**{key: read_count(first, key, where) for key in keys},
            "resample": read_fact(first, "resample", where=where, kind=(int, str), allowed=RESIZE_TOOLS)}


def _frame_facts(block: Mapping[str, Any], where: str) -> Dict[str, Any]:
    """Which frames of a video are taken, and how their places are written in the prompt."""
    word = read_fact(block, "frame_sampling", where=where, kind=str, allowed=tuple(FRAME_SAMPLINGS))
    facts: Dict[str, Any] = {"frame_sampling": word,
                             "placeholder": read_fact(block, "placeholder", where=where, kind=str,
                                                      allowed=("image", "video")),
                             "frame_layout": read_fact(block, "frame_layout", where=where, kind=str, nullable=True)}
    facts.update({key: read_count(block, key, where) for key in FRAME_SAMPLINGS[word]})
    if word.startswith("fps_"):
        facts["fps"] = float(read_fact(block, "fps", where=where, kind=float))
        if facts["fps"] <= 0:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'fps' = {facts['fps']}; it is a rate.")
    if word in INTERVALS:                      # a creator of one way of taking frames has no such key
        facts["frame_sampling_choices"] = _samplings(block, word, where)
    layout = facts["frame_layout"]
    if layout is not None:
        if layout.count("{frame}") != 1:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'frame_layout' = {layout!r} writes no frame, or "
                                  f"writes it twice.")
        facts["frame_separator"] = read_fact(block, "frame_separator", where=where, kind=str)
        if any(name in layout for name in INSTANTS):
            facts["frame_time"] = read_fact(block, "frame_time", where=where, kind=str, allowed=("first", "mean"))
    if "second_per_grid" in block:             # the step between two groups in the positions: one model counts seconds
        facts["second_per_grid"] = float(read_fact(block, "second_per_grid", where=where, kind=float))
    return facts
