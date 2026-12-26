"""An image or a video as a model that answers about it reads it, for both branches: the arrays its vision component is
handed, and the places its vectors take in the prompt. Every setting is the container's (`visual_facts`); numpy, with the
tools the creators themselves resize with: PIL, OpenCV, and torchvision's bicubic by the function each branch has of it."""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision.heard_video import BY_SECOND, facts_of_container, frames_between, on_one_sheet
from neurobrix.core.module.vision.video_frames import group_seconds, grouped, quarter_turns, read_frames, sampled_frames, video_facts_of
from neurobrix.core.module.vision.photo import read_photo
from neurobrix.core.module.vision.visual_detail import with_detail
from neurobrix.core.module.vision.visual_facts import (
    OPENCV_CUBIC, TORCHVISION_V1, TORCHVISION_V2, clip_view_facts, visual_facts,
)


class VisualPass(NamedTuple):
    """What the vision component is handed in one run: `pixels` (float32), `places` (the grid, the positions or the
    sizes the pixels stand at; None when the graph asks for none) and `mask` (the patches that are real; None when every
    creator of the kind sends none)."""
    pixels: np.ndarray
    places: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None


class VisualGroup(NamedTuple):
    """The places one image, or one group of frames, takes in the prompt: the length of each unbroken `run` of them; the
    (time, height, width) cells of a run for positions on three planes, None when the model counts one position a
    place; the instant of a group of frames; the (columns, rows) of slices that follow a whole image; whether it is the
    sheet of the frames `between` the one before it and the next."""
    runs: Tuple[int, ...]
    cells: Optional[Tuple[int, int, int]] = None
    seconds: Optional[float] = None
    slices: Optional[Tuple[int, int]] = None
    between: bool = False


class Visual(NamedTuple):
    """One image or one video of a request: `sense` ("image", "video"), the runs of the vision component whose vectors,
    laid end to end, fill the places of `groups` in order, and the facts it was prepared by."""
    sense: str
    passes: Tuple[VisualPass, ...]
    groups: Tuple[VisualGroup, ...]
    facts: Dict[str, Any]

    @property
    def count(self) -> int:
        """The places it takes in the prompt."""
        return sum(sum(group.runs) for group in self.groups)


def read_visuals(cache_path, shown: Sequence[Tuple[str, str]], detail: Optional[Mapping[str, Any]] = None) -> Tuple[Visual, ...]:
    """The images and videos a conversation shows, each (its sense, its path), in order; `detail`: how finely the
    request asks them (`visual_detail.asked_detail`)."""
    beside = any(sense == "video" for sense, _ in shown)
    return tuple(read_visual(cache_path, sense, path, detail, beside) for sense, path in shown)


def read_visual(cache_path, sense: str, path: str, detail: Optional[Mapping[str, Any]] = None,
                beside_a_video: bool = False) -> Visual:
    """The image or the video at `path`, prepared as this container's creator prepares it. `detail`: what the
    request asks in place of the creator's settings (None: nothing)."""
    facts = visual_facts(cache_path, sense, beside_a_video)
    if sense == "video" and detail and {"video_sound", "stack_frames"} & set(detail):
        facts = _as_heard(facts, facts_of_container(cache_path), "video_sound" in detail)
    facts = with_detail(facts, sense, detail)
    if sense == "image" and detail and "_image_gen_input_pixels" in detail:
        if "image_min_pixels" not in detail and "min_pixels" in facts:
            facts = {**facts, "min_pixels": int(detail["_image_gen_input_pixels"])}
        if "image_max_pixels" not in detail and "max_pixels" in facts:
            facts = {**facts, "max_pixels": int(detail["_image_gen_input_pixels"])}
    if sense == "image":
        frames, seconds = [read_photo(path, facts["exif_transpose"], facts.get("background_color"))], [None]
    else:
        from PIL import Image
        video = video_facts_of(path)
        taken = sampled_frames(video, facts)
        turns = quarter_turns(path) if facts["exif_transpose"] else 0
        read = lambda which: [Image.fromarray(np.ascontiguousarray(np.rot90(frame, turns)))            # noqa: E731
                              for frame in read_frames(path, which, turned=False)]
        seconds = group_seconds(taken, video, facts)
        if facts.get("stack_frames", 1) > 1:
            return _with_the_frames_between(sense, read, taken, seconds, video, facts)
        frames = read(taken)
    return _PREPARED[facts["type"]](sense, frames, seconds, facts)


def _as_heard(facts: Dict[str, Any], heard: Optional[Mapping[str, Any]], with_its_sound: bool) -> Dict[str, Any]:
    """The facts of a video whose creator reads it a second at a time (`heard`), beside its sound or not."""
    if heard is None or heard["method"] != BY_SECOND:
        return facts
    own = ("max_frames", "max_slice_nums", "use_image_id") if with_its_sound else ()
    return {**facts, **{key: heard[key] for key in (*own, "stack_frames", "mosaic")}}


def _with_the_frames_between(sense: str, read, taken: Sequence[int], seconds: list, video, facts: Dict[str, Any]) -> Visual:
    """The video, the sheet of the frames in between behind each frame that has some."""
    between = frames_between(video, facts["stack_frames"], facts["max_frames"])[:len(taken)]
    held = iter(read([*taken, *(i for some in between for i in some)]))
    frames, shown = [next(held) for _ in taken], []
    for frame, at, some in zip(frames, seconds, between):
        shown.append((frame, at, False))
        if some:
            shown.append((on_one_sheet([next(held) for _ in some], facts["mosaic"]), at, True))
    made = _PREPARED[facts["type"]](sense, [one[0] for one in shown], [one[1] for one in shown], facts)
    return Visual(sense, made.passes, tuple(VisualGroup(*group[:4], one[2]) for group, one in zip(made.groups, shown)), made.facts)


def _resized(img, height: int, width: int, resample):
    """`img` at `height` x `width` by the creator's function `resample` (`visual_facts.RESIZE_TOOLS`): 8-bit pixels in, an
    image out; float32 pixels where the function gives those."""
    if resample == OPENCV_CUBIC:
        import cv2
        return cv2.resize(np.asarray(img, dtype=np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    if resample in (TORCHVISION_V1, TORCHVISION_V2):
        from PIL import Image
        pixels = np.asarray(img)
        if pixels.shape[:2] == (height, width):
            return img
        bicubic, = branch_door.names("vision_resize", "", "bicubic")
        pixels = bicubic(pixels.transpose(2, 0, 1), height, width, in_float32=resample == TORCHVISION_V1).transpose(1, 2, 0)
        return Image.fromarray(np.ascontiguousarray(pixels)) if pixels.dtype == np.uint8 else pixels
    return img if img.size == (width, height) else img.resize((width, height), resample)


def _values(img, facts: Mapping[str, Any]) -> np.ndarray:
    """The pixels [3, H, W] in float32: multiplied by the factor in float64, then normalised in float32."""
    a = np.asarray(img)
    a = (a.astype(np.float64) * facts["rescale_factor"]).astype(np.float32) if facts["do_rescale"] else a.astype(np.float32)
    if facts["do_normalize"]:
        a = (a - np.asarray(facts["image_mean"], np.float32)) / np.asarray(facts["image_std"], np.float32)
    return a.transpose(2, 0, 1)


def clip_view_np(cache_path, path: str) -> np.ndarray:
    """The view [1, 3, height, width] of the image at `path` a CLIP image encoder reads."""
    facts = clip_view_facts(cache_path)
    img, height, width = read_photo(path, facts["exif_transpose"]), facts["height"], facts["width"]
    if facts["do_resize"]:
        img = _resized(img, height, width, facts["resample"])
    elif img.size != (width, height):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the model's creator does not resize the image its encoder "
                              f"reads (do_resize false); it is {width}x{height}, the request's is {img.width}x{img.height}.")
    return np.ascontiguousarray(_values(img, facts))[np.newaxis]


def _refuse_a_size(why: str, height: int, width: int) -> None:
    raise RuntimeError(f"ZERO FALLBACK: an image of {height} x {width} pixels {why}; its creator refuses it too.")


def _whole(height: int, width: int, unit: int) -> None:
    """An image its creator does not resize must hold whole units."""
    if height % unit or width % unit:
        _refuse_a_size(f"is not made of whole squares of {unit}, and this model does not resize", height, width)


# -- patches on a grid, frames in groups (native_patch_grid, native_patch_grid_video) -------------------------------

def fitted_size(height: int, width: int, factor: int, least: float, most: float, frames: int = 1,
                whole_frames: int = 1, smallest: int = 0) -> Tuple[int, int]:
    """The size nearest to `height` x `width` made of whole `factor`s whose pixels stay within `least` and `most`:
    rounded, then shrunk (floor) or enlarged (ceiling) in the square root of the excess. A budget that counts frames is
    met by `whole_frames` frames at the rounded size, and its excess is measured over the `frames` taken. `smallest`:
    the side a rounded one is raised to before the budget is looked at."""
    if max(height, width) / min(height, width) > 200:
        _refuse_a_size("is over 200 times longer than wide", height, width)
    if whole_frames > 1 and min(height, width) < factor:
        # one creator who counts frames enlarges such an image, the other refuses it: not this engine's to settle
        _refuse_a_size(f"has a side under {factor}", height, width)
    high, wide = (max(smallest, round(side / factor) * factor) for side in (height, width))
    if whole_frames * high * wide > most:
        beta = math.sqrt(frames * height * width / most)
        high = max(factor, math.floor(height / beta / factor) * factor)
        wide = max(factor, math.floor(width / beta / factor) * factor)
    elif whole_frames * high * wide < least:
        beta = math.sqrt(least / (frames * height * width))
        high = math.ceil(height * beta / factor) * factor
        wide = math.ceil(width * beta / factor) * factor
    return high, wide


def pre_resized_image(cache_path, path: str):
    """The image at `path` opened as RGB (`exif_transpose`) and brought through `preprocessor_config.json :: pre_resize`
    when declared (contract 2.6 `flow.image_gen.reference`, Amendment 62): PIL Image."""
    facts = visual_facts(cache_path, "image")
    img = read_photo(path, facts["exif_transpose"], facts.get("background_color"))
    if first := facts.get("pre_resize"):
        size = _pre_resized_size(img.height, img.width, first, "image", 1)
        img = _resized(img, *size, first["resample"])
    return img


def _pre_resized_size(height: int, width: int, first: Mapping[str, int], sense: str, frames: int) -> Tuple[int, int]:
    """The size of the first of two resizes; a video's budget is shared between its frames."""
    least, most = first["min_pixels"], first["max_pixels"]
    if sense == "video":
        most = max(min(most, first["total_pixels"] / frames * 2), int(least * 1.05))      # the creator's 2 and 1.05
        most = min(first.get("asked_max_pixels", most), most)
    return fitted_size(height, width, first["factor"], least, most, smallest=first["factor"])


def _native_patch_grid(sense: str, frames: list, seconds: list, facts: Dict[str, Any]) -> Visual:
    patch, merge, group = facts["patch_size"], facts["merge_size"], facts["temporal_patch_size"]
    if first := facts["pre_resize"]:
        size = _pre_resized_size(frames[0].height, frames[0].width, first, sense, len(frames))
        frames = [_resized(frame, *size, first["resample"]) for frame in frames]
        # after that function torchvision goes on in float32; a creator whose second resize is PIL's goes back to 8 bits
        if first["resample"] == TORCHVISION_V1 and facts["resample"] in (TORCHVISION_V1, TORCHVISION_V2):
            frames = [np.asarray(frame, dtype=np.float32) for frame in frames]
    height, width = np.asarray(frames[0]).shape[:2]
    if facts["do_resize"]:
        counted = ()                                                   # an image alone counts for a whole group
        if facts["pixel_budget_counts_frames"]:
            counted = (group if sense == "image" else len(frames), -(-len(frames) // group) * group)
        height, width = fitted_size(height, width, patch * merge, facts["min_pixels"], facts["max_pixels"], *counted)
        frames = [_resized(frame, height, width, facts["resample"]) for frame in frames]
    _whole(height, width, patch * merge)
    held = np.stack([np.stack(g) for g in grouped([_values(frame, facts) for frame in frames], group)])   # [T, group, 3, H, W]
    t, h, w = held.shape[0], height // patch, width // patch
    cells = held.reshape(t, group, 3, h // merge, merge, patch, w // merge, merge, patch)
    rows = cells.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(t * h * w, 3 * group * patch * patch)
    one = VisualPass(np.ascontiguousarray(rows), np.array([[t, h, w]], dtype=np.int64))
    tall, wide = h // merge, w // merge
    if facts.get("frame_layout") is None:                              # an image, or a video written as one run
        groups = (VisualGroup((t * tall * wide,), (t, tall, wide)),)
    else:
        groups = tuple(VisualGroup((tall * wide,), (1, tall, wide), at) for at in seconds)
    return Visual(sense, (one,), groups, facts)


# -- patches at stated positions (patch_pos_grid) -------------------------------------------------------------------

def _pooled_size(height: int, width: int, facts: Mapping[str, Any]) -> Tuple[int, int]:
    """The largest size of the image's shape made of whole tokens, at most `max_soft_tokens` of them."""
    unit, most = facts["pooling_kernel_size"] * facts["patch_size"], facts["max_soft_tokens"]
    scale = math.sqrt(most * unit ** 2 / (height * width))
    high, wide = math.floor(scale * height / unit), math.floor(scale * width / unit)
    if not high and not wide:
        _refuse_a_size("has no size of whole tokens", height, width)
    if not high:
        high, wide = 1, min(math.floor(width / height), most)
    elif not wide:
        high, wide = min(math.floor(height / width), most), 1
    return high * unit, wide * unit


def _patch_pos_grid(sense: str, frames: list, seconds: list, facts: Dict[str, Any]) -> Visual:
    pool = facts["pooling_kernel_size"]
    patch = facts["patch_size"] * (pool if facts["merge_pooled_patches"] else 1)
    per_token = 1 if facts["merge_pooled_patches"] else pool * pool
    passes, groups = [], []
    for frame, at in zip(frames, seconds):
        if facts["do_resize"]:
            frame = _resized(frame, *_pooled_size(frame.height, frame.width, facts), facts["resample"])
        _whole(frame.height, frame.width, pool * facts["patch_size"])
        h, w = frame.height // patch, frame.width // patch
        rows = _values(frame, facts).reshape(3, h, patch, w, patch).transpose(1, 3, 2, 4, 0).reshape(1, h * w, -1)
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        passes.append(VisualPass(np.ascontiguousarray(rows), np.stack([x, y], -1).reshape(1, h * w, 2).astype(np.int64)))
        groups.append(VisualGroup((h * w // per_token,), None, at))
    return Visual(sense, tuple(passes), tuple(groups), facts)


# -- one picture, a run of places a row (longest_edge_patch_grid) ---------------------------------------------------

def _longest_edge(sense: str, frames: list, seconds: list, facts: Dict[str, Any]) -> Visual:
    img, unit = frames[0], facts["patch_size"] * facts["merge_size"]
    high, wide = img.height, img.width
    if facts["do_resize"]:
        over = max(high, wide) / facts["longest_edge"]
        if over > 1:
            whole = round if facts["longest_edge_rounding"] == "nearest_even" else math.floor
            high, wide = max(1, whole(high / over)), max(1, whole(wide / over))
        high, wide = ((side - 1) // unit * unit + unit for side in (high, wide))
        img = _resized(img, high, wide, facts["resample"])
    _whole(high, wide, unit)
    one = VisualPass(np.ascontiguousarray(_values(img, facts)[None]), np.array([[high, wide]], dtype=np.int64))
    return Visual(sense, (one,), (VisualGroup((wide // unit,) * (high // unit)),), facts)


# -- one picture padded to a square (fixed_square_vlm) --------------------------------------------------------------

def _fixed_square(sense: str, frames: list, seconds: list, facts: Dict[str, Any]) -> Visual:
    from PIL import Image
    img, side = frames[0], facts["image_size"]
    if facts["do_resize"]:
        longest = max(img.size)
        high, wide = (max(int(n / longest * side), facts["min_size"]) for n in (img.height, img.width))
        img = _resized(img, high, wide, facts["resample"])
    if max(img.size) != side:
        _refuse_a_size(f"is no picture of {side}, and this model does not resize", img.height, img.width)
    sheet = Image.new("RGB", (side, side), tuple(facts["background_color"]))
    sheet.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return Visual(sense, (VisualPass(np.ascontiguousarray(_values(sheet, facts)[None])),),
                  (VisualGroup((facts["image_seq_length"],)),), facts)


# -- a whole picture, then its slices (minicpm_adaptive_slice) ------------------------------------------------------

def _divided(length: float, unit: int) -> int:
    return max(round(length / unit) * unit, unit)


def _slice_size(width: float, height: float, facts: Mapping[str, Any], enlarge: bool) -> Tuple[int, int]:
    """(width, height) in whole patches; brought to the area of `scale_resolution` squared when it is over it, or when
    `enlarge`."""
    side = facts["scale_resolution"]
    if width * height > side * side or enlarge:
        ratio = width / height
        height = int(side / math.sqrt(ratio))
        width = int(height * ratio)
    return _divided(width, facts["patch_size"]), _divided(height, facts["patch_size"])


def slice_grid(width: int, height: int, facts: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    """The (columns, rows) the picture is also read in, None when it is read whole only: the grid whose shape is
    nearest to the picture's, over the number of slices its area asks for, one fewer and one more."""
    most = facts["max_slice_nums"]
    asked = min(math.ceil(width * height / facts["scale_resolution"] ** 2), most)
    if asked <= 1:
        return None
    grids = [(m, n // m) for n in (asked - 1, asked, asked + 1) if n != 1 and n <= most
             for m in range(1, n + 1) if n % m == 0]
    shape = math.log(width / height)
    return min(grids, key=lambda grid: abs(shape - math.log(grid[0] / grid[1])))


def _adaptive_slices(sense: str, frames: list, seconds: list, facts: Dict[str, Any]) -> Visual:
    passes, groups = [], []
    for frame, at in zip(frames, seconds):
        grid = slice_grid(frame.width, frame.height, facts)
        wide, high = _slice_size(frame.width, frame.height, facts, enlarge=grid is None)
        parts = [_resized(frame, high, wide, facts["resample"])]
        if grid is not None:
            columns, rows = grid
            wide, high = _slice_size(_divided(frame.width, columns) / columns, _divided(frame.height, rows) / rows,
                                     facts, enlarge=True)
            whole = _resized(frame, high * rows, wide * columns, facts["resample"])
            parts += [whole.crop((c * wide, r * high, (c + 1) * wide, (r + 1) * high))
                      for r in range(rows) for c in range(columns)]
        passes += [_slice_pass(part, facts) for part in parts]
        groups.append(VisualGroup((facts["image_seq_length"],) * len(parts), None, at, grid))
    return Visual(sense, tuple(passes), tuple(groups), facts)


def _slice_pass(img, facts: Mapping[str, Any]) -> VisualPass:
    patch = facts["patch_size"]
    h, w = img.height // patch, img.width // patch
    rows = _values(img, facts).reshape(3, h, patch, w, patch).transpose(1, 3, 0, 2, 4).reshape(1, h * w, -1)
    return VisualPass(np.ascontiguousarray(rows), np.array([[h, w]], dtype=np.int64), np.ones((1, 1, h * w), dtype=bool))


_PREPARED = {"native_patch_grid": _native_patch_grid, "native_patch_grid_video": _native_patch_grid,
             "patch_pos_grid": _patch_pos_grid, "longest_edge_patch_grid": _longest_edge,
             "fixed_square_vlm": _fixed_square, "minicpm_adaptive_slice": _adaptive_slices}


# -- the arrays under the names a graph gives its inputs ------------------------------------------------------------

def graph_inputs(graph: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{input name: its declaration} of a component's graph."""
    return {spec["input_name"]: spec for spec in (graph.get("tensors") or {}).values() if spec.get("is_input")}


def _kind(dtype: Any) -> str:
    word = str(dtype).rpartition(".")[2]
    return "mask" if word == "bool" else "places" if word.startswith(("int", "uint")) else "vectors"


def input_kinds(graph: Mapping[str, Any], component: str) -> Dict[str, str]:
    """{"vectors" | "places" | "mask": input name} of a component that reads an image, told by the types its graph
    declares: floating, integer, boolean. Two inputs of a kind, or no floating one, is refused by name."""
    where, names = f"components/{component}/graph.json", {}
    for name, spec in graph_inputs(graph).items():
        kind = _kind(spec.get("dtype"))
        if kind in names:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} takes two inputs of {kind}, '{names[kind]}' and "
                                  f"'{name}': which one reads the image is not said.")
        names[kind] = name
    if "vectors" not in names:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} has no floating input: it reads no image.")
    return names


def named_inputs(graph: Mapping[str, Any], component: str, vectors: Any, places: Optional[np.ndarray] = None,
                 mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """{input name: what it is handed} of a component that reads an image (`input_kinds`): `vectors` (pixels, or the
    vectors of the component before it), `mask`, and `places` at the integer type the graph declares. An input nothing
    is there for is refused by name."""
    given, out, declared = {"vectors": vectors, "places": places, "mask": mask}, {}, graph_inputs(graph)
    for kind, name in input_kinds(graph, component).items():
        value, dtype = given[kind], declared[name].get("dtype")
        if value is None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): components/{component}/graph.json asks for '{name}' "
                                  f"({dtype}), which this container's image preparation does not make.")
        out[name] = value.astype(str(dtype).rpartition(".")[2]) if kind == "places" else value
    return out
