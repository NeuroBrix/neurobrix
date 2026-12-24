"""How finely a request asks its images and videos to be read, in place of the settings its container states: the options
themselves (`DETAIL`, the one list every door reads: the command line, the served requests, the plan), which of them a
container's creator takes, and the facts of an image or a video under those asked.

Pure Python (no tensor): both branches read the same facts."""
from __future__ import annotations

from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from neurobrix.core.module.vision.visual_facts import FRAME_SAMPLINGS

IMAGE, VIDEO = "image", "video"


class Detail(NamedTuple):
    """One option: the `senses` it is about, the `fact` it takes the place of (`visual_facts`), the `kind` of its value
    and what the command line says of it."""
    senses: Tuple[str, ...]
    fact: str
    kind: type
    help: str


DETAIL: Dict[str, Detail] = {
    "fps": Detail((VIDEO,), "fps", float, "frames read of each second of a video"),
    "image_tokens": Detail((IMAGE,), "max_soft_tokens", int, "The most tokens an image is read in, one of the budgets the model states"),
    "video_tokens": Detail((VIDEO,), "max_soft_tokens", int, "The most tokens a frame of a video is read in, one of the budgets the model states"),
    "image_min_pixels": Detail((IMAGE,), "min_pixels", int, "The pixels a smaller image is enlarged to"),
    "image_max_pixels": Detail((IMAGE,), "max_pixels", int, "The pixels a larger image is reduced to"),
    "video_min_pixels": Detail((VIDEO,), "min_pixels", int, "The pixels a smaller video is enlarged to"),
    "video_max_pixels": Detail((VIDEO,), "max_pixels", int, "The pixels a larger video is reduced to"),
    "max_slices": Detail((IMAGE, VIDEO), "max_slice_nums", int, "The most slices an image, or a frame of a video, is also read in"),
    "sampled_frames": Detail((VIDEO,), "sampled_frames", int, "How many frames of a video are read"),
    "min_sampled_frames": Detail((VIDEO,), "min_frames", int, "The fewest frames read of a video, however short"),
    "max_sampled_frames": Detail((VIDEO,), "max_frames", int, "The most frames read of a video, however long"),
    "stack_frames": Detail((VIDEO,), "stack_frames", int, "How many frames a second of a video are read, those after the first on one sheet"),
    "video_sound": Detail((VIDEO,), "video_sound", bool, "The videos are heard with their own sound"),
    "frame_sampling": Detail((VIDEO,), "frame_sampling", str, "Which frames of a video are read, by one of the names the model states; with none, the way its creator's "
                             "own examples ask for, which may differ from what the creator's function does when it is told nothing"),
}
#: the ways of taking frames whose creators also take their number; the others are bounded, or thinned by rate, alone
COUNTED = ("fps_linspace", "fps_arange", "fps_floor_linspace", "fps_interval_middle", "fps_interval_edges",
           "fps_interval_random", "uniform_count")
#: the sense and the pixels a pair of bounds is about
_BOUNDS = (("image_min_pixels", "image_max_pixels"), ("video_min_pixels", "video_max_pixels"),
           ("min_sampled_frames", "max_sampled_frames"))


def flag_of(name: str) -> str:
    """The command line's name of an option."""
    return "--" + name.replace("_", "-")


def asked_detail(request: Any) -> Dict[str, Any]:
    """{option: value} of what a request asks, its names read off a mapping or off the attributes of an object; with its
    seed when the frames it asks are drawn."""
    held = request.get if isinstance(request, Mapping) else lambda name: getattr(request, name, None)
    asked = {name: value for name in DETAIL if (value := held(name)) is not None and value is not False}
    if "frame_sampling" in asked and held("seed") is not None:
        asked["seed"] = held("seed")
    return asked


def takes(block: Mapping[str, Any], name: str, heard: Optional[Mapping[str, Any]] = None) -> bool:
    """Whether the creator of a container whose image or video is prepared by `block`, and whose videos are `heard` that way
    (contract 2.6 `video_with_sound`), takes the option."""
    if name == "video_sound":
        return heard is not None
    if name == "stack_frames":
        return "stack_frames" in (heard or block)
    kind, word, fact = block.get("type"), block.get("frame_sampling"), DETAIL[name].fact
    if fact in ("min_pixels", "max_pixels"):
        return str(kind).startswith("native_patch_grid")
    if fact == "max_soft_tokens":
        return kind == "patch_pos_grid"
    if fact == "max_slice_nums":
        return kind == "minicpm_adaptive_slice"
    if fact == "fps":
        return str(word).startswith("fps_")
    if fact == "sampled_frames":
        return word in COUNTED
    if fact == "frame_sampling":
        return "frame_sampling_choices" in block
    return fact in FRAME_SAMPLINGS.get(word, ())


def _refused(name: str, why: str) -> Exception:
    from neurobrix.core.runtime.request_options import RefusedInput
    return RefusedInput(flag_of(name), f"ZERO FALLBACK: {flag_of(name)} {why}")


def _refuse_what_contradicts(asked: Mapping[str, Any]) -> None:
    for name, value in asked.items():
        if name in DETAIL and DETAIL[name].kind in (int, float) and not value > 0:
            raise _refused(name, f"{value} reads nothing; it is more than 0.")
    if "fps" in asked and "sampled_frames" in asked:
        raise _refused("sampled_frames", f"{asked['sampled_frames']} and --fps {asked['fps']} both say how many frames are "
                                         f"read; pass one of them.")
    for least, most in _BOUNDS:
        if least in asked and most in asked and asked[least] > asked[most]:
            raise _refused(least, f"{asked[least]} is over {flag_of(most)} {asked[most]}.")


def with_detail(facts: Dict[str, Any], sense: str, asked: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The facts of an image or a video (`visual_facts`) under what the request asks of that sense; an option its creator
    does not take is refused by its name (a door drops it before, `core/runtime/request_options`)."""
    if not asked:
        return facts
    _refuse_what_contradicts(asked)
    out = dict(facts)
    for name, value in asked.items():
        if name not in DETAIL or sense not in DETAIL[name].senses or name == "video_sound":     # heard, not seen
            continue
        if not takes(facts, name):
            raise _refused(name, f"{value} has no use: this model's creator does not take it.")
        out.update(_changed(facts, out, name, value))
    first = out.get("pre_resize") or {}
    if sense == IMAGE and first and first["max_pixels"] < first["min_pixels"]:       # the creators of two resizes refuse it
        raise _refused("image_max_pixels", f"{first['max_pixels']} is under the {first['min_pixels']} pixels an image is read "
                                           f"at least at; --image-min-pixels asks for fewer.")
    if "seed" in asked and sense == VIDEO:
        out["seed"] = asked["seed"]
    return out


def _changed(facts: Mapping[str, Any], out: Mapping[str, Any], name: str, value: Any) -> Dict[str, Any]:
    fact = DETAIL[name].fact
    if fact == "max_soft_tokens" and value not in facts["max_soft_tokens_choices"]:
        raise _refused(name, f"{value} is no budget of this model; its creator takes "
                             f"{', '.join(map(str, facts['max_soft_tokens_choices']))}.")
    if fact == "frame_sampling":
        choices = facts["frame_sampling_choices"]
        if value not in choices:
            raise _refused(name, f"{value} is no way this model takes its frames; its creator takes {', '.join(choices)}.")
        return {fact: choices[value]}
    if fact in ("min_pixels", "max_pixels") and out.get("pre_resize"):
        # a creator of two resizes hands the request's bounds to the first; what is asked of a video stays under its budget
        bound = "asked_max_pixels" if fact == "max_pixels" and "total_pixels" in out["pre_resize"] else fact
        return {"pre_resize": {**out["pre_resize"], bound: value}}
    return {fact: float(value) if fact == "fps" else value}
