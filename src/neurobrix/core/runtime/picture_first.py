"""The first image of a video, drawn by another model (contract 2.2 `flow.picture_first`), and the sizes its creator
gives each aspect ratio. Pure Python: which picture a request asks for, at what size, and what its model is told.

The two models never share the card: the picture's is loaded, draws, gives its memory back, and the video starts from the
picture as from any `--input-image` (`serving/first_picture.py` draws it).
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

WHERE = "topology.json flow.picture_first"
#: what the picture's model may be told as the video's is: the container's word, the option that carries it
SHARED = {"num_inference_steps": "steps", "seed": "seed"}
#: what the picture's model is told in the place of its own scheduler's values
SCHEDULE = {"time_shift_type": str, "base_shift": float, "max_shift": float}
#: the images and the video a request gives itself, which a picture drawn first leaves no place to
GIVEN = {"input_image": "--input-image", "last_image": "--last-image", "video": "--video"}

Size = Tuple[int, int]


class SizeRefused(ValueError):
    """A size, a ratio or an image that a picture drawn first cannot go with."""


class Facts(NamedTuple):
    container: str
    same_as_the_video: Tuple[str, ...]
    prompt_template: Optional[str]
    guidance_scale: float
    schedule: Dict[str, Any]
    rounding: str
    sizes: Dict[str, Tuple[Tuple[Size, ...], Size]]          # ratio: the video's sizes, the picture's


class FirstPicture(NamedTuple):
    """What a request is made at: the video's (height, width), and the picture's when one is drawn (else None)."""
    video: Size
    picture: Optional[Size]
    facts: Facts


def facts_of(topology: Mapping[str, Any]) -> Optional[Facts]:
    """The block of a container whose creator has the first image drawn by another model, None for any other."""
    from neurobrix.core.runtime.resolution.i2v_spec import PLACES
    flow = (topology or {}).get("flow") or {}
    if "picture_first" not in flow:
        return None
    block = read_fact(flow, "picture_first", where="topology.json flow", kind=dict)
    if read_fact(block, "place", where=WHERE, kind=int) != 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE} 'place' = {block['place']}; a picture drawn first is "
                              f"the image a video starts on ({PLACES[0]}), place 0.")
    shared = tuple(read_fact(block, "same_as_the_video", where=WHERE, kind=list))
    if unknown := [name for name in shared if name not in SHARED]:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE} 'same_as_the_video' names {unknown[0]!r}; the "
                              f"contract knows {', '.join(SHARED)}.")
    table = read_fact(block, "sizes", where=WHERE, kind=dict)
    sizes = {}
    for ratio in table:
        row, place = read_fact(table, ratio, where=f"{WHERE}.sizes", kind=dict), f"{WHERE}.sizes.{ratio}"
        sizes[ratio] = (tuple(_size(one, place) for one in read_fact(row, "videos", where=place, kind=list)),
                        _size(read_fact(row, "picture", where=place, kind=list), place))
    if not sizes:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE} 'sizes' is empty.")
    return Facts(read_fact(block, "container", where=WHERE, kind=str), shared,
                 read_fact(block, "prompt_template", where=WHERE, kind=str, nullable=True),
                 read_fact(block, "guidance_scale", where=WHERE, kind=float),
                 {key: read_fact(block, key, where=WHERE, kind=kind) for key, kind in SCHEDULE.items()},
                 read_fact(block, "rounding", where=WHERE, kind=str), sizes)


def _size(given: Any, where: str) -> Size:
    if not isinstance(given, list) or len(given) != 2 or not all(type(side) is int and side > 0 for side in given):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} holds {given!r}, not a [height, width].")
    return given[0], given[1]


def asked(request: Any, topology: Mapping[str, Any], defaults: Mapping[str, Any]) -> Optional[FirstPicture]:
    """What `request` (an object of the command line's names) is made at when it asks for a picture first or names an
    aspect ratio, None when it does neither. The size is the request's, a side it leaves out the container's; a ratio
    with no size takes, in its own row, the creator's size of the container's class. A size several ratios share is the
    first one's in the creator's order. Refused by name: a ratio or a size the creator does not have, and an image or
    a video given beside a picture to draw."""
    draws, ratio = bool(getattr(request, "picture_first", None)), getattr(request, "aspect_ratio", None)
    if not draws and ratio is None:
        return None
    facts = facts_of(topology)
    if facts is None:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the container has no '{WHERE}' to draw a picture by.")
    if draws:
        for name, flag in GIVEN.items():
            if getattr(request, name, None):
                raise SizeRefused(f"--picture-first draws the image the video starts on, and {flag} gives one: pass one "
                                  f"of the two.")
    if ratio is not None and ratio not in facts.sizes:
        raise SizeRefused(f"--aspect-ratio {ratio} is not one of this model's: {', '.join(facts.sizes)}.")
    height, width = getattr(request, "height", None), getattr(request, "width", None)
    own = tuple(read_fact(defaults, side, where="runtime/defaults.json", kind=int) for side in ("height", "width"))
    size = (height or own[0], width or own[1])
    if ratio is not None and height is None and width is None:
        size = facts.sizes[ratio][0][_class_of(own, facts.sizes)]
    rows = facts.sizes if ratio is None else {ratio: facts.sizes[ratio]}
    for videos, picture in rows.values():
        if size in videos:
            return FirstPicture(size, picture if draws else None, facts)
    raise SizeRefused(f"--height {size[0]} --width {size[1]} is not a size of this model"
                      + (f" at --aspect-ratio {ratio}" if ratio is not None else "") + ". Its sizes, height x width: "
                      + "; ".join(f"{name} " + ", ".join(f"{h}x{w}" for h, w in videos) for name, (videos, _) in rows.items())
                      + ".")


def _class_of(own: Size, sizes: Mapping[str, Tuple[Tuple[Size, ...], Size]]) -> int:
    """The creator's class (the column of its table) of the container's own size."""
    for videos, _ in sizes.values():
        if own in videos:
            return videos.index(own)
    raise ContractRefusal(f"ZERO FALLBACK (red line 23): the container's own size {own[0]}x{own[1]} is in no row of "
                          f"{WHERE}.sizes.")


def drawing_request(first: FirstPicture, request: Any, defaults: Mapping[str, Any], seed: Optional[int]) -> Dict[str, Any]:
    """What the picture's model is asked, under the served requests' names: the prompt as the request gives it, what the
    container says is the video's own, its guidance scale and its size."""
    video = {"num_inference_steps": getattr(request, "steps", None), "seed": seed}
    if video["num_inference_steps"] is None and "num_inference_steps" in first.facts.same_as_the_video:
        video["num_inference_steps"] = read_fact(defaults, "num_inference_steps", where="runtime/defaults.json", kind=int)
    told = {SHARED[name]: video[name] for name in first.facts.same_as_the_video if video[name] is not None}
    height, width = first.picture
    return {"prompt": getattr(request, "prompt", None), **told, "cfg": first.facts.guidance_scale, "height": height, "width": width}


def seed_for_both(request: Any, facts: Facts, defaults: Mapping[str, Any]) -> Optional[int]:
    """The one seed the picture and the video are drawn under: the request's, else the video container's rule
    (`run_seed`), drawn here so that both take the same; the request's alone where the two do not share it."""
    from neurobrix.core.runtime.run_seed import run_seed
    given = getattr(request, "seed", None)
    return run_seed({"global.seed": given}, defaults) if "seed" in facts.same_as_the_video else given


def told_for_the_video(package: Any, facts: Facts) -> Any:
    """The picture model's package with what the video's container says in the place of its own: the sentence it reads,
    its schedule's shift and how its image becomes integers. Everything else stays its own."""
    where = f"{facts.container} as {WHERE} runs it"
    scheduler = read_fact(package.modules, "scheduler", where=where, kind=dict)
    output = read_fact(package.defaults, "output_processing", where=where, kind=dict)
    config = {**read_fact(scheduler, "config", where=where, kind=dict), **facts.schedule}
    return dataclasses.replace(
        package,
        defaults={**package.defaults, "prompt_template": facts.prompt_template,
                  "output_processing": {**output, "rounding": facts.rounding}},
        modules={**package.modules, "scheduler": {**scheduler, "config": config}})


def missing(facts: Facts) -> str:
    """What to do when the model that draws the picture is not installed."""
    return (f"--picture-first has its image drawn by {facts.container}, which is not installed: run `neurobrix import "
            f"<org>/{facts.container}`, or leave --picture-first out and the video is made from the text alone.")


def served_request(params: Mapping[str, Any], prompt: Optional[str]) -> SimpleNamespace:
    """A served request (its own names) as `asked` reads one."""
    from neurobrix.core.runtime.request_options import SERVED
    named = {SERVED.get(name, name): given for name, given in params.items()}
    return SimpleNamespace(**{**named, "prompt": prompt})
