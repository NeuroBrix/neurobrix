"""A video heard with its own sound (contract 2.6 `flow.vlm.video_with_sound`): which stretch of the sound goes with each
frame, the frames in between pasted on one sheet, and the order in which the prompt holds what is seen and what is heard.

  by_time    the whole sound beside the whole video, their vectors in the order of their instants: a group of frames stands
             at its rank times `second_per_grid` times `position_id_per_seconds`, a vector of the sound at its own rank, the
             frames first when both stand at one instant.
  by_second  a frame, the sound up to the next frame, then a sheet of the frames in between when `stack_frames` is over one.

numpy and PIL, for both branches."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact, read_member
from neurobrix.core.module.audio.sound_loading import has_a_sound
from neurobrix.core.module.vision.video_frames import VideoFacts, seconds_shown, video_facts_of

_log = logging.getLogger(__name__)

WHERE = "topology.json flow.vlm.video_with_sound"
BY_TIME, BY_SECOND = "by_time", "by_second"
#: a stretch of a sound, in seconds; None: the whole of it
Span = Optional[Tuple[float, float]]


def heard_video_facts(vlm: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """How the creator of a `flow.vlm` has a video heard, every key of its way required; None: he does not."""
    if "video_with_sound" not in vlm:
        return None
    block = read_fact(vlm, "video_with_sound", where="topology.json flow.vlm", kind=dict)
    way = read_fact(block, "method", where=WHERE, kind=str, allowed=(BY_TIME, BY_SECOND))
    if way == BY_TIME:
        return {"method": way, "position_id_per_seconds": read_count(block, "position_id_per_seconds", WHERE)}
    read_fact(block, "seconds", where=WHERE, kind=int, allowed=(1,))       # `per_second` takes a frame a second
    return {"method": way, **{key: read_count(block, key, WHERE) for key in ("max_frames", "stack_frames", "max_slice_nums")},
            "use_image_id": read_fact(block, "use_image_id", where=WHERE, kind=bool),
            "separator": read_fact(block, "separator", where=WHERE, kind=str), "mosaic": _sheet_facts(block)}


def _sheet_facts(block: Mapping[str, Any]) -> Dict[str, Any]:
    sheet, where = read_fact(block, "mosaic", where=WHERE, kind=dict), f"{WHERE}.mosaic"
    facts = {"line_width": read_count(sheet, "line_width", where)}
    read_fact(sheet, "resample", where=where, kind=str, allowed=("bicubic",))
    for key in ("line_color", "background"):
        colour = read_fact(sheet, key, where=where, kind=list)
        if len(colour) != 3 or not all(isinstance(c, int) and 0 <= c <= 255 for c in colour):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {colour}; it is a colour, red, green and blue.")
        facts[key] = tuple(colour)
    return facts


def facts_of_container(cache_path) -> Optional[Dict[str, Any]]:
    """`heard_video_facts` of an installed container."""
    topo = read_member(Path(cache_path) / "topology.json")
    flow = read_fact(topo, "flow", where="topology.json", kind=dict)
    vlm = read_fact(flow, "vlm", where="topology.json flow", kind=dict) if "vlm" in flow else {}
    return heard_video_facts(vlm)


def stretches_heard(path: str, facts: Mapping[str, Any]) -> List[Span]:
    """The stretches of the sound of the video at `path` a model hears it in. A video without one is refused where the whole
    is read by time, as its creator refuses it; read a second at a time it is shown alone, as its creator does."""
    if not has_a_sound(path):
        if facts["method"] == BY_TIME:
            from neurobrix.core.runtime.request_options import RefusedInput
            raise RefusedInput("--video-sound", f"ZERO FALLBACK: --video-sound: {path} holds no sound; its creator refuses it too.")
        _log.info(f"{path} holds no sound: it is shown alone")
        return []
    return [None] if facts["method"] == BY_TIME else spans_by_second(video_facts_of(path), facts["max_frames"])


# -- by_second --------------------------------------------------------------------------------------------------------

def spans_by_second(video: VideoFacts, most: int) -> List[Span]:
    """The stretch of the sound that goes with each frame of a video read a frame a second, `most` at most: up to the
    instant of the next frame, the last one to the end of the video."""
    instants = [*seconds_shown(video, most), video.count / video.rate]
    return list(zip(instants[:-1], instants[1:]))


def frames_between(video: VideoFacts, stack: int, most: int) -> List[List[int]]:
    """The indices of the frames in between, those of each second in a list of their own: `stack - 1` a second, thinned to
    the number `most` frames would have."""
    length = video.count / video.rate
    instants = [at for second in range(math.ceil(length)) for i in range(1, stack) if (at := second + i / stack) < length]
    if len(instants) > most * (stack - 1):
        instants = [instants[i] for i in np.linspace(0, len(instants) - 1, most * (stack - 1), dtype=int)]
    seconds: List[List[int]] = [[] for _ in range(math.ceil(length))]
    for at in instants:
        seconds[int(at)].append(min(int(at * video.rate), video.count - 1))
    return seconds


def _rows_and_columns(pictures: Sequence[Any], cell: Tuple[int, int], line: int) -> Tuple[int, int]:
    n, (wide, high) = len(pictures), cell
    if n == 4:
        return 2, 2
    if n not in (2, 3):
        return 1, n
    from_square = [abs((columns * wide + (columns - 1) * line) / (rows * high + (rows - 1) * line) - 1.0)
                   for rows, columns in ((1, n), (n, 1))]
    if n == 2 and from_square[0] == from_square[1]:
        return (1, 2) if np.mean([p.width / p.height for p in pictures]) >= 1.0 else (2, 1)
    return (1, n) if from_square[0] <= from_square[1] else (n, 1)


def on_one_sheet(pictures: Sequence[Any], facts: Mapping[str, Any]):
    """`pictures` pasted on one: cells of the largest width and height, each picture brought to its cell in its own shape
    and centred, a line between two cells and none around."""
    from PIL import Image
    line = facts["line_width"]
    wide, high = max(p.width for p in pictures), max(p.height for p in pictures)
    rows, columns = _rows_and_columns(pictures, (wide, high), line)
    sheet = Image.new("RGB", (columns * wide + (columns - 1) * line, rows * high + (rows - 1) * line), facts["line_color"])
    for i, picture in enumerate(pictures):
        row, column = divmod(i, columns)
        scale = min(wide / picture.width, high / picture.height)
        size = tuple(max(1, int(round(side * scale))) for side in picture.size)
        cell = Image.new("RGB", (wide, high), facts["background"])
        cell.paste(picture.resize(size, Image.Resampling.BICUBIC), ((wide - size[0]) // 2, (high - size[1]) // 2))
        sheet.paste(cell, (column * (wide + line), row * (high + line)))
    return sheet


# -- by_time ----------------------------------------------------------------------------------------------------------

class Stretch(NamedTuple):
    """An unbroken run of vectors: of the sound (`frame` None), or one group of frames, its rank; the `at`th of the sound's."""
    frame: Optional[int]
    at: int
    count: int


def in_order_of_time(frames: int, step: float, heard: int) -> List[Stretch]:
    """`frames` groups of frames `step` apart and `heard` vectors of a sound, in the order of their instants."""
    out, at = [], 0
    for frame in range(frames):
        before = min(heard, math.ceil(frame * step))
        if before > at:
            out.append(Stretch(None, at, before - at))
            at = before
        out.append(Stretch(frame, 0, 0))
    return out + ([Stretch(None, at, heard - at)] if heard > at else [])
