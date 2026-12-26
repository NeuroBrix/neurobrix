"""The frames a model reads of a video file: which ones (contract 2.5 `video.frame_sampling`), decoded by ffmpeg, and
the instant of each group of them. numpy, for both branches.

`N` below is the file's frame count and `r` its frames per second."""
from __future__ import annotations

import math
import random
import re
import subprocess
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.components.ffmpeg import ffmpeg_library


class VideoFacts(NamedTuple):
    """What the file says of itself: its frame count, its rate, and its length in seconds (None: it does not say)."""
    count: int
    rate: float
    duration: Optional[float]


def _asked_in_steps(f: Dict[str, Any], step: int) -> Optional[int]:
    """The number of frames the request asks, in the nearest whole steps; None when it asks none."""
    return round(f["sampled_frames"] / step) * step if "sampled_frames" in f else None


def _fps_linspace(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    n = f.get("sampled_frames") or min(max(int(video.count / video.rate * f["fps"]), f["min_frames"]), f["max_frames"], video.count)
    return np.linspace(0, video.count - 1, n).round().astype(int).tolist()


def _fps_ceil_unique(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    last, fps, longest = video.count - 1, f["fps"], f["max_duration"]
    seconds = video.duration or round(last / video.rate) + 1
    if seconds <= longest:
        taken = [math.ceil(i * video.rate / fps) for i in range(math.floor(seconds * fps))]
    elif int(longest * fps) >= video.count:
        taken = list(range(video.count))
    else:
        taken = [math.ceil(t * video.rate) for t in np.linspace(0, seconds, int(longest * fps))]
    taken = list(dict.fromkeys(min(last, i) for i in taken))
    return taken + taken[-1:] * (len(taken) % 2)           # the creator's own 2, here as for a group's instant


def _whole_steps(n: float, step: int) -> int:
    return math.floor(n / step) * step


def _steps_over(n: int, step: int) -> int:
    return -(-n // step) * step


def _by_rate(video: VideoFacts, f: Dict[str, Any], step: int, least: int) -> int:
    """The frames the request asks, or the rate gives, in whole steps: at least `least`, at most `max_frames`."""
    if (asked := _asked_in_steps(f, step)) is not None:
        return asked
    most = _whole_steps(f["max_frames"], step)
    return _whole_steps(min(max(video.count / video.rate * f["fps"], least), most, video.count), step)


def _a_step_apart(count: int, n: int) -> List[int]:
    """`count / n` frames apart from the first, cut to whole ones, as `torch.arange(0, count, count / n).int()` counts
    them: each instant is computed in float64 and rounded to float32 before it is cut."""
    step = count / n
    return (np.arange(math.ceil(count / step)) * step).astype(np.float32).astype(int).tolist()


def _fps_arange(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    n = _by_rate(video, f, step, f["min_frames"])
    _refuse_a_count(n, 1, video.count, f)
    return _a_step_apart(video.count, n)


def _fps_floor_linspace(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    n = _by_rate(video, f, step, _steps_over(f["min_frames"], step))
    _refuse_a_count(n, 2, video.count, f)
    return np.linspace(0, video.count - 1, n, dtype=np.float32).round().astype(int).tolist()


def _intervals(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    """The bounds of the equal parts of the video one frame each is taken of."""
    # 2.0 and 5 are written in this calculation of the creator's: they belong to the word, not to `fps`
    thinned = video.rate > 2.0 and video.count / video.rate > 5
    most = int(video.count / video.rate * f["fps"]) if thinned else video.count
    least, bound = _steps_over(f["min_frames"], step), _whole_steps(f["max_frames"], step)
    asked = _asked_in_steps(f, step)
    n = _whole_steps(max(min(most, bound), least), step) if asked is None else asked
    _refuse_a_count(n, 2, most, f)
    return np.linspace(0, video.count, n + 1).astype(int).tolist()


def _fps_interval_middle(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    bounds = _intervals(video, f, step)
    return [(a + b - 1) // 2 for a, b in zip(bounds[:-1], bounds[1:])]


def _fps_interval_edges(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    return np.linspace(0, video.count - 1, len(_intervals(video, f, step)) - 1).astype(int).tolist()


def _fps_interval_random(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    """One frame drawn of each part, never its last one; parts of one frame leave as many drawn of the whole video."""
    bounds, drawn = _intervals(video, f, step), random.Random(f.get("seed"))
    parts = [range(a, b - 1) for a, b in zip(bounds[:-1], bounds[1:])]
    return [drawn.choice(part) for part in parts] if all(parts) else sorted(drawn.sample(range(video.count), len(parts)))


def _uniform_count(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    n = f.get("sampled_frames") or f["num_frames"]
    _refuse_a_count(n, 1, video.count, f)
    return _a_step_apart(video.count, n)


def seconds_shown(video: VideoFacts, most: int) -> List[float]:
    """The instants a video is read at, one a second; `most` of its tenths of a second when it lasts longer."""
    seconds = video.count / video.rate
    if seconds <= most:
        return [float(i) for i in range(math.ceil(seconds))]
    tenths = [round(0.1 * i, 1) for i in range(int(seconds / 0.1))]
    return [tenths[i] for i in np.linspace(0, len(tenths) - 1, most).astype(int)]


def _per_second(video: VideoFacts, f: Dict[str, Any], step: int) -> List[int]:
    return [int(at * video.rate) for at in seconds_shown(video, f["max_frames"])]


SAMPLINGS = {"fps_linspace": _fps_linspace, "fps_ceil_unique": _fps_ceil_unique, "fps_arange": _fps_arange,
             "fps_floor_linspace": _fps_floor_linspace, "fps_interval_middle": _fps_interval_middle,
             "fps_interval_edges": _fps_interval_edges, "fps_interval_random": _fps_interval_random,
             "uniform_count": _uniform_count, "per_second": _per_second}


def _refuse_a_count(n: int, least: int, most: int, facts: Dict[str, Any]) -> None:
    if not least <= n <= most:
        from neurobrix.core.runtime.request_options import RefusedInput
        raise RefusedInput("--sampled-frames", f"ZERO FALLBACK: '{facts['frame_sampling']}' takes {n} frames of this video, "
                           f"which gives {least} to {most}; its creator refuses it too. --sampled-frames asks another number.")


def sampled_frames(video: VideoFacts, facts: Dict[str, Any]) -> List[int]:
    """The index of each frame the model reads, in order. A type that groups frames repeats the last one up to a whole
    group when it cuts them (`grouped`), not here."""
    taken = SAMPLINGS[facts["frame_sampling"]](video, facts, facts.get("temporal_patch_size", 1))
    if not taken:
        raise RuntimeError(f"ZERO FALLBACK: '{facts['frame_sampling']}' takes no frame of this video "
                           f"({video.count} frames at {video.rate} per second).")
    return taken


def grouped(items: Sequence[Any], size: int) -> List[list]:
    """`items` in groups of `size`, the last one repeated up to a whole group."""
    filled = [*items, *[items[-1]] * (-len(items) % size)]
    return [filled[i:i + size] for i in range(0, len(filled), size)]


def group_seconds(taken: Sequence[int], video: VideoFacts, facts: Dict[str, Any]) -> List[Optional[float]]:
    """The instant written with each group, None when the layout writes none."""
    groups = grouped([i / video.rate for i in taken], facts.get("temporal_patch_size", 1))
    word = facts.get("frame_time")
    if word is None:
        return [None] * len(groups)
    return [g[0] if word == "first" else (g[0] + g[-1]) / 2 for g in groups]


def frame_count(video_path: str) -> int:
    """The number of frames ffmpeg finds in the file."""
    return int(ffmpeg_library().count_frames_and_secs(str(video_path))[0])


def decode_frames(video_path: str, wanted=None, turned: bool = True):
    """(what ffmpeg says of the file, then each frame as it is decoded): `(index, [H, W, 3] uint8)` for the indices
    in `wanted`, all of them when None; `turned`: as the file asks to be shown, else as its frames are stored. A generator,
    so a long video is never held whole."""
    as_stored = {} if turned else {"input_params": ["-noautorotate"]}
    # each frame of the file once, as `frame_count` counts them and as the models' creators read them: ffmpeg repeats and
    # drops frames to give a video of variable rate a constant one, unless told to pass them through
    stream = ffmpeg_library().read_frames(str(video_path), output_params=["-fps_mode", "passthrough"], **as_stored)
    try:
        meta = next(stream)
        yield meta
        width, height = meta["size"]
        last = None if wanted is None else max(wanted)
        for index, raw in enumerate(stream):
            if wanted is None or index in wanted:
                yield index, np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            if index == last:
                return
    finally:
        stream.close()


def is_a_video(path: str) -> bool:
    """Whether the file is no picture: what a model starting from an image is then given is a frame of a video."""
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path):
            return False
    except UnidentifiedImageError:
        return True


def video_size(video_path: str, turned: bool) -> Tuple[int, int]:
    """The (height, width) of a video's frames as `decode_frames` gives them."""
    stream = decode_frames(video_path, turned=turned)
    try:
        width, height = next(stream)["size"]
    except Exception as exc:
        raise RuntimeError(f"ZERO FALLBACK: could not decode video {str(video_path)!r} ({exc})") from exc
    finally:
        stream.close()
    return int(height), int(width)


def quarter_turns(video_path: str) -> int:
    """The quarter turns, counter-clockwise, the file asks its frames to be shown with: its `rotate` label (degrees,
    clockwise), else the angle of its display matrix, whose mirror, if it holds one, is not one."""
    said = subprocess.run([ffmpeg_library().get_ffmpeg_exe(), "-hide_banner", "-i", str(video_path)], capture_output=True,
                          stdin=subprocess.DEVNULL).stderr.decode("utf-8", "replace")
    stream = re.search(r"Stream #[^\n]*: Video:.*?(?=\n  Stream #|\Z)", said, re.S)
    if stream is None:
        raise RuntimeError(f"ZERO FALLBACK: {str(video_path)!r} holds no video ffmpeg can name.")
    label = re.search(r"^\s*rotate\s*:\s*(-?\d+)\s*$", stream[0], re.M | re.I)
    matrix = re.search(r"display ?matrix: rotation of (-?[\d.]+) degrees", stream[0], re.I)
    angle = -float(label[1]) if label else float(matrix[1]) if matrix else 0.0
    return round(angle / 90) % 4


def video_facts_of(video_path: str) -> VideoFacts:
    """What the file says of itself, refused by name when it holds no frame or states no rate."""
    try:
        stream = decode_frames(video_path)
        meta = next(stream)
        stream.close()
        count = frame_count(video_path)
    except Exception as exc:
        raise RuntimeError(f"ZERO FALLBACK: could not decode video {str(video_path)!r} ({exc})") from exc
    rate = float(meta.get("fps") or 0.0)
    if count <= 0 or rate <= 0:
        raise RuntimeError(f"ZERO FALLBACK: {str(video_path)!r} holds {count} frames at {rate} per second; the frames to "
                           f"read are chosen by both.")
    return VideoFacts(count, rate, float(meta["duration"]) if meta.get("duration") else None)


def read_frames(video_path: str, taken: Sequence[int], turned: bool = True) -> List[np.ndarray]:
    """The frames at `taken` (repeats allowed), in order."""
    wanted = set(taken)
    stream = decode_frames(video_path, wanted, turned)
    next(stream)
    held = {index: frame.copy() for index, frame in stream}
    if missing := sorted(wanted - set(held)):
        raise RuntimeError(f"ZERO FALLBACK: {str(video_path)!r} ends before its frames {missing}: the file announces more "
                           f"frames than it holds.")
    return [held[i] for i in taken]
