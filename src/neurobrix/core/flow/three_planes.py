"""The positions, on three planes (time, height, width), of a prompt that holds images, videos and sounds, for both branches:
those its language model reads, and those of a talker that reads what is said of it again. Host values: numpy, no tensor of
a branch."""
from __future__ import annotations

from typing import Any, List, NamedTuple, Sequence, Tuple

import numpy as np


class Positions(NamedTuple):
    """The positions `held` [3, 1, S] of a prompt, and the `following` one, where what comes after it goes on."""
    held: np.ndarray
    following: int

    def over(self, length: int) -> np.ndarray:
        """The positions of the prompt and of what was added behind it, `length` in all."""
        added = np.arange(self.following, self.following + length - self.held.shape[2], dtype=np.int64)
        return np.concatenate([self.held, np.broadcast_to(added, (3, 1, len(added)))], axis=2)


def on_three_planes(segments: Sequence[Tuple[str, int, Any]]) -> Positions:
    """The positions of the `segments` of a prompt (`PlacedPrompt.segments`), each starting one past the largest of the one
    before it. A text counts one a token on the three planes; a grid (time, height, width, positions between two of its
    steps in time) its cells; a run of a video and its sound (`Laid`) what they share."""
    planes: List[np.ndarray] = []
    start = furthest = 0
    for kind, length, held in segments:
        if kind == "laid":
            planes.append(held.planes + start)
            furthest = max(furthest, int(planes[-1].max()) + 1)
            start += held.after
            continue
        if kind == "text":
            planes.append(np.broadcast_to(np.arange(length, dtype=np.int64), (3, length)) + start)
        else:
            time, height, width, step = held
            cells = np.indices((time, height, width), dtype=np.int64).reshape(3, -1)
            cells[0] = (cells[0].astype(np.float32) * np.float32(step)).astype(np.int64)
            planes.append(cells + start)
        start = int(planes[-1].max()) + 1
    return Positions(np.concatenate(planes, axis=1)[:, None], max(start, furthest))


def of_a_talker(prompt, kept: Sequence[Tuple[int, int]], rows: int) -> Positions:
    """The positions of the `rows` a talker reads: the parts `kept` [start, end) of the `prompt`, then what is said. Its creator
    does not tell it that a video is heard: it lays one with its sound only while an image is still to come, and counts it
    as a text after the last."""
    last_image = max((run.start for run in prompt.runs if run.sense == "image"), default=-1)
    segments: List[Tuple[str, int, Any]] = []
    for start, end in kept:
        at = start
        for kind, length, held in prompt.segments(start, end):
            segments.append(("text", length, None) if kind == "laid" and at > last_image else (kind, length, held))
            at += length
    return on_three_planes([*segments, ("text", rows - sum(end - start for start, end in kept), None)])
