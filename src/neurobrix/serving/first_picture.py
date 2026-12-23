"""Draws the image a video starts on with the model its container names (`core/runtime/picture_first`), in this process:
loaded, one image, its memory given back. The two models are never on the card together."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Tuple

from neurobrix.core.runtime.picture_first import Facts, drawing_request, missing, seed_for_both, told_for_the_video

_log = logging.getLogger(__name__)


def find_the_model(facts: Facts) -> Path:
    """The installed container that draws, refused with the command that installs it."""
    from neurobrix.cli.utils import find_model
    try:
        return find_model(facts.container)
    except FileNotFoundError as absent:
        raise FileNotFoundError(missing(facts)) from absent


def place_for(size: Tuple[int, int]) -> tempfile.TemporaryDirectory:
    """A folder of this run's work cache for the picture, with a blank image of its size in it (`picture_in`): the video is
    planned, and refused if it must be, before anything is drawn. It leaves with the object that holds it."""
    from PIL import Image
    from neurobrix.core.paths import branch_cache
    root = branch_cache() / "first_pictures"
    root.mkdir(parents=True, exist_ok=True)
    held = tempfile.TemporaryDirectory(dir=root)
    Image.new("RGB", (size[1], size[0])).save(picture_in(held))
    return held


def picture_in(held: tempfile.TemporaryDirectory) -> str:
    return str(Path(held.name) / "picture.png")


class FirstPictureRun:
    """The picture a `run` (or a plan) draws first: what its model is asked (`request`, the command line's names), the plan it
    gets (`planned`, set by the planner), and the file (`path`) that holds a blank image until `draw`."""

    def __init__(self, first, args, defaults) -> None:
        self.facts, self.planned = first.facts, None
        self.container = find_the_model(self.facts)
        args.seed = seed_for_both(args, self.facts, defaults)
        self.told = drawing_request(first, args, defaults, args.seed)
        self._held, self._kept = place_for(first.picture), False
        self.path = picture_in(self._held)
        self.request = SimpleNamespace(model=self.facts.container, hardware=getattr(args, "hardware", None),
                                       accept_slow=bool(getattr(args, "accept_slow", False)),
                                       ssd_stream_budget_mb=getattr(args, "ssd_stream_budget_mb", 0), **self.told)

    def __enter__(self) -> "FirstPictureRun":
        return self

    def __exit__(self, *_exc) -> None:
        if not self._kept:
            self._held.cleanup()
        self._kept = False

    def keep(self) -> None:
        """The plan holds: the folder outlives the `with` it is in, for the run to draw in."""
        self._kept = True

    def said(self, video_plan) -> str:
        """The two models of the request in one line, and the memory it needs: the larger, one leaving before the other."""
        drawn = self.planned["execution_plan"].total_memory_mb
        return (f"{self.facts.container} draws the first image ({drawn:.0f} MB) and leaves the card before the video is made "
                f"({video_plan.total_memory_mb:.0f} MB): the request needs {max(drawn, video_plan.total_memory_mb):.0f} MB")

    def draw(self, hardware_id: str, mode: str) -> None:
        from neurobrix.core.runtime.steps import drain
        from neurobrix.kernels import census
        if census.active():                  # a shadow run draws nothing: the blank image has the picture's size
            return
        drain(draw_steps(self.facts, self.told, self.path, hardware_id=hardware_id, mode=mode,
                         accept_slow=self.request.accept_slow))


def draw_steps(facts: Facts, told: Mapping[str, Any], path: str, *, hardware_id: str, mode: str, accept_slow: bool):
    """The picture `told` asks for (`drawing_request`) written at `path`, as the units of its request (a generator): a
    request that is stopped while it is drawn stops there, and the memory is given back either way."""
    from neurobrix.serving.engine import InferenceEngine
    find_the_model(facts)
    _log.info(f"[picture first] {facts.container} draws the image the video starts on "
              f"({told['width']}x{told['height']})")
    engine = InferenceEngine(facts.container, hardware_id, mode=mode, accept_slow=accept_slow,
                             plan_at_the_request=True, retold=lambda package: told_for_the_video(package, facts))
    try:
        engine.load()
        drawn = yield from engine.generate_steps(**told)
        engine.save_output(drawn["outputs"], path)
    finally:
        engine.unload()
