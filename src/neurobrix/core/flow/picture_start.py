"""An image model that starts from the picture of a request (contract 2.2 `config.picture_start`, amendment 53): the
picture's latents take the place of the noise at a step of the schedule the request's strength chooses.

`{condition_component, first_step, mix, size_without_request: {multiple, cut}}`, every key declared by the denoiser. Without
a size asked, the picture keeps its own, cut at its top left to a whole number of `multiple`; with one, it is fitted as
its encoder's `condition_image_fit` says. No tensor here."""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Optional, Tuple

FIRST_STEPS = ("floor_of_steps_left",)
MIXES = ("flow_interpolation",)
CUTS = ("top_left",)


class PictureStart(NamedTuple):
    component: str
    multiple: int

    def first_step(self, steps: int, strength: float) -> int:
        """The step a run of `steps` starts at: `int((1 - strength) * steps)` in double precision. At strength 0 it is
        `steps`: none runs, and the picture comes back as its autoencoder gives it."""
        return int((1.0 - float(strength)) * int(steps))

    def size(self, picture_hw: Tuple[int, int], height: Optional[int], width: Optional[int]) -> Tuple[int, int]:
        """(height, width) of the output: a side the request names, else the picture's own, cut to the multiple."""
        cut = tuple(int(side) // self.multiple * self.multiple for side in picture_hw)
        if not all(asked or own for asked, own in zip((height, width), cut)):
            raise ValueError(f"the picture is {picture_hw[1]} x {picture_hw[0]} and the model's sides are multiples of "
                             f"{self.multiple}: give a larger picture, or ask for a size with --height and --width.")
        return int(height or cut[0]), int(width or cut[1])


def picture_start(cache_path: Any, topology: Optional[Mapping[str, Any]], model: str) -> Optional[PictureStart]:
    """What the loop's denoiser declares, None for a model that declares nothing of the kind."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    for denoiser in (((topology or {}).get("flow") or {}).get("loop") or {}).get("components") or ():
        config, where = component_config(cache_path, denoiser, model)
        if "picture_start" not in config:
            continue
        block, where = read_fact(config, "picture_start", where=where, kind=dict), f"{where}.picture_start"
        read_fact(block, "first_step", where=where, kind=str, allowed=FIRST_STEPS)
        read_fact(block, "mix", where=where, kind=str, allowed=MIXES)
        size, inner = read_fact(block, "size_without_request", where=where, kind=dict), f"{where}.size_without_request"
        read_fact(size, "cut", where=inner, kind=str, allowed=CUTS)
        return PictureStart(read_fact(block, "condition_component", where=where, kind=str),
                            read_fact(size, "multiple", where=inner, kind=int))
    return None


def zero_is_a_strength(cache_path: Any, topology: Optional[Mapping[str, Any]], model: str) -> bool:
    """Whether a request may ask for a strength of 0: its creator admits it where the model starts from a picture."""
    return picture_start(cache_path, topology, model) is not None
