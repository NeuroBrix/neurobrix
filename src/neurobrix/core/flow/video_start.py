"""A video model that starts from a given video (contract 2.2 `config.video_start`, Amendment 58 Part A):
all frames of the video are encoded by `condition_component`, then mixed with noise drawn AFTER the encoder on
`run_stream` via `scheduler.add_noise` at `first_step = steps - min(int(steps * strength), steps)`.

`{condition_component, first_step, mix, frames}`, every key declared by the denoiser. Pure Python, zero Torch."""
from __future__ import annotations

import math
from typing import Tuple, Any, Mapping, NamedTuple, Optional

FIRST_STEPS = ("steps_less_kept",)
MIXES = ("scheduler_add_noise",)
FRAMES = ("all_given",)


def min_valid_strength(steps: int) -> float:
    """Smallest float `s_min` in `(0, 1]` verified to satisfy `int(steps * s_min) >= 1` (e.g. `steps=49`)."""
    n = int(steps)
    if n < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")
    s = 1.0 / n
    while int(n * s) < 1:
        s = math.nextafter(s, math.inf)
    return s


class VideoStart(NamedTuple):
    component: str

    def first_step(self, steps: int, strength: float) -> int:
        """Index of the first kept step: `steps - min(int(steps * strength), steps)`.
        Refuses by name when `kept <= 0`, naming `--strength` and `min_valid_strength(steps)`."""
        n = int(steps)
        s = float(strength)
        if not (0.0 < s <= 1.0):
            s_min = min_valid_strength(n)
            raise ValueError(
                f"ZERO FALLBACK: --strength must be in (0.0, 1.0] (got {strength!r}); "
                f"for {n} steps pass at least --strength {s_min!r}."
            )
        kept = min(int(n * s), n)
        if kept <= 0:
            s_min = min_valid_strength(n)
            raise ValueError(
                f"ZERO FALLBACK: --strength {strength!r} leaves 0 steps out of {n}; "
                f"pass at least --strength {s_min!r}."
            )
        return n - kept


def video_start(cache_path: Any, topology: Optional[Mapping[str, Any]], model: str = "the container") -> Optional[VideoStart]:
    """What the loop's denoiser declares for `config.video_start`, or None when none declares it."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    loop_comps = (((topology or {}).get("flow") or {}).get("loop") or {}).get("components") or ()
    for denoiser in loop_comps:
        config, where = component_config(cache_path, denoiser, model)
        if "video_start" not in config:
            continue
        block = read_fact(config, "video_start", where=where, kind=dict)
        w = f"{where}.video_start"
        extra_vs = set(block) - {"condition_component", "first_step", "strength_rounding", "mix", "frames", "fit", "source"}
        if extra_vs:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra_vs)} in {w}.")
        read_fact(block, "first_step", where=w, kind=str, allowed=FIRST_STEPS)
        read_fact(block, "mix", where=w, kind=str, allowed=MIXES)
        read_fact(block, "frames", where=w, kind=str, allowed=FRAMES)
        return VideoStart(read_fact(block, "condition_component", where=w, kind=str))
    return None


TIMESTEP_AXES_CHOICES = (("batch",), ("batch", "time"))


class FrameStart(NamedTuple):
    condition_component: str
    latent_frames: Tuple[int, ...]
    timestep_of_given: int
    noise_scale: float
    scheduler: str


def frame_start_spec(cache_path: Any, topology: Optional[Mapping[str, Any]]) -> Optional[FrameStart]:
    """Read & validate denoiser `config.frame_start` (Amendment 58 B), or None when absent."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    loop_comps = (((topology or {}).get("flow") or {}).get("loop") or {}).get("components") or ()
    for denoiser in loop_comps:
        cfg, where = component_config(cache_path, denoiser, "the container")
        if "frame_start" not in cfg:
            continue
        blk = read_fact(cfg, "frame_start", where=where, kind=dict)
        w = f"{where}.frame_start"
        extra_fs = set(blk) - {"condition_component", "latent_frames", "timestep_of_given", "noise_scale", "scheduler", "source"}
        if extra_fs:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal(f"ZERO FALLBACK: unknown key(s) {sorted(extra_fs)} in {w}.")
        comp = read_fact(blk, "condition_component", where=w, kind=str)
        lframes = read_fact(blk, "latent_frames", where=w, kind=list)
        if not lframes or not all(isinstance(i, int) and not isinstance(i, bool) for i in lframes):
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal(f"ZERO FALLBACK: {w}.latent_frames must be a non-empty list of ints, got {lframes!r}")
        t_given = read_fact(blk, "timestep_of_given", where=w, kind=int)
        n_scale = float(read_fact(blk, "noise_scale", where=w, kind=float))
        sched = read_fact(blk, "scheduler", where=w, kind=str)
        return FrameStart(comp, tuple(int(i) for i in lframes), int(t_given), n_scale, sched)
    return None


def timestep_axes_of(cache_path: Any, component: str) -> Tuple[str, ...]:
    """Return `("batch",)` (default if absent) or `("batch", "time")` from `config.timestep_axes`."""
    from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
    cfg, where = component_config(cache_path, component, "the container")
    if "timestep_axes" not in cfg:
        return ("batch",)
    axes = tuple(str(a) for a in read_fact(cfg, "timestep_axes", where=where, kind=list))
    if axes not in TIMESTEP_AXES_CHOICES:
        raise ContractRefusal(f"ZERO FALLBACK: {where}.timestep_axes {list(axes)!r} not in {TIMESTEP_AXES_CHOICES}.")
    return axes

