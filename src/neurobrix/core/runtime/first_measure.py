"""A size refused for want of a measurement is measured for, once, and planned again: the user prepares nothing.

On a card that computes in fp16 a component whose magnitudes were never measured is held in fp32, twice as wide
(`core/runtime/precision_contract`). At a model's large size that alone can refuse every plan, and the run that would
measure it never starts. The record holds at any size, so a smaller request of the same model measures it.

Contract. `planned(solve, measure)`: `solve()`, and where it is refused with components named unmeasured (`naming`, by
either branch's planner), `measure(names)` once then `solve()` once more; any other refusal, a measurement that gave
nothing, and the second refusal stand as they are. `smaller_request` in: the size asked, the family's configuration and
what the container states of its own requests. Out: the smallest request they name, None where none is smaller.
`measure_apart` runs it through `neurobrix calibrate`, the one command that writes these records, in a process of its
own: the card is given back whole when it ends, and nothing of this process changes, its seed and its draws included.
What it makes is erased with its folder.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from neurobrix.core.runtime.replan import first_in_chain

_log = logging.getLogger(__name__)

#: a side cut to a fraction falls on a multiple of this, one every image and video model here takes (32 or 64)
SIDE_STEP = 64
#: what a request brings beside its text, a model made to read it cannot run without: the name `run` gives it
BROUGHT = ("mode", "input_image", "last_image", "video", "video_at", "video_frames", "mask_image")


def naming(refusal: RuntimeError, unmeasured: Sequence[str]) -> RuntimeError:
    """`refusal`, carrying the components its plan held in fp32 because nothing measured them yet."""
    refusal.unmeasured = tuple(sorted(unmeasured))
    return refusal


def unmeasured_said(names) -> str:
    """What frees memory on a card that computes in fp16 when the magnitudes of the components `names` were never measured:
    their results are held in fp32, twice as wide, until one run measured them. The record holds whatever the size of
    the request, so a smaller one measures it. Nothing to say of no component."""
    if not names:
        return ""
    return (f"  0. `neurobrix calibrate` on a smaller request of this model: {', '.join(sorted(names))} held in fp32 until "
            f"their magnitudes are measured, then in fp16 at any size\n")


def planned(solve: Callable[[], Any], measure: Callable[[Tuple[str, ...]], bool]) -> Any:
    """`solve()`, its components measured first where only that is missing (module docstring)."""
    try:
        return solve()
    except RuntimeError as refusal:
        held = first_in_chain(refusal, lambda e: bool(getattr(e, "unmeasured", ())))
        if held is None or not measure(held.unmeasured):
            raise
    return solve()


def smaller_request(asked: Any, family: Mapping[str, Any], stated: Mapping[str, Any]) -> Optional[Dict[str, int]]:
    """{height, width, num_frames, steps} of the smallest request the container (`manifest.json` validation) or else the
    family names for this model, None where neither names one smaller than `asked` (its height, width, num_frames)."""
    judged = {**(family.get("confirmation") or {}), **(stated.get("confirmation") or {})}
    gate = {**(family.get("gate") or {}), **(stated.get("gate") or {})}
    if not (asked.height and asked.width):
        return None
    whole = {"height": int(asked.height), "width": int(asked.width)}
    least = (stated.get("envelope") or {}).get("min") or {k: judged[k] for k in whole if judged.get(k)}
    if not least and judged.get("size_fraction"):
        least = {k: max(SIDE_STEP, int(n * judged["size_fraction"]) // SIDE_STEP * SIDE_STEP) for k, n in whole.items()}
    size = {k: int(least[k]) for k in whole} if least else whole
    if size["height"] * size["width"] > whole["height"] * whole["width"]:
        size = whole
    frames = int(asked.num_frames or 1)
    fewer = min(frames, int(gate.get("num_frames") or judged.get("num_frames") or frames))
    if size["height"] * size["width"] * fewer >= whole["height"] * whole["width"] * frames:
        return None
    steps = gate.get("steps") or judged.get("steps")
    return {**size, **({"num_frames": fewer} if asked.num_frames else {}), **({"steps": int(steps)} if steps else {})}


def measured_for(container: Any, mode: str, names: Sequence[str], asked: Any, request: Any, **how: Any) -> bool:
    """Whether `names` were measured on a smaller request than `asked` (False: there is none, or it did not run). A shadow
    census computes nothing: it measures nothing."""
    from neurobrix.core.config import get_family_config
    from neurobrix.kernels import census
    manifest = container.get_manifest()
    small = None if census.active() else smaller_request(
        asked, get_family_config(manifest["family"]) or {}, manifest.get("validation") or {})
    from neurobrix.nbx.names import recorded_name
    entry = container.cache_path
    return small is not None and measure_apart(recorded_name(entry) or str(entry), mode, names, small, request, **how)


def measure_apart(model: str, mode: str, names: Sequence[str], small: Mapping[str, int], request: Any, *,
                  hardware: Optional[str] = None, accept_slow: bool = False, env: Optional[Mapping[str, str]] = None) -> bool:
    """`neurobrix calibrate --only-missing` of `model` at `small`, with what `request` brings; whether it ended well."""
    brought = {name: getattr(request, name, None) for name in BROUGHT}
    options = {**small, **{k: v for k, v in brought.items() if v is not None}, **({"hardware": hardware} if hardware else {})}
    _log.info(f"[NeuroBrix] first use of {model} at this size: the magnitudes of {', '.join(names)} are measured once, on a "
              f"smaller request ({', '.join(f'{k} {v}' for k, v in small.items())}), and kept for every size")
    with tempfile.TemporaryDirectory(prefix="nbx_measure_") as folder:
        command = [sys.executable, "-m", "neurobrix", "calibrate", "--only-missing", "--model", str(model),
                   "--" + mode.replace("_", "-"), "--output", str(Path(folder) / "measured"),
                   *(part for k, v in options.items() for part in ("--" + k.replace("_", "-"), str(v))),
                   *(["--accept-slow"] if accept_slow else [])]
        done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", env=None if env is None else dict(env))
    if done.returncode:
        said = [line.strip() for line in (done.stdout or "").splitlines() if line.strip()]
        _log.info(f"[NeuroBrix] the smaller request did not run ({said[-1] if said else f'exit {done.returncode}'}): "
                  f"nothing is measured")
    return done.returncode == 0
