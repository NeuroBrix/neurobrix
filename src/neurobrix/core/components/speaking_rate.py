"""How fast a voice speaks, as a request asks for it (container contract `generation.speed`).

One speed for the whole text, or one per length: `0:1.0,80:1.2` speaks a segment of 80 phonemes and more at 1.2 and a
shorter one at 1.0. The length is the whole string of phonemes of a segment, the signs the model does not know
included, as a creator's own function of the length receives it. Pure Python: no tensor passes here."""
from __future__ import annotations

import math
import struct
from typing import Any, Mapping, NamedTuple, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact

WHERE = "runtime/defaults.json"


def _single(value: float) -> float:
    """`value` as a float32 holds it, the type a graph receives it in."""
    return struct.unpack("f", struct.pack("f", value))[0]


class SpeakingRate(NamedTuple):
    """`(phonemes, speed)` in growing order of phonemes, the first from 0: a segment takes the last one it reaches."""
    steps: Tuple[Tuple[int, float], ...]

    def at(self, phonemes: int) -> float:
        return next(speed for start, speed in reversed(self.steps) if phonemes >= start)

    def most_frames(self, longest: int, ends: int, per_token: int) -> int:
        """The most frames a segment lasts, over every length up to `longest` phonemes: each of its tokens, its `ends`
        marks included, lasts `per_token` frames at most at speed 1, divided by the speed, rounded, one at least."""
        bounds = []
        for (start, speed), after in zip(self.steps, (*(s for s, _ in self.steps[1:]), longest + 1)):
            if start <= longest:
                phonemes = min(after - 1, longest)
                bounds.append((phonemes + ends) * max(1, round(_single(per_token / _single(speed)))))
        return max(bounds)


def _speed(text: Any, asked: Any) -> float:
    try:
        speed = float(text)
        fits = _single(speed) > 0 and math.isfinite(speed)
    except (TypeError, ValueError, OverflowError):
        fits = False
    if not fits or isinstance(text, bool):
        raise RuntimeError(f"ZERO FALLBACK: --speed {asked!r}: a speed is a number above 0, or a table of them by length, "
                           f"as in 0:1.0,80:1.2.")
    return speed


def rate_asked(asked: Any) -> SpeakingRate:
    """The rate `--speed` asks for: a number, or its table."""
    if not isinstance(asked, str) or ":" not in asked:
        return SpeakingRate(((0, _speed(asked, asked)),))
    steps = []
    for entry in asked.split(","):
        start, _, speed = entry.partition(":")
        if not start.strip().isdecimal():
            raise RuntimeError(f"ZERO FALLBACK: --speed {asked!r}: {entry.strip()!r} is not <phonemes>:<speed>.")
        steps.append((int(start), _speed(speed.strip(), asked)))
    starts = [start for start, _ in steps]
    if starts[0] != 0 or sorted(set(starts)) != starts:
        raise RuntimeError(f"ZERO FALLBACK: --speed {asked!r}: a table of speeds starts at 0 phonemes and its lengths grow.")
    return SpeakingRate(tuple(steps))


def rate_of(asked: Any, defaults: Mapping[str, Any]) -> SpeakingRate:
    """The rate of a request: what it asks, else the container's own `speed`."""
    if asked is not None:
        return rate_asked(asked)
    speed = read_fact(defaults, "speed", where=WHERE, kind=(int, float))
    if not speed > 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE} 'speed' = {speed!r}; it is above 0.")
    return SpeakingRate(((0, float(speed)),))


def frames_per_token(defaults: Mapping[str, Any]) -> int:
    """The frames the longest token of this model lasts at speed 1 (`generation.max_frames_per_token`)."""
    return read_count(defaults, "max_frames_per_token", WHERE)
