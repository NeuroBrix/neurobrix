"""The PyTorch branch's run stream: one seeded CPU `torch.Generator` that every draw of a seeded run takes, in order.

A diffusers pipeline threads ONE generator through every draw of a run: an image encoder's posterior sample, the
initial noise, each ancestral or eta > 0 scheduler step. The PyTorch branch does the same with torch's own CPU
generator, seeded with the request's seed (`executor.run_seed`): the initial noise is the vendor's CPU draw for that
seed, byte for byte, and every further draw continues the same stream. A draw is made on the CPU in float32 and the
caller moves it to its device and dtype.

The executor arms the stream once per request (`set_run_seed`) before any variable resolves; a request with no seed
leaves it unarmed, and each caller then draws unseeded as before.
"""
from typing import Optional, Sequence

import torch

_GENERATOR: Optional[torch.Generator] = None


def set_run_seed(seed) -> None:
    """Arm the stream with `seed` (a fresh CPU generator), or disarm it with None."""
    global _GENERATOR
    _GENERATOR = None if seed is None else torch.Generator(device="cpu").manual_seed(int(seed))


def held() -> Optional[torch.Generator]:
    """The armed generator itself (None when unarmed): a request that interleaves with another holds its own."""
    return _GENERATOR


def hold(generator: Optional[torch.Generator]) -> None:
    """Install a generator `held` returned."""
    global _GENERATOR
    _GENERATOR = generator


def active() -> bool:
    """Whether a seeded run armed the stream."""
    return _GENERATOR is not None


def _generator() -> torch.Generator:
    if _GENERATOR is None:
        raise RuntimeError("ZERO FALLBACK: a draw from the run stream while no seed armed it (a seedless run draws "
                           "unseeded; its callers ask `active()` first)")
    return _GENERATOR


def next_normal(shape: Sequence[int]) -> torch.Tensor:
    """The stream's next standard normals: a float32 CPU tensor of `shape`."""
    return torch.randn(tuple(int(s) for s in shape), generator=_generator(), dtype=torch.float32)


def next_uniform(shape: Sequence[int]) -> torch.Tensor:
    """The stream's next [0, 1) uniforms: a float32 CPU tensor of `shape`."""
    return torch.rand(tuple(int(s) for s in shape), generator=_generator(), dtype=torch.float32)
