"""The PyTorch branch's run stream: one seeded CPU `torch.Generator` that every draw of a seeded run takes, in order.

A diffusers pipeline threads ONE generator through every draw of a run: an image encoder's posterior sample, the
initial noise, each ancestral or eta > 0 scheduler step. The PyTorch branch does the same with torch's own CPU
generator, seeded with the request's seed (`executor.run_seed`): the initial noise is the vendor's CPU draw for that
seed, byte for byte, and every further draw continues the same stream. A draw is made on the CPU, in the dtype the
creator draws it in (torch's generator advances differently for float16 and bfloat16 than for float32), and the caller
moves it to its device.

The executor arms the stream once per request (`set_run_seed`) before any variable resolves, with the seed of the run
(`core.runtime.run_seed`); a text model that declares none leaves it unarmed.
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
        raise RuntimeError("ZERO FALLBACK (red line 23): a draw from the run stream while no seed armed it: neither the "
                           "request (--seed) nor the container (runtime/defaults.json 'seed') declares a seed.")
    return _GENERATOR


def next_normal(shape: Sequence[int], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The stream's next standard normals: a CPU tensor of `shape`, drawn in `dtype`."""
    return torch.randn(tuple(int(s) for s in shape), generator=_generator(), dtype=dtype)


def next_uniform(shape: Sequence[int]) -> torch.Tensor:
    """The stream's next [0, 1) uniforms: a float32 CPU tensor of `shape`."""
    return torch.rand(tuple(int(s) for s in shape), generator=_generator(), dtype=torch.float32)
