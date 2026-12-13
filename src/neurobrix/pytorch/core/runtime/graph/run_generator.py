"""The ATen branch's run-scoped generator for the graph's own random draws.

A diffusers pipeline threads ONE seeded `torch.Generator` through every draw
of a run, in consumption order: an image encoder's posterior sample
(`retrieve_latents(vae.encode(x), generator)`), then the initial noise, then
each stochastic scheduler step. The ATen branch carries that generator as
`VariableResolver.sampling_generator()` and draws the initial noise and the
scheduler noise from it - but an RNG op INSIDE a graph (`aten::randn_like`
for a built posterior sample, `aten::rand` for a vocoder phase) drew from
torch's GLOBAL generator, seeded with the SAME seed at the CLI. Two streams
from one seed re-emit one sequence: a [1, 16, 1, 60, 90] posterior draw from
the global stream equals, element for element, the first frame of the
[1, 13, 16, 60, 90] initial noise drawn from the run's generator (CPU,
2026-10-04, 86 400 of 86 400) - the correlated-injection class the
resolver's docstring records for the scheduler noise.

A seeded run's graph draws are the branch's run stream's next values
(`neurobrix.pytorch.run_stream`, the vendor's CPU generator continued); the
executor also arms this module once per request with the resolver's
generator, which a run with no stream draws from. Draws follow diffusers'
`randn_tensor` semantics: on the generator's device, then moved (a
`torch.Generator` is device-bound; a multi-device plan may run the op
elsewhere). A run with no generator (a seedless request) draws from the
global stream, as before.
"""
from typing import Any, Callable, Optional, Sequence

import torch

from neurobrix.pytorch import run_stream

_PROVIDER: Optional[Callable[[], Optional[Any]]] = None

UNIFORM_OPS = ("rand", "rand_like")
NORMAL_OPS = ("randn", "randn_like")
DRAW_OPS = UNIFORM_OPS + NORMAL_OPS


def arm(provider: Optional[Callable[[], Optional[Any]]]) -> None:
    """Arm the run's generator provider (None disarms). The provider is
    called at each draw, so a lazily created generator is created once, by
    whichever draw comes first, and shared by all."""
    global _PROVIDER
    _PROVIDER = provider


def armed() -> Optional[Callable[[], Optional[Any]]]:
    """The provider armed now (what `arm` was given): a request that interleaves with another holds its own."""
    return _PROVIDER


def generator() -> Optional[Any]:
    return _PROVIDER() if _PROVIDER is not None else None


def draw(op_name: str, shape: Sequence[int], dtype: Any,
         device: Any) -> Optional[Any]:
    """The op's draw from the run's generator, or None when the run has none.

    `op_name` is one of DRAW_OPS; anything else is refused by name."""
    if op_name not in DRAW_OPS:
        raise ValueError(f"run_generator.draw: {op_name!r} is not one of {DRAW_OPS}")
    # A seeded run: the run stream's next values (the vendor's CPU generator, continued).
    if run_stream.active():
        out = run_stream.next_uniform(shape) if op_name in UNIFORM_OPS else run_stream.next_normal(shape)
        return out.to(device=device, dtype=dtype)
    gen = generator()
    if gen is None:
        return None
    fn = torch.rand if op_name in UNIFORM_OPS else torch.randn
    out = fn(tuple(int(s) for s in shape), generator=gen, device=gen.device, dtype=dtype)
    return out.to(device)
