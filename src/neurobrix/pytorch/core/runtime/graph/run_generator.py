"""The PyTorch branch's draws for the random ops of a graph (`aten::randn_like` of a built posterior sample,
`aten::rand` of a vocoder's phase): a seeded run's are the next values of its stream (`neurobrix.pytorch.run_stream`),
the one generator the initial noise and the scheduler's noise come from. A second generator on the same seed would
re-emit the sequence the first one gave: noise correlated with the initial latents instead of independent of them. A
run with no seed (a text model's decode) has no stream, and the op draws from torch's global one."""
from typing import Any, Optional, Sequence


from neurobrix.pytorch import run_stream

UNIFORM_OPS = ("rand", "rand_like")
NORMAL_OPS = ("randn", "randn_like")
DRAW_OPS = UNIFORM_OPS + NORMAL_OPS


def draw(op_name: str, shape: Sequence[int], dtype: Any,
         device: Any) -> Optional[Any]:
    """The op's draw from the run's stream, or None for a run with no seed.

    `op_name` is one of DRAW_OPS; anything else is refused by name."""
    if op_name not in DRAW_OPS:
        raise ValueError(f"run_generator.draw: {op_name!r} is not one of {DRAW_OPS}")
    if not run_stream.active():
        return None
    out = run_stream.next_uniform(shape) if op_name in UNIFORM_OPS else run_stream.next_normal(shape)
    return out.to(device=device, dtype=dtype)
