"""The PyTorch branch's pinned noise: `NBX_FORCE_RAND_SEED=<int>` draws every random op from one numpy RandomState.

The diagnostic pin (and the shared-seed determinism of a stochastic vocoder) is a contract of both engines: the same op
order and shapes draw the same arrays in each. The Triton branch reads `nbxtensor.random.rng_pin`; the PyTorch branch
never reaches the library (red line R34) and reads this twin, held equal by
tests/unit/flow/test_the_pytorch_run_stream_is_the_librarys.py. Default off: torch's draws are unchanged.
"""
import os

import numpy as np

_STATE = None
_SEED_USED = "<unset>"



def pinned_seed():
    """Return the configured seed (int) or None when pinning is disabled."""
    v = os.environ.get("NBX_FORCE_RAND_SEED")
    if v is None or v == "":
        return None
    try:
        return int(v)
    except ValueError:
        return 1234


def _state():
    global _STATE, _SEED_USED
    s = pinned_seed()
    if _STATE is None or _SEED_USED != s:
        _STATE = np.random.RandomState(s if s is not None else 1234)
        _SEED_USED = s
    return _STATE


def _shape(shape):
    return tuple(int(d) for d in shape)


def pinned_normal(shape):
    """Standard-normal N(0,1) float32 array of the given shape."""
    return _state().standard_normal(size=_shape(shape)).astype(np.float32)


def pinned_uniform(shape):
    """Uniform [0,1) float32 array of the given shape."""
    return _state().random_sample(size=_shape(shape)).astype(np.float32)
