"""The PyTorch branch's noise pin: `NBX_FORCE_RAND_SEED` (red line R34: this branch reaches no nbxtensor).

Under the pin every `rand` / `randn` / `*_like` op of the compiled and sequential engines and the Euler ancestral
noise draw from ONE sequential `numpy.RandomState`, the same stream the Triton branch draws from through its library
(`nbxtensor.random.rng_pin`): both run the same graph, same draw order and shapes, so `--compiled` and `--triton` add
the same noise and a cross-engine comparison past the first stochastic op compares kernels, not two noise streams. Two
uses: a diagnostic (an op-by-op drift that stays meaningful past the first random op), and a seeded determinism equal
across the four execution modes (a stochastic vocoder's source noise).

Numpy only: the functions return float32 arrays, which the callers wrap with `torch.from_numpy(...).to(device, dtype)`.
A torch generator would not give the Triton branch's values. The rules are the library's;
`tests/unit/runtime/test_the_pytorch_noise_pin_draws_the_librarys_stream.py` imports both and holds every draw equal.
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
