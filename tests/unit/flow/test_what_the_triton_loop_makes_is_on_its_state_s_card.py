"""The Triton loop makes small tensors of its own (the timestep, a latent space's statistics). Made without a device they
took the current one, which a re-planned component on another card changes in the middle of a run; they take the state's."""
import types

import numpy as np
import pytest

from neurobrix.triton.flow import iterative_process as ip
from neurobrix.triton.flow import latent_conditioning as lc


class State:
    """What the loop reads of its latent before it computes on it."""
    nbx_dtype, dtype = None, "float16"

    def __init__(self, kind, index, shape=(1, 2, 3, 4, 4)):
        self.device, self.shape = types.SimpleNamespace(kind=kind, index=index), shape

    def dim(self):
        return len(self.shape)

    def _itself(self, *_a):
        return self

    float = to = __sub__ = __mul__ = _itself


CARDS = pytest.mark.parametrize("kind, index, expected", [("cuda", 1, 1), ("metal", 0, 0), ("cpu", None, "cpu")])


@pytest.fixture
def made(monkeypatch):
    seen = []

    class Library(State):
        @staticmethod
        def from_numpy(arr, device="unsaid", **_k):
            seen.append((tuple(arr.shape), device))
            return arr
    for module in (ip, lc):
        monkeypatch.setattr(module, "Tensor", Library)
    return types.SimpleNamespace(seen=seen, state=Library)


@CARDS
@pytest.mark.parametrize("axes, shape", [(("batch",), (1,)), (("batch", "time"), (1, 3))])
def test_the_timestep(made, monkeypatch, kind, index, expected, axes, shape):
    from neurobrix.core.flow import video_start
    monkeypatch.setattr(video_start, "timestep_axes_of", lambda *_a: axes)
    loop = ip.TritonIterativeProcessHandler.__new__(ip.TritonIterativeProcessHandler)
    loop.ctx = types.SimpleNamespace(pkg=types.SimpleNamespace(cache_path=None))
    loop._build_step_timestep("transformer", made.state(kind, index), "latent", None, 7.0, np.float32, 7.0)
    assert made.seen == [(shape, expected)]


@CARDS
def test_the_statistics_of_the_decoder_s_latent_space(made, monkeypatch, kind, index, expected):
    from neurobrix.core.runtime.resolution import latent_statistics
    monkeypatch.setattr(latent_statistics, "latent_affine", lambda *_a: ([1.0, 2.0], [0.0, 1.0]))
    monkeypatch.setattr(ip.nbxtensor, "mul", lambda a, _b: a)
    monkeypatch.setattr(ip.nbxtensor, "add", lambda a, _b: a)
    loop = ip.TritonIterativeProcessHandler.__new__(ip.TritonIterativeProcessHandler)
    loop.ctx = types.SimpleNamespace(pkg=types.SimpleNamespace(cache_path=None),
                                     variable_resolver=types.SimpleNamespace(set=lambda *_a: None))
    loop._resolve_as_nbx = lambda _k: made.state(kind, index)
    loop._apply_latent_affine("latent", "vae")
    assert made.seen == [((1, 2, 1, 1, 1), expected)] * 2


@CARDS
def test_the_statistics_of_the_encoder_s_latent_space(made, monkeypatch, kind, index, expected):
    monkeypatch.setattr(lc, "encoded_latents", lambda latents, _scale: latents)
    lc._apply_vae_norm(made.state(kind, index), types.SimpleNamespace(mean=[0.0, 1.0], std=[1.0, 2.0]))
    assert made.seen == [((1, 2, 1, 1, 1), expected)] * 2
