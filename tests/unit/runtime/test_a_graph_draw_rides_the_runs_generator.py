"""A random op inside a graph of the PyTorch branch draws from the run's one stream, as on Triton
(`nbxtensor.random` serves every draw there).

A diffusers pipeline threads ONE seeded generator through a run: an image encoder's posterior sample, then the initial
noise, then every stochastic scheduler step. A graph's own `aten::randn_like` once drew from torch's global generator
seeded alike: the two streams re-emit one sequence, so the posterior's draw equalled the first frame of the initial
noise, element for element.

What this file does if the code is wrong: the first cells fail when either dispatch site (compiled, sequential) draws
elsewhere than from the stream, or draws from a copy that leaves the stream where it was; the seedless cell fails when
a run with no seed no longer draws."""
import pytest
import torch

from neurobrix.pytorch import run_stream
from neurobrix.pytorch.core.runtime.graph import run_generator
from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher

SEED = 7
POSTERIOR = (1, 4, 1, 4, 8)            # [B, C, F=1, H, W]: an encoded first frame
INIT = (1, 3, 4, 4, 8)                 # [B, F, C, H, W]: the initial noise, frame 0 first


@pytest.fixture(autouse=True)
def _disarmed():
    run_stream.set_run_seed(None)
    yield
    run_stream.set_run_seed(None)


def _compiled(op, ref):
    return CompiledOpResolver(torch.device("cpu"), torch.float32)._make_pinned_rand(op)(ref)


def _sequential(op, ref):
    return NativeATenDispatcher(device="cpu", compute_dtype=torch.float32).dispatch(f"aten::{op}", [ref], {"kwargs": {}})


@pytest.mark.parametrize("site", [_compiled, _sequential])
@pytest.mark.parametrize("op, vendor_draw", [("randn_like", torch.randn), ("rand_like", torch.rand)])
def test_the_graph_s_draw_and_the_initial_noise_are_one_stream_in_order(site, op, vendor_draw):
    run_stream.set_run_seed(SEED)
    torch.manual_seed(SEED)                                        # the global stream seeded alike, as the CLI does
    drawn = site(op, torch.zeros(POSTERIOR))
    init = run_stream.next_normal(INIT)
    vendor = torch.Generator().manual_seed(SEED)
    assert torch.equal(drawn, vendor_draw(POSTERIOR, generator=vendor))
    assert torch.equal(init, torch.randn(INIT, generator=vendor))
    assert not torch.equal(drawn.reshape(-1), init[:, 0].reshape(-1))


@pytest.mark.parametrize("site", [_compiled, _sequential])
def test_a_run_without_a_seed_draws_from_the_global_stream(site):
    torch.manual_seed(SEED)
    drawn = site("randn_like", torch.zeros(POSTERIOR))
    torch.manual_seed(SEED)
    assert torch.equal(drawn, torch.randn(POSTERIOR))


def test_an_unknown_op_is_refused_by_name():
    with pytest.raises(ValueError, match="normal"):
        run_generator.draw("normal", [2], torch.float32, "cpu")
