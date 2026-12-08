"""The PyTorch branch's executor and its plan's graph normalizer run the PyTorch modes only; a Triton mode is refused
by name at their entry, never run on the PyTorch branch's code (red line R34: a PyTorch process never reaches the
Triton branch, and the Triton modes are the Triton branch's own executor and normalizer).

A process runs one branch (`branch_door.choose`): the commands read the executor and the planner after the engine
choice, from the chosen branch. These entries are the PyTorch branch's own: asked for a Triton mode (a caller that
read them before any choice, from the branch of the default mode), they refuse it, and the executor chooses nothing.

What this test does if the code is wrong: the PyTorch executor built for `triton` / `triton_sequential` does not raise
the ZERO FALLBACK refusal naming the mode, or it records a branch choice first (red); the PyTorch normalizer asked for
`triton` returns a graph instead of refusing (red); the PyTorch modes stop being accepted (red)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix import branch_door


@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
def test_the_pytorch_executor_refuses_a_triton_mode_before_any_choice(monkeypatch, mode):
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor
    monkeypatch.setattr(branch_door, "_CHOSEN", [None])
    chosen = []
    monkeypatch.setattr(branch_door, "choose", lambda m: chosen.append(m) or branch_door.side_of(m))
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{mode}"):
        RuntimeExecutor(SimpleNamespace(root_path="unused.nbx"), SimpleNamespace(), mode=mode)
    assert chosen == [] and branch_door.chosen() is None


@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
def test_the_pytorch_normalizer_refuses_a_triton_mode(mode):
    from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_branch
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{mode}"):
        normalize_for_branch({"tensors": {}, "ops": {}, "execution_order": []}, mode)


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_the_pytorch_normalizer_takes_the_pytorch_modes(mode):
    from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_branch
    graph = {"tensors": {}, "ops": {}, "execution_order": []}
    out = normalize_for_branch(graph, mode)
    assert out == graph and out is not graph
