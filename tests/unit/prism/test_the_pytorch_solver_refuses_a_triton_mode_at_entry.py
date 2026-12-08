"""The PyTorch Prism refuses a Triton mode at the entry of `PrismSolver.solve`, before any plan is built.

The Triton refusals sat deeper (`_attention_scratch`, `_prefill_chunk`, `runtime_widths`), reached only by a component
that prices attention or a session: a graphless component without a session reach could pass and come back with a plan
priced without the Triton rules. `triton.prism.solver` plans the Triton modes.

What it would do if the claim were wrong: a Triton mode reaches the PyTorch planner's work (red: anything but the
named refusal is raised, here the missing container's AttributeError), or an ATen mode is refused by the door (red)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism.solver import PrismSolver


@pytest.mark.parametrize("mode", ["triton", "triton_sequential"])
def test_a_triton_mode_is_refused_before_any_plan(mode):
    with pytest.raises(ValueError, match=r"does not plan Triton engine .*use neurobrix\.triton\.prism\.solver"):
        PrismSolver().solve(None, SimpleNamespace(devices=[]), None, mode=mode)


def test_an_aten_mode_passes_the_door():
    # past the door the planner's own work starts: with no container it fails on the container, not on the mode
    with pytest.raises(Exception) as e:
        PrismSolver().solve(None, SimpleNamespace(devices=[]), None, mode="compiled")
    assert "does not plan Triton engine" not in str(e.value)
