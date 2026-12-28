"""The solver reads a component's output where the loop's state is: the strategy brings it back
(`transfer_model_output`), at every step and at the step played again after a non-finite one."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.flow.denoising_loop import BRANCHES, PLAIN, Loop, numbers, put_under_the_triton_flows, tensor

PROFILE = {**PLAIN, "guidance_mode": "cfg", "out_channels": 4, "latent_packing": None}


def _loop(branch, root, factor, brought=None):
    loop = Loop(branch, root, lambda name, x, t: {"output_0": x * factor}, profile=PROFILE, steps=3,
                start=tensor(branch, np.full((1, 4, 2, 2), 0.5, dtype=np.float32)))
    if brought is not None:
        loop.handler.ctx.strategy = SimpleNamespace(
            transfer_model_output=lambda out, state: brought.append((out, state)) or out * 2.0)
    return loop


@pytest.mark.parametrize("branch", BRANCHES)
def test_every_step_reads_the_output_brought_to_the_state(monkeypatch, tmp_path, branch):
    put_under_the_triton_flows(monkeypatch)
    brought = []
    stepped = numbers(_loop(branch, tmp_path / "a", 0.25, brought).run())
    np.testing.assert_allclose(stepped, numbers(_loop(branch, tmp_path / "b", 0.5).run()), rtol=1e-6)
    assert len(brought) == 3
    for out, state in brought:
        np.testing.assert_allclose(numbers(out), 0.25 * numbers(state), rtol=1e-6)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_step_played_again_reads_it_too(monkeypatch, tmp_path, branch):
    put_under_the_triton_flows(monkeypatch)
    brought, stepped = [], []
    handler = _loop(branch, tmp_path, 1.0, brought).handler
    state, output = (tensor(branch, np.full((1, 4, 2, 2), v, dtype=np.float32)) for v in (1.0, 3.0))
    same = {"_run_one_loop_component": lambda *_a: (output, None, None), "_extract_primary_output": lambda _c, out: out,
            "_signed_prediction": lambda out, _facts: out, "_kept_prediction": lambda _c, out, _state: out,
            "_step_with_masked_keep": lambda _driver, out, at, *_a: stepped.append((out, at)) or at,
            "_retry_non_finite_short_step": lambda *a: a[-2](state)}
    for name, does in same.items():
        monkeypatch.setattr(handler, name, does)
    advance = getattr(handler, {"pytorch": "_advance_loop_state_pt", "triton": "_advance_loop_state_tr"}[branch])
    unread = tensor(branch, np.full((1, 4, 2, 2), np.nan, dtype=np.float32))
    played, _ = advance("transformer", "global.x", state, unread, None, None, False, 1.0, 0, 1.0, 3, (state, {}, {}))
    assert [(o is output, s is state) for o, s in brought] == [(True, True)]
    np.testing.assert_allclose(numbers(played), 6.0)
    assert stepped[-1][0] is played and stepped[-1][1] is state
