"""A strategy the cascade turns down before it is weighed (`_declined_why`: it ran out of device memory in this run, or
its host side overshot the pool) is never priced (both Prism twins): the measures a candidate owes (`owed_facts.
measure_owed`, the reload probe of a streamed one) and its time are taken for the candidates still eligible only. A
declined `layer_streaming` priced first ran its reload probe on a busy card, and a probe that failed stopped the
selection before it reached the CPU plan the descent was for.

What each test would do if the code were wrong: the declined streamed candidate still owes and runs its reload probe
(red); the solver prices the whole group (red)."""
from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace as NS

import pytest

BRANCHES = ("pytorch", "triton")
CANDIDATES = [(4.0, "layer_streaming", {"lm": "cuda:0"}, None), (1.0, "cpu_execution", {"lm": "cpu"}, None)]


def _solver(branch):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = object.__new__(mod.PrismSolver)
    s._host_declined, s._oom_declined = set(), frozenset({"layer_streaming"})
    return s, mod


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_declined_candidates_are_left_out_of_the_pricing(branch):
    s, _ = _solver(branch)
    OF = importlib.import_module(f"neurobrix.{branch}.prism.owed_facts")
    assert [c[1] for c in OF.eligible(CANDIDATES, s._declined_why)] == ["cpu_execution"]
    s._oom_declined = frozenset()
    assert [c[1] for c in OF.eligible(CANDIDATES, s._declined_why)] == ["layer_streaming", "cpu_execution"]


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_declined_streamed_candidate_owes_no_reload_probe(branch, monkeypatch):
    s, _ = _solver(branch)
    OF = importlib.import_module(f"neurobrix.{branch}.prism.owed_facts")
    probes = []
    monkeypatch.setattr(importlib.import_module(f"neurobrix.{branch}.prism.autodetect"), "ACTIVE_HARDWARE_ID", "hw")
    monkeypatch.setattr(OF, "measure_reload_rates", lambda *a, **k: probes.append(a) or [])
    monkeypatch.setattr(OF, "measure_host_facts", lambda hw: [])
    profile = NS(host_measured=None, devices=[NS(measured={"memory_gbps": 900.0})])
    OF.measure_owed("compiled" if branch == "pytorch" else "triton", OF.eligible(CANDIDATES, s._declined_why),
                    NS(cache_path="/x"), profile)
    assert probes == [], "a declined layer_streaming is never probed"


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_solver_prices_the_eligible_candidates_only(branch):
    _, mod = _solver(branch)
    src = inspect.getsource(mod.PrismSolver._solve_at_rung)
    assert "group = OF.eligible(group, self._declined_why)" in src, "the pricing reads the eligible candidates"
