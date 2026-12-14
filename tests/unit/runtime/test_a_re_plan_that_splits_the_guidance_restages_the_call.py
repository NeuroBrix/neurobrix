"""A re-plan after a device out-of-memory that changes how a component's call is staged - a guidance engine's batch of
both branches, for a component the adopted plan splits (`ExecutionPlan.cfg_split_components`) - is not retried with the
inputs staged for the previous plan: the executor's call raises `replan.Restaged` and the guidance engine (both twins)
runs the component branch by branch under the adopted plan. A caller whose staging still holds is retried as before.

What each test would do if the code were wrong: the batch of both branches runs again under a plan priced for one
branch (red); a call whose staging holds is not retried (red); a guidance engine that does not stage again (red)."""
from __future__ import annotations

import inspect
import types

import pytest

from neurobrix import branch_door as _branch_door
RuntimeExecutor = _branch_door.module("core.runtime", "executor").RuntimeExecutor
from neurobrix.core.runtime.replan import Restaged


class _OOM(RuntimeError):
    pass


def _executor(split_after_replan: set):
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    ex.replan = types.SimpleNamespace(is_device_oom=lambda e: isinstance(e, _OOM), consented=None)
    ex._completed, ex._replanned = set(), set()
    ex.plan = types.SimpleNamespace(cfg_split_components=frozenset())
    calls = []
    # the re-plan gives the plan's host-held pieces back first (`release_host_tiers`, the strategy's release)
    ex.executors = {"transformer": object()}
    ex.strategy = types.SimpleNamespace(release_host_tier=lambda name: calls.append(f"release {name}"))

    def call(comp, phase, ts):
        calls.append(phase)
        if len(calls) == 1:
            raise _OOM("out of memory")
        return f"{comp} {phase}"

    def replan(comp, failure, demand_mb=None):
        ex._replanned.add(comp)
        ex.plan = types.SimpleNamespace(cfg_split_components=frozenset(split_after_replan))
    ex._execute_component_call, ex._replan_after_oom = call, replan
    return ex, calls


def test_a_call_the_adopted_plan_stages_otherwise_is_handed_back():
    ex, calls = _executor({"transformer"})
    with pytest.raises(Restaged):
        ex._execute_component("transformer", "loop_cfg_batched",
                              still=lambda: "transformer" not in ex.plan.cfg_split_components)
    assert calls == ["loop_cfg_batched", "release transformer"], "the batch priced for the previous plan is never run again"
    assert "transformer" not in ex._completed


def test_a_call_whose_staging_holds_is_retried():
    ex, calls = _executor(set())
    out = ex._execute_component("transformer", "loop_cfg_batched",
                                still=lambda: "transformer" not in ex.plan.cfg_split_components)
    assert out == "transformer loop_cfg_batched" and calls == ["loop_cfg_batched", "release transformer", "loop_cfg_batched"]


class _Resolver:
    def __init__(self):
        self.resolved, self.loop_state = {}, {}

    def set(self, k, v):
        self.resolved[k] = v

    def get(self, k):
        return self.resolved[k]


class _Ctx:
    def __init__(self, ex):
        self._ex, self.variable_resolver, self.loop_id = ex, _Resolver(), "loop"

    @property
    def plan(self):
        return self._ex.plan


def test_the_guidance_engine_runs_the_split_branch_by_branch_after_the_re_plan():
    """The PyTorch guidance engine over the executor above: the batched call hands back after the re-plan that splits
    the transformer, and the engine runs it once per branch, under the adopted plan."""
    from neurobrix.pytorch.core.cfg import engine as cfg
    ex, calls = _executor({"transformer"})
    eng = cfg.CFGEngine.__new__(cfg.CFGEngine)
    torch = pytest.importorskip("torch")
    eng._ctx = _Ctx(ex)
    eng._execute_component = ex._execute_component
    eng._extract_primary_output = lambda comp, out: torch.full((1, 2), float(out.endswith("cfg_cond")))
    out = eng._guidance_pass("transformer", {"global.h": torch.tensor([[0.0], [1.0]])}, torch.tensor([5.0, 5.0]), [], [])
    assert calls == ["loop_cfg_batched", "release transformer", "cfg_uncond", "cfg_cond"], calls
    assert out.tolist() == [[0.0, 0.0], [1.0, 1.0]], "the halves joined where the single pass puts them"


@pytest.mark.parametrize("module", ["neurobrix.pytorch.core.cfg.engine", "neurobrix.triton.cfg.engine"])
def test_both_guidance_engines_stage_the_split_again(module):
    import importlib
    mod = importlib.import_module(module)
    cls = next(c for _, c in inspect.getmembers(mod, inspect.isclass) if hasattr(c, "_execute_batched_cfg")
               and c.__module__ == module)
    src = inspect.getsource(cls._guidance_pass)
    assert "still=lambda: comp_name not in self._split_components()" in src
    assert "except Restaged:\n            return by_branch()" in src
    assert "self._guidance_pass(" in inspect.getsource(cls._execute_batched_cfg)
