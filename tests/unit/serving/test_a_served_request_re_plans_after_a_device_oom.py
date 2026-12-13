"""A request served by `neurobrix serve` meets a device out-of-memory the way `run` does: re-planned once at the component
and re-entered there (core/runtime/replan.py, armed by cli/commands/run.py arm_replan); the daemon then serves under the
new plan (reste_apres_064 point 8; the owner's next useful version, 2026-11-09 18:58). Before: the daemon never armed the
recovery, so the same OOM answered a 500 where `run` recovered.

No card: the serving engine over a fake executor. What this test would do if the code were wrong: a request executed with
the recovery unarmed (red), an OOM of the engine not recognised by the armed recovery (red), a re-planned request leaving
the daemon on its old plan or its old warm/cold mode (red), an ordinary request changing the daemon's plan (red)."""
from __future__ import annotations

import types

from neurobrix.serving.engine import InferenceEngine


def _plan(strategy, loading_mode):
    # no topology, no residency tier: the plan's loading mode decides (InferenceEngine._resolve_warm_serving)
    return types.SimpleNamespace(strategy=strategy, loading_mode=loading_mode, primary_device="cuda:0", components={})


class _Executor:
    def __init__(self, plan, replans_to=None):
        self.plan, self.replan, self._persistent_mode, self._to, self.armed_at_call = plan, None, True, replans_to, None

    def execute_steps(self, inputs, **kw):          # the engine runs a request as the executor's units
        yield
        self.armed_at_call = self.replan
        if self._to is not None:              # what RuntimeExecutor._replan_after_oom leaves: its new plan, and the
            self.plan = self._to              # daemon's warm or cold decision for it, taken before it rebuilds
            self._persistent_mode = self.replan.persistent(self._to)
        return {"out": 1}


def _engine(executor, plan):
    e = object.__new__(InferenceEngine)
    e.mode, e.model_name, e._plan, e._device, e._warm_serving = "triton", "org/m", plan, "cuda:0", True
    e._executor, e._hw_profile, e._input_config, e._growth = executor, None, None, None
    e._container = types.SimpleNamespace(_cache_path="unused")
    return e


def test_a_request_runs_with_the_recovery_armed_for_its_engine():
    from nbxtensor.errors import OutOfDeviceMemory
    p = _plan("single_gpu", "eager")
    ex = _Executor(p)
    e = _engine(ex, p)
    assert e._execute({"global.prompt": "x"}) == {"out": 1}
    armed = ex.armed_at_call
    assert armed is not None, "the request ran with no recovery armed"
    assert armed.is_device_oom(RuntimeError("Failed at op 12").with_traceback(None)) is False
    try:
        try:
            raise OutOfDeviceMemory("out of memory")
        except OutOfDeviceMemory as oom:
            raise RuntimeError("Failed at op 12") from oom
    except RuntimeError as chained:
        assert armed.is_device_oom(chained)
    assert e._plan is p and e._warm_serving is True


def test_a_re_planned_request_leaves_the_daemon_on_the_new_plan():
    old, new = _plan("single_gpu", "eager"), _plan("lazy_sequential", "lazy")
    ex = _Executor(old, replans_to=new)
    e = _engine(ex, old)
    e._execute({"global.prompt": "x"})
    assert e._plan is new and e._warm_serving is False and ex._persistent_mode is False


def test_the_recovery_carries_the_daemon_s_warm_or_cold_decision_for_the_new_plan():
    """The executor applies the cold decision before it rebuilds the re-planned components (`Replan.persistent`): a
    daemon that left it to the end of the request kept the rebuilt executors warm under a plan priced phase by phase
    (red); the daemon then reads the executor's decision, never a second one of its own."""
    p = _plan("single_gpu", "eager")
    ex = _Executor(p)
    e = _engine(ex, p)
    e._execute({"global.prompt": "x"})
    decide = ex.armed_at_call.persistent
    assert decide is not None, "the daemon armed the recovery without its warm or cold decision"
    assert decide(_plan("single_gpu", "eager")) is True and decide(_plan("lazy_sequential", "lazy")) is False
