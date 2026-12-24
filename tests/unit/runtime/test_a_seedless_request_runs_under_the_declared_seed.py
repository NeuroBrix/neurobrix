"""The seed of a run is the request's, else the container's, else one drawn for the request when the container declares
null as its creator does; the executor of each branch arms its stream with it and records it (contract 2.7.4).

What this file does if the code is wrong: a request that names no seed (the CLI writes `global.seed: None`) no longer
runs under the declared one; a null seed becomes a constant, or is drawn and not recorded, so the run cannot be asked
for again; a container with no seed key gets one from the engine; a flow that draws runs without any."""
import importlib
from types import MethodType, SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime import run_seed as RS
from tests.unit.run_draws import BRANCHES, Stream, armed_executor, disarm, resolver


@pytest.mark.parametrize("asked", [{}, {"global.seed": None}])
def test_a_request_that_names_no_seed_runs_under_the_container_s(asked):
    assert RS.run_seed(asked, {"seed": 42}) == 42


@pytest.mark.parametrize("asked", [7, 0])
def test_the_request_s_seed_wins(asked):
    assert RS.run_seed({"global.seed": asked}, {"seed": 42}) == asked


def test_a_null_seed_is_drawn_for_each_request():
    drawn = {RS.run_seed({}, {"seed": None}) for _ in range(8)}
    assert len(drawn) > 1 and all(0 <= seed < 2 ** 32 for seed in drawn)


def test_a_drawn_seed_is_told_to_the_user_and_no_other_is(caplog):
    with caplog.at_level("INFO"):
        drawn = RS.run_seed({}, {"seed": None})
        assert f"seed {drawn} " in caplog.text
        caplog.clear()
        RS.run_seed({"global.seed": 7}, {"seed": None})
        RS.run_seed({}, {"seed": 42})
        assert not caplog.text


def test_a_container_that_declares_no_seed_gives_the_run_none():
    assert RS.run_seed({"global.seed": None}, {}) is None


def test_a_seed_that_is_no_integer_is_refused():
    with pytest.raises(ContractRefusal, match="seed"):
        RS.run_seed({}, {"seed": "42"})


@pytest.mark.parametrize("resolved", [{}, {"global.seed": None}])
def test_a_flow_that_draws_refuses_a_run_with_no_seed(resolved):
    with pytest.raises(ContractRefusal, match="seed"):
        RS.seed_of(resolved)
    assert RS.seed_of({"global.seed": 0}) == 0


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_executor_arms_its_stream_with_the_seed_it_records(branch):
    executor, stream = armed_executor(branch, {}, {"seed": None})
    recorded = RS.seed_of(executor.variable_resolver.resolved)
    first = stream.numbers((2, 16))
    _, again = armed_executor(branch, {"global.seed": recorded}, {"seed": None})
    assert (first == again.numbers((2, 16))).all()


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_executor_arms_nothing_and_records_nothing_without_a_seed(branch):
    executor, stream = armed_executor(branch, {}, {"seed": 3})
    assert stream.active()
    executor, stream = armed_executor(branch, {}, {})
    assert not stream.active() and "global.seed" not in executor.variable_resolver.resolved


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_request_is_armed_before_its_flow_runs(branch):
    disarm()
    executor_class = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor").RuntimeExecutor
    seen = []

    def execute():
        seen.append((Stream(branch).active(), me.variable_resolver.resolved.get("global.seed")))
        return {}
    nothing = lambda *_a, **_k: None                                                              # noqa: E731
    me = SimpleNamespace(
        mode={"pytorch": "compiled", "triton": "triton"}[branch], variable_resolver=resolver(branch, {}, {"seed": 5}),
        strategy=object(), speculative=None, _binned_request=None, _prepare_defaults=lambda _i: {"seed": 5},
        _init_variable_resolver=nothing, _set_runtime_resolution_on_executors=nothing, _init_helpers=nothing,
        _detect_flow_type=lambda: "toy", _flow_context=nothing, _end_of_request=nothing,
        _create_flow_handler=lambda *_a: SimpleNamespace(execute=execute),
        _arm_user_lora=lambda *_a: None, _disarm_user_lora=lambda: None)
    me._arm_random_stream = MethodType(executor_class._arm_random_stream, me)
    units = executor_class._request_units(me, None, {}, None, None, *([{}] if branch == "triton" else []))
    with pytest.raises(StopIteration):
        next(units)
    disarm()
    assert seen == [(True, 5)]
