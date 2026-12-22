"""The seed of a run is the request's, else the container's, else one drawn for the request when the container declares
null as its creator does; the executor of each branch arms its stream with it and records it (contract 2.7.4).

What this file does if the code is wrong: a request that names no seed (the CLI writes `global.seed: None`) no longer
runs under the declared one; a null seed becomes a constant, or is drawn and not recorded, so the run cannot be asked
for again; a container with no seed key gets one from the engine; a flow that draws runs without any."""
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime import run_seed as RS
from tests.unit.run_draws import BRANCHES, armed_executor


@pytest.mark.parametrize("asked", [{}, {"global.seed": None}])
def test_a_request_that_names_no_seed_runs_under_the_container_s(asked):
    assert RS.run_seed(asked, {"seed": 42}) == 42


@pytest.mark.parametrize("asked", [7, 0])
def test_the_request_s_seed_wins(asked):
    assert RS.run_seed({"global.seed": asked}, {"seed": 42}) == asked


def test_a_null_seed_is_drawn_for_each_request():
    drawn = {RS.run_seed({}, {"seed": None}) for _ in range(8)}
    assert len(drawn) > 1 and all(0 <= seed < 2 ** 32 for seed in drawn)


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
