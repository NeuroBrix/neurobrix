"""The connections of a component's inputs are the ones `topology.json` states, in both branches; a container that
states none is refused. The order of the components used to stand in for them: the first output of one was handed to
an input called `input` of the next, whatever the two graphs declare."""
import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.connections import index_connections


def _topology(*edges, loop=None):
    return {"components": {"model": {}, "model.encoder": {}, "vae": {}}, "flow": {"loop": loop, "order": ["model", "vae"]},
            "connections": [{"from": a, "to": b} for a, b in edges]}


def test_each_input_lists_its_ports_the_longest_component_name_first():
    assert index_connections(_topology(("global.x", "model.encoder.pixels"), ("global.x", "model.cond.size"),
                                       ("model.output_0", "vae.z"))) == {
        "model.encoder": {"pixels": ["global.x"]}, "model": {"cond.size": ["global.x"]}, "vae": {"z": ["model.output_0"]}}


def test_a_component_s_output_comes_before_a_value_of_the_run_except_the_loop_s_state():
    edges = [("global.latents", "vae.z"), ("model.output_0", "vae.z")]
    assert index_connections(_topology(*edges))["vae"]["z"] == ["model.output_0", "global.latents"]
    loop = {"state_variable": "global.latents", "state_input": "z"}
    assert index_connections(_topology(*edges, loop=loop))["vae"]["z"] == ["global.latents", "model.output_0"]


@pytest.mark.parametrize("missing", ["connections", "components"])
def test_a_topology_without_its_connections_is_refused(missing):
    topology = _topology(("model.output_0", "vae.z"))
    del topology[missing]
    with pytest.raises(ContractRefusal, match=f"'{missing}'"):
        index_connections(topology)


@pytest.mark.parametrize("port", ["decoder.z", "vae", "vae."])
def test_a_port_of_no_declared_component_is_refused(port):
    with pytest.raises(ContractRefusal, match=repr(port)):
        index_connections(_topology(("model.output_0", port)))


@pytest.mark.parametrize("branch, mode", [("pytorch", "compiled"), ("triton", "triton")])
def test_both_executors_read_that_index(branch, mode, monkeypatch):
    if branch == "pytorch":
        pytest.importorskip("torch")
    module = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor")
    monkeypatch.setattr("neurobrix.core.workspace.adopt_load_ceiling", lambda plan: None)
    monkeypatch.setattr(module._branch_door, "choose", lambda mode: None)       # the process's branch stays as it is
    with pytest.raises(ContractRefusal, match="'connections'"):
        module.RuntimeExecutor(SimpleNamespace(topology={"components": {}}, root_path="."), SimpleNamespace(), mode=mode)
