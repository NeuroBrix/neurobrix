"""The connections of a component's inputs are the ones `topology.json` states, in both branches; a container that
states none is refused. The order of the components used to stand in for them: the first output of one was handed to
an input called `input` of the next, whatever the two graphs declare."""
import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.connections import index_connections, lengths_fed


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
    for given in (edges, edges[::-1]):
        assert index_connections(_topology(*given, loop=loop))["vae"]["z"] == ["global.latents", "model.output_0"]


@pytest.mark.parametrize("missing", ["connections", "components"])
def test_a_topology_without_its_connections_is_refused(missing):
    topology = _topology(("model.output_0", "vae.z"))
    del topology[missing]
    with pytest.raises(ContractRefusal, match=f"'{missing}'"):
        index_connections(topology)


@pytest.mark.parametrize("port", ["decoder.z", "vae", "vae.", "vae2.z"])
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


def _graph(inputs, outputs, symbols=None):
    """`inputs` {name: dims}, `outputs` [(name or None, dims)]; `symbols` {id: source}."""
    tensors = {f"input::{name}": {"input_name": name, "symbolic_shape": {"dims": dims}} for name, dims in inputs.items()}
    tensors.update({f"t{i}": {**({"output_name": name} if name else {}), "symbolic_shape": {"dims": dims}}
                    for i, (name, dims) in enumerate(outputs)})
    return {"tensors": tensors, "input_tensor_ids": [f"input::{n}" for n in inputs],
            "output_tensor_ids": [f"t{i}" for i in range(len(outputs))],
            "symbolic_context": {"symbols": {s: {"name": s, "source": source, "trace_value": 7}
                                             for s, source in (symbols or {}).items()}}}


def test_a_length_another_component_makes_is_read_where_its_graph_writes_it():
    """`model` makes a length `m` (the output of one of its ops) and hands it over twice as long in its second output,
    named `frames`; `vae` reads it on the axis 1 of `z`. Its axis 0 is the request's, and `w` comes from the run."""
    m = {"type": "symbol", "id": "m", "trace": 7}
    twice = {"type": "mul", "left": m, "right": 2, "trace": 14}
    b = {"type": "symbol", "id": "b", "trace": 7}
    graphs = {"model": _graph({"x": [b]}, [(None, [b]), ("frames", [b, twice]), ("pooled", [b, 5])],
                              {"b": "input::x::dim_0", "m": "op::9::out_0::dim_0"}),
              "model.encoder": _graph({"y": [b]}, [(None, [b, b])], {"b": "input::y::dim_0"}),
              "vae": _graph({"z": [b, m], "w": [m]}, [],
                            {"s0": "input::z::dim_0", "s1": "input::z::dim_1", "s2": "input::w::dim_0"})}
    of = graphs.__getitem__
    for port in ("model.frames", "model.output_1"):
        assert lengths_fed(_topology((port, "vae.z"), ("global.w", "vae.w")), "vae", of) == {"s1": ("model", twice)}
    # an output that names no such axis, a producer that makes no length: the request states every axis
    assert lengths_fed(_topology(("model.output_0", "vae.z")), "vae", of) == {}
    assert lengths_fed(_topology(("model.pooled", "vae.z")), "vae", of) == {}, "a fixed extent is no length it makes"
    assert lengths_fed(_topology(("model.encoder.output_0", "vae.z")), "vae", of) == {}
    assert lengths_fed(_topology(), "vae", of) == {}
    with pytest.raises(ContractRefusal, match="'model.nothing'"):
        lengths_fed(_topology(("model.nothing", "vae.z")), "vae", of)


def test_the_state_goes_first_at_its_own_input_and_nowhere_else():
    loop = {"state_variable": "global.latents", "state_input": "z"}
    index = index_connections(_topology(("global.latents", "vae.size"), ("model.output_0", "vae.size"),
                                        ("global.image", "vae.z"), ("model.output_0", "vae.z"), loop=loop))
    assert index["vae"]["size"] == ["model.output_0", "global.latents"], "another input the state feeds"
    assert index["vae"]["z"] == ["model.output_0", "global.image"], "the state's input, which something else feeds"


def test_a_length_read_from_a_value_of_an_input_is_the_request_s():
    """`grid` is made by another component whose graph makes a length: its VALUES are not that length."""
    n = {"type": "symbol", "id": "n", "trace": 7}
    made = _graph({"x": [1]}, [(None, [n])], {"n": "op::9::out_0::dim_0"})
    for source, fed in (("input::grid::dim_0", {"s": ("model", n)}), ("input::grid::val_0", {})):
        graphs = {"model": made, "vae": _graph({"grid": [n]}, [], {"s": source})}
        assert lengths_fed(_topology(("model.output_0", "vae.grid")), "vae", graphs.__getitem__) == fed
