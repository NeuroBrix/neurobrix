"""A component the topology connects to nothing is run by its flow: it reads what the flow bound under the names its graph
gives its inputs, its one output is read as one tensor, and a stage says how it runs. Nothing is searched for by a name
the container does not write."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.audio_utils import bind_waveform
from neurobrix.core.flow.shared_steps import sole_output, stage_execution
from neurobrix.core.runtime.resolution.input_resolver import InputResolver


def _resolver(resolved, executors, connections=None, topology=None):
    return InputResolver(SimpleNamespace(resolved=resolved), connections or {}, topology or {}, "loop", executors)


def _graph(*names):
    tensors = {f"t{i}": {"input_name": name} for i, name in enumerate(names)}
    return SimpleNamespace(_dag={"tensors": {**tensors, "w": {"shape": [1]}}})


def test_the_component_s_own_binding_goes_before_the_request_s():
    held = {"lm.ids": 1, "global.ids": 2, "global.mask": 3, "mask": 4, "extra": 5, "global.other": 6}
    assert _resolver(held, {"lm": _graph("ids", "mask", "extra")}).resolve_component_inputs("lm") == {"ids": 1, "mask": 3}


def test_a_list_of_the_topology_is_not_read_for_the_names_of_inputs():
    topology = {"components": {"lm": {"interface": {"inputs": ["ids"]}}}}
    assert _resolver({"global.ids": 1, "ids": 1}, {}, topology=topology).resolve_component_inputs("lm") == {}


@pytest.mark.parametrize("outputs", [{"anything": np.ones(2)}, np.ones(2)])
def test_the_one_output_of_a_graph_is_read_whatever_its_name(outputs):
    assert np.array_equal(sole_output(outputs, "head"), np.ones(2))


@pytest.mark.parametrize("outputs", [{}, {"a": np.ones(1), "last_hidden_state": np.ones(1)}, None, {"a": None}])
def test_no_output_or_several_are_refused(outputs):
    with pytest.raises(RuntimeError, match="'head' is read for one tensor"):
        sole_output(outputs, "head")


def test_a_stage_that_does_not_say_how_it_runs_is_refused():
    assert stage_execution({"component": "lm", "execution": "autoregressive"}) == "autoregressive"
    with pytest.raises(ContractRefusal, match=r"flow.stages\['lm'\] has no 'execution'"):
        stage_execution({"component": "lm"})


def test_the_sound_is_the_primary_output_of_the_last_component():
    held = {"codec.output_0": "sound", "lm.output_0": "codes", "codec.audio": "other"}
    bind_waveform(held, "codec")
    assert held["global.output_audio"] == "sound"
    with pytest.raises(RuntimeError, match="'vocoder' ends the flow and gave no sound"):
        bind_waveform(held, "vocoder")
