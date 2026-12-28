"""A component's graph constants reach the card with its weights and leave with them: opening the graph places none.

Ming-Lite-Omni-1.5 on a 32 GB card (2026-12-28): the constants of every component were placed as its graph was opened,
984 MB held through the whole request, 864 MB of them those of two image denoisers that describing an image never runs;
the language model ran out of device memory by a few tens of MB. Both engines' loaders, no card.

What each test would do if the code were wrong: a constant placed at the opening, missing after the load, alive after
the unload, or missing after the graph is replaced under loaded weights (red); a constant with no data accepted at the
opening, or a computable buffer refused for the data it does not need, its spec lost (red); a graph run without a load
that finds no constant, those of the graph before it, or decodes them again at each run (red); a streamed base that
places its graph's constants, or gives up the flow's table, when its contract is reloaded (red); a component whose
graph is only opened taken for a loaded one, and never loaded (red)."""
from __future__ import annotations

import base64
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from neurobrix.core.runtime import graph_executor
from neurobrix.core.runtime.graph_executor import GraphExecutor

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

MODES = pytest.mark.parametrize("mode", ["compiled", "triton"])
SCALE = np.array([0.5, 2.0], dtype=np.float32)


def _dag(**constant) -> dict:
    record = {"constant": True, "weight_name": "scale", "shape": [2], "dtype": "float32", **constant}
    return {"format": "tensor_dag", "version": "0.1", "component_name": "lm", "dtype": "float32",
            "tensors": {"in": {"shape": [2], "dtype": "float32", "is_input": True, "input_name": "x"},
                        "const::scale": record, "out": {"shape": [2], "dtype": "float32"}},
            "ops": {"aten.mul::0": {"op_uid": "aten.mul::0", "op_type": "aten::mul",
                                    "input_tensor_ids": ["in", "const::scale"], "output_tensor_ids": ["out"],
                                    "attributes": {"args": [{"type": "tensor", "tensor_id": "in"},
                                                            {"type": "tensor", "tensor_id": "const::scale"}],
                                                   "kwargs": {}}}},
            "execution_order": ["aten.mul::0"], "input_tensor_ids": ["in"], "output_tensor_ids": ["out"]}


INLINE = {"constant_inline": base64.b64encode(SCALE.tobytes()).decode()}


@pytest.fixture
def opened(monkeypatch):
    """An executor whose weights file is empty: what its load places is its graph's constants. The Triton placement
    (`Tensor.from_numpy`) is a stand-in that keeps the array; the figure the release logs is read on a card, so it is
    left out."""
    from nbxtensor import Tensor
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(lambda arr, dtype=None, device=None: np.array(arr)))
    monkeypatch.setattr(graph_executor, "_left_after_release", lambda device, mode: "")
    monkeypatch.setattr(GraphExecutor, "_load_weights_triton", lambda self, *a, **k: None)
    monkeypatch.setattr(GraphExecutor, "_load_weights_native", lambda self, *a, **k: None)

    def build(mode, **constant):
        ex = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu" if mode == "compiled" else "cuda:0",
                           dtype="float32", mode=mode)
        ex.load_graph_from_dict(_dag(**(constant or INLINE)))
        return ex
    return build


@MODES
def test_opening_a_graph_places_no_constant(mode, opened):
    assert opened(mode)._weights == {}


@MODES
def test_the_load_places_them_and_the_unload_gives_them_back(mode, opened):
    ex = opened(mode)
    for _ in range(2):                                    # a component is loaded again after an unload
        ex.load_weights("container", "lm")
        assert np.asarray(ex._weights["scale"]).tolist() == SCALE.tolist()
        ex.unload_weights()
        assert ex._weights == {}


@MODES
def test_a_graph_replaced_under_loaded_weights_takes_its_constants_at_once(mode, opened):
    ex = opened(mode)
    ex.load_weights("container", "lm")
    del ex._weights["scale"]
    ex.load_graph_from_dict(_dag(**INLINE))
    assert "scale" in ex._weights


@MODES
def test_a_computable_buffer_needs_no_data_and_keeps_its_spec(mode, opened):
    spec = {"kind": "sincos_2d_pos_embed"}
    ex = opened(mode, is_computable=True, computation_spec=spec)
    assert ex._computable_specs == {"scale": spec} and ex._weights == {}


@MODES
def test_a_constant_without_data_is_refused_at_the_opening(mode, opened):
    with pytest.raises(RuntimeError, match="scale"):
        opened(mode, constant_inline=None)


@MODES
@pytest.mark.parametrize("release", ["unload_weights", "cleanup"])
def test_a_graph_replaced_after_the_weights_left_places_none(mode, release, opened):
    """The strategy may take the component over after a whole load was given back: the flag alone says nothing."""
    ex = opened(mode)
    ex.load_weights("container", "lm")
    getattr(ex, release)()
    ex._weights_loaded = True                             # what the runtime writes on a base its strategy took over
    ex.load_graph_from_dict(_dag(**INLINE))
    assert ex._weights == {}


@MODES
def test_a_streamed_base_holds_only_what_the_flow_reads(mode, opened, monkeypatch):
    branch = "triton" if mode == "triton" else "pytorch"
    streaming = importlib.import_module(f"neurobrix.{branch}.strategies.layer_streaming").LayerStreamingStrategy
    base, table, computed = opened(mode), object(), []
    context = SimpleNamespace(component_executors={"lm": base}, layer_segments={"lm": [("aten.mul::0", "aten.mul::0")]})
    strategy = streaming(context, "layer_streaming")
    piece = SimpleNamespace(_weights={"token_embed.weight": table}, reload_from_source_graph=lambda: None)
    monkeypatch.setattr(strategy, "_build_segment_executors", lambda name: [piece])
    monkeypatch.setattr(strategy, "_ensure_flow_reads",
                        lambda name, ex: ex._weights.setdefault("token_embed.weight", object()))
    base._weights["token_embed.weight"] = table
    assert strategy.install_for_executor("lm", base) is True
    base._weights_loaded = True                           # what the runtime writes once the strategy took it over
    monkeypatch.setattr(base, "source_graph", lambda: _dag(**INLINE))
    monkeypatch.setattr(base, "_compute_computable_buffers", lambda: computed.append(1))
    base.reload_from_source_graph()
    assert list(base._weights) == ["token_embed.weight"] and base._weights["token_embed.weight"] is table
    assert computed == []


@MODES
@pytest.mark.parametrize("door", ["base", "shared_steps"])
def test_a_component_only_opened_is_not_taken_for_a_loaded_one(mode, door, opened):
    branch = "triton" if mode == "triton" else "pytorch"
    ex, loads, unloads = opened(mode), [], []
    ex.load_weights = lambda *a: loads.append(a)
    ex.unload_weights = lambda: unloads.append(1)
    strategy = SimpleNamespace(
        context=SimpleNamespace(component_executors={"lm": ex}, _active_component=None), _loaded_components=set(),
        get_shard_map=lambda name: {}, resolve_artifact_path=lambda name: "container",
        get_component_devices=lambda name: [])
    module = importlib.import_module(f"neurobrix.{branch}.strategies.{door}")
    if door == "base":
        load, unload = module.ExecutionStrategy.load_weights, module.ExecutionStrategy.unload_weights
    else:
        load, unload = module._load_sharded_weights, module.unload_sharded_weights
    unload(strategy, "lm")
    load(strategy, "lm")
    assert (loads, unloads) == ([("container", "lm")], [])


@pytest.fixture
def seen(opened, monkeypatch):
    """An executor whose engines are stand-ins: each run notes the constant it finds and the two binding flags."""
    def build(mode):
        ex, runs = opened(mode), []

        def engine(*a, **k):
            runs.append((np.asarray(ex._weights["scale"]).tolist(), ex._weights_bound, ex._fp32_constants_bound))
            ex._weights_bound = ex._fp32_constants_bound = True       # what an engine writes once it bound them
            return {}
        if mode == "triton":
            monkeypatch.setattr(ex, "_run_triton", engine)
        else:
            monkeypatch.setattr(ex._torch_side(), "run", engine)
        return ex, runs
    return build


@MODES
def test_a_graph_run_without_a_load_holds_its_constants_from_its_first_run(mode, seen, monkeypatch):
    ex, runs = seen(mode)
    places, place = [], graph_executor.place_constants
    monkeypatch.setattr(graph_executor, "place_constants", lambda *a: (places.append(1), place(*a)))
    ex.run({}), ex.run({})
    assert runs == [(SCALE.tolist(), False, False), (SCALE.tolist(), True, True)] and len(places) == 1


@MODES
def test_a_loaded_component_runs_on_the_constants_of_its_load(mode, seen, monkeypatch):
    ex, runs = seen(mode)
    ex.load_weights("container", "lm")
    monkeypatch.setattr(graph_executor, "place_constants", lambda *a: pytest.fail("decoded again at the run"))
    ex.run({})
    assert runs == [(SCALE.tolist(), False, False)]


@MODES
@pytest.mark.parametrize("release", ["unload_weights", "cleanup"])
def test_a_run_after_a_release_places_them_again(mode, release, seen):
    ex, runs = seen(mode)
    ex.run({})
    getattr(ex, release)()
    assert ex._weights == {}
    ex.run({})
    assert runs[1] == (SCALE.tolist(), False, False)


@MODES
def test_a_graph_replaced_between_two_runs_without_a_load_takes_its_own(mode, seen):
    ex, runs = seen(mode)
    ex.run({})
    other = np.array([3.0, 4.0], dtype=np.float32)
    ex.load_graph_from_dict(_dag(constant_inline=base64.b64encode(other.tobytes()).decode()))
    ex.run({})
    assert runs[1] == (other.tolist(), False, False)
