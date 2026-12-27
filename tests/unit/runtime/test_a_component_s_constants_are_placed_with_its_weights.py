"""A component's graph constants reach the card with its weights and leave with them: opening the graph places none.

Ming-Lite-Omni-1.5 on a 32 GB card (2026-12-28): the constants of every component were placed as its graph was opened,
984 MB held through the whole request, 864 MB of them those of two image denoisers that describing an image never runs;
the language model ran out of device memory by a few tens of MB. Both engines' loaders, no card.

What each test would do if the code were wrong: a constant placed at the opening, missing after the load, alive after
the unload, or missing after the graph is replaced under loaded weights (red); a constant with no data accepted at the
opening (red)."""
from __future__ import annotations

import base64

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
def test_a_constant_without_data_is_refused_at_the_opening(mode, opened):
    with pytest.raises(RuntimeError, match="scale"):
        opened(mode, constant_inline=None)
