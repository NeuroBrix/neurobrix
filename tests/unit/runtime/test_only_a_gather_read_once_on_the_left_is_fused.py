"""`fuse_indexed_bmm_pairs` replaces a gather of stacked experts and the product that reads it. The gather's tensor goes
with it: one more reader would find nothing, and a gather on the right of the product is another product.

What each cell does if the code is wrong: the pair is fused and the gather leaves the graph (red)."""
import copy

import pytest

from neurobrix.core.runtime.graph.indexed_experts_fusion import fuse_indexed_bmm_pairs


def _graph(bmm_inputs, second_reader=False):
    tensors = {"w": {"shape": [8, 4, 6]}, "ids": {"shape": [3]}, "x": {"shape": [3, 6, 2]}, "sel": {"shape": [3, 4, 6]}}
    ops = {"gather": {"op_type": "aten::index", "input_tensor_ids": ["w", "ids"], "output_tensor_ids": ["sel"]},
           "product": {"op_type": "aten::bmm", "input_tensor_ids": bmm_inputs, "output_tensor_ids": ["y"]}}
    readers = {"w": ["gather"], "ids": ["gather"], "sel": ["product"], "x": ["product"]}
    if second_reader:
        ops["other"] = {"op_type": "aten::relu", "input_tensor_ids": ["sel"], "output_tensor_ids": ["z"]}
        readers["sel"].append("other")
    return ops, list(ops), tensors, readers


def test_a_gather_read_once_on_the_left_is_fused():
    ops, order, tensors, readers = _graph(["sel", "x"])
    fuse_indexed_bmm_pairs(ops, order, tensors, readers)
    assert order == ["product"] and ops["product"]["op_type"] == "custom::indexed_bmm"
    assert ops["product"]["input_tensor_ids"] == ["w", "ids", "x"] and "sel" not in tensors


@pytest.mark.parametrize("bmm_inputs, second_reader", [(["sel", "x"], True), (["x", "sel"], False)])
def test_any_other_gather_stays(bmm_inputs, second_reader):
    graph = _graph(bmm_inputs, second_reader)
    before = copy.deepcopy(graph)
    fuse_indexed_bmm_pairs(*graph)
    assert graph == before
