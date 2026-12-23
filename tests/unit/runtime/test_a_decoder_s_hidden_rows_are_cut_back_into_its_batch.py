"""`GraphExecutor.get_hidden_states`: a decoder's rows as [batch, sequence, width], whatever the shape its graph leaves
them in, None when no tensor of that width is held. Device-free."""
import numpy as np
import pytest

from neurobrix.core.runtime.graph_executor import GraphExecutor


class _Rows(np.ndarray):
    def view(self, *shape):
        return np.asarray(self).reshape(shape)


def _rows(*shape):
    return np.arange(int(np.prod(shape))).reshape(shape).view(_Rows)


def _executor(held, outputs=("y",), op="aten::mm"):
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._component_name, ex._pieces_capture = "lm", held
    ex._dag = {"output_tensor_ids": list(outputs), "execution_order": ["a", "p"], "tensors": {t: {} for t in outputs},
               "ops": {"a": {"op_type": "aten::mm", "input_tensor_ids": ["early"], "output_tensor_ids": ["z"]},
                       "p": {"op_type": op, "input_tensor_ids": ["h", "w"], "output_tensor_ids": list(outputs)}}}
    return ex


def test_the_output_of_the_asked_width_is_the_answer():
    whole = _rows(2, 3, 4)
    assert _executor({"y": whole, "h": _rows(2, 3, 4) + 1}).get_hidden_states(4, 2) is whole


@pytest.mark.parametrize("held", [{}, {"y": None}, {"y": _rows(2, 3, 9)}])
def test_a_graph_that_ends_on_its_head_gives_the_rows_its_last_product_reads(held):
    flat = _rows(6, 4)
    got = _executor({**held, "h": flat, "early": _rows(2, 3, 4)}).get_hidden_states(4, 2)
    assert got.shape == (2, 3, 4) and got[1, 0].tolist() == flat[3].tolist()


@pytest.mark.parametrize("held", [{"y": _rows(2, 3, 9)}, {"h": _rows(6, 5)}])
def test_no_tensor_of_that_width_is_none(held):
    assert _executor(held).get_hidden_states(4, 2) is None


def test_a_graph_with_no_product_is_none():
    ex = _executor({"early": _rows(6, 4), "h": _rows(6, 4)}, op="aten::add")
    ex._dag["ops"]["a"]["op_type"] = "aten::add"
    assert ex.get_hidden_states(4, 2) is None


def test_rows_that_do_not_divide_into_the_batch_are_refused():
    with pytest.raises(RuntimeError, match="7 hidden rows of 'lm' do not divide into the 2 sequences"):
        _executor({"h": _rows(7, 4)}).get_hidden_states(4, 2)
