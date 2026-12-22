"""An `aten::expand` whose graph size does not broadcast its input is refused by name (`core/runtime/expand_size.py`).

Both PyTorch paths (the op-by-op dispatcher and the compiled resolver) put the input's own extent in place of a
graph size that did not fit - a silent repair that hid every dimension frozen in a container at its build-time value.
They now refuse, naming the axis and both shapes; a size that broadcasts runs as the graph says. The Triton branch
reaches expand through the library's dispatch, whose own repair is the library's to remove.
"""
from __future__ import annotations

import pytest

from neurobrix.core.runtime.expand_size import expand_refusal


@pytest.mark.parametrize("shape,size", [([1, 4], [3, 4]), ([2, 1, 5], [2, 7, 5]), ([2, 3], [-1, 3]),
                                        ([3], [2, 3]), ([2, 3], [2, 3]), ([], [4])])
def test_a_size_that_broadcasts_is_none(shape, size):
    assert expand_refusal(shape, size) is None


@pytest.mark.parametrize("shape,size,axis", [([14, 8], [23, 8], "axis 0 holds 14 and the graph asks 23"),
                                             ([2, 62], [2, 34], "axis 1 holds 62 and the graph asks 34"),
                                             ([2, 3], [3], "1 axes for an input of 2"),
                                             ([3], [-1, 3], "new axis 0 takes -1")])
def test_a_frozen_size_is_refused_naming_the_axis(shape, size, axis):
    why = expand_refusal(shape, size)
    assert why is not None and axis in why and "frozen in the container" in why


def test_the_op_by_op_dispatcher_refuses_instead_of_repairing():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher
    d = NativeATenDispatcher(device="cpu")
    ok = d.dispatch("aten::expand", [torch.zeros(1, 4), [3, 4]], {})
    assert list(ok.shape) == [3, 4]
    with pytest.raises(RuntimeError, match="axis 0 holds 14 and the graph asks 23"):
        d.dispatch("aten::expand", [torch.zeros(14, 8), [23, 8]], {})


def test_the_compiled_resolver_refuses_instead_of_repairing():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
    expand = CompiledOpResolver(torch.device("cpu"), torch.float32)._make_expand()
    assert list(expand(torch.zeros(2, 1, 5), [2, 7, 5]).shape) == [2, 7, 5]
    with pytest.raises(RuntimeError, match="axis 1 holds 62 and the graph asks 34"):
        expand(torch.zeros(2, 62), [2, 34])
