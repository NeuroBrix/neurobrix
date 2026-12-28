"""The PyTorch loop tells an op the card it runs on, by position as by keyword, and tells none to a conversion whose
graph says `device: null` (the twin of tests/unit/triton/test_an_op_is_told_the_card_it_runs_on.py). Card-less: the
placement is written on the ops, the ops are recorders."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from neurobrix.pytorch.core.runtime.graph import compiled_sequence as seq_mod  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import placement_device  # noqa: E402

CARD = torch.device("cuda", 1)


def _dev(value):
    return {"type": "device", "value": value}


X = {"type": "tensor", "tensor_id": "x"}
F32 = {"type": "dtype", "value": "float32"}


def _received(monkeypatch, op_type, args, card, **kwargs):
    """What the op receives when its place is `card` (None: an op before the first weighted one)."""
    monkeypatch.setattr(seq_mod, "_set_torch_device", lambda device: None)
    dag = {"format": "tensor_dag", "version": "0.1", "component_name": "toy", "torch_dtype": "float32",
           "input_tensor_ids": ["x"], "output_tensor_ids": ["y"],
           "tensors": {"x": {"shape": [4], "dtype": "float32", "is_input": True, "input_name": "x"},
                       "y": {"shape": [4], "dtype": "float32"}},
           "ops": {"op::0": {"op_type": op_type, "attributes": {"args": args, "kwargs": kwargs},
                             "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}}, "execution_order": ["op::0"]}
    seq = seq_mod.CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    seen = []
    op = seq._ops[0]
    op.func = lambda *a, **k: seen.append((a, k)) or a[0]
    op.device = card
    seq.bind_inputs({"x": torch.zeros(4)})
    seq._run_inner_multi_device(seq._arena)
    return seen[0]


def test_a_card_given_by_keyword_or_by_position_is_the_op_s(monkeypatch):
    _, kwargs = _received(monkeypatch, "aten::_to_copy", [X], CARD, device=_dev("cuda:0"))
    assert kwargs["device"] == CARD
    args, _ = _received(monkeypatch, "aten::to", [X, _dev("cuda:0"), F32], CARD)
    assert args[1] == CARD


@pytest.mark.parametrize("card", [None, CARD])
def test_a_null_device_of_a_conversion_is_told_no_card(monkeypatch, card):
    _, kwargs = _received(monkeypatch, "aten::_to_copy", [X], card, device=_dev(None), dtype=F32)
    assert "device" not in kwargs
    args, _ = _received(monkeypatch, "aten::to", [X, _dev(None), F32], card)
    assert args[1] is None


def test_an_op_that_makes_a_tensor_makes_it_on_its_card(monkeypatch):
    _, kwargs = _received(monkeypatch, "aten::ones_like", [X], CARD, device=_dev(None))
    assert kwargs["device"] == CARD


def test_another_word_is_refused_by_name(monkeypatch):
    with pytest.raises(ValueError, match="tpu"):
        _received(monkeypatch, "aten::ones_like", [X], CARD, device=_dev("tpu"))
    with pytest.raises(ValueError, match="tpu"):
        placement_device("tpu")


@pytest.mark.parametrize("backend, told", [("metal", "mps"), ("cpu", "cpu")])
def test_the_dispatcher_s_accelerator_is_this_machine_s(monkeypatch, backend, told):
    from neurobrix.pytorch import device as device_mod
    monkeypatch.setattr(device_mod, "_torch_backend", lambda: backend)
    assert placement_device("accelerator") == placement_device("cuda:7") == torch.device(told)
    assert placement_device("cpu") == torch.device("cpu")
