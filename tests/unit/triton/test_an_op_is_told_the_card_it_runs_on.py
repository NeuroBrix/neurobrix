"""The card a graph op is told, by position or by keyword, is the card it runs on; a conversion whose graph says
`device: null` is told none.

A graph names a kind (`accelerator`, `cuda` in an older container, `cpu`), never a card: Prism chooses it. The four
regimes of the Triton loop are held here on compiled graphs, card-less (stub tensors, the transfers recorded):
one card; several cards; the prologue, before the first weighted op; zero3, the weights and their metadata on the host.
"""
from __future__ import annotations

import types

import pytest

import neurobrix.triton.sequence as seq_mod
from nbxtensor import Device
from tests.unit._compute_kept import keep_compute
from tests.unit.triton.test_multi_device_weightless_op_aligns_operands import _patch_transfers, _StubTensor


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _dev(value):
    return {"type": "device", "value": value}


NULL = _dev(None)
CONVERT = "aten::_to_copy"


def _op(op_type, args, out, **kwargs):
    return {"op_type": op_type, "attributes": {"args": args, "kwargs": kwargs},
            "input_tensor_ids": [a["tensor_id"] for a in args if a["type"] == "tensor"], "output_tensor_ids": [out]}


def _run(monkeypatch, ops, tensors, *, backend="cuda", home=0, zero3=False):
    """Compile `ops`, bind `tensors` ({tid: (kind, index)}; a `param::` one is a weight), run the loop its placement
    asks for. Returns what each op received: {op_uid: (args, kwargs)}."""
    from nbxtensor.dtype import set_compute
    from neurobrix import branch_door
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    keep_compute(monkeypatch)
    set_compute(hardware_profile=types.SimpleNamespace(devices=[types.SimpleNamespace(
        brand="nvidia", vendor="nvidia", architecture="volta", index=0)]), native_bf16=False)
    monkeypatch.setattr(seq_mod._nbx_device, "gpu_backend", lambda: backend)
    _patch_transfers(monkeypatch)

    weights = [t for t in tensors if t.startswith("param::")]
    dag = {"format": "tensor_dag", "version": "0.1", "component_name": "toy", "torch_dtype": "float32",
           "input_tensor_ids": [t for t in tensors if t not in weights],
           "output_tensor_ids": [o["output_tensor_ids"][0] for o in ops],
           "tensors": {**{t: {"shape": [4], "dtype": "float32",
                              **({"is_param": True} if t in weights else {"is_input": True, "input_name": t})}
                          for t in tensors},
                       **{o["output_tensor_ids"][0]: {"shape": [4], "dtype": "float32"} for o in ops}},
           "ops": {f"op::{i}": o for i, o in enumerate(ops)}, "execution_order": [f"op::{i}" for i in range(len(ops))]}
    seq = seq_mod.TritonSequence(dag, device_idx=home, stores_fp64=False)
    seen = {}

    def recorder(uid):
        def func(*args, **kwargs):
            seen[uid] = (args, kwargs)
            first = next((a for a in args if isinstance(a, _StubTensor)), None)
            told = kwargs.get("device")
            if first is not None and told is None:
                return first
            return _StubTensor(uid, "cuda", getattr(told, "index", home))
        return func

    for uid in dag["ops"]:
        seq.register_op_uid_interceptor(uid, recorder(uid))
    seq.compile()
    arena = seq._arena
    for tid, (kind, index) in tensors.items():
        arena[seq._tid_to_slot[tid]] = _StubTensor(tid, kind, index)
        arena[seq._tid_to_slot[tid]]._device = "cpu" if kind == "cpu" else "cuda"
    seq.compute_op_devices()
    if zero3:
        seq.override_weightless_op_devices(home)
        seq.mark_cpu_weighted_ops_for_transfer(home)
    (seq._run_multi_device if seq._is_multi_device else seq._run_single_device)()
    return seen


def _index(tensor):
    return None if tensor.device.kind == "cpu" else tensor.device.index


def test_a_prologue_op_is_told_the_card_of_its_operand(monkeypatch):
    # card 1 holds the executor's input; the sequence's own card is 0 and the first weight comes later
    seen = _run(monkeypatch, [
        _op(CONVERT, [_t("x")], "a", device=_dev("cuda:0")),
        _op("aten::mul", [_t("a"), _t("param::w")], "b"),
    ], {"x": ("cuda", 1), "param::w": ("cuda", 1)})
    args, kwargs = seen["op::0"]
    assert _index(args[0]) == 1
    assert kwargs["device"] == Device("cuda", 1)


def test_a_card_given_by_position_follows_the_op(monkeypatch):
    seen = _run(monkeypatch, [
        _op("aten::mul", [_t("x"), _t("param::w")], "a"),
        _op("aten::to", [_t("a"), _dev("cuda:0"), {"type": "dtype", "value": "float32"}], "b"),
    ], {"x": ("cuda", 0), "param::w": ("cuda", 1)})
    args, _ = seen["op::1"]
    assert args[1] == Device("cuda", 1)
    assert _index(args[0]) == 1


@pytest.mark.parametrize("tensors, zero3", [
    ({"x": ("cuda", 0), "param::w": ("cuda", 0)}, False),       # one card
    ({"x": ("cuda", 0), "param::w": ("cuda", 1)}, False),       # several cards
    ({"x": ("cuda", 0), "param::w": ("cpu", 0)}, True),      # zero3: the weight and its metadata wait on the host
])
def test_a_null_device_of_a_conversion_is_never_told_a_card(monkeypatch, tensors, zero3):
    seen = _run(monkeypatch, [
        _op("aten::mul", [_t("x"), _t("param::w")], "a"),
        _op(CONVERT, [_t("a")], "b", device=NULL, dtype={"type": "dtype", "value": "float32"}),
        _op("aten::to", [_t("a"), NULL, {"type": "dtype", "value": "float32"}], "c"),
    ], tensors, zero3=zero3)
    assert "device" not in seen["op::1"][1]
    assert seen["op::2"][0][1] is None


def test_under_zero3_a_weight_s_metadata_stays_on_the_host(monkeypatch):
    seen = _run(monkeypatch, [_op("aten::mul", [_t("x"), _t("param::w")], "a"),
                              _op(CONVERT, [_t("shape")], "b", device=NULL)],
                {"x": ("cuda", 0), "shape": ("cpu", 0), "param::w": ("cpu", 0)}, zero3=True)
    args, kwargs = seen["op::1"]
    assert args[0].device.kind == "cpu" and "device" not in kwargs
    assert _index(seen["op::0"][0][1]) == 0                     # the weight itself reached the card


@pytest.mark.parametrize("word", ["accelerator", "cuda", "cuda:3", "cpu"])
def test_every_word_of_a_graph_is_the_op_s_card(monkeypatch, word):
    # `cpu` too: a graph's `arange(device=cpu)` feeds card operands and its kernel is a card's
    seen = _run(monkeypatch, [
        _op("aten::mul", [_t("x"), _t("param::w")], "a"),
        _op("aten::arange", [{"type": "scalar", "value": 4}], "b", device=_dev(word)),
    ], {"x": ("cuda", 0), "param::w": ("cuda", 1)})
    assert seen["op::1"][1]["device"] == Device("cuda", 1)


def test_an_op_that_makes_a_tensor_makes_it_on_its_card(monkeypatch):
    # its graph names none and its operand waits on the host: the sum that follows meets a card tensor
    seen = _run(monkeypatch, [_op("aten::mul", [_t("x"), _t("param::w")], "a"),
                              _op("aten::ones_like", [_t("shape")], "b", device=NULL)],
                {"x": ("cuda", 0), "shape": ("cpu", 0), "param::w": ("cpu", 0)}, zero3=True)
    assert seen["op::1"][1]["device"] == Device("cuda", 0)


@pytest.mark.parametrize("backend", ["cuda", "hip", "metal"])
def test_the_card_carries_its_maker_s_name(monkeypatch, backend):
    seen = _run(monkeypatch, [_op("aten::arange", [{"type": "scalar", "value": 4}], "b", device=_dev("cuda:0"))],
                {"x": ("cuda", 0)}, backend=backend)
    assert seen["op::0"][1]["device"] == Device(backend, 0)


def test_another_word_is_refused_by_name(monkeypatch):
    with pytest.raises(ValueError, match="tpu"):
        _run(monkeypatch, [_op("aten::arange", [{"type": "scalar", "value": 4}], "b", device=_dev("tpu"))],
             {"x": ("cuda", 0)})


def test_the_sequential_dispatcher_answers_the_card_it_was_given(monkeypatch):
    from neurobrix.triton.sequential import TritonSequentialDispatcher
    monkeypatch.setattr(seq_mod._nbx_device, "gpu_backend", lambda: "hip")
    dispatcher = object.__new__(TritonSequentialDispatcher)
    dispatcher.device_idx = 2
    assert dispatcher.resolve_attr(_dev("accelerator")) == Device("hip", 2)
    assert dispatcher.resolve_attr(NULL) is None
    with pytest.raises(ValueError, match="tpu"):
        dispatcher.resolve_attr(_dev("tpu"))
