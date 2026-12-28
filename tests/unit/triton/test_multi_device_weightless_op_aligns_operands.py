"""Multi-device TritonSequence: a weightless op before the first weighted op has
`op.device_idx is None` on the slow path (`_run_multi_device`). Since nbxtensor
4099 refuses operands on two different cards, the slow path must resolve `target`
from the first device tensor in args (or kwargs) - matching the PyTorch twin
(`compiled_sequence.py`) - and transfer the remaining operands onto that card.

Card-less: runs without a GPU driver in both `nbx_t214` and `nbx_notorch`.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import neurobrix.triton.sequence as seq_mod
from nbxtensor import Device


class _StubTensor(seq_mod.Tensor):
    """Lightweight Tensor subclass with no GPU allocation or driver call."""

    def __init__(self, label: str, kind: str, index: int | None):
        self._label = label
        self._stub_device = SimpleNamespace(kind=kind, index=index)

    @property
    def device(self):
        return self._stub_device

    def numel(self) -> int:
        return 4

    def nbytes(self) -> int:
        return 16

    def __del__(self):
        pass


class _NoopDeferredFrees:
    nbytes = 0

    def __init__(self, *args, **kwargs):
        pass

    def add(self, obj):
        pass

    def maybe_drain(self, *args, **kwargs):
        return False

    def step(self, op_idx):
        return None

    def release(self):
        pass

    def flush(self):
        pass

    def finish(self):
        pass


def _make_seq(ops, arena, *, device_idx: int = 0, num_weights: int = 0, num_inputs: int = 0):
    seq = object.__new__(seq_mod.TritonSequence)
    seq.dag = {"component_name": "test_comp"}
    seq.device_idx = device_idx
    seq._arena = list(arena)
    seq._ops = list(ops)
    seq._num_weights = num_weights
    seq._num_inputs = num_inputs
    seq._is_multi_device = True
    seq._planned_drain_cliff = 64 * 1024 * 1024
    seq._symbol_resolver = None
    return seq


def _patch_transfers(monkeypatch):
    log = []

    def fake_needs_move(t, target_dev: int) -> bool:
        return t.device.kind == "cpu" or t.device.index != target_dev

    def fake_transfer(t, target_dev: int):
        log.append(("transfer", t._label, (t.device.kind, t.device.index), target_dev))
        return _StubTensor(f"{t._label}@cuda:{target_dev}", "cuda", target_dev)

    def fake_select(dev: int):
        log.append(("select", dev))

    def fake_select_launch(dev: int):
        log.append(("select_launch", dev))

    monkeypatch.setattr(seq_mod, "needs_move", fake_needs_move)
    monkeypatch.setattr(seq_mod, "transfer_tensor", fake_transfer)
    monkeypatch.setattr(seq_mod, "DeferredFrees", _NoopDeferredFrees)
    monkeypatch.setattr(seq_mod, "resolve_drain_policy", lambda planned=None: (64 << 20, 16 << 20, 256 << 20, 16, 64))
    monkeypatch.setattr(seq_mod._nbx_device, "select", fake_select)
    monkeypatch.setattr(seq_mod._nbx_device, "select_for_launch", fake_select_launch)
    return log


def _compiled_op(op_uid: str, func, args_resolver, kwargs_resolver=None, *,
                 device_idx=None, needs_transfer=True, output_slots=(2,),
                 weight_input_slots=(), all_input_slots=(), device_places=()):
    return SimpleNamespace(
        op_uid=op_uid,
        op_type="aten::add",
        func=func,
        args_resolver=args_resolver,
        kwargs_resolver=kwargs_resolver or (lambda arena: {}),
        device_idx=device_idx,
        needs_transfer=needs_transfer,
        output_slots=tuple(output_slots),
        kill_slots=(),
        weight_input_slots=tuple(weight_input_slots),
        all_input_slots=tuple(all_input_slots),
        device_places=tuple(device_places),
    )


def test_weightless_op_resolves_target_from_first_device_arg_and_moves_other_card(monkeypatch):
    log = _patch_transfers(monkeypatch)
    seen = []

    def op_add(a, b):
        assert a.device.kind == "cuda" and b.device.kind == "cuda"
        assert a.device.index == b.device.index
        seen.append((a._label, a.device.index, b._label, b.device.index))
        return _StubTensor("out", "cuda", a.device.index)

    t_card1 = _StubTensor("x", "cuda", 1)
    t_card0 = _StubTensor("y", "cuda", 0)
    op = _compiled_op(
        "add::0", op_add,
        lambda arena: [arena[0], arena[1]],
        device_idx=None, needs_transfer=True, output_slots=(2,),
    )
    seq = _make_seq([op], [t_card1, t_card0, None], device_idx=0)
    seq._run_multi_device()

    assert seen == [("x", 1, "y@cuda:1", 1)]
    assert ("transfer", "y", ("cuda", 0), 1) in log
    assert ("select", 1) in log
    assert ("select_launch", 1) in log


def test_weightless_op_aligns_nested_list_args_and_kwargs_lists(monkeypatch):
    log = _patch_transfers(monkeypatch)
    monkeypatch.setattr(seq_mod._nbx_device, "gpu_backend", lambda: "cuda")
    seen = []

    def op_fn(pair, *, extra=None, device=None):
        seen.append(([t.device.index for t in pair], [t.device.index for t in extra], device))
        return _StubTensor("out", "cuda", pair[0].device.index)

    a0 = _StubTensor("a0", "cuda", 0)
    a1 = _StubTensor("a1", "cuda", 1)
    k1 = _StubTensor("k1", "cuda", 1)
    op = _compiled_op(
        "cat::0", op_fn,
        lambda arena: [[arena[0], arena[1]]],
        lambda arena: {"extra": (arena[2],), "device": "cuda:1"},
        device_idx=None, needs_transfer=True, output_slots=(3,), device_places=("device",),
    )
    seq = _make_seq([op], [a0, a1, k1, None], device_idx=1)
    seq._run_multi_device()

    assert seen == [([0, 0], [0], Device("cuda", 0))]
    assert ("transfer", "a1", ("cuda", 1), 0) in log
    assert ("transfer", "k1", ("cuda", 1), 0) in log
    assert ("select", 0) in log


def test_weightless_op_with_only_cpu_args_does_not_promote(monkeypatch):
    log = _patch_transfers(monkeypatch)
    seen = []

    def op_view(a):
        seen.append((a._label, a.device.kind))
        return a

    cpu_t = _StubTensor("w_cpu", "cpu", None)
    op = _compiled_op(
        "t::0", op_view,
        lambda arena: [arena[0]],
        device_idx=None, needs_transfer=True, output_slots=(1,),
    )
    seq = _make_seq([op], [cpu_t, None], device_idx=0)
    seq._run_multi_device()

    assert seen == [("w_cpu", "cpu")]
    assert log == []


def test_compute_op_devices_flags_prologue_two_card_slots_and_preserves_zero_index():
    # Two pre-bound buffers/weights on card 0 and card 1, exec device = card 1.
    # Op 0 is weightless before any weighted op and reads both slots 0 and 1.
    # Op 1 is weighted on card 0; Op 2 is weightless reading Op 1 output.
    w0 = _StubTensor("w0", "cuda", 0)
    w1 = _StubTensor("w1", "cuda", 1)
    op0 = _compiled_op(
        "add::0", lambda a, b: a, lambda arena: [],
        device_idx=None, needs_transfer=False,
        weight_input_slots=(), all_input_slots=(0, 1), output_slots=(2,),
    )
    op1 = _compiled_op(
        "mm::1", lambda a, b: a, lambda arena: [],
        device_idx=None, needs_transfer=False,
        weight_input_slots=(0,), all_input_slots=(0, 2), output_slots=(3,),
    )
    op2 = _compiled_op(
        "mm::2", lambda a, b: a, lambda arena: [],
        device_idx=None, needs_transfer=False,
        weight_input_slots=(1,), all_input_slots=(1, 3), output_slots=(4,),
    )
    seq = _make_seq([op0, op1, op2], [w0, w1, None, None, None],
                    device_idx=1, num_weights=2, num_inputs=0)
    seq._is_multi_device = False
    seq.compute_op_devices()

    assert seq._is_multi_device is True
    assert op0.device_idx is None
    assert op0.needs_transfer is True
    assert op1.device_idx == 0
    assert op2.device_idx == 1
    assert op2.needs_transfer is True
