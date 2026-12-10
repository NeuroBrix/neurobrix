"""Unit tests for Task #2353: InvariantState + FrozenPlan multi-step replay."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.core.state.invariant import InvariantState
from neurobrix.triton import replay


class _FakeTensor:
    shape = (2,)
    nbx_dtype = 1

    def __init__(self, data, ptr):
        self.data = data
        self._ptr = ptr

    @staticmethod
    def same_bits(a, b):
        return a.data == b.data

    @staticmethod
    def clone(t):
        return _FakeTensor(list(t.data), t._ptr + 1000)

    @staticmethod
    def shares_storage(a, b):
        return a._ptr == b._ptr

    @staticmethod
    def data_ptr(t):
        return t._ptr


def test_invariant_state_reused_across_new_tensor_objects_gives_replay_signature():
    plan = {"op_indices": [0], "frontier_slots": [1], "input_slots": [0]}
    inv = InvariantState(plan, _FakeTensor.same_bits, _FakeTensor.clone, _FakeTensor.shares_storage, _FakeTensor.data_ptr)
    arena = [_FakeTensor([1.0, 2.0], 100), None]
    seq = SimpleNamespace(
        dag={"component_name": "transformer"},
        _is_multi_device=False,
        _replay_ineligible=False,
        _op_uid_interceptors={},
        _op_interceptors={},
        _num_weights=0,
        _num_inputs=1,
        _arena=arena,
        _symbol_resolver=None,
        _invariant=inv,
        _run_skip=None,
        _ops=[SimpleNamespace(op_type="aten::mm")],
    )

    # Step 1: invariant state evaluated -> replay declines
    assert inv.begin(arena) is False
    assert replay.signature(seq) is None
    arena[1] = _FakeTensor([3.0, 4.0], 200)
    inv.end(arena)

    # Step 2: new Tensor object with identical bits (e.g. CFG/iterative_process rebind)
    arena[0] = _FakeTensor([1.0, 2.0], 300)
    arena[1] = None
    assert inv.begin(arena) is True
    seq._run_skip = inv.skip_flags(1)
    assert arena[1] is not None and arena[1]._ptr == 200
    sig = replay.signature(seq)
    assert sig is not None
    seq._run_skip = None
    sig_unskipped = replay.signature(seq)
    assert sig_unskipped is not None
    assert sig != sig_unskipped

    # Step 3: another new Tensor object with identical bits at a new data_ptr -> same replay bucket!
    arena[0] = _FakeTensor([1.0, 2.0], 500)
    arena[1] = None
    assert inv.begin(arena) is True
    seq._run_skip = inv.skip_flags(1)
    assert arena[1] is not None and arena[1]._ptr == 200
    sig_step3 = replay.signature(seq)
    assert sig_step3 == sig
