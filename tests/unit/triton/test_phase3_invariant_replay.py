"""Unit tests for InvariantState + FrozenPlan multi-step replay."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.core.state.invariant import InvariantState
from neurobrix.triton import replay, sequence as sequence_mod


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

    # Step 3: another new Tensor object with identical bits at a new data_ptr -> same replay bucket
    arena[0] = _FakeTensor([1.0, 2.0], 500)
    arena[1] = None
    assert inv.begin(arena) is True
    seq._run_skip = inv.skip_flags(1)
    assert arena[1] is not None and arena[1]._ptr == 200
    assert replay.signature(seq) == sig


def test_triton_sequence_run_refreshes_invariant_before_replay_signature(monkeypatch):
    plan = {"op_indices": [0], "frontier_slots": [1], "input_slots": [0]}
    inv = InvariantState(plan, _FakeTensor.same_bits, _FakeTensor.clone, _FakeTensor.shares_storage, _FakeTensor.data_ptr)
    arena = [_FakeTensor([1.0, 2.0], 100), None]

    seq = sequence_mod.TritonSequence.__new__(sequence_mod.TritonSequence)
    seq.dag = {"component_name": "transformer"}
    seq.device_idx = 0
    seq._compute_dtype = None
    seq._activations_fp16_safe = False
    seq._is_multi_device = False
    seq._replay_ineligible = False
    seq._op_uid_interceptors = {}
    seq._op_interceptors = {}
    seq._num_weights = 0
    seq._num_inputs = 1
    seq._arena = arena
    seq._symbol_resolver = None
    seq._invariant = inv
    seq._inv_skip = (True,)
    seq._run_skip = None
    seq._ops = [SimpleNamespace(op_type="aten::mm")]
    seq._the_replayed_weights_are_the_bound_ones = lambda: None

    import nbxtensor.tuning as _tuning
    monkeypatch.setattr(sequence_mod, "invalidate_device_cache", lambda: None)
    monkeypatch.setattr(sequence_mod._nbx_device, "select_for_launch", lambda idx: None)
    monkeypatch.setattr(_tuning, "reset_run_caches", lambda: None)
    monkeypatch.setattr(sequence_mod._replay, "ENABLED", True)

    seen_sigs = []

    def _fake_maybe_run(s, skip_kills, pre_op_callback):
        seen_sigs.append(replay.signature(s))
        return False

    monkeypatch.setattr(sequence_mod._replay, "maybe_run", _fake_maybe_run)
    monkeypatch.setattr(seq, "_run_single_device", lambda skip_kills, pre_op_callback: arena.__setitem__(1, _FakeTensor([3.0, 4.0], 200)))

    # Step 1: evaluates invariant state and keeps frontier.
    seq.run()
    assert seen_sigs[-1] is None

    # Step 2: re-bound with a new Tensor object carrying identical bits; run() must call inv.begin()
    # before _replay.maybe_run() so replay.signature(seq) sees the refreshed _kept_live.
    arena[0] = _FakeTensor([1.0, 2.0], 300)
    arena[1] = None
    seq.run()
    assert seen_sigs[-1] is not None
