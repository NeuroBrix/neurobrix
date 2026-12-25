"""Unit tests for stable frontier buffer addresses in InvariantState across warm requests.

Verifies on both PyTorch (CPU) and zero-Torch / nbxtensor paths:
  (a) Across two warm requests separated by `inv.release()` with different invariant inputs of the same
      (shape, dtype, device), `inv.replay_identity(arena)` returns the exact same tuple of addresses
      on request 2 as on request 1 and frontier values are updated accurately.
  (b) `release()` frees `_kept_inputs`, `_kept_frontier`, `_pending`, `_kept_live`, and `_live_inputs`
      while preserving `_frontier_buffers`.
  (c) A change in shape, dtype, or device reallocates only the affected slot's buffer cleanly.
  (d) `drop_buffers()` calls `release()` and clears `_frontier_buffers`.
  (e) Edge cases: aliasing with existing buffer (`shares_storage`), incomplete frontier (`None`),
      and legacy fake tensors without `copy_`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.optim.passes.invariant import DAG_KEY
from neurobrix.core.state.invariant import InvariantState
from neurobrix.triton import replay


# ---------------------------------------------------------------------------
# Zero-Torch copyable tensor mimicking nbxtensor.Tensor (nbx_dtype / device_idx)
# ---------------------------------------------------------------------------

_NBX_DTYPE_CODE = {
    np.dtype("float32"): 1,
    np.dtype("float16"): 2,
    np.dtype("int32"): 3,
    np.dtype("int64"): 4,
}


class _CopyableNbxLikeTensor:
    """Numpy-backed zero-Torch tensor exposing copy_, shape, nbx_dtype, device_idx, and data_ptr."""

    def __init__(self, arr: np.ndarray, *, device_idx: int = 0):
        self._arr = np.ascontiguousarray(arr)
        self.shape = tuple(self._arr.shape)
        self.nbx_dtype = _NBX_DTYPE_CODE[self._arr.dtype]
        self.device_idx = device_idx

    def copy_(self, src: "_CopyableNbxLikeTensor") -> "_CopyableNbxLikeTensor":
        assert self.shape == src.shape
        assert self.nbx_dtype == src.nbx_dtype
        assert self.device_idx == src.device_idx
        np.copyto(self._arr, src._arr)
        return self

    def numpy(self) -> np.ndarray:
        return self._arr.copy()

    @staticmethod
    def same_bits(a: "_CopyableNbxLikeTensor", b: "_CopyableNbxLikeTensor") -> bool:
        if a.shape != b.shape or a.nbx_dtype != b.nbx_dtype or a.device_idx != b.device_idx:
            return False
        return a._arr.tobytes() == b._arr.tobytes()

    @staticmethod
    def clone(t: "_CopyableNbxLikeTensor") -> "_CopyableNbxLikeTensor":
        return _CopyableNbxLikeTensor(t._arr.copy(), device_idx=t.device_idx)

    @staticmethod
    def shares_storage(a: "_CopyableNbxLikeTensor", b: "_CopyableNbxLikeTensor") -> bool:
        return np.shares_memory(a._arr, b._arr)

    @staticmethod
    def data_ptr(t: "_CopyableNbxLikeTensor") -> int:
        return int(t._arr.ctypes.data)


class _LegacyFakeTensor:
    """Fake tensor without copy_, like _FakeTensor in test_phase3_invariant_replay.py."""

    def __init__(self, data, ptr: int):
        self.data = list(data)
        self._ptr = ptr

    @staticmethod
    def same_bits(a, b):
        return a.data == b.data

    @staticmethod
    def clone(t):
        return _LegacyFakeTensor(t.data, t._ptr + 1000)

    @staticmethod
    def shares_storage(a, b):
        return a._ptr == b._ptr

    @staticmethod
    def data_ptr(t):
        return t._ptr


# ---------------------------------------------------------------------------
# Zero-Torch tests (run in both nbx_t214 and nbx_notorch without CUDA or Torch)
# ---------------------------------------------------------------------------

def test_zero_torch_warm_requests_stable_addresses_and_replay_bucket():
    plan = {"op_indices": [0, 1], "frontier_slots": [1, 2], "input_slots": [0]}
    inv = InvariantState(
        plan,
        _CopyableNbxLikeTensor.same_bits,
        _CopyableNbxLikeTensor.clone,
        _CopyableNbxLikeTensor.shares_storage,
        _CopyableNbxLikeTensor.data_ptr,
    )
    arena = [None, None, None]
    seq = SimpleNamespace(
        dag={"component_name": "decoder"},
        _is_multi_device=False,
        _replay_ineligible=False,
        _op_uid_interceptors={},
        _op_interceptors={},
        _num_weights=0,
        _num_inputs=1,
        _arena=arena,
        _symbol_resolver=None,
        _invariant=inv,
        _ops=[SimpleNamespace(op_type="aten::mm"), SimpleNamespace(op_type="aten::add")],
    )

    # Request 1, step 0 (evaluate)
    in1 = _CopyableNbxLikeTensor(np.array([[1.0, 2.0]], dtype=np.float32))
    f1_a = _CopyableNbxLikeTensor(np.array([[10.0, 20.0]], dtype=np.float32))
    f1_b = _CopyableNbxLikeTensor(np.array([[30.0, 40.0, 50.0]], dtype=np.float32))
    arena[0], arena[1], arena[2] = in1, None, None
    assert inv.begin(arena) is False
    assert inv.replay_identity(arena) is None
    arena[1], arena[2] = f1_a, f1_b
    inv.end(arena)
    assert inv.evaluations == 1
    assert inv.holds is True

    # Request 1, step 1 (reuse on fast path)
    arena[1], arena[2] = None, None
    assert inv.begin(arena) is True
    id1 = inv.replay_identity(arena)
    sig1 = replay.signature(seq)
    assert id1 is not None and len(id1) == 2
    assert sig1 is not None
    assert np.array_equal(arena[1].numpy(), f1_a.numpy())
    assert np.array_equal(arena[2].numpy(), f1_b.numpy())

    # End of Request 1: release drops kept inputs/frontier but retains reusable frontier buffers
    inv.release()
    assert inv._kept_inputs is None
    assert inv._kept_frontier is None
    assert inv._pending is None
    assert inv._kept_live is None
    assert inv._live_inputs == ()
    assert inv.holds is False
    assert inv.replay_identity(arena) is None
    assert set(inv._frontier_buffers.keys()) == {1, 2}

    # Request 2, step 0 (evaluate with different invariant input and different frontier values)
    in2 = _CopyableNbxLikeTensor(np.array([[9.0, 8.0]], dtype=np.float32))
    f2_a = _CopyableNbxLikeTensor(np.array([[-1.0, -2.0]], dtype=np.float32))
    f2_b = _CopyableNbxLikeTensor(np.array([[7.0, 8.0, 9.0]], dtype=np.float32))
    arena[0], arena[1], arena[2] = in2, None, None
    assert inv.begin(arena) is False
    arena[1], arena[2] = f2_a, f2_b
    inv.end(arena)
    assert inv.evaluations == 2

    # Request 2, step 1: exact same replay_identity and replay signature bucket, with updated values
    arena[1], arena[2] = None, None
    assert inv.begin(arena) is True
    id2 = inv.replay_identity(arena)
    sig2 = replay.signature(seq)
    assert id2 == id1
    assert sig2 == sig1
    assert np.array_equal(arena[1].numpy(), f2_a.numpy())
    assert np.array_equal(arena[2].numpy(), f2_b.numpy())

    # Change shape, nbx_dtype, and device_idx -> reallocates affected slot cleanly
    inv.release()
    in3 = _CopyableNbxLikeTensor(np.array([[3.0, 4.0]], dtype=np.float32))
    f3_a = _CopyableNbxLikeTensor(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))       # shape changed
    f3_b = _CopyableNbxLikeTensor(np.array([[4.0, 5.0, 6.0]], dtype=np.float16))       # nbx_dtype changed
    arena[0], arena[1], arena[2] = in3, None, None
    assert inv.begin(arena) is False
    arena[1], arena[2] = f3_a, f3_b
    inv.end(arena)
    id3 = inv.replay_identity(arena)
    assert id3 is not None
    assert id3[0] != id2[0] and id3[1] != id2[1]
    assert arena[1].shape == (1, 3) and np.array_equal(arena[1].numpy(), f3_a.numpy())
    assert arena[2].nbx_dtype == _NBX_DTYPE_CODE[np.dtype("float16")] and np.array_equal(arena[2].numpy(), f3_b.numpy())

    # Change device_idx -> reallocates affected slot while keeping unchanged slot stable
    inv.release()
    in4 = _CopyableNbxLikeTensor(np.array([[5.0, 6.0]], dtype=np.float32))
    f4_a = _CopyableNbxLikeTensor(np.array([[9.0, 8.0, 7.0]], dtype=np.float32), device_idx=1)
    f4_b = _CopyableNbxLikeTensor(np.array([[1.0, 2.0, 3.0]], dtype=np.float16), device_idx=0)
    arena[0], arena[1], arena[2] = in4, None, None
    assert inv.begin(arena) is False
    arena[1], arena[2] = f4_a, f4_b
    inv.end(arena)
    id4 = inv.replay_identity(arena)
    assert id4 is not None
    assert id4[0] != id3[0]      # device_idx changed: reallocated
    assert id4[1] == id3[1]      # unchanged spec: reused in-place
    assert arena[1].device_idx == 1 and np.array_equal(arena[1].numpy(), f4_a.numpy())
    assert np.array_equal(arena[2].numpy(), f4_b.numpy())

    # drop_buffers() empties both kept state and reusable buffers
    inv.drop_buffers()
    assert inv._kept_inputs is None
    assert inv._kept_frontier is None
    assert inv.holds is False
    assert inv._frontier_buffers == {}


def test_zero_torch_fake_tensor_without_copy_preserves_legacy_behavior():
    plan = {"op_indices": [0], "frontier_slots": [1], "input_slots": [0]}
    inv = InvariantState(
        plan,
        _LegacyFakeTensor.same_bits,
        _LegacyFakeTensor.clone,
        _LegacyFakeTensor.shares_storage,
        _LegacyFakeTensor.data_ptr,
    )
    inp = _LegacyFakeTensor([1.0, 2.0], 100)
    arena = [inp, None]
    assert inv.begin(arena) is False
    # Frontier aliasing input must still be cloned on legacy path
    arena[1] = _LegacyFakeTensor([1.0, 2.0], 100)
    inv.end(arena)
    assert inv._frontier_buffers == {}
    assert inv._kept_frontier[1]._ptr == 1100

    inv.release()
    arena[0] = _LegacyFakeTensor([3.0, 4.0], 200)
    arena[1] = None
    assert inv.begin(arena) is False
    arena[1] = _LegacyFakeTensor([5.0, 6.0], 300)
    inv.end(arena)
    assert inv._frontier_buffers == {}
    assert inv._kept_frontier[1]._ptr == 300


# ---------------------------------------------------------------------------
# PyTorch tests (CPU, skipped cleanly in nbx_notorch)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_torch_warm_requests_keep_stable_frontier_addresses_across_dtypes(dtype_name):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.invariant_tensors import (
        address, keep, same_bits, shares_storage)

    dtype = getattr(torch, dtype_name)
    plan = {"op_indices": [0, 1], "frontier_slots": [1, 2], "input_slots": [0]}
    inv = InvariantState(plan, same_bits, keep, shares_storage, address)

    # Request 1
    in1 = torch.tensor([[1.0, 2.0]], dtype=dtype)
    f1_a = torch.tensor([[3.0, 4.0]], dtype=dtype)
    f1_b = torch.tensor([[5.0, 6.0, 7.0]], dtype=dtype)
    arena = [in1, None, None]
    assert inv.begin(arena) is False
    arena[1], arena[2] = f1_a, f1_b
    inv.end(arena)
    id1 = inv.replay_identity(arena)
    assert id1 is not None and len(id1) == 2
    assert arena[1] is inv._frontier_buffers[1]
    assert arena[2] is inv._frontier_buffers[2]
    assert torch.equal(arena[1], f1_a) and torch.equal(arena[2], f1_b)

    # Release at end of request 1
    inv.release()
    assert inv._kept_inputs is None
    assert inv._kept_frontier is None
    assert inv._pending is None
    assert inv._kept_live is None
    assert inv._live_inputs == ()
    assert inv.holds is False
    assert set(inv._frontier_buffers.keys()) == {1, 2}

    # Request 2: different invariant inputs and frontier values, same (shape, dtype, device)
    in2 = torch.tensor([[8.0, 9.0]], dtype=dtype)
    f2_a = torch.tensor([[-3.0, -4.0]], dtype=dtype)
    f2_b = torch.tensor([[11.0, 12.0, 13.0]], dtype=dtype)
    arena = [in2, None, None]
    assert inv.begin(arena) is False
    arena[1], arena[2] = f2_a, f2_b
    inv.end(arena)
    id2 = inv.replay_identity(arena)
    assert id2 == id1
    assert torch.equal(arena[1], f2_a) and torch.equal(arena[2], f2_b)

    # Reuse step inside Request 2 keeps exact same addresses and Request 2 values
    arena[1], arena[2] = None, None
    assert inv.begin(arena) is True
    assert inv.replay_identity(arena) == id1
    assert torch.equal(arena[1], f2_a) and torch.equal(arena[2], f2_b)


def test_torch_shape_or_dtype_change_reallocates_only_changed_slot():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.invariant_tensors import (
        address, keep, same_bits, shares_storage)

    plan = {"op_indices": [0, 1], "frontier_slots": [1, 2], "input_slots": [0]}
    inv = InvariantState(plan, same_bits, keep, shares_storage, address)

    arena = [torch.ones(1, 2), None, None]
    assert inv.begin(arena) is False
    arena[1], arena[2] = torch.full((2, 3), 1.0), torch.full((2, 4), 2.0)
    inv.end(arena)
    buf1_r1, buf2_r1 = inv._frontier_buffers[1], inv._frontier_buffers[2]
    id1 = inv.replay_identity(arena)

    # Shape change on slot 1 only
    inv.release()
    arena = [torch.full((1, 2), 2.0), None, None]
    assert inv.begin(arena) is False
    arena[1], arena[2] = torch.full((3, 3), 5.0), torch.full((2, 4), 6.0)
    inv.end(arena)
    id2 = inv.replay_identity(arena)
    assert inv._frontier_buffers[1] is not buf1_r1
    assert inv._frontier_buffers[2] is buf2_r1
    assert id2[1] == id1[1]
    assert arena[1].shape == (3, 3) and torch.equal(arena[1], torch.full((3, 3), 5.0))
    assert torch.equal(arena[2], torch.full((2, 4), 6.0))

    # Dtype change on slot 2 only
    inv.release()
    buf1_r2 = inv._frontier_buffers[1]
    arena = [torch.full((1, 2), 3.0), None, None]
    assert inv.begin(arena) is False
    arena[1], arena[2] = torch.full((3, 3), 7.0), torch.full((2, 4), 8.0, dtype=torch.float16)
    inv.end(arena)
    id3 = inv.replay_identity(arena)
    assert inv._frontier_buffers[1] is buf1_r2
    assert id3[0] == id2[0]
    assert inv._frontier_buffers[2] is not buf2_r1
    assert arena[2].dtype == torch.float16
    assert torch.equal(arena[2], torch.full((2, 4), 8.0, dtype=torch.float16))


def test_torch_drop_buffers_clears_state_and_reusable_buffers():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.invariant_tensors import (
        address, keep, same_bits, shares_storage)

    plan = {"op_indices": [0], "frontier_slots": [1], "input_slots": [0]}
    inv = InvariantState(plan, same_bits, keep, shares_storage, address)

    arena = [torch.ones(2, 2), None]
    assert inv.begin(arena) is False
    arena[1] = torch.full((2, 2), 4.0)
    inv.end(arena)
    old_buf = inv._frontier_buffers[1]
    assert inv.holds is True

    inv.drop_buffers()
    assert inv._kept_inputs is None
    assert inv._kept_frontier is None
    assert inv._pending is None
    assert inv._kept_live is None
    assert inv._live_inputs == ()
    assert inv.holds is False
    assert inv._frontier_buffers == {}

    # Subsequent request allocates a fresh buffer object
    arena = [torch.zeros(2, 2), None]
    assert inv.begin(arena) is False
    arena[1] = torch.full((2, 2), 9.0)
    inv.end(arena)
    assert 1 in inv._frontier_buffers
    assert inv._frontier_buffers[1] is not old_buf
    assert torch.equal(arena[1], torch.full((2, 2), 9.0))

    # release(drop_buffers=True) also clears kept state and reusable buffers
    inv.release(drop_buffers=True)
    assert inv.holds is False
    assert inv._frontier_buffers == {}


def test_torch_shares_storage_with_existing_buffer_reallocates_safely():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.invariant_tensors import (
        address, keep, same_bits, shares_storage)

    plan = {"op_indices": [0], "frontier_slots": [1], "input_slots": [0]}
    inv = InvariantState(plan, same_bits, keep, shares_storage, address)

    arena = [torch.ones(2, 2), None]
    assert inv.begin(arena) is False
    arena[1] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    inv.end(arena)
    buf1 = inv._frontier_buffers[1]

    inv.release()
    arena = [torch.zeros(2, 2), None]
    assert inv.begin(arena) is False
    # Pass a view sharing storage with buf1: must allocate a fresh buffer rather than self-copying
    arena[1] = buf1.view_as(buf1)
    inv.end(arena)
    assert inv._frontier_buffers[1] is not buf1
    assert not shares_storage(inv._frontier_buffers[1], buf1)
    assert torch.equal(arena[1], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


def test_torch_missing_frontier_slot_does_not_corrupt_buffers():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.invariant_tensors import (
        address, keep, same_bits, shares_storage)

    plan = {"op_indices": [0, 1], "frontier_slots": [1, 2], "input_slots": [0]}
    inv = InvariantState(plan, same_bits, keep, shares_storage, address)

    arena = [torch.ones(2, 2), None, None]
    assert inv.begin(arena) is False
    arena[1] = torch.full((2, 2), 1.0)
    arena[2] = torch.full((2, 2), 2.0)
    inv.end(arena)
    assert inv.evaluations == 1

    inv.release()
    arena = [torch.zeros(2, 2), None, None]
    assert inv.begin(arena) is False
    arena[1] = torch.full((2, 2), 99.0)
    arena[2] = None  # incomplete run
    inv.end(arena)
    assert inv.evaluations == 1
    assert inv.holds is False
    assert torch.equal(inv._frontier_buffers[1], torch.full((2, 2), 1.0))


def test_compiled_sequence_warm_requests_keep_stable_replay_identity():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

    def _T(tid):
        return {"type": "tensor", "tensor_id": tid}

    def _tensor(shape, param=False):
        d = {"shape": list(shape), "dtype": "float32"}
        if param:
            d.update(is_parameter=True, weight_name="w")
        return d

    dag = {
        "component_name": "decoder",
        "torch_dtype": "float32",
        "input_tensor_ids": ["input::x", "input::c"],
        "output_tensor_ids": ["t::y"],
        "tensors": {
            "input::x": _tensor((4, 3)),
            "input::c": _tensor((4, 3)),
            "param::w": _tensor((3, 3), True),
            "t::k": _tensor((4, 3)),
            "t::y": _tensor((4, 3)),
        },
        "ops": {
            "aten::mm::0": {
                "op_type": "aten::mm",
                "attributes": {"args": [_T("input::c"), _T("param::w")], "kwargs": {}},
                "input_tensor_ids": ["input::c", "param::w"],
                "output_tensor_ids": ["t::k"],
            },
            "aten::add::1": {
                "op_type": "aten::add",
                "attributes": {"args": [_T("input::x"), _T("t::k")], "kwargs": {"alpha": 1}},
                "input_tensor_ids": ["input::x", "t::k"],
                "output_tensor_ids": ["t::y"],
            },
        },
        "execution_order": ["aten::mm::0", "aten::add::1"],
        DAG_KEY: ["input::c"],
    }

    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    w = torch.randn(3, 3)
    seq.bind_weights({"param::w": w})

    # Request 1: step 0 evaluates, step 1 reuses
    c1 = torch.ones(4, 3)
    for _ in range(2):
        x = torch.randn(4, 3)
        seq.bind_inputs({"input::x": x, "input::c": c1})
        seq.run()
        assert torch.equal(seq.gather_outputs(["t::y"])["t::y"], x + c1 @ w)
    id1 = seq._invariant.replay_identity(seq._arena)
    assert id1 is not None

    # End of Request 1
    seq.release_invariant_state()
    assert not seq._invariant.holds
    assert seq._invariant._kept_inputs is None

    # Request 2: different invariant input, same shape/dtype/device -> same replay_identity
    c2 = torch.full((4, 3), 3.0)
    for _ in range(2):
        x = torch.randn(4, 3)
        seq.bind_inputs({"input::x": x, "input::c": c2})
        seq.run()
        assert torch.equal(seq.gather_outputs(["t::y"])["t::y"], x + c2 @ w)
    id2 = seq._invariant.replay_identity(seq._arena)
    assert id2 == id1


# ---------------------------------------------------------------------------
# Real nbxtensor.Tensor test (runs when a CUDA card is available)
# ---------------------------------------------------------------------------

def test_real_nbxtensor_warm_requests_keep_stable_frontier_addresses():
    nbx = pytest.importorskip("nbxtensor")
    try:
        from nbxtensor.memory.allocator import DeviceAllocator
        DeviceAllocator.ensure_launch_device(0)
    except Exception:
        pytest.skip("no CUDA card")

    Tensor = nbx.Tensor
    plan = {"op_indices": [0], "frontier_slots": [1], "input_slots": [0]}
    inv = InvariantState(plan, Tensor.same_bits, Tensor.clone, Tensor.shares_storage, Tensor.data_ptr)

    # Request 1
    in1 = Tensor.from_numpy(np.ones((2, 3), dtype=np.float32)).to("cuda")
    f1 = Tensor.from_numpy(np.full((2, 3), 2.0, dtype=np.float32)).to("cuda")
    arena = [in1, None]
    assert inv.begin(arena) is False
    arena[1] = f1
    inv.end(arena)
    id1 = inv.replay_identity(arena)
    assert id1 is not None

    # Release at end of Request 1
    inv.release()
    assert inv._kept_inputs is None
    assert not inv.holds
    assert 1 in inv._frontier_buffers

    # Request 2 with different values, same shape/dtype/device -> identical GPU address
    in2 = Tensor.from_numpy(np.full((2, 3), 5.0, dtype=np.float32)).to("cuda")
    f2 = Tensor.from_numpy(np.full((2, 3), 7.0, dtype=np.float32)).to("cuda")
    arena = [in2, None]
    assert inv.begin(arena) is False
    arena[1] = f2
    inv.end(arena)
    id2 = inv.replay_identity(arena)
    assert id2 == id1
    assert np.array_equal(arena[1].numpy(), np.full((2, 3), 7.0, dtype=np.float32))

    inv.drop_buffers()
    assert inv._frontier_buffers == {}
