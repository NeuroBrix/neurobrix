"""Triton replay isolates caller input views and segment boundary slots via FP.record(..., arena=, input_slots=).

What this file catches if replay.py stops passing arena/input_slots to FP.record or stops restoring inputs at VERIFY:
- a caller feeding _ContextEmbedsBuffer.last() (a narrow view into a persistent [B, cap, D] buffer) across
  MEASURE -> RECORD -> VERIFY -> REPLAY has its RECORD row overwritten by later replayed steps, and the plan
  retains a reference to _ContextEmbedsBuffer._buf;
- a segmented decode step (_run_expert_tail) whose tail kills a boundary slot in extra_scan during RECORD loses
  its arena_snapshot entry and replays stale values;
- a plan rejected at VERIFY or broken at RECORD corrupts _ContextEmbedsBuffer or fails to empty arena_snapshot
  and frozen_inputs on retirement.
"""
from __future__ import annotations

import ctypes
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor import Tensor
from nbxtensor.backend import frozen_plan as FP
from nbxtensor.memory.arena import Arena

from neurobrix.triton import replay
from neurobrix.triton.flow.vlm import _ContextEmbedsBuffer
from neurobrix.triton.sequence import TritonSequence


WIDTH = 16
INIT_ROWS = 4
DECODE_STEPS = 9  # steps 0..8 -> rows 3..11 (row 3 MEASURE, row 4 RECORD, row 5 VERIFY, rows 6..11 REPLAY)


@pytest.fixture(autouse=True)
def _restore_replay_seams(monkeypatch):
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(FP, "_INSTALLED", FP._INSTALLED)
    monkeypatch.setattr(DeviceAllocator, "_interceptor", DeviceAllocator._interceptor)
    monkeypatch.setattr(Tensor, "item", Tensor.item)
    monkeypatch.setattr(replay, "_AT_SEEDED", replay._AT_SEEDED)


class _HostAxpyKernel:
    """dst = scale * a + b over raw host addresses, matching a launched device kernel."""
    name, function, packed_metadata = "host_axpy", None, b""

    def run(self, g0, g1, g2, stream, function, metadata, a0, a1, a2, a, b, dst, n, scale_bits):
        scale = ctypes.c_float.from_buffer(ctypes.c_uint32(scale_bits)).value
        a_arr = np.frombuffer((ctypes.c_float * n).from_address(a), dtype=np.float32)
        b_arr = np.frombuffer((ctypes.c_float * n).from_address(b), dtype=np.float32)
        d_arr = np.frombuffer((ctypes.c_float * n).from_address(dst), dtype=np.float32)
        d_arr[:] = scale * a_arr + b_arr


class _HostEnv:
    device = "cpu"
    device_idx = None

    def __init__(self, monkeypatch):
        from nbxtensor.backend import replay_graph
        monkeypatch.setattr(replay_graph, "capable", lambda: False)
        monkeypatch.setattr(replay, "_install_seams", lambda: None)
        monkeypatch.setattr(replay, "_seed_autotune_once", lambda: None)
        monkeypatch.setattr(replay, "_load_slab_size", lambda _s, _sig: None)
        monkeypatch.setattr(replay, "_store_slab_size", lambda _s, _sig, _own, _others: None)
        monkeypatch.setattr(replay, "_room_for_the_plan", lambda _s, _sig, _b, _o: True)
        monkeypatch.setattr(replay, "_mem_diag", lambda _tag: None)
        monkeypatch.setattr(FP, "measure", self._measure)
        monkeypatch.setattr(FP, "slabs", self._slabs)
        monkeypatch.setattr(FP, "values_sha256", self._values_sha256)
        self.kernel = _HostAxpyKernel()
        self.retired_slabs = []

    @staticmethod
    def _values_sha256(t: Tensor) -> str:
        arr = np.array(t.contiguous().to_host().numpy(), copy=True)
        return hashlib.sha256(repr(tuple(t.shape)).encode() + arr.tobytes()).hexdigest()

    def _measure(self, run, _dev_idx):
        run()
        return (1 << 20), {}, 0

    def _slabs(self, slab_bytes, _dev_idx, _others):
        retired = self.retired_slabs
        slab = SimpleNamespace(
            device=0, dev_idx=0, base=0, size=slab_bytes, allocs=set(), shortfall=0,
            retire=lambda: retired.append(slab_bytes),
        )
        return slab, {}

    def tensor(self, arr: np.ndarray) -> Tensor:
        return Tensor.from_numpy(np.ascontiguousarray(arr, dtype=np.float32), device="cpu").clone()

    def axpy(self, a: Tensor, b: Tensor, scale: float = 2.0) -> Tensor:
        dst = Tensor.from_numpy(np.zeros(tuple(a.shape), dtype=np.float32), device="cpu").clone()
        scale_bits = ctypes.c_uint32.from_buffer(ctypes.c_float(scale)).value
        batch, width = int(a.shape[0]), int(a.shape[-1])
        for i in range(batch):
            a_ptr = a.data_ptr() + 4 * i * a.stride(0)
            b_ptr = b.data_ptr() + 4 * i * b.stride(0)
            d_ptr = dst.data_ptr() + 4 * i * width
            launch = (self.kernel, 1, 1, 1, 0, (a_ptr, b_ptr, d_ptr, width, scale_bits))
            if FP.STATE.recording:
                FP.STATE.records.append((FP.KERNEL, launch))
            self.kernel.run(1, 1, 1, 0, None, b"", 0, 0, 0, a_ptr, b_ptr, d_ptr, width, scale_bits)
        return dst


class _CardEnv:
    device = "cuda:0"
    device_idx = 0

    def __init__(self, monkeypatch):
        from nbxtensor.backend import launcher
        from nbxtensor.backend.runtime import gpu_backend
        from nbxtensor.memory.allocator import DeviceAllocator
        if gpu_backend() is None or DeviceAllocator.device_count() == 0:
            pytest.skip("no GPU card on this host")
        launcher.install()
        FP.install_seams()
        monkeypatch.setattr(replay, "_load_slab_size", lambda _s, _sig: None)
        monkeypatch.setattr(replay, "_store_slab_size", lambda _s, _sig, _own, _others: None)

    def tensor(self, arr: np.ndarray) -> Tensor:
        return Tensor.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to_device(0)

    def axpy(self, a: Tensor, b: Tensor, scale: float = 2.0) -> Tensor:
        if scale == 2.0:
            return (a + a) + b
        return (a * scale) + b


@pytest.fixture(params=[
    pytest.param(_HostEnv, marks=pytest.mark.cardless, id="host"),
    pytest.param(_CardEnv, id="card"),
])
def env(request, monkeypatch):
    return request.param(monkeypatch)


def _to_np(t: Tensor) -> np.ndarray:
    return np.array(t.contiguous().to_host().numpy(), copy=True)


def _assert_no_buf_ref(plan: replay.FrozenPlan, buf: Tensor) -> None:
    lo = buf.data_ptr()
    hi = lo + buf.nbytes()
    for t in list(plan.arena_snapshot) + list(plan.frozen_inputs.values()):
        if isinstance(t, Tensor):
            assert t.storage_root() is not buf
            assert not (lo <= t.data_ptr() < hi), "FrozenPlan must not point into caller buffer"


def _make_whole_seq(env, weight: Tensor, extra_hook=None) -> TritonSequence:
    seq = object.__new__(TritonSequence)
    seq.dag = {"component_name": "thinker.model", "output_tensor_ids": ["t::out"]}
    seq.device_idx = env.device_idx
    seq._is_multi_device = False
    seq._several_cards = False
    seq._num_weights = 1
    seq._num_inputs = 1
    seq._ops = [SimpleNamespace(op_type="aten::add", all_input_slots=(1, 0), output_slots=(2,), op_uid="op0")]
    seq._arena = Arena(3, num_weights=1, num_inputs=1)
    seq._arena[0] = weight
    seq._tid_to_slot = {"t::out": 2}
    seq._replay_state_owners = ()
    seq._the_replayed_weights_are_the_bound_ones = lambda: None

    def _run_direct(skip_kills, pre_op_callback):
        if extra_hook is not None:
            extra_hook(seq)
        seq._arena[2] = env.axpy(seq._arena[1], seq._arena[0], scale=2.0)

    seq._run_single_device = _run_direct
    seq._run_multi_device = _run_direct
    return seq


@pytest.mark.parametrize("batch", [1, 2])
def test_whole_plan_preserves_context_embeds_buffer_across_measure_record_verify_replay(env, monkeypatch, batch):
    rng = np.random.default_rng(42 + batch)
    all_rows = rng.standard_normal((batch, INIT_ROWS + DECODE_STEPS, WIDTH)).astype(np.float32)
    weight_np = rng.standard_normal((batch, 1, WIDTH)).astype(np.float32)
    weight = env.tensor(weight_np)

    ctx_buf = _ContextEmbedsBuffer(env.tensor(all_rows[:, :INIT_ROWS, :]), max_tokens=DECODE_STEPS + 2)
    seq = _make_whole_seq(env, weight)
    sig = ("whole", batch)
    monkeypatch.setattr(replay, "signature", lambda _s: sig)

    try:
        for step in range(DECODE_STEPS):
            row_idx = INIT_ROWS - 1 + step
            seq._arena[1] = ctx_buf.last()
            assert replay.maybe_run(seq, False, None) is True
            got = _to_np(seq._arena[2])
            expected = 2.0 * all_rows[:, row_idx:row_idx + 1, :] + weight_np
            assert got.tobytes() == expected.tobytes(), f"output mismatch at step {step} (row {row_idx})"

            state = seq._replay_plans[sig]
            if step == 0:
                assert isinstance(state, tuple) and state[0] == "MEASURED"
            elif step == 1:
                assert isinstance(state, tuple) and state[0] == "VERIFY"
                _assert_no_buf_ref(state[1], ctx_buf._buf)
            else:
                assert isinstance(state, replay.FrozenPlan)
                _assert_no_buf_ref(state, ctx_buf._buf)

            next_row = INIT_ROWS + step
            if next_row < all_rows.shape[1]:
                ctx_buf.append(env.tensor(all_rows[:, next_row:next_row + 1, :]))

        got_view = _to_np(ctx_buf.view())
        assert got_view.tobytes() == all_rows.tobytes(), "_ContextEmbedsBuffer was mutated by FrozenPlan replay"
    finally:
        replay.retire_sequence_plans(seq)


@pytest.mark.parametrize("batch", [1, 2])
def test_segmented_expert_tail_preserves_caller_views_and_killed_boundary_slot(env, monkeypatch, batch):
    rng = np.random.default_rng(100 + batch)
    all_rows = rng.standard_normal((batch, INIT_ROWS + DECODE_STEPS, WIDTH)).astype(np.float32)
    w0_np = rng.standard_normal((batch, 1, WIDTH)).astype(np.float32)
    w1_np = rng.standard_normal((batch, 1, WIDTH)).astype(np.float32)
    w0, w1 = env.tensor(w0_np), env.tensor(w1_np)

    ctx_buf = _ContextEmbedsBuffer(env.tensor(all_rows[:, :INIT_ROWS, :]), max_tokens=DECODE_STEPS + 2)

    # Arena layout: 0=w0, 1=w1, 2=input(ctx_buf.last()), 3=seg0_out(H), 4=moe_out(EXTRA), 5=tail_out(OUT)
    IN, H, EXTRA, OUT = 2, 3, 4, 5
    segments = [
        ("replay", 0, 1, (), [False, True, True]),
        ("direct", 1, 2, (), [True, False, True]),
        ("tail", 2, 3, (EXTRA,), [True, True, False]),
    ]

    seq = object.__new__(TritonSequence)
    seq.dag = {"component_name": "thinker.model", "output_tensor_ids": ["t::out"]}
    seq.device_idx = env.device_idx
    seq._is_multi_device = False
    seq._several_cards = False
    seq._num_weights = 2
    seq._num_inputs = 1
    seq._ops = [
        SimpleNamespace(op_type="aten::add", all_input_slots=(IN, 0), output_slots=(H,), op_uid="h0"),
        SimpleNamespace(op_type="custom::moe_fused", all_input_slots=(H, 1), output_slots=(EXTRA,), op_uid="m0"),
        SimpleNamespace(op_type="aten::add", all_input_slots=(IN, EXTRA), output_slots=(OUT,), op_uid="t0"),
    ]
    seq._arena = Arena(6, num_weights=2, num_inputs=1)
    seq._arena[0] = w0
    seq._arena[1] = w1
    seq._tid_to_slot = {"t::out": OUT}
    seq._replay_state_owners = ()
    seq._expert_segments = lambda: segments
    seq._the_replayed_weights_are_the_bound_ones = lambda: None

    def _run_direct(skip_kills, pre_op_callback):
        skip = seq._run_skip
        if not skip[0]:
            seq._arena[H] = env.axpy(seq._arena[IN], seq._arena[0], scale=2.0)
        if not skip[1]:
            seq._arena[EXTRA] = env.axpy(seq._arena[H], seq._arena[1], scale=2.0)
        if not skip[2]:
            seq._arena[OUT] = env.axpy(seq._arena[IN], seq._arena[EXTRA], scale=2.0)
            if not skip_kills:
                seq._arena[EXTRA] = None  # simulates kill_slots freeing boundary slot inside tail

    seq._run_single_device = _run_direct
    seq._run_multi_device = _run_direct
    monkeypatch.setattr(replay, "signature", lambda s: ("seg", batch, getattr(s, "_replay_segment", None)))

    try:
        for step in range(DECODE_STEPS):
            row_idx = INIT_ROWS - 1 + step
            seq._arena[IN] = ctx_buf.last()
            seq._run_expert_tail(skip_kills=False, pre_op_callback=None)

            x_np = all_rows[:, row_idx:row_idx + 1, :]
            h_np = 2.0 * x_np + w0_np
            extra_np = 2.0 * h_np + w1_np
            expected = 2.0 * x_np + extra_np
            got = _to_np(seq._arena[OUT])
            assert got.tobytes() == expected.tobytes(), f"segmented output mismatch at step {step} (row {row_idx})"

            if step >= 2:
                seg0_plan = seq._replay_plans[("seg", batch, 0)]
                seg2_plan = seq._replay_plans[("seg", batch, 2)]
                assert isinstance(seg0_plan, replay.FrozenPlan)
                assert isinstance(seg2_plan, replay.FrozenPlan)
                assert seg2_plan.arena_snapshot[EXTRA] is not None, "killed extra_scan boundary slot must stay staged"
                _assert_no_buf_ref(seg0_plan, ctx_buf._buf)
                _assert_no_buf_ref(seg2_plan, ctx_buf._buf)

            next_row = INIT_ROWS + step
            if next_row < all_rows.shape[1]:
                ctx_buf.append(env.tensor(all_rows[:, next_row:next_row + 1, :]))

        got_view = _to_np(ctx_buf.view())
        assert got_view.tobytes() == all_rows.tobytes(), "_ContextEmbedsBuffer mutated in segmented replay"
    finally:
        replay.retire_sequence_plans(seq)


def test_rejected_verify_and_broken_record_leave_caller_buffer_intact_and_retire_plan(env, monkeypatch):
    rng = np.random.default_rng(777)
    all_rows = rng.standard_normal((1, INIT_ROWS + 4, WIDTH)).astype(np.float32)
    weight_np = rng.standard_normal((1, 1, WIDTH)).astype(np.float32)
    weight = env.tensor(weight_np)

    # Part A: plan rejected at VERIFY
    ctx_buf = _ContextEmbedsBuffer(env.tensor(all_rows[:, :INIT_ROWS, :]), max_tokens=6)
    seen_normal_inputs = []
    diverge = {"on": False}

    def _hook_verify(seq):
        seen_normal_inputs.append(seq._arena[1])

    seq = _make_whole_seq(env, weight, extra_hook=_hook_verify)
    orig_run = seq._run_single_device

    def _run_with_verify_divergence(skip_kills, pre_op_callback):
        orig_run(skip_kills, pre_op_callback)
        if diverge["on"]:
            seq._arena[2] = env.axpy(seq._arena[1], seq._arena[0], scale=3.0)

    seq._run_single_device = _run_with_verify_divergence
    seq._run_multi_device = _run_with_verify_divergence
    sig = ("reject_verify",)
    monkeypatch.setattr(replay, "signature", lambda _s: sig)

    try:
        # Step 0: MEASURE (row 3)
        seq._arena[1] = ctx_buf.last()
        assert replay.maybe_run(seq, False, None) is True
        ctx_buf.append(env.tensor(all_rows[:, 4:5, :]))

        # Step 1: RECORD (row 4)
        seq._arena[1] = ctx_buf.last()
        assert replay.maybe_run(seq, False, None) is True
        state = seq._replay_plans[sig]
        assert isinstance(state, tuple) and state[0] == "VERIFY"
        plan = state[1]
        assert len(plan.arena_snapshot) > 0 and len(plan.frozen_inputs) > 0
        ctx_buf.append(env.tensor(all_rows[:, 5:6, :]))

        # Step 2: VERIFY (row 5) with forced divergence on the normal re-run
        seen_normal_inputs.clear()
        caller_view = ctx_buf.last()
        seq._arena[1] = caller_view
        diverge["on"] = True
        assert replay.maybe_run(seq, False, None) is True

        assert seq._replay_plans[sig] == "UNREPLAYABLE"
        assert plan.arena_snapshot == [] and plan.frozen_inputs == {}
        assert len(seen_normal_inputs) == 1 and seen_normal_inputs[0] is caller_view, "VERIFY must restore caller exact input view before _run_normally"
        assert _to_np(ctx_buf.view()).tobytes() == all_rows[:, :6, :].tobytes()
    finally:
        replay.retire_sequence_plans(seq)

    # Part B: broken at RECORD
    ctx_buf2 = _ContextEmbedsBuffer(env.tensor(all_rows[:, :INIT_ROWS, :]), max_tokens=6)
    seen_after_break = []
    break_on_record = {"on": False}

    def _hook_break(seq):
        if break_on_record["on"] and FP.STATE.recording:
            FP.STATE.broken = "D2H memcpy during recording"
        else:
            seen_after_break.append(seq._arena[1])

    seq2 = _make_whole_seq(env, weight, extra_hook=_hook_break)
    sig2 = ("broken_record",)
    monkeypatch.setattr(replay, "signature", lambda _s: sig2)

    try:
        # Step 0: MEASURE (row 3)
        seq2._arena[1] = ctx_buf2.last()
        assert replay.maybe_run(seq2, False, None) is True
        ctx_buf2.append(env.tensor(all_rows[:, 4:5, :]))

        # Step 1: RECORD (row 4) breaks -> _recording_failed runs normal path on restored caller view
        seen_after_break.clear()
        caller_view2 = ctx_buf2.last()
        seq2._arena[1] = caller_view2
        break_on_record["on"] = True
        assert replay.maybe_run(seq2, False, None) is True

        assert seq2._replay_plans[sig2] == "UNREPLAYABLE"
        assert seq2._arena[1] is caller_view2, "broken RECORD must restore caller input view in arena"
        assert _to_np(ctx_buf2.view()).tobytes() == all_rows[:, :5, :].tobytes()
    finally:
        replay.retire_sequence_plans(seq2)
