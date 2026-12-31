"""LayerStreamingStrategy evicts non-held segment weights between steps without
destroying `_compiled_seq` / `_triton_seq` or re-reading calibration from disk,
while `uninstall_for_executor` still tears down the compiled sequences at the
end of a request/component.

Covers both the Triton branch (zero Torch, runs in `nbx_notorch` and `nbx_t214`,
CPU-only with zero skips) and the PyTorch branch (runs in `nbx_t214`).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from nbxtensor import DType, Tensor
from nbxtensor import device as nbx_device
from nbxtensor import memory as nbx_memory
from nbxtensor.memory.allocator import DeviceAllocator
from neurobrix import branch_door
from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.triton import replay as triton_replay
from neurobrix.triton.sequence import TritonSequence
from neurobrix.triton.strategies.base import StrategyContext as TritonStrategyContext
from neurobrix.triton.strategies.layer_streaming import (
    LayerStreamingStrategy as TritonLayerStreamingStrategy,
)


def _t(tid: str) -> Dict[str, Any]:
    return {"type": "tensor", "tensor_id": tid}


def _cpu_nbx(arr: np.ndarray) -> Tensor:
    """Create a numpy-backed CPU NBXTensor without touching CUDA."""
    dt = DType.float16 if arr.dtype == np.float16 else DType.float32
    t = Tensor.empty_host(arr.shape, dtype=dt, pinned=False)
    t.host_view()[...] = arr
    return t


def _two_segment_dags(dtype: str = "float32"):
    """Return `(base_dag, seg0_dag, seg1_dag)` for a 2-segment graph:
      seg0: h = input::x + param::seg0.bias
      seg1: y = h * param::seg1.scale
    """
    add_kwargs = {"alpha": {"type": "scalar", "value": 1}}
    base_dag = {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "demo_stream",
        "torch_dtype": dtype,
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["y"],
        "tensors": {
            "input::x": {"tensor_id": "input::x", "shape": [2, 4], "dtype": dtype, "is_parameter": False},
            "param::seg0.bias": {
                "tensor_id": "param::seg0.bias", "shape": [2, 4], "dtype": dtype,
                "is_parameter": True, "weight_name": "seg0.bias",
            },
            "h": {"tensor_id": "h", "shape": [2, 4], "dtype": dtype, "is_parameter": False},
            "param::seg1.scale": {
                "tensor_id": "param::seg1.scale", "shape": [2, 4], "dtype": dtype,
                "is_parameter": True, "weight_name": "seg1.scale",
            },
            "y": {
                "tensor_id": "y", "shape": [2, 4], "dtype": dtype,
                "is_parameter": False, "output_name": "y",
            },
        },
        "ops": {
            "aten.add::0": {
                "op_uid": "aten.add::0",
                "op_type": "aten::add",
                "input_tensor_ids": ["input::x", "param::seg0.bias"],
                "output_tensor_ids": ["h"],
                "attributes": {"args": [_t("input::x"), _t("param::seg0.bias")], "kwargs": add_kwargs},
                "parent_module": "block.0",
            },
            "aten.mul::1": {
                "op_uid": "aten.mul::1",
                "op_type": "aten::mul",
                "input_tensor_ids": ["h", "param::seg1.scale"],
                "output_tensor_ids": ["y"],
                "attributes": {"args": [_t("h"), _t("param::seg1.scale")], "kwargs": {}},
                "parent_module": "block.1",
            },
        },
        "execution_order": ["aten.add::0", "aten.mul::1"],
    }

    seg0_dag = {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "demo_stream",
        "segment_index": 0,
        "torch_dtype": dtype,
        "input_tensor_ids": ["input::x"],
        "segment_input_names": ["x"],
        "output_tensor_ids": ["h"],
        "tensors": {
            "input::x": {"tensor_id": "input::x", "shape": [2, 4], "dtype": dtype, "is_parameter": False},
            "param::seg0.bias": {
                "tensor_id": "param::seg0.bias", "shape": [2, 4], "dtype": dtype,
                "is_parameter": True, "weight_name": "seg0.bias",
            },
            "h": {"tensor_id": "h", "shape": [2, 4], "dtype": dtype, "is_parameter": False},
        },
        "ops": {
            "aten.add::0": dict(base_dag["ops"]["aten.add::0"]),
        },
        "execution_order": ["aten.add::0"],
    }

    seg1_dag = {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "demo_stream",
        "segment_index": 1,
        "torch_dtype": dtype,
        "input_tensor_ids": ["input::h"],
        "segment_input_names": ["h"],
        "output_tensor_ids": ["y"],
        "tensors": {
            "input::h": {"tensor_id": "input::h", "shape": [2, 4], "dtype": dtype, "is_parameter": False},
            "param::seg1.scale": {
                "tensor_id": "param::seg1.scale", "shape": [2, 4], "dtype": dtype,
                "is_parameter": True, "weight_name": "seg1.scale",
            },
            "y": {
                "tensor_id": "y", "shape": [2, 4], "dtype": dtype,
                "is_parameter": False, "output_name": "y",
            },
        },
        "ops": {
            "aten.mul::1": {
                "op_uid": "aten.mul::1",
                "op_type": "aten::mul",
                "input_tensor_ids": ["input::h", "param::seg1.scale"],
                "output_tensor_ids": ["y"],
                "attributes": {"args": [_t("input::h"), _t("param::seg1.scale")], "kwargs": {}},
                "parent_module": "block.1",
            },
        },
        "execution_order": ["aten.mul::1"],
    }

    return base_dag, seg0_dag, seg1_dag


def _build_executor(dag: Dict[str, Any], mode: str, device: str = "cpu", dtype: str = "float32") -> GraphExecutor:
    ex = GraphExecutor(device=device, dtype=dtype, mode=mode, family="llm", vendor="nvidia", arch="volta")
    ex.load_graph_from_dict(dag)
    ex._component_name = "demo_stream"
    return ex


def _install_cpu_triton_harness(monkeypatch, *executors: GraphExecutor) -> List[str]:
    """Allow real TritonSequence compile/bind/run/evict on CPU-only machines (no CUDA)."""
    from nbxtensor import dtype as nbx_dtype
    from nbxtensor.memory import deferred_frees as nbx_df
    from neurobrix.triton.strategies import layer_streaming as triton_ls

    sync_log: List[str] = []
    monkeypatch.setattr(branch_door, "chosen", lambda: "triton")
    fake_profile = SimpleNamespace(devices=[SimpleNamespace(brand="nvidia", architecture="volta")])
    prev_prof = nbx_dtype.compute().hardware_profile
    nbx_dtype.set_compute(hardware_profile=fake_profile, native_bf16=False)
    from nbxtensor.memory import allocator as nbx_alloc
    monkeypatch.setattr(nbx_alloc, "sync_device", lambda *a, **kw: sync_log.append("sync"), raising=False)
    monkeypatch.setattr(nbx_dtype, "has_native_bf16", lambda: False)
    monkeypatch.setattr(triton_ls, "_reset_segment_peak", lambda seg: None)
    monkeypatch.setattr(triton_ls, "_segment_memory_line", lambda seg: "")
    monkeypatch.setattr(nbx_device, "select", lambda idx: None)
    monkeypatch.setattr(nbx_device, "select_for_launch", lambda idx: None)
    monkeypatch.setattr(nbx_device, "synchronize", lambda *a, **kw: sync_log.append("sync"))
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(lambda d: None))
    monkeypatch.setattr(DeviceAllocator, "sync_device", staticmethod(lambda: sync_log.append("sync")))
    monkeypatch.setattr(DeviceAllocator, "device_synchronize", staticmethod(lambda d=0: sync_log.append("sync")))
    monkeypatch.setattr(nbx_df, "sync_devices_of", lambda tensors: sync_log.append("sync"))

    def _cpu_add(a: Tensor, b: Tensor, alpha: Any = 1):
        res = a.host_view().astype(np.float32) + float(alpha) * b.host_view().astype(np.float32)
        out_dt = np.float32 if (a.nbx_dtype == DType.float32 or b.nbx_dtype == DType.float32) else np.float16
        return _cpu_nbx(res.astype(out_dt))

    def _cpu_mul(a: Tensor, b: Tensor):
        res = a.host_view().astype(np.float32) * b.host_view().astype(np.float32)
        out_dt = np.float32 if (a.nbx_dtype == DType.float32 or b.nbx_dtype == DType.float32) else np.float16
        return _cpu_nbx(res.astype(out_dt))

    for ex in executors:
        ex.register_triton_interceptors({"aten::add": _cpu_add, "aten::mul": _cpu_mul})
    return sync_log


def test_triton_layer_streaming_preserves_compiled_sequence_and_retires_replay(monkeypatch):
    base_dag, seg0_dag, seg1_dag = _two_segment_dags("float32")
    base = _build_executor(base_dag, mode="triton", device="cpu", dtype="float32")
    seg0 = _build_executor(seg0_dag, mode="triton", device="cpu", dtype="float32")
    seg1 = _build_executor(seg1_dag, mode="triton", device="cpu", dtype="float32")
    sync_log = _install_cpu_triton_harness(monkeypatch, seg0, seg1)

    # Track compile() and precision_contract(at_compile=True) calls without replacing them.
    compile_calls: List[int] = []
    orig_compile = TritonSequence.compile

    def spy_compile(self_seq):
        compile_calls.append(id(self_seq))
        return orig_compile(self_seq)

    monkeypatch.setattr(TritonSequence, "compile", spy_compile)

    pc_calls: List[int] = []
    orig_pc = GraphExecutor.precision_contract

    def spy_pc(self_ex, *args, **kwargs):
        if kwargs.get("at_compile"):
            pc_calls.append(id(self_ex))
        return orig_pc(self_ex, *args, **kwargs)

    monkeypatch.setattr(GraphExecutor, "precision_contract", spy_pc)

    # Track release_store (device sync + slot drop) and retire_sequence_plans order.
    events: List[tuple] = []
    orig_release_store = nbx_memory.release_store

    def spy_release_store(store):
        events.append(("release_store", id(store)))
        return orig_release_store(store)

    monkeypatch.setattr(nbx_memory, "release_store", spy_release_store)

    orig_retire = triton_replay.retire_sequence_plans

    def spy_retire(seq):
        n = orig_retire(seq)
        events.append(("retire_plans", id(seq), n))
        return n

    monkeypatch.setattr(triton_replay, "retire_sequence_plans", spy_retire)

    # Distinct weight values per step to prove fresh weights are actually rebound on steps 2 & 3
    # (never replaying stale pointers or stale values).
    step_weights = [
        (np.full((2, 4), 1.0, dtype=np.float32), np.full((2, 4), 2.0, dtype=np.float32)),
        (np.full((2, 4), 3.0, dtype=np.float32), np.full((2, 4), 4.0, dtype=np.float32)),
        (np.full((2, 4), 5.0, dtype=np.float32), np.full((2, 4), 0.5, dtype=np.float32)),
    ]
    step_idx = {"i": 0}

    def _attach_loader(seg: GraphExecutor, weight_name: str, slot_idx: int):
        def fake_load_weights(nbx_path, component, **kwargs):
            arr = step_weights[step_idx["i"]][slot_idx].copy()
            seg._weights = {weight_name: _cpu_nbx(arr)}
            seg._weights_loaded = True
            seg._weights_bound = False

        seg.load_weights = fake_load_weights

    _attach_loader(seg0, "seg0.bias", 0)
    _attach_loader(seg1, "seg1.scale", 1)

    ctx = TritonStrategyContext(
        strategy_name="layer_streaming",
        allocations={"demo_stream": {"strategy": "layer_streaming", "device": "cpu"}},
        runtime_package=SimpleNamespace(cache_path="/fake/demo.nbx"),
        layer_segments={"demo_stream": [seg0_dag, seg1_dag]},
        layer_resident={"demo_stream": []},
    )
    strat = TritonLayerStreamingStrategy(ctx, "layer_streaming")
    strat._installed_pieces["demo_stream"] = [seg0, seg1]

    seq0_ids: List[int] = []
    seq1_ids: List[int] = []

    for s in range(3):
        step_idx["i"] = s
        x_np = np.arange(8, dtype=np.float32).reshape(2, 4) + float(s * 10)
        x_t = _cpu_nbx(x_np)

        # Before step 2, plant a fake frozen replay plan on seg0._triton_seq and verify
        # would_replay sees it, then verify evict_weights() retires it cleanly so step 2
        # rebinds fresh weights instead of replaying stale pointers.
        if s == 1:
            # Plant a real FrozenPlan instance keyed by the sequence signature (with
            # interceptors temporarily cleared so signature() returns a live key),
            # verify would_replay() sees it, then verify evict_weights() retires it
            # and clears _deferred_weight_bind so step 2 must rebind fresh weights.
            sig = ("sig_step1",)
            slab_retired = []
            fake_slab = SimpleNamespace(dev_idx=0, size=0, allocs=set(), retire=lambda: slab_retired.append(True))
            fake_plan = object.__new__(triton_replay.FrozenPlan)
            fake_plan.slab = fake_slab
            fake_plan.other_slabs = {}
            fake_plan.graph = None
            fake_plan.arena_snapshot = []
            fake_plan.frozen_inputs = {}
            seg0._triton_seq._replay_plans = {sig: fake_plan}
            seg0._triton_seq._deferred_weight_bind = {"stale": "weights"}
            orig_sig = triton_replay.signature
            monkeypatch.setattr(triton_replay, "signature", lambda _s: sig)
            try:
                assert triton_replay.would_replay(seg0._triton_seq, None) is True
                seg0.unload_weights(keep_compiled=True)
                assert slab_retired == [True]
                assert not seg0._triton_seq.__dict__.get("_replay_plans")
                assert triton_replay.would_replay(seg0._triton_seq, None) is False
                assert seg0._triton_seq._deferred_weight_bind is None
            finally:
                monkeypatch.setattr(triton_replay, "signature", orig_sig)

        out = strat._run_pieces("demo_stream", base, [seg0, seg1], {"x": x_t})
        expected = (x_np + step_weights[s][0]) * step_weights[s][1]
        np.testing.assert_allclose(out["y"].host_view(), expected, rtol=0, atol=0)

        # Both non-held segments must have evicted their weights & arena slots
        # while preserving their compiled TritonSequence.
        for seg, seq_ids in ((seg0, seq0_ids), (seg1, seq1_ids)):
            assert len(seg._weights) == 0
            assert seg._weights_loaded is False
            assert seg._weights_bound is False
            assert seg._fp32_constants_bound is False
            assert seg._ctx is None
            assert seg._resolver is None
            assert seg._weight_map_held is None
            assert seg._triton_seq is not None
            assert getattr(seg._triton_seq, "_deferred_weight_bind", None) is None
            assert all(slot is None for slot in seg._triton_seq.slot_store._slots)
            assert not seg._triton_seq.__dict__.get("_replay_plans")
            seq_ids.append(id(seg._triton_seq))

    # Same compiled TritonSequence across all 3 steps; compile & precision_contract once per segment.
    assert len(set(seq0_ids)) == 1
    assert len(set(seq1_ids)) == 1
    assert len(compile_calls) == 2
    assert len(pc_calls) == 2
    assert any(ev[0] == "release_store" for ev in events)
    assert any(ev[0] == "retire_plans" for ev in events)
    assert len(sync_log) >= 6  # device synchronized before dropping Triton slots on every eviction

    # End-of-request teardown via uninstall_for_executor MUST destroy _triton_seq
    # even though non-held segments already have _weights_loaded == False.
    strat.uninstall_for_executor("demo_stream", base)
    assert seg0._triton_seq is None
    assert seg1._triton_seq is None


def test_triton_evict_weights_rebinds_fp32_constants_without_recompiling(monkeypatch):
    """After evict_weights(), `_fp32_pre_bind` is dropped, `_fp32_bound_names` is kept,
    and the next run re-promotes the freshly loaded fp16 constants to fp32 before
    bind_weights without calling compile() or precision_contract(at_compile=True)."""
    _, seg0_dag, _ = _two_segment_dags("float16")
    ex = _build_executor(seg0_dag, mode="triton", device="cpu", dtype="float16")
    _install_cpu_triton_harness(monkeypatch, ex)

    pc_calls = 0

    def spy_pc(self_ex, *args, **kwargs):
        nonlocal pc_calls
        if kwargs.get("at_compile"):
            pc_calls += 1
        return (False, frozenset({"aten.add::0"}), frozenset())

    monkeypatch.setattr(GraphExecutor, "precision_contract", spy_pc)

    compile_calls = 0
    orig_compile = TritonSequence.compile

    def spy_compile(self_seq):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(self_seq)

    monkeypatch.setattr(TritonSequence, "compile", spy_compile)

    # On CPU tests `w.is_cpu` is True, which `_bind_fp32_constants` skips for host tensors;
    # simulate a device fp16 weight promotion on CPU by temporarily exposing is_cpu=False
    # and a CPU-backed `.to(DType.float32)` inside `_bind_fp32_constants`.
    from neurobrix.triton.core.runtime import graph_executor_triton as get_mod

    promoted_calls: List[tuple] = []
    orig_bind = get_mod._bind_fp32_constants

    def spy_bind(self_ex, narrow=None, islands=None, names=None):
        promoted_calls.append((narrow, islands, names))
        orig_is_cpu = Tensor.is_cpu
        orig_to = Tensor.to
        monkeypatch.setattr(Tensor, "is_cpu", property(lambda _s: False))
        monkeypatch.setattr(
            Tensor,
            "to",
            lambda self_t, dt: _cpu_nbx(self_t.host_view().astype(np.float32))
            if dt == DType.float32
            else orig_to(self_t, dt),
        )
        try:
            return orig_bind(self_ex, narrow=narrow, islands=islands, names=names)
        finally:
            monkeypatch.setattr(Tensor, "is_cpu", orig_is_cpu)
            monkeypatch.setattr(Tensor, "to", orig_to)

    monkeypatch.setattr(get_mod, "_bind_fp32_constants", spy_bind)
    monkeypatch.setattr(get_mod, "bind_fp32_constants", spy_bind)

    seq_first = None
    for step, bias_val in enumerate((1.5, 2.5, 3.5)):
        ex._weights = {
            "seg0.bias": _cpu_nbx(np.full((2, 4), bias_val, dtype=np.float16)),
        }
        ex._weights_loaded = True
        x_np = np.full((2, 4), 2.0, dtype=np.float16)
        out = ex.run({"x": _cpu_nbx(x_np)})
        assert ex._weights["seg0.bias"].nbx_dtype == DType.float32
        assert ex._fp32_constants_bound is True
        np.testing.assert_allclose(
            out["h"].host_view().astype(np.float32),
            np.full((2, 4), 2.0 + bias_val, dtype=np.float32),
            rtol=1e-3,
            atol=1e-3,
        )
        if step == 0:
            seq_first = ex._triton_seq
            assert ex._fp32_bound_names == frozenset({"seg0.bias"})
        else:
            assert ex._triton_seq is seq_first

        ex.unload_weights(keep_compiled=True)
        assert "_fp32_pre_bind" not in ex.__dict__
        assert ex._fp32_bound_names == frozenset({"seg0.bias"})
        assert ex._fp32_constants_bound is False
        assert ex._triton_seq is seq_first

    assert pc_calls == 1
    assert compile_calls == 1
    assert len(promoted_calls) == 3
    # Steps 2 and 3 re-promoted using the saved `_fp32_bound_names` without re-deriving contract.
    assert promoted_calls[1][2] == frozenset({"seg0.bias"})
    assert promoted_calls[2][2] == frozenset({"seg0.bias"})

    # Persistent flag must prevent eviction.
    ex._weights = {"seg0.bias": _cpu_nbx(np.ones((2, 4), dtype=np.float16))}
    ex._weights_loaded = True
    ex._persistent = True
    ex.unload_weights(keep_compiled=True)
    assert ex._weights_loaded is True
    assert len(ex._weights) == 1
    assert ex._triton_seq is seq_first


def test_pytorch_layer_streaming_preserves_compiled_sequence(monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    from neurobrix.pytorch.strategies.base import StrategyContext as TorchStrategyContext
    from neurobrix.pytorch.strategies.layer_streaming import (
        LayerStreamingStrategy as TorchLayerStreamingStrategy,
    )

    pc_calls: List[int] = []
    orig_pc = GraphExecutor.precision_contract

    def spy_pc(self_ex, *args, **kwargs):
        pc_calls.append(id(self_ex))
        return orig_pc(self_ex, *args, **kwargs)

    monkeypatch.setattr(GraphExecutor, "precision_contract", spy_pc)

    base_dag, seg0_dag, seg1_dag = _two_segment_dags("float32")
    base = _build_executor(base_dag, mode="compiled", device="cpu", dtype="float32")
    seg0 = _build_executor(seg0_dag, mode="compiled", device="cpu", dtype="float32")
    seg1 = _build_executor(seg1_dag, mode="compiled", device="cpu", dtype="float32")
    pc_after_init = len(pc_calls)

    compile_calls: List[int] = []
    orig_compile = CompiledSequence.compile

    def spy_compile(self_seq):
        compile_calls.append(id(self_seq))
        return orig_compile(self_seq)

    monkeypatch.setattr(CompiledSequence, "compile", spy_compile)

    step_weights = [
        (torch.full((2, 4), 1.0, dtype=torch.float32), torch.full((2, 4), 2.0, dtype=torch.float32)),
        (torch.full((2, 4), 3.0, dtype=torch.float32), torch.full((2, 4), 4.0, dtype=torch.float32)),
        (torch.full((2, 4), 5.0, dtype=torch.float32), torch.full((2, 4), 0.5, dtype=torch.float32)),
    ]
    step_idx = {"i": 0}

    def _attach_loader(seg: GraphExecutor, weight_name: str, slot_idx: int):
        def fake_load_weights(nbx_path, component, **kwargs):
            seg._weights = {weight_name: step_weights[step_idx["i"]][slot_idx].clone()}
            seg._weights_loaded = True
            seg._weights_bound = False

        seg.load_weights = fake_load_weights

    _attach_loader(seg0, "seg0.bias", 0)
    _attach_loader(seg1, "seg1.scale", 1)

    ctx = TorchStrategyContext(
        strategy_name="layer_streaming",
        allocations={"demo_stream": {"strategy": "layer_streaming", "device": "cpu"}},
        runtime_package=SimpleNamespace(cache_path="/fake/demo.nbx"),
        layer_segments={"demo_stream": [seg0_dag, seg1_dag]},
        layer_resident={"demo_stream": []},
    )
    strat = TorchLayerStreamingStrategy(ctx, "layer_streaming")
    strat._installed_pieces["demo_stream"] = [seg0, seg1]

    seq0_ids: List[int] = []
    seq1_ids: List[int] = []

    for s in range(3):
        step_idx["i"] = s
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4) + float(s * 10)
        out = strat._run_pieces("demo_stream", base, [seg0, seg1], {"x": x})
        expected = (x + step_weights[s][0]) * step_weights[s][1]
        assert torch.equal(out["y"], expected)

        for seg, seq_ids in ((seg0, seq0_ids), (seg1, seq1_ids)):
            assert len(seg._weights) == 0
            assert seg._weights_loaded is False
            assert seg._weights_bound is False
            assert seg._ctx is None
            assert seg._resolver is None
            assert seg._weight_map_held is None
            assert seg._compiled_seq is not None
            assert seg._compiled_seq._weights_placed is None
            assert all(slot is None for slot in seg._compiled_seq._arena.memory)
            seq_ids.append(id(seg._compiled_seq))

    assert len(set(seq0_ids)) == 1
    assert len(set(seq1_ids)) == 1
    assert len(compile_calls) == 2
    assert len(pc_calls) == pc_after_init  # never re-read across steps 1..3

    # Persistent flag must prevent eviction on PyTorch too.
    seg0._weights = {"seg0.bias": torch.ones((2, 4), dtype=torch.float32)}
    seg0._weights_loaded = True
    seg0._persistent = True
    seg0.unload_weights(keep_compiled=True)
    assert seg0._weights_loaded is True
    assert len(seg0._weights) == 1
    seg0._persistent = False
    seg0.unload_weights(keep_compiled=True)
    assert seg0._weights_loaded is False
    assert seg0._compiled_seq is not None

    # End-of-request teardown via uninstall_for_executor destroys _compiled_seq.
    strat.uninstall_for_executor("demo_stream", base)
    assert seg0._compiled_seq is None
    assert seg1._compiled_seq is None


def test_release_triton_weights_calls_release_store_before_retire_sequence_plans(monkeypatch):
    """QA #4017 point 2 mutant killer: release_triton_weights MUST call
    nbxtensor.memory.release_store BEFORE retire_sequence_plans."""
    from neurobrix.triton.core.runtime import graph_executor_triton as _get

    events: List[str] = []
    monkeypatch.setattr(_get._nbx_memory, "release_store", lambda store: events.append("release_store"))
    monkeypatch.setattr(triton_replay, "retire_sequence_plans", lambda seq: events.append("retire_sequence_plans"))

    fake_seq = SimpleNamespace(
        slot_store=object(),
        _deferred_weight_bind=object(),
        _const_fold_sig="sig1",
        _bound_sig="sig2",
    )
    fake_ex = SimpleNamespace(_triton_seq=fake_seq)
    _get.release_triton_weights(fake_ex)

    assert events == ["release_store", "retire_sequence_plans"]
    assert fake_seq._deferred_weight_bind is None
    assert fake_seq._const_fold_sig is None
    assert fake_seq._bound_sig is None


def _chunked_norm_and_contraction_dag(dtype: str = "float32") -> Dict[str, Any]:
    """Minimal DAG for ChunkedPiece containing:
      1) aten::native_group_norm over [1, 4, s0, 2] (group=2) -> _norm_stats read on every step
      2) operator::getitem(gn, 0)
      3) aten::add(norm_out, param::w) -> [1, 4, s0, 2]
      4) aten::sum(added, [2], False) -> [1, 4, 2] (contraction over s0 -> _settle_sums + pin_fp32_ops)
    """
    s0 = {"type": "symbol", "id": "s0"}
    hw = {"type": "mul", "left": s0, "right": 2}
    tensors = {
        "input::x": {
            "shape": [1, 4, 4, 2],
            "symbolic_shape": {"dims": [1, 4, s0, 2]},
            "dtype": dtype,
        },
        "param::gn.weight": {"shape": [4], "dtype": dtype, "is_parameter": True, "weight_name": "gn.weight"},
        "param::gn.bias": {"shape": [4], "dtype": dtype, "is_parameter": True, "weight_name": "gn.bias"},
        "param::w": {"shape": [1, 4, 1, 2], "dtype": dtype, "is_parameter": True, "weight_name": "w"},
        "t::gn_out": {"shape": [1, 4, 4, 2], "symbolic_shape": {"dims": [1, 4, s0, 2]}, "dtype": dtype},
        "t::gn_mean": {"shape": [1, 2], "symbolic_shape": {"dims": [1, 2]}, "dtype": "float32"},
        "t::gn_rstd": {"shape": [1, 2], "symbolic_shape": {"dims": [1, 2]}, "dtype": "float32"},
        "t::added": {"shape": [1, 4, 4, 2], "symbolic_shape": {"dims": [1, 4, s0, 2]}, "dtype": dtype},
        "t::summed": {"shape": [1, 4, 2], "symbolic_shape": {"dims": [1, 4, 2]}, "dtype": dtype, "is_output": True},
    }
    ops = {
        "aten.native_group_norm::0": {
            "op_uid": "aten.native_group_norm::0",
            "op_type": "aten::native_group_norm",
            "input_tensor_ids": ["input::x", "param::gn.weight", "param::gn.bias"],
            "output_tensor_ids": ["t::gn_out", "t::gn_mean", "t::gn_rstd"],
            "attributes": {
                "args": [
                    _t("input::x"),
                    _t("param::gn.weight"),
                    _t("param::gn.bias"),
                    {"type": "scalar", "value": 1},
                    {"type": "scalar", "value": 4},
                    {"type": "expr", "value": hw},
                    {"type": "scalar", "value": 2},
                    {"type": "scalar", "value": 1e-5},
                ],
                "kwargs": {},
            },
        },
        "aten.add::0": {
            "op_uid": "aten.add::0",
            "op_type": "aten::add",
            "input_tensor_ids": ["t::gn_out", "param::w"],
            "output_tensor_ids": ["t::added"],
            "attributes": {"args": [_t("t::gn_out"), _t("param::w")], "kwargs": {"alpha": {"type": "scalar", "value": 1}}},
        },
        "aten.sum::0": {
            "op_uid": "aten.sum::0",
            "op_type": "aten::sum",
            "input_tensor_ids": ["t::added"],
            "output_tensor_ids": ["t::summed"],
            "attributes": {
                "args": [
                    _t("t::added"),
                    {"type": "list", "value": [2]},
                    {"type": "scalar", "value": False},
                ],
                "kwargs": {},
            },
        },
    }
    order = ["aten.native_group_norm::0", "aten.add::0", "aten.sum::0"]
    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "demo_chunked",
        "segment_index": 0,
        "segment_input_names": ["x"],
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["t::summed"],
        "symbolic_context": {
            "symbols": {
                "s0": {"source": "input::x::dim_2", "example_value": 4},
            },
            "expressions": {},
        },
    }


def test_triton_chunked_piece_preserves_compiled_passes_across_steps_and_recompiles_on_pin_change(monkeypatch):
    """Part 2 + Amendment D (Triton, CPU-only, runs in nbx_notorch and nbx_t214 with zero skips):
    - ChunkedPiece keeps compiled pass sequences across steps via _evict_piece_weights(piece)
      (zero recompilation when nothing changes).
    - Changing step length so _settle_sums flips fp32 pins triggers clean recompilation.
    - GroupNorm statistics are recomputed per step; every step's output equals a freshly
      recompiled ChunkedPiece.
    - Full piece.unload_weights() destroys all compiled sequences.
    """
    from neurobrix.triton.strategies import chunked_piece as triton_cp
    from neurobrix.triton.strategies.chunked_piece import ChunkedPiece as TritonChunkedPiece
    from neurobrix.triton.strategies.layer_streaming import _evict_piece_weights as triton_evict
    triton_slices = triton_cp._axis_slices

    _install_cpu_triton_harness(monkeypatch)
    monkeypatch.setattr("neurobrix.triton.strategies.chunked_piece.to_device", lambda v, dev: v)

    def _cpu_take_slice(x: Tensor, axis: int, total: int, inner: Any, start: int, length: int) -> Tensor:
        arr = x.host_view()
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(start, start + length)
        return _cpu_nbx(np.ascontiguousarray(arr[tuple(sl)]))

    def _cpu_accumulate(acc: Any, part: Tensor, dtype: DType) -> Tensor:
        p_arr = part.host_view().astype(np.float32)
        if acc is None:
            return _cpu_nbx(p_arr.copy())
        return _cpu_nbx((acc.host_view().astype(np.float32) + p_arr).astype(np.float32))

    def _cpu_store(val: Tensor, dtype: DType) -> Tensor:
        np_dt = np.float16 if dtype == DType.float16 else np.float32
        return _cpu_nbx(val.host_view().astype(np_dt))

    monkeypatch.setattr(triton_slices, "take_slice", _cpu_take_slice)
    monkeypatch.setattr(triton_slices, "accumulate", _cpu_accumulate)
    monkeypatch.setattr(triton_slices, "store", _cpu_store)

    def _cpu_norm_stats(x: Tensor, groups: int, eps: float):
        arr = x.host_view().astype(np.float32)
        n = arr.shape[0]
        g_arr = arr.reshape(n, groups, -1)
        mean = g_arr.mean(axis=-1)
        var = g_arr.var(axis=-1)
        rstd = 1.0 / np.sqrt(var + float(eps))
        return _cpu_nbx(mean.astype(np.float32)), _cpu_nbx(rstd.astype(np.float32))

    def _cpu_group_norm_apply(x: Tensor, weight: Tensor, bias: Tensor, groups: int, mean: Tensor, rstd: Tensor):
        arr = x.host_view().astype(np.float32)
        n, c = arr.shape[0], arr.shape[1]
        rest = arr.shape[2:]
        m = mean.host_view().reshape(n, groups, 1, *([1] * len(rest)))
        r = rstd.host_view().reshape(n, groups, 1, *([1] * len(rest)))
        g_arr = arr.reshape(n, groups, c // groups, *rest)
        normed = ((g_arr - m) * r).reshape(arr.shape)
        w = weight.host_view().astype(np.float32).reshape(1, c, *([1] * len(rest)))
        b = bias.host_view().astype(np.float32).reshape(1, c, *([1] * len(rest)))
        out = (normed * w + b).astype(np.float32)
        return (_cpu_nbx(out), mean, rstd)

    def _cpu_add(a: Tensor, b: Tensor, alpha: Any = 1):
        res = a.host_view().astype(np.float32) + float(alpha) * b.host_view().astype(np.float32)
        return _cpu_nbx(res.astype(np.float32))

    def _cpu_sum(x: Tensor, dim: Any = None, keepdim: bool = False):
        axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
        res = x.host_view().astype(np.float32).sum(axis=axis, keepdims=bool(keepdim))
        return _cpu_nbx(np.ascontiguousarray(res, dtype=np.float32))

    monkeypatch.setattr("neurobrix.triton.strategies.chunked_piece.norm_statistics", _cpu_norm_stats)
    monkeypatch.setattr("neurobrix.triton.strategies.chunked_piece.group_norm_apply", _cpu_group_norm_apply)

    dag = _chunked_norm_and_contraction_dag("float32")
    chunk = {
        "symbol": "s0",
        "slice": 4,
        "unit": 1,
        "first_op": "aten.native_group_norm::0",
        "last_op": "aten.sum::0",
        "passes": 1,
    }

    rng = np.random.default_rng(42)
    step_weights = [
        {
            "gn.weight": rng.standard_normal(4).astype(np.float32),
            "gn.bias": rng.standard_normal(4).astype(np.float32),
            "w": rng.standard_normal((1, 4, 1, 2)).astype(np.float32),
        }
        for _ in range(3)
    ]
    step_inputs = [
        rng.standard_normal((1, 4, 8, 2)).astype(np.float32),  # step 0: s0=8, slice=4 -> rows=4 -> stored float16 -> pin
        rng.standard_normal((1, 4, 8, 2)).astype(np.float32),  # step 1: s0=8, slice=4 -> rows=4 -> same pins -> 0 recompile
        rng.standard_normal((1, 4, 2, 2)).astype(np.float32),  # step 2: s0=2, slice=4 -> rows=2 -> stored float32 -> unpin -> recompile
    ]
    current_step = {"i": 0}

    def _make_piece():
        holder = _build_executor(dag, mode="triton", device="cpu", dtype="float32")

        def _holder_load(nbx_path, component, **kwargs):
            w = step_weights[current_step["i"]]
            holder._weights = {k: _cpu_nbx(v.copy()) for k, v in w.items()}
            holder._weights_loaded = True
            holder._weights_bound = False

        holder.load_weights = _holder_load

        def make_pass(sub_dag, lender):
            ex = _build_executor(sub_dag, mode="triton", device="cpu", dtype="float32")
            ex._contract_from = lender
            ex.register_triton_interceptors({"aten::add": _cpu_add, "aten::sum": _cpu_sum})

            def _pass_load(nbx_path, component, **kwargs):
                ex._weights = dict(lender._weights)
                ex._weights_loaded = True
                ex._weights_bound = False

            def _stored_dtypes(shape_of, seams):
                rows = shape_of("t::added")[2]
                return {"t::summed": DType.float16 if rows > 2 else DType.float32}

            ex.load_weights = _pass_load
            ex.stored_dtypes = _stored_dtypes
            ex.accumulation_dtype = lambda dt: DType.float32
            return ex

        return TritonChunkedPiece(dag, holder, chunk, make_pass)

    compile_log: List[int] = []
    orig_compile = TritonSequence.compile

    def spy_compile(self_seq):
        compile_log.append(id(self_seq))
        return orig_compile(self_seq)

    monkeypatch.setattr(TritonSequence, "compile", spy_compile)

    piece = _make_piece()
    compile_counts: List[int] = []
    pass_seqs: List[Any] = []  # held: a freed address would be handed out again

    for s in range(3):
        current_step["i"] = s
        before = len(compile_log)
        piece.load_weights("/fake/demo.nbx", "demo_chunked")
        out = piece.run({"x": _cpu_nbx(step_inputs[s])})
        triton_evict(piece)
        compile_counts.append(len(compile_log) - before)

        assert piece._loaded is False
        assert piece._last_run == {}
        assert piece._passes is not None and len(piece._passes) == 1
        pass_ex = piece._passes[0]
        assert pass_ex._triton_seq is not None
        assert len(pass_ex._weights) == 0
        pass_seqs.append(pass_ex._triton_seq)

        # Reference: fresh piece compiled from scratch on this step.
        ref_piece = _make_piece()
        ref_piece.load_weights("/fake/demo.nbx", "demo_chunked")
        ref_out = ref_piece.run({"x": _cpu_nbx(step_inputs[s])})
        ref_piece.unload_weights()

        assert out["t::summed"].nbx_dtype == ref_out["t::summed"].nbx_dtype
        np.testing.assert_allclose(
            out["t::summed"].host_view().astype(np.float32),
            ref_out["t::summed"].host_view().astype(np.float32),
            atol=1e-5,
            rtol=1e-5,
        )

    # Step 0 compiled once; Step 1 reused the exact same compiled sequence (0 recompiles);
    # Step 2 changed fp32 pins so TritonSequence was dropped and recompiled.
    assert compile_counts == [1, 0, 1]
    assert pass_seqs[0] is pass_seqs[1]
    assert pass_seqs[2] is not pass_seqs[1]

    # End-of-request teardown destroys all compiled sequences.
    piece.unload_weights()
    assert piece._passes[0]._triton_seq is None
    assert getattr(piece._holder, "_triton_seq", None) is None


def test_pytorch_chunked_piece_preserves_compiled_passes_across_steps_and_recompiles_on_pin_change(monkeypatch):
    """Part 2 + Amendment D (PyTorch, CPU-only):
    - ChunkedPiece keeps CompiledSequence across steps via _evict_piece_weights(piece)
      (zero recompilation when nothing changes).
    - Changing step length so _settle_sums flips fp32 pins triggers clean recompilation.
    - GroupNorm statistics are recomputed per step; every step's output equals a freshly
      recompiled ChunkedPiece.
    - Full piece.unload_weights() destroys all compiled sequences.
    """
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    from neurobrix.pytorch.strategies.chunked_piece import ChunkedPiece as TorchChunkedPiece
    from neurobrix.pytorch.strategies.layer_streaming import _evict_piece_weights as torch_evict

    dag = _chunked_norm_and_contraction_dag("float32")
    chunk = {
        "symbol": "s0",
        "slice": 4,
        "unit": 1,
        "first_op": "aten.native_group_norm::0",
        "last_op": "aten.sum::0",
        "passes": 1,
    }

    g = torch.Generator().manual_seed(42)
    step_weights = [
        {
            "gn.weight": torch.randn(4, generator=g, dtype=torch.float32),
            "gn.bias": torch.randn(4, generator=g, dtype=torch.float32),
            "w": torch.randn(1, 4, 1, 2, generator=g, dtype=torch.float32),
        }
        for _ in range(3)
    ]
    step_inputs = [
        torch.randn(1, 4, 8, 2, generator=g, dtype=torch.float32),  # step 0: s0=8, slice=4 -> rows=4 -> stored float16 -> pin
        torch.randn(1, 4, 8, 2, generator=g, dtype=torch.float32),  # step 1: s0=8, slice=4 -> rows=4 -> same pins -> 0 recompile
        torch.randn(1, 4, 2, 2, generator=g, dtype=torch.float32),  # step 2: s0=2, slice=4 -> rows=2 -> stored float32 -> unpin -> recompile
    ]
    current_step = {"i": 0}

    def _make_piece():
        holder = _build_executor(dag, mode="compiled", device="cpu", dtype="float32")

        def _holder_load(nbx_path, component, **kwargs):
            w = step_weights[current_step["i"]]
            holder._weights = {k: v.clone() for k, v in w.items()}
            holder._weights_loaded = True
            holder._weights_bound = False

        holder.load_weights = _holder_load

        def make_pass(sub_dag, lender):
            ex = _build_executor(sub_dag, mode="compiled", device="cpu", dtype="float32")
            ex._contract_from = lender

            def _pass_load(nbx_path, component, **kwargs):
                ex._weights = dict(lender._weights)
                ex._weights_loaded = True
                ex._weights_bound = False

            def _stored_dtypes(shape_of, seams):
                rows = shape_of("t::added")[2]
                return {"t::summed": torch.float16 if rows > 2 else torch.float32}

            ex.load_weights = _pass_load
            ex.stored_dtypes = _stored_dtypes
            ex.accumulation_dtype = lambda dt: torch.float32
            return ex

        return TorchChunkedPiece(dag, holder, chunk, make_pass)

    piece = _make_piece()
    compile_counts: List[int] = []
    pass_seqs: List[Any] = []  # held: a freed address would be handed out again
    orig_compile = CompiledSequence.compile
    compile_log: List[int] = []

    def spy_compile(self_seq):
        compile_log.append(id(self_seq))
        return orig_compile(self_seq)

    monkeypatch.setattr(CompiledSequence, "compile", spy_compile)

    for s in range(3):
        current_step["i"] = s
        before = len(compile_log)
        piece.load_weights("/fake/demo.nbx", "demo_chunked")
        out = piece.run({"x": step_inputs[s]})
        torch_evict(piece)
        compile_counts.append(len(compile_log) - before)

        assert piece._loaded is False
        assert piece._last_run == {}
        assert piece._passes is not None and len(piece._passes) == 1
        pass_ex = piece._passes[0]
        assert pass_ex._compiled_seq is not None
        assert len(pass_ex._weights) == 0
        pass_seqs.append(pass_ex._compiled_seq)

        # Reference: fresh piece compiled from scratch on this step.
        ref_piece = _make_piece()
        ref_piece.load_weights("/fake/demo.nbx", "demo_chunked")
        ref_out = ref_piece.run({"x": step_inputs[s]})
        ref_piece.unload_weights()

        assert out["t::summed"].dtype == ref_out["t::summed"].dtype
        assert torch.allclose(out["t::summed"].float(), ref_out["t::summed"].float(), atol=1e-5, rtol=1e-5)

    # Step 0 compiled once; Step 1 did ZERO recompilation and kept the same CompiledSequence;
    # Step 2 changed fp32 pins so CompiledSequence recompiled.
    assert compile_counts == [1, 0, 1]
    assert pass_seqs[0] is pass_seqs[1]
    assert pass_seqs[2] is not pass_seqs[1]

    # End-of-request teardown destroys all compiled sequences.
    piece.unload_weights()
    assert piece._passes[0]._compiled_seq is None
    assert piece._holder._compiled_seq is None
