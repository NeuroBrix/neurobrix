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
