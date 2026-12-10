"""Unit tests for triton/strategies fixes (task 2401)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from neurobrix.triton.strategies.base import StrategyContext, TritonStrategy
from neurobrix.triton.strategies.cpu_execution import CPUExecutionStrategy
from neurobrix.triton.strategies.layer_streaming import (
    LayerStreamingStrategy,
    _weights_bytes,
)
from neurobrix.triton.strategies.shared_steps import (
    ComponentPlacementSteps,
    unload_sharded_weights,
)
from neurobrix.triton.strategies.single_gpu import SingleGPUStrategy
from neurobrix.triton.strategies.zero3 import Zero3Strategy


class _DummyPublicTensor:
    """Tensor double exposing only public .device.kind, .nbytes(), .to_device."""

    def __init__(self, kind: str = "cpu", nbytes: int = 1024):
        self.device = SimpleNamespace(kind=kind)
        self._nbytes = nbytes

    def nbytes(self) -> int:
        return self._nbytes

    def to_device(self, dev):
        return f"moved:{dev}"


def _make_sharded_strategy(devices):
    ctx = StrategyContext(
        strategy_name="block_scatter",
        allocations={"comp": {"device": "cuda:0", "shard_map": {}}},
    )
    executor = MagicMock()
    executor._weights = {"w": object()}
    executor._is_fgp_mode = True
    ctx.component_executors["comp"] = executor

    strat = MagicMock()
    strat.context = ctx
    strat._loaded_components = {"comp"}
    strat.get_component_devices.return_value = devices
    return strat, executor


def test_unload_sharded_weights_empty_devices():
    strat, executor = _make_sharded_strategy([])
    unload_sharded_weights(strat, "comp")
    executor.unload_weights.assert_called_once()
    assert "comp" not in strat._loaded_components
    strat.synchronize_device.assert_not_called()
    strat._release_device_cache.assert_not_called()


def test_unload_sharded_weights_multi_device():
    strat, executor = _make_sharded_strategy(["cuda:0", "cuda:1"])
    unload_sharded_weights(strat, "comp")
    executor.unload_weights.assert_called_once()
    assert strat.synchronize_device.call_args_list == [
        (("cuda:0",),),
        (("cuda:1",),),
    ]
    assert strat._release_device_cache.call_args_list == [
        (("cuda:0",),),
        (("cuda:1",),),
    ]


def test_component_placement_prepare_inputs_syncs_when_async():
    class _CP(ComponentPlacementSteps, TritonStrategy):
        pass

    ctx = StrategyContext(
        strategy_name="component_placement",
        allocations={"comp": {"device": "cuda:0"}},
    )
    strat = _CP(ctx)
    strat.transfer_dict = MagicMock(return_value={"x": "moved"})
    strat.synchronize_device = MagicMock()

    out = strat.prepare_inputs("comp", {"x": 1})
    assert out == {"x": "moved"}
    strat.transfer_dict.assert_called_once_with({"x": 1}, "cuda:0", True)
    strat.synchronize_device.assert_called_once_with("cuda:0")


@pytest.mark.parametrize("cls,alloc", [
    (SingleGPUStrategy, {"comp": {"device": "cuda:0"}}),
    (CPUExecutionStrategy, {"comp": {"device": "cpu"}}),
])
def test_execute_whole_component_lazy_does_not_unload_on_error(cls, alloc):
    ctx = StrategyContext(
        strategy_name="test",
        allocations=alloc,
        loading_mode="lazy",
    )
    executor = MagicMock()
    executor.run.side_effect = RuntimeError("boom")
    ctx.component_executors["comp"] = executor

    strat = cls(ctx)
    strat.load_weights = MagicMock()
    strat.unload_weights = MagicMock()
    strat.prepare_inputs = MagicMock(side_effect=lambda c, i: i)

    with pytest.raises(RuntimeError, match="boom"):
        strat.execute_component("comp", "run", {"a": 1})

    strat.load_weights.assert_called_once_with("comp")
    strat.unload_weights.assert_not_called()


@pytest.mark.parametrize("cls,alloc", [
    (SingleGPUStrategy, {"comp": {"device": "cuda:0"}}),
    (CPUExecutionStrategy, {"comp": {"device": "cpu"}}),
])
def test_execute_whole_component_eager_does_not_unload(cls, alloc):
    ctx = StrategyContext(
        strategy_name="test",
        allocations=alloc,
        loading_mode="eager",
    )
    executor = MagicMock()
    executor.run.return_value = {"ok": True}
    ctx.component_executors["comp"] = executor

    strat = cls(ctx)
    strat.load_weights = MagicMock()
    strat.unload_weights = MagicMock()

    out = strat.execute_component("comp", "run")
    assert out == {"ok": True}
    strat.unload_weights.assert_not_called()


def test_zero3_non_cuda_exec_device_and_evict_before_prefetch():
    ctx = StrategyContext(
        strategy_name="zero3",
        allocations={"comp": {"device": "zero3:hip:1"}},
    )
    strat = Zero3Strategy(ctx)
    assert strat.exec_device == "hip:1"

    prefetcher = MagicMock()
    prefetcher.prefetch.return_value = {"w": "gpu_tensor"}
    prefetcher.next_keys.return_value = [2]

    state = {
        "blocks": {1: {"weight_tensor_ids": ["w1"]}, 2: {"weight_tensor_ids": ["w2"]}},
        "cpu_originals": {"w1": _DummyPublicTensor(), "w2": _DummyPublicTensor()},
        "exec_dev_idx": 1,
        "prefetcher": prefetcher,
        "gpu_cache": {0: {"w": "old"}, 1: {"w": "cur"}},
        "block_events": {},
        "is_triton": True,
        "fresh_pass": False,
        "op_to_block": {10: 1},
        "current_block": 0,
        "resident": set(),
        "streamed": [0, 1, 2],
    }

    strat._prefetch_block(state, 2, True)
    prefetcher.prefetch.assert_called_once()
    assert prefetcher.prefetch.call_args.kwargs["device"] == "hip:1"

    # Reset cache for 2 to test _ratchet_on_op call order
    del state["gpu_cache"][2]
    events = []
    strat._wait_for_block = MagicMock()
    strat._install_block_on_arena = MagicMock()
    strat._prefetch_block = MagicMock(side_effect=lambda s, b, t: events.append(("prefetch", b)))
    strat._evict_block = MagicMock(side_effect=lambda s, b, t: events.append(("evict", b)))

    strat._ratchet_on_op(state, 10)
    assert events == [("evict", 0), ("prefetch", 2)]


def test_zero3_pin_cpu_weights_uses_public_device_kind_and_nbytes():
    ctx = StrategyContext(
        strategy_name="zero3",
        allocations={"comp": {"device": "zero3:cuda:0"}},
    )
    strat = Zero3Strategy(ctx)
    t_cpu = _DummyPublicTensor(kind="cpu", nbytes=2 * 1024 * 1024)
    t_cpu.pin_host = MagicMock(return_value=t_cpu)
    t_gpu = _DummyPublicTensor(kind="cuda", nbytes=4 * 1024 * 1024)
    executor = SimpleNamespace(_weights={"a": t_cpu, "b": t_gpu})

    strat._pin_cpu_weights("comp", executor)
    t_cpu.pin_host.assert_called_once()


def test_triton_strategy_transfer_tensor_uses_public_device_kind():
    class _ConcreteTriton(TritonStrategy):
        def execute_component(self, component_name, phase, inputs=None): return None
        def prepare_inputs(self, component_name, inputs): return inputs

    ctx = StrategyContext(strategy_name="test", allocations={"comp": ("cuda:0", {})})
    strat = _ConcreteTriton(ctx, "test")
    t = _DummyPublicTensor(kind="cpu")

    with patch("neurobrix.triton.strategies.base.to_named_device", return_value="on_gpu") as m:
        assert strat.transfer_tensor(t, "cuda:0") == "on_gpu"
        m.assert_called_once_with(t, "cuda:0")

    assert strat.transfer_tensor(42, "cuda:0") == 42


def test_layer_streaming_inherits_triton_strategy_and_public_nbytes():
    assert issubclass(LayerStreamingStrategy, TritonStrategy)
    executor = SimpleNamespace(
        _weights={
            "w1": _DummyPublicTensor(nbytes=128),
            "w2": _DummyPublicTensor(nbytes=0),
            "_arenas": _DummyPublicTensor(nbytes=9999),
        }
    )
    assert _weights_bytes(executor) == 128


def test_library_nbytes_is_method_contract():
    """Guard against property/method drift: nbxtensor Tensor.nbytes is a method."""
    import nbxtensor
    assert callable(getattr(nbxtensor.Tensor, "nbytes", None))
    assert not isinstance(nbxtensor.Tensor.__dict__.get("nbytes"), property)


def test_zero3_pin_cpu_weights_skips_dict_entries():
    """_pin_cpu_weights ignores non-tensor dict entries (such as _arenas) in executor._weights."""
    ctx = StrategyContext(strategy_name="zero3", allocations={"comp": {"device": "cuda:0"}})
    strat = Zero3Strategy(ctx)
    exec_obj = SimpleNamespace(
        _weights={
            "_arenas": {"arena_0": {"size": 4096}},
            "nested": {"meta": 1},
            "w_cpu": _DummyPublicTensor(kind="cpu", nbytes=0),
        }
    )
    # Should not raise AttributeError: 'dict' object has no attribute 'device'
    strat._pin_cpu_weights("comp", exec_obj)


def test_zero3_host_bytes_uses_nbytes_method_for_both_on_card_modes():
    """Zero3Strategy._host_bytes calls t.nbytes() as a method for both CPU and on-card tensors."""
    entry = {"weight_tensor_ids": ["w_cpu", "w_gpu", "w_cpu"]}
    cpu_originals = {
        "w_cpu": _DummyPublicTensor(kind="cpu", nbytes=1200),
        "w_gpu": _DummyPublicTensor(kind="cuda", nbytes=800),
    }
    assert Zero3Strategy._host_bytes(entry, cpu_originals, on_card=False) == 1200
    assert Zero3Strategy._host_bytes(entry, cpu_originals, on_card=True) == 800
