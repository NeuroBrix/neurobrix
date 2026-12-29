"""Card #3635: Triton cold-serving lifecycle regressions (host-backed _bind_fp32_constants & ExpertStore release)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from nbxtensor import DType, Tensor
from neurobrix.triton.core.runtime import graph_executor_triton as get_mod
from neurobrix.triton.expert_store import NBXExpertStore
from neurobrix.triton.strategies.base import StrategyContext
from neurobrix.triton.strategies.lazy_sequential import LazySequentialStrategy
from neurobrix.triton.strategies.zero3 import Zero3Strategy


class _FakeResidency:
    def __init__(self, n_slots: int = 4) -> None:
        self.n_slots = n_slots
        self.hits = 0
        self.misses = 0
        self.cleared = False

    def clear(self) -> None:
        self.cleared = True

    def summary(self) -> str:
        return f"slots={self.n_slots} hits={self.hits} misses={self.misses}"


def test_bind_fp32_constants_skips_host_tensors_and_converts_device_tensors():
    host_w = Tensor.from_raw(0x7100001000, (4,), DType.bfloat16, "cpu", owns_data=False)
    dev_w = Tensor.from_raw(0x7200001000, (4,), DType.bfloat16, "cuda", owns_data=False)
    converted_marker = Tensor.from_raw(0x7200002000, (4,), DType.float32, "cuda", owns_data=False)

    to_calls = []

    def fake_to(self_t, target):
        to_calls.append((self_t.data_ptr(), self_t.is_cpu, target))
        if self_t.is_cpu:
            raise AssertionError("host tensor must never be cast via device .to() in _bind_fp32_constants")
        return converted_marker

    fake_exec = SimpleNamespace(
        mode="triton",
        _weights={"host_norm.weight": host_w, "dev_norm.weight": dev_w},
        _dag={"ops": []},
        _fp32_constants_bound=False,
        _fp32_bound_names=frozenset(),
    )

    with patch.object(Tensor, "to", fake_to):
        get_mod._bind_fp32_constants(
            fake_exec,
            names=["host_norm.weight", "dev_norm.weight"],
        )

    assert fake_exec._weights["host_norm.weight"] is host_w
    assert fake_exec._weights["dev_norm.weight"] is converted_marker
    assert to_calls == [(dev_w.data_ptr(), False, DType.float32)]


def test_lazy_sequential_uninstall_releases_zero3_expert_store_across_five_cycles():
    ctx = StrategyContext(
        strategy_name="lazy_sequential",
        allocations={"model": {"strategy": "expert_store", "device": "mps:0", "expert_cache_mb": 64}},
        component_executors={},
    )
    strat = LazySequentialStrategy(ctx)
    z3 = Zero3Strategy(ctx, strategy_name="triton_lazy_sequential+zero3")
    strat._zero3_brick = z3

    super_release_calls = 0

    def fake_super_release(self_store):
        nonlocal super_release_calls
        super_release_calls += 1
        self_store.residency.clear()

    with patch("nbxtensor.memory.ExpertSlotStore.release", fake_super_release):
        for _cycle in range(5):
            store = object.__new__(NBXExpertStore)
            store.trace = None
            store.residency = _FakeResidency(n_slots=4)
            store.hosts = {0: object()}
            plan_host_homes = {0: {0: "file", 1: "file"}}
            store.host_homes = plan_host_homes
            store._file_gates = {}

            ex = SimpleNamespace(
                _persistent_pre_op_callback=lambda *a: None,
                _post_run_hook=lambda: None,
                _expert_store=store,
                _triton_seq=SimpleNamespace(_expert_store=store),
            )
            z3._installed["model"] = ex
            z3._loaded_components.add("model")
            z3._pinned_components.add("model")
            z3._ratchet["model"] = {
                "is_triton": True,
                "gpu_cache": {},
                "expert_store": store,
                "seq": ex._triton_seq,
                "executor": ex,
                "block_events": {},
                "transfer_stream": 0,
            }
            strat._loaded_components.add("model")
            strat._pinned_components.add("model")

            strat.uninstall_for_executor("model", ex)

            assert store.hosts == {}
            assert store.host_homes == {}
            assert plan_host_homes == {0: {0: "file", 1: "file"}}
            assert store.residency.cleared is True
            assert ex._expert_store is None
            assert ex._triton_seq._expert_store is None
            assert "model" not in z3._ratchet
            assert "model" not in z3._installed
            assert "model" not in strat._loaded_components
            assert "model" not in strat._pinned_components

    assert super_release_calls == 5
