"""Unit tests: compiled-side brick-consolidation helpers (CPU-only, no GPU).

Covers the compiled half of the P-BRICK-CONSOLIDATION latent-correctness
clusters:

  - `MemoryManager.release_flow_memory` - the flow-boundary release that
    replaced the hand-rolled `gc.collect(); device_empty_cache(dev)` pairs
    in core/flow/. The sync-BEFORE-collect ordering (err-700 protection) is
    asserted via recorded call sequences.
  - `FlowContext.compute_dtype` - the one place a flow's dtype comes from: the
    dtype the plan gives the component it names, on `ExecutionPlan.components`.
    The manifest's build dtype, the plan's own and another component's are
    never an answer; its Triton half is in
    tests/unit/triton/test_device_parse_and_flow_memory.py.

Runnable two ways:
  - pytest:  PYTHONPATH=src python3 -m pytest tests/unit/runtime/test_flow_memory_and_dtype_resolver.py -v
  - script:  PYTHONPATH=src python3 tests/unit/runtime/test_flow_memory_and_dtype_resolver.py
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from neurobrix.core.flow.base import FlowContext
from neurobrix.core.memory import manager as memory_manager


# ---------------------------------------------------------------------------
# MemoryManager.release_flow_memory - sync-before-free ordering
# ---------------------------------------------------------------------------

def _patched_release(monkeypatch, device):
    events = []
    monkeypatch.setattr(memory_manager, "device_sync",
                        lambda d=None: events.append(f"sync:{d}"))
    monkeypatch.setattr(memory_manager, "device_empty_cache",
                        lambda d=None: events.append(f"empty:{d}"))
    monkeypatch.setattr(memory_manager, "gc",
                        SimpleNamespace(collect=lambda: events.append("gc")))
    memory_manager.MemoryManager.release_flow_memory(device)
    return events


def test_release_flow_memory_orders_sync_gc_empty(monkeypatch):
    # sync BEFORE gc (finalizers → cudaFree must not race in-flight
    # kernels: the err-700 class), empty_cache AFTER the collect.
    assert _patched_release(monkeypatch, "cuda:0") == \
        ["sync:cuda:0", "gc", "empty:cuda:0"]


def test_release_flow_memory_none_device_still_collects(monkeypatch):
    # device_sync(None)/device_empty_cache(None) are documented no-ops in
    # device_utils; the collect must still run.
    events = _patched_release(monkeypatch, None)
    assert "gc" in events


def test_release_flow_memory_convenience_function(monkeypatch):
    events = []
    monkeypatch.setattr(memory_manager, "device_sync",
                        lambda d=None: events.append(f"sync:{d}"))
    monkeypatch.setattr(memory_manager, "device_empty_cache",
                        lambda d=None: events.append(f"empty:{d}"))
    monkeypatch.setattr(memory_manager, "gc",
                        SimpleNamespace(collect=lambda: events.append("gc")))
    memory_manager.release_flow_memory("cuda:1")
    assert events == ["sync:cuda:1", "gc", "empty:cuda:1"]


# ---------------------------------------------------------------------------
# FlowContext.compute_dtype - the plan's dtype of the component named
# ---------------------------------------------------------------------------

def _flow_ctx(plan):
    # the container's own build dtype is no answer: it is there to be ignored
    return FlowContext(
        pkg=SimpleNamespace(manifest={"dtype": "bfloat16"}),
        plan=plan,
        variable_resolver=None,
        executors={},
        modules={},
        strategy=None,
        connections_index={},
        loop_id="",
        nbx_path_str="",
        mode="compiled",
    )


def _plan(**dtypes):
    return SimpleNamespace(components={c: SimpleNamespace(dtype=d) for c, d in dtypes.items()}, target_dtype="float32")


def test_compute_dtype_is_the_one_the_plan_gives_the_component_named():
    # two components of one model compute in two dtypes: neither the first allocation's nor the plan's widest answers
    # for the other (a decoder's context made at its vocoder's float32, or a vocoder's input rounded to float16)
    ctx = _flow_ctx(_plan(vae="float32", lm="float16"))
    assert ctx.compute_dtype("vae") == torch.float32
    assert ctx.compute_dtype("lm") == torch.float16


@pytest.mark.parametrize("plan", [None, SimpleNamespace(target_dtype="float16"), _plan(), _plan(lm="float16"),
                                  _plan(vae=None)], ids=["no-plan", "no-components", "empty", "another", "no-dtype"])
def test_compute_dtype_of_a_component_the_plan_does_not_give_one_is_refused_by_name(plan):
    with pytest.raises(RuntimeError, match="no compute dtype for component 'vae'"):
        _flow_ctx(plan).compute_dtype("vae")


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
