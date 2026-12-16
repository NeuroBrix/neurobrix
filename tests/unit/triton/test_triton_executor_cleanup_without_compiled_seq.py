"""Regression test: Triton GraphExecutor.cleanup() must not raise AttributeError on _weight_map_held."""
from __future__ import annotations

import pytest

from neurobrix.core.runtime import engines
from neurobrix.core.runtime.graph_executor import GraphExecutor


@pytest.mark.parametrize("persistent", [False, True])
def test_triton_graph_executor_cleanup_without_compiled_seq(persistent: bool, monkeypatch) -> None:
    monkeypatch.setattr(engines, "require_engine", lambda mode: mode)
    ex = GraphExecutor("llm", "nvidia", "volta", "cpu", mode="triton")
    ex._persistent = persistent
    ex._tritonseq_captured = {"tmp_act": object()}
    ex.cleanup()
    assert ex._tritonseq_captured == {}
    assert ex._weight_map_held is None


def test_graph_executor_cleanup_preserves_or_clears_weight_map_held(monkeypatch) -> None:
    monkeypatch.setattr(engines, "require_engine", lambda mode: mode)
    sentinel = {"w": object()}

    ex_keep = GraphExecutor("llm", "nvidia", "volta", "cpu", mode="triton")
    ex_keep._persistent = True
    ex_keep._weight_map_held = sentinel
    ex_keep.cleanup()
    assert ex_keep._weight_map_held is sentinel

    ex_drop = GraphExecutor("llm", "nvidia", "volta", "cpu", mode="triton")
    ex_drop._persistent = False
    ex_drop._weight_map_held = sentinel
    ex_drop.cleanup()
    assert ex_drop._weight_map_held is None
