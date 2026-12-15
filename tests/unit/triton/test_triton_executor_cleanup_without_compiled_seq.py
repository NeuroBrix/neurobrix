"""Regression (main PR 436 / t3337g02): a Triton GraphExecutor never builds a PyTorch compiled sequence, so its
cleanup() during serve warm-up (_persistent=True) and one-shot end (_persistent=False) must not raise AttributeError
on _weight_map_held."""
import pytest

from neurobrix.core.runtime.graph_executor import GraphExecutor


@pytest.mark.parametrize("persistent", [True, False])
def test_triton_graph_executor_cleanup_succeeds_without_compiled_seq(persistent):
    ex = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")
    ex._persistent = persistent
    assert ex._compiled_seq is None
    ex.cleanup()
    assert ex._weight_map_held is None
