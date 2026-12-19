"""Card #3643: layer_streaming must preserve named component outputs that also cross segment seams."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from neurobrix.triton.strategies import layer_streaming as tr_ls_mod
from neurobrix.triton.strategies.base import StrategyContext as TritonContext
from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy as TritonLayerStreaming


def _make_two_segment_base_and_pieces():
    tap_tid = "aten.add::218::out_0"
    final_tid = "aten.add::300::out_0"
    base_dag = {
        "tensors": {
            tap_tid: {"output_name": "hidden_tap"},
            final_tid: {"output_name": "last_hidden_state"},
        },
        "output_tensor_ids": [tap_tid, final_tid],
    }

    class _FakeSegExec:
        def __init__(self, sub_dag, run_fn):
            self._dag = sub_dag
            self._run_fn = run_fn
            self._weights_loaded = True
            self.device = "cpu"
            self.mode = "triton"
            self._consumed_input_tids = frozenset()

        def run(self, feed, *args, **kwargs):
            return self._run_fn(feed)

        def tensors_of_last_run(self, tids):
            return {}

        def unload_weights(self):
            self._weights_loaded = False

        def release_run_tensors(self):
            pass

    seg0_dag = {
        "segment_index": 0,
        "segment_input_names": ["x"],
        "output_tensor_ids": [tap_tid],
        "ops": {"op0": {"output_tensor_ids": [tap_tid]}},
    }
    seg1_dag = {
        "segment_index": 1,
        "segment_input_names": [tap_tid],
        "output_tensor_ids": [final_tid],
        "ops": {"op1": {"output_tensor_ids": [final_tid]}},
    }

    seg0 = _FakeSegExec(seg0_dag, lambda feed: {"hidden_tap": feed["x"] + 1})
    seg1 = _FakeSegExec(seg1_dag, lambda feed: {"last_hidden_state": feed[tap_tid] * 2})

    base = SimpleNamespace(
        _dag=base_dag,
        _persistent_tensor_ids=frozenset(),
        _pieces_capture=None,
        _weight_loading_params={"nbx_path": "/tmp/fake.nbx"},
    )
    return base, [seg0, seg1]


def test_triton_layer_streaming_aliases_named_cross_segment_output():
    ctx = TritonContext(
        strategy_name="layer_streaming",
        allocations={"thinker.model": {"strategy": "layer_streaming", "device": "mps:0"}},
        component_executors={},
    )
    strat = TritonLayerStreaming(ctx, "layer_streaming")
    base, pieces = _make_two_segment_base_and_pieces()
    strat._load_piece = lambda *a, **k: None
    strat._nbx_path = lambda _c: "/tmp/fake.nbx"

    with (
        patch.object(tr_ls_mod, "_reset_segment_peak", return_value=None),
        patch.object(tr_ls_mod, "_segment_memory_line", return_value="cpu"),
    ):
        result = strat._run_pieces("thinker.model", base, pieces, {"x": 10})
    assert result == {"hidden_tap": 11, "last_hidden_state": 22}


def test_pytorch_layer_streaming_aliases_named_cross_segment_output():
    pytest.importorskip("torch")
    from neurobrix.pytorch.strategies import layer_streaming as pt_ls_mod
    from neurobrix.pytorch.strategies.base import StrategyContext as PtContext
    from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy as PtLayerStreaming

    ctx = PtContext(
        strategy_name="layer_streaming",
        allocations={"thinker.model": {"strategy": "layer_streaming", "device": "mps:0"}},
        component_executors={},
    )
    strat = PtLayerStreaming(ctx, "layer_streaming")
    base, pieces = _make_two_segment_base_and_pieces()
    strat._load_piece = lambda *a, **k: None
    strat._nbx_path = lambda _c: "/tmp/fake.nbx"

    with (
        patch.object(pt_ls_mod, "_reset_segment_peak", return_value=None),
        patch.object(pt_ls_mod, "_segment_memory_line", return_value="cpu"),
    ):
        result = strat._run_pieces("thinker.model", base, pieces, {"x": 10})
    assert result == {"hidden_tap": 11, "last_hidden_state": 22}
