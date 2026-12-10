"""Unit tests for Triton spatial tiling, tiling_engine residual-chain modes, and cfg/engine fast paths."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from nbxtensor import Tensor
from neurobrix.triton.cfg import engine as cfg_engine
from neurobrix.triton.core.module.tiling_engine import OpLevelTilingEngine
from neurobrix.triton.core.runtime.executor import RuntimeExecutor


def test_executor_spatial_tiling_preserves_conditioning_and_uses_strategy():
    spatial = Tensor.from_numpy(np.zeros((1, 4, 8, 8), dtype=np.float32), device="cpu")
    cond = Tensor.from_numpy(np.ones((1, 77, 16), dtype=np.float32), device="cpu")
    ts = Tensor.from_numpy(np.array([10.0], dtype=np.float32), device="cpu")

    # Intentionally put non-spatial "conditioning" FIRST so next(iter(...)) would have been wrong
    comp_inputs = {"conditioning": cond, "sample": spatial, "timestep": ts}

    seen_tile_inputs = []

    class _FakeTiling:
        def should_tile(self, x):
            return x is spatial

        def tiled_execute(self, x, execute_tile):
            assert x is spatial
            return execute_tile(x)

    fake_strategy = MagicMock()
    fake_strategy.execute_component.side_effect = (
        lambda comp, phase, inputs: seen_tile_inputs.append(inputs) or {"out": inputs["sample"]}
    )

    rt = object.__new__(RuntimeExecutor)
    rt.plan = SimpleNamespace(components={}, allocations=[])
    rt._component_tiling = {"vae": _FakeTiling()}
    rt._strategy_name = "lazy_sequential"
    rt.strategy = fake_strategy

    fake_executor = MagicMock()
    out = rt._run_component_once("vae", "post_loop", fake_executor, comp_inputs)

    fake_executor.run.assert_not_called()
    fake_strategy.execute_component.assert_called_once()
    assert len(seen_tile_inputs) == 1
    assert set(seen_tile_inputs[0].keys()) == {"conditioning", "sample", "timestep"}
    assert seen_tile_inputs[0]["conditioning"] is cond
    assert seen_tile_inputs[0]["timestep"] is ts
    assert seen_tile_inputs[0]["sample"] is spatial
    assert out is spatial


@pytest.mark.parametrize("mode", ["triton", "triton_sequential", "compiled", "sequential"])
def test_tiling_engine_residual_chains_all_supported_modes(mode):
    plan = SimpleNamespace(
        component_name="vae",
        tiled_ops={},
        fusion_pairs=[],
        inplace_adds={},
        inplace_unary={},
        broadcast_clone_chains=[],
        residual_chains=[{
            "fork_uid": "fork_0",
            "merge_uid": "merge_0",
            "chain_uids": [],
        }],
    )
    eng = OpLevelTilingEngine(plan)
    registered = {}
    graph_executor = SimpleNamespace(
        mode=mode,
        graph=SimpleNamespace(nodes=[]),
        register_op_uid_interceptors=lambda interceptors, **kw: registered.update(interceptors),
    )
    count = eng.register_into_graph_executor(graph_executor)
    assert count == 2
    assert "fork_0" in registered and "merge_0" in registered


def test_cfg_engine_ensure_nbx_fast_path_and_top_level_os():
    assert hasattr(cfg_engine, "os")
    t = Tensor.from_numpy(np.zeros((1, 4), dtype=np.float32), device="cpu")
    with patch.object(cfg_engine._torch_interop, "torch_to_nbx") as spy_conv:
        assert cfg_engine._ensure_nbx(t) is t
        assert cfg_engine._ensure_nbx(None) is None
        spy_conv.assert_not_called()

        sentinel = object()
        spy_conv.return_value = t
        assert cfg_engine._ensure_nbx(sentinel) is t
        spy_conv.assert_called_once_with(sentinel)


def test_executor_spatial_tiling_rejects_secondary_matching_spatial_tensor():
    spatial = Tensor.from_numpy(np.zeros((1, 4, 8, 8), dtype=np.float32), device="cpu")
    cond_non_spatial = Tensor.from_numpy(np.ones((1, 77, 16), dtype=np.float32), device="cpu")
    secondary_spatial = Tensor.from_numpy(np.ones((1, 4, 8, 8), dtype=np.float32), device="cpu")

    class _FakeTiling:
        def should_tile(self, x):
            return x is spatial

        def tiled_execute(self, x, execute_tile):
            return execute_tile(x)

    rt = object.__new__(RuntimeExecutor)
    rt.plan = SimpleNamespace(components={}, allocations=[])
    rt._component_tiling = {"vae": _FakeTiling()}
    rt._strategy_name = "none"
    rt.strategy = None

    fake_executor = MagicMock()
    fake_executor.run.return_value = {"out": spatial}

    # Non-spatial conditioning (rank 3, trailing dims 77x16 != 8x8) rides whole
    out = rt._run_component_once(
        "vae", "post_loop", fake_executor, {"sample": spatial, "conditioning": cond_non_spatial}
    )
    assert out is spatial
    fake_executor.run.assert_called_once()

    # Secondary tensor with rank >= 3 and trailing dims (8, 8) == (H, W) must be refused
    fake_executor.reset_mock()
    with pytest.raises(ValueError, match="ZERO FALLBACK: spatial tiling cannot pass secondary spatial tensor"):
        rt._run_component_once(
            "vae",
            "post_loop",
            fake_executor,
            {"sample": spatial, "mask": secondary_spatial, "conditioning": cond_non_spatial},
        )
    fake_executor.run.assert_not_called()
