"""Unit tests for Triton dtype, spatial tiling, tiling_engine modes, and cfg/engine fast-paths."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from nbxtensor import DType, Tensor
from neurobrix.triton import dtype as triton_dtype
from neurobrix.triton.cfg import engine as cfg_engine
from neurobrix.triton.core.module.tiling_engine import OpLevelTilingEngine
from neurobrix.triton.core.runtime.executor import RuntimeExecutor


class _SpyTensor:
    """Minimal duck-typed tensor to count .to() and .contiguous() calls."""

    def __init__(self, dt: DType, contiguous: bool = True, name: str = "t"):
        self.nbx_dtype = dt
        self.dtype = dt
        self._contiguous = contiguous
        self.name = name
        self.to_calls = []
        self.contiguous_calls = 0

    def is_floating_point(self) -> bool:
        return self.nbx_dtype in (DType.float16, DType.bfloat16, DType.float32, DType.float64)

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self):
        self.contiguous_calls += 1
        return _SpyTensor(self.nbx_dtype, contiguous=True, name=f"{self.name}.contig")

    def to(self, dt: DType):
        self.to_calls.append(dt)
        return _SpyTensor(dt, contiguous=True, name=f"{self.name}.to({dt.name})")


def test_dtype_cast_args_fp32_no_redundant_contiguous():
    fp16 = _SpyTensor(DType.float16, contiguous=False, name="fp16")
    fp32_c = _SpyTensor(DType.float32, contiguous=True, name="fp32_c")
    fp32_nc = _SpyTensor(DType.float32, contiguous=False, name="fp32_nc")

    out_fp16, out_c, out_nc = triton_dtype._cast_args_fp32((fp16, fp32_c, fp32_nc))
    assert fp16.to_calls == [DType.float32]
    assert out_fp16.contiguous_calls == 0
    assert fp16.contiguous_calls == 0
    assert out_c is fp32_c
    assert fp32_c.contiguous_calls == 0
    assert fp32_nc.contiguous_calls == 1
    assert out_nc.is_contiguous()


def test_dtype_wrap_complex_output_floor_preserves_fp64():
    eng = triton_dtype.TritonDtypeEngine(
        compute_dtype=DType.float16, graph_dtype="float16", stores_fp64=False
    )
    fp16 = _SpyTensor(DType.float16, name="fp16")
    fp64 = _SpyTensor(DType.float64, contiguous=True, name="fp64")

    received = []
    wrapped = eng._wrap_complex_output(lambda *a: received.append(a) or a)
    wrapped(fp16, fp64)
    assert len(received) == 1
    assert received[0][0].nbx_dtype == DType.float32
    assert received[0][0].contiguous_calls == 0
    assert received[0][1] is fp64
    assert fp64.to_calls == []


def test_dtype_wrap_fp32_internal_hoists_amp_decision():
    eng = triton_dtype.TritonDtypeEngine(
        compute_dtype=DType.bfloat16, graph_dtype="bfloat16", stores_fp64=False
    )
    fp16 = _SpyTensor(DType.float16, name="fp16")

    with patch.object(triton_dtype, "amp_fp32_output_dtype", wraps=triton_dtype.amp_fp32_output_dtype) as spy_amp:
        wrapped = eng._wrap_fp32_internal_compute_dtype_output(lambda x: x, force_cast_back=False)
        calls_at_wrap = spy_amp.call_count
        assert calls_at_wrap >= 1
        for _ in range(5):
            wrapped(fp16)
        assert spy_amp.call_count == calls_at_wrap


def test_dtype_lower_precision_and_promote_fast_path():
    eng = triton_dtype.TritonDtypeEngine(
        compute_dtype=DType.bfloat16, graph_dtype="bfloat16", stores_fp64=False
    )
    a = _SpyTensor(DType.bfloat16, name="a")
    b = _SpyTensor(DType.bfloat16, name="b")
    c = _SpyTensor(DType.float32, name="c")

    seen = []
    lower_fn = eng._wrap_lower_precision(lambda *args: seen.append(args) or args[0])
    lower_fn(a)
    lower_fn(a, b)
    assert seen[0][0] is a
    assert seen[1][0] is a and seen[1][1] is b
    assert a.to_calls == [] and b.to_calls == []

    lower_fn(a, c)
    assert c.to_calls == [DType.bfloat16]

    seen.clear()
    promote_fn = eng._wrap_promote(lambda *args: seen.append(args) or args[0])
    promote_fn(a)
    promote_fn(a, b)
    assert seen[0][0] is a
    assert seen[1][0] is a and seen[1][1] is b
    assert a.to_calls == [] and b.to_calls == []

    c2 = _SpyTensor(DType.float32, name="c2")
    promote_fn(a, c2)
    assert a.to_calls == [DType.float32]
    assert c2.to_calls == []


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


@pytest.mark.parametrize("mode,expected_active", [
    ("triton", True),
    ("triton_sequential", True),
    ("compiled", False),
    ("sequential", False),
])
def test_tiling_engine_residual_chains_triton_modes_only(mode, expected_active):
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
    if expected_active:
        count = eng.register_into_graph_executor(graph_executor)
        assert count == 2
        assert "fork_0" in registered and "merge_0" in registered
    else:
        with pytest.raises(RuntimeError, match="residual chains: a mode without the chain wrapper"):
            eng.register_into_graph_executor(graph_executor)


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
