"""RL22 ZERO FALLBACK negative boundary tests for symbolic resolution, view/reshape, and retired pickle constant_data."""

import inspect
import numpy as np
import pytest

from neurobrix.core.runtime.stored_constants import place_constants
from neurobrix.core.runtime.symbols import (
    ShapeResolutionError,
    SymbolResolver,
    UnboundSymbolError,
)


def test_unified_symbol_resolver_is_strict_only_and_full_featured():
    sig = inspect.signature(SymbolResolver.__init__)
    assert "strict" not in sig.parameters

    ctx = {
        "symbols": {
            "s0": {"name": "batch", "source": "input::x::dim_0", "constraints": {"min": 1, "max": 8}},
            "s1": {"name": "width", "source": "input::x::dim_1", "constraints": {"min": 4, "multiple_of": 4}},
            "s2": {"name": "grid_h", "source": "input::grid_thw::val_1_fd2", "constraints": {"min": 1}},
            "s3": {"name": "res", "source": "input::cond.res::dim_0", "constraints": {"min": 1}},
        }
    }
    r = SymbolResolver(ctx)
    assert r.symbolic_shapes_enabled
    r.bind_from_inputs(
        {
            "x": np.zeros((2, 16), dtype=np.float32),
            "grid_thw": np.array([[1, 24, 32]], dtype=np.int64),
            "cond": {"res": np.zeros((8,), dtype=np.float32)},
        }
    )
    assert r.resolve(["s0", "s1", "s2", "s3"]) == [2, 16, 12, 8]
    assert r.resolve(("s0", 32)) == (2, 32)
    assert r.resolve_scalar("s2") == 12
    assert r.binding_key() == (("s0", 2), ("s1", 16), ("s2", 12), ("s3", 8))

    # Constraint refusal (multiple_of)
    with pytest.raises(ShapeResolutionError, match="multiple of 4"):
        r.bind_from_inputs({"x": np.zeros((2, 10), dtype=np.float32)})

    # Unbound symbol refusal by name
    r_empty = SymbolResolver(ctx)
    with pytest.raises(UnboundSymbolError, match="ZERO FALLBACK"):
        r_empty.resolve("s0")


def test_retired_pickle_constant_data_refused_in_stored_constants():
    records = {
        "const_legacy": {
            "constant": True,
            "constant_data": "AAAA",
            "dtype": "float32",
            "shape": [4],
        }
    }
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: legacy base64 pickle constant_data is retired"):
        place_constants(object(), {}, records, object())


def test_retired_pickle_constant_data_refused_in_triton_loader():
    from neurobrix.triton.core.runtime.graph_executor_triton import _load_constant_triton

    with pytest.raises(RuntimeError, match="ZERO FALLBACK: legacy base64 pickle constant_data is retired"):
        _load_constant_triton(object(), "AAAA", "const_legacy", {})


def test_pytorch_view_reshape_refuses_numel_mismatch_without_minus_one_guessing():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver

    view_fn = CompiledOpResolver("cpu", torch.float32)._make_view_reshape()
    # Non-contiguous transpose succeeds via reshape
    t = torch.arange(12).reshape(3, 4).transpose(0, 1)
    assert not t.is_contiguous()
    assert tuple(view_fn(t, (2, 6)).shape) == (2, 6)

    # Numel mismatch MUST raise RuntimeError directly (no -1 axis guessing)
    with pytest.raises(RuntimeError):
        view_fn(t, (4, 4))


def test_pytorch_tensor_resolver_no_time_embed_hack_no_unflatten_fallback_no_pickle():
    torch = pytest.importorskip("torch")
    from neurobrix.core.runtime.graph.execution_context import ExecutionContext
    from neurobrix.pytorch.core.runtime.graph.tensor_resolver import TensorResolver

    resolver = SymbolResolver({"symbols": {"s1": {"name": "seq_len", "source": "input::x::dim_1"}}})
    resolver.bind_from_inputs({"x": torch.zeros(1, 32)})
    ctx = ExecutionContext(
        dag={
            "tensors": {
                "t_legacy": {"constant": True, "constant_data": "AAAA", "dtype": "float32", "shape": [4]},
                "t_bad_out": {"symbolic_shape": {"dims": ["s1", 16], "concrete": [16, 16]}},
            }
        },
        device="cpu",
        dtype=torch.float32,
        tensor_store={"t_in": torch.zeros(1, 32, 8)},
        weights={},
        shape_resolver=resolver,
        symbolic_shapes_enabled=True,
    )
    tr = TensorResolver(ctx)

    # 1. No time_embed / timestep / freq heuristic: live bound value (32) wins over trace_value (16)
    got = tr._resolve_arg_info(
        "op_0",
        "arange",
        {"type": "symbol", "symbol_id": "s1", "trace_value": 16},
        op_data={"op_type": "arange", "parent_module": "model.time_embed.freq_proj"},
    )
    assert got == 32

    # 2. _resolve_unflatten_shape raises ZERO FALLBACK on volume mismatch (32*16=512 != 256)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        tr._resolve_unflatten_shape(
            "op_view",
            {"input_tensor_ids": ["t_in"], "output_tensor_ids": ["t_bad_out"]},
        )

    # 3. Legacy constant_data pickle raises ZERO FALLBACK
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: legacy base64 pickle constant_data is retired"):
        tr.resolve("t_legacy")

    # 4. graph_executor_torch.load_constant raises ZERO FALLBACK
    from neurobrix.pytorch.core.runtime.graph_executor_torch import load_constant

    with pytest.raises(RuntimeError, match="ZERO FALLBACK: legacy base64 pickle constant_data is retired"):
        load_constant(object(), "AAAA", "const_legacy")


def test_refuse_unplaceable_rejects_weight_nameless_constant_data():
    from neurobrix.core.runtime.stored_constants import refuse_unplaceable

    rec = {"constant": True, "constant_data": "AAAA", "dtype": "float32", "shape": [4]}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: legacy base64 pickle constant_data is retired"):
        refuse_unplaceable("const::legacy_nameless", rec)


def test_symbol_resolver_b5_host_unwrap_sequence_dim_and_default_min_zero():
    class _FakeCudaTensor:
        def __init__(self, arr):
            self._arr = arr
            self._detached = False
            self._on_cpu = False

        def detach(self):
            out = _FakeCudaTensor(self._arr)
            out._detached = True
            out._on_cpu = self._on_cpu
            return out

        def cpu(self):
            out = _FakeCudaTensor(self._arr)
            out._detached = self._detached
            out._on_cpu = True
            return out

        def numpy(self):
            if not (self._detached and self._on_cpu):
                raise TypeError("cannot convert CUDA/grad tensor directly to numpy")
            return self._arr

    class _FakeParked:
        def __init__(self, host):
            self._host = host

    ctx = {
        "symbols": {
            "s0": {"name": "grid_h", "source": "input::grid_thw::val_1"},
            "s1": {"name": "res_h", "source": "input::added_cond_kwargs.resolution::dim_0"},
            "s2": {"name": "free", "source": "input::pos::val_0"},
        }
    }
    r = SymbolResolver(ctx)
    r.bind_from_inputs(
        {
            "grid_thw": _FakeParked(_FakeCudaTensor(np.array([[1, 24, 32]], dtype=np.int64))),
            "added_cond_kwargs": {"resolution": [1024, 768]},
            "pos": np.array([0], dtype=np.int64),
        }
    )
    assert r.resolve(["s0", "s1", "s2"]) == [24, 1024, 0]

    # B5b: out-of-range or non-int sequence dim raises ShapeResolutionError
    with pytest.raises(ShapeResolutionError):
        r.bind_from_inputs({"added_cond_kwargs": {"resolution": ["bad"]}})

    # B5c: default min=0 floor refuses negative extent even when constraints.min is omitted
    with pytest.raises(ShapeResolutionError):
        r.bind_from_inputs({"pos": np.array([-1], dtype=np.int64)})
