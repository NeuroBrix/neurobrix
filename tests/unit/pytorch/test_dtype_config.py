"""Tests for neurobrix.pytorch.core.dtype.config zero-fallback dtype resolution."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neurobrix.pytorch.core.cfg.engine import _resolve_torch_dtype
from neurobrix.pytorch.core.dtype.config import DTYPE_MAP, get_torch_dtype, parse_dtype
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher
from neurobrix.pytorch.core.runtime.graph.tensor_resolver import TensorResolver


@pytest.mark.parametrize("name,expected", sorted(DTYPE_MAP.items()))
def test_known_dtypes_resolve(name: str, expected: torch.dtype) -> None:
    """Every entry in DTYPE_MAP resolves in both get_torch_dtype and parse_dtype."""
    assert get_torch_dtype(name) is expected
    assert parse_dtype(name) is expected
    assert parse_dtype(f"torch.{name}") is expected


def test_parse_dtype_half_precision_remap() -> None:
    """parse_dtype remaps half dtypes to compute_dtype while leaving float32 unchanged."""
    assert parse_dtype("bfloat16", compute_dtype=torch.float16) is torch.float16
    assert parse_dtype("torch.bfloat16", compute_dtype=torch.float16) is torch.float16
    assert parse_dtype("float16", compute_dtype=torch.bfloat16) is torch.bfloat16
    assert parse_dtype("torch.float16", compute_dtype=torch.bfloat16) is torch.bfloat16
    assert parse_dtype("float32", compute_dtype=torch.float16) is torch.float32
    assert parse_dtype("torch.float32", compute_dtype=torch.bfloat16) is torch.float32


@pytest.mark.parametrize("bad", ["torch.flaot16", "flaot16", "fp16", "", "unknown"])
def test_unknown_dtype_raises_value_error_naming_it(bad: str) -> None:
    """Unknown dtype strings raise ValueError naming the unknown value (zero fallback)."""
    with pytest.raises(ValueError) as exc_get:
        get_torch_dtype(bad)
    assert repr(bad) in str(exc_get.value)

    with pytest.raises(ValueError) as exc_parse:
        parse_dtype(bad)
    assert repr(bad) in str(exc_parse.value)


def test_cfg_resolve_torch_dtype_behavior() -> None:
    """CFGEngine._resolve_torch_dtype resolves valid carriers and raises on unknown ones."""
    assert _resolve_torch_dtype(torch.bfloat16) is torch.bfloat16
    assert _resolve_torch_dtype("float16") is torch.float16
    assert _resolve_torch_dtype("torch.bfloat16") is torch.bfloat16
    assert _resolve_torch_dtype(np.dtype("float16")) is torch.float16

    with pytest.raises(ValueError, match="flaot16"):
        _resolve_torch_dtype("torch.flaot16")

    class _WeirdCarrier:
        def __str__(self) -> str:
            return "weird_dtype_carrier"

    with pytest.raises(ValueError, match="weird_dtype_carrier"):
        _resolve_torch_dtype(_WeirdCarrier())


def test_sequential_dispatcher_resolve_attr_value_dtype() -> None:
    """NativeATenDispatcher._resolve_attr_value resolves valid dtypes and raises on empty or typos."""
    dispatcher = NativeATenDispatcher.__new__(NativeATenDispatcher)
    dispatcher._compute_dtype = torch.float16
    dispatcher._runtime_device = "cpu"

    assert dispatcher._resolve_attr_value({"type": "dtype", "value": "torch.float16"}) is torch.float16
    assert dispatcher._resolve_attr_value({"type": "dtype", "value": "torch.bfloat16"}) is torch.float16

    with pytest.raises(ValueError) as exc_empty:
        dispatcher._resolve_attr_value({"type": "dtype", "value": ""})
    assert repr("") in str(exc_empty.value)

    with pytest.raises(ValueError, match="flaot16"):
        dispatcher._resolve_attr_value({"type": "dtype", "value": "torch.flaot16"})


def test_missing_dtype_keys_refuse_without_float32_fallback() -> None:
    """TensorResolver and CompiledSequence refuse absent dtype keys rather than defaulting to float32."""
    ctx = SimpleNamespace(
        tensor_store={},
        weights_dict={},
        tensors_metadata={"constant_0": {"shape": [2, 2]}},
        device="cpu",
        dtype=torch.float32,
        input_dtypes={},
        graph_inputs={},
        plan_input_dtypes={},
    )
    resolver = TensorResolver(ctx)
    with pytest.raises(ValueError, match="constant_0"):
        resolver.resolve("constant_0")

    seq = CompiledSequence.__new__(CompiledSequence)
    seq.dtype = torch.float32
    seq.device = "cpu"
    seq._tensor_id_to_slot = {}
    with pytest.raises(ValueError, match="dtype arg missing 'value'"):
        seq._compile_arg({"type": "dtype"}, {})
