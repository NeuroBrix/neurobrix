"""The PyTorch branch's SEQUENTIAL path narrows an op the build saw produce float64 on a device without fp64, by the
same DtypeEngine rule as the compiled path (`DtypeEngine.fp64_ceiling`), never a second one.

Measured 2026-12-06 on the M4 Pro: Z-Image-Turbo `--sequential` stopped at the transformer's RoPE op
`aten.arange::25` (built `dtype=torch.float64`): "Cannot convert a MPS Tensor to float64 dtype as the MPS framework
doesn't support float64". The compiled path ran it: its resolver hands every op to `DtypeEngine.compile_op`, whose
ceiling narrows the request; the sequential dispatcher called the op with the built dtype as it was.

What these tests would see if the code were wrong: a float64 tensor out of the sequential dispatch on an engine
placed on an Apple GPU (red), or a float32 one on an engine placed on a card with fp64 (red).
"""
from __future__ import annotations

import torch

from neurobrix.pytorch.core.dtype.engine import DtypeEngine
from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher
import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

#: Z-Image's `aten.arange::25` as the build recorded it (graph.json), the device kept on the host for this test
_ARANGE = {"args": [{"type": "scalar", "value": 0}, {"type": "scalar", "value": 32}, {"type": "scalar", "value": 2}],
           "kwargs": {"dtype": {"type": "dtype", "value": "torch.float64"}},
           "output_dtypes": ["torch.float64"]}


def _dispatch(hardware, device):
    engine = DtypeEngine(torch.float32, hardware=hardware, device=device)
    seq = NativeATenDispatcher(device="cpu", compute_dtype=torch.float32, dtype_engine=engine)
    return engine, seq.dispatch("aten::arange", [0, 32, 2], dict(_ARANGE))


def test_on_a_device_without_fp64_the_sequential_op_is_narrowed_as_the_compiled_one():
    engine, out = _dispatch(("apple", "apple_m4_pro"), "mps:0")
    assert engine.device_has_fp64 is False
    assert out.dtype == engine.storage_dtype(torch.float64) == torch.float32
    assert torch.equal(out, torch.arange(0, 32, 2, dtype=torch.float32))


def test_on_a_device_with_fp64_the_built_dtype_is_kept():
    engine, out = _dispatch(("nvidia", "volta"), "cuda:0")
    assert engine.device_has_fp64 is True and out.dtype == torch.float64


def test_the_compiled_and_sequential_paths_read_one_ceiling():
    engine = DtypeEngine(torch.float32, hardware=("apple", "apple_m4_pro"), device="mps:0")
    narrowed = engine.fp64_ceiling(torch.arange, {"output_dtypes": ["torch.float64"]})
    kept = engine.fp64_ceiling(torch.arange, {"output_dtypes": ["torch.float32"]})
    assert narrowed(0, 4, dtype=torch.float64).dtype == torch.float32
    assert kept is torch.arange


class _Resolver:
    """The resolver's stand-in: the arange has scalar arguments only, read from the op record's args."""
    def resolve_args(self, op_uid, attrs, op_type, op_data):
        return [a["value"] for a in attrs["args"]]

    def normalize_inputs(self, inputs):
        return list(inputs)


def _executor_run(hardware, device):
    """The executor's sequential op path on the op record AS THE BUILD WRITES IT: `output_dtypes` sits on the op,
    beside `attributes`, never inside them. What it would see if the executor did not carry the build's output
    dtypes into the op's attributes: the ceiling reads no float64 and a float64 tensor comes out on a device
    without fp64 (the Z-Image stop)."""
    import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg <-> runtime import cycle)
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    engine = DtypeEngine(torch.float32, hardware=hardware, device=device)
    ex = object.__new__(GraphExecutor)
    ex._dtype_engine, ex._resolver, ex._op_interceptors, ex._op_uid_interceptors = engine, _Resolver(), {}, {}
    ex._sequential_dispatcher = NativeATenDispatcher(device="cpu", compute_dtype=torch.float32, dtype_engine=engine)
    stored = {}
    ex._store_op_outputs = lambda uid, data, result: stored.setdefault(uid, result)
    record = {"op_type": "aten::arange", "output_tensor_ids": ["aten.arange::25::out_0"],
              "attributes": {k: v for k, v in _ARANGE.items() if k != "output_dtypes"},
              "output_dtypes": _ARANGE["output_dtypes"]}
    from neurobrix.pytorch.core.runtime.graph_executor_torch import execute_native_op
    execute_native_op(ex, "aten.arange::25", record, "aten::arange")
    return stored["aten.arange::25"]


def test_the_executor_carries_the_build_s_output_dtypes_to_the_sequential_ceiling():
    assert _executor_run(("apple", "apple_m4_pro"), "mps:0").dtype == torch.float32
    assert _executor_run(("nvidia", "volta"), "cuda:0").dtype == torch.float64
