"""Zero-Torch unit tests for ``TritonHybridRecurrentState`` default ``nbxtensor.pad`` wiring."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import nbxtensor

from neurobrix.core.runtime.graph.recurrent_state import CausalConvSpec, RecurrentGraphSpec
from neurobrix.triton.recurrent_state import TritonHybridRecurrentState, _default_constant_pad


def _conv_spec(k_size: int = 4) -> RecurrentGraphSpec:
    return RecurrentGraphSpec(
        gdr_ops=(),
        conv_ops=(
            CausalConvSpec(
                op_uid="conv_0",
                kernel_size=k_size,
                channels=2,
                mode="pad_and_slice",
                pad_op_uid=None,
            ),
        ),
    )


def _left_pad_spec(k_size: int = 4) -> RecurrentGraphSpec:
    return RecurrentGraphSpec(
        gdr_ops=(),
        conv_ops=(
            CausalConvSpec(
                op_uid="conv_0",
                kernel_size=k_size,
                channels=2,
                mode="explicit_left_pad",
                pad_op_uid="pad_0",
            ),
        ),
    )


def test_zero_torch_in_subprocess_and_default_pad_adapter():
    src_root = str(Path(__file__).resolve().parents[3] / "src")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import neurobrix.triton.recurrent_state; "
            "assert 'torch' not in sys.modules",
            src_root,
        ],
        check=True,
    )
    state = TritonHybridRecurrentState(_conv_spec())
    assert state._pad_fn is _default_constant_pad


def test_default_pad_binds_constant_mode_to_real_nbxtensor_pad_signature(monkeypatch):
    """Real ``nbxtensor.pad`` rejects positional ``0.0`` as ``mode``; ``_default_constant_pad`` binds ``mode=\"constant\"``."""
    import inspect

    class _FakeTensor:
        shape = (1, 2, 2)
        dtype = "float32"
        device = "cpu"
        ndim = 3

        def narrow(self, dim, start, length):
            return self

        def contiguous(self):
            return self

        def clone(self):
            return self

    # Exercise the real, unpatched nbxtensor.pad validation: positional 0.0 binds to `mode` and fails.
    with pytest.raises(RuntimeError, match=r"pad mode='0\.0' not implemented"):
        nbxtensor.pad(_FakeTensor(), [1, 0], 0.0)

    real_sig = inspect.signature(nbxtensor.pad)
    calls = []

    def _spy_pad(*args, **kwargs):
        bound = real_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        assert bound.arguments["mode"] == "constant", f"expected constant mode, got {bound.arguments['mode']!r}"
        calls.append((list(bound.arguments["pad"]), float(bound.arguments["value"])))
        return bound.arguments["input"]

    monkeypatch.setattr(nbxtensor, "pad", _spy_pad)

    spec = _conv_spec(k_size=4)
    state = TritonHybridRecurrentState(
        spec,
        _conv1d_fn=lambda x, w, b, *a, **kw: x,
        _cat_fn=lambda ts, dim: ts[0],
        _narrow_clone_fn=lambda x, d, s, l: x,
    )
    conv_fn = state._make_conv_pad_and_slice_interceptor(spec.conv_ops[0])
    # Prefill real_l (2) < k_m1 (3) -> pad [1, 0], value 0.0
    conv_fn(_FakeTensor(), None)
    # Decode with prev is not None -> pad [0, 3], value 0.0
    conv_fn(_FakeTensor(), None)

    lp_spec = _left_pad_spec(k_size=4)
    lp_state = TritonHybridRecurrentState(
        lp_spec,
        _cat_fn=lambda ts, dim: ts[0],
        _narrow_clone_fn=lambda x, d, s, l: x,
    )
    lp_fn = lp_state._make_explicit_left_pad_interceptor(lp_spec.conv_ops[0])
    lp_fn(_FakeTensor(), [3, 0], 0.5)

    assert calls == [([1, 0], 0.0), ([0, 3], 0.0), ([3, 0], 0.5), ([1, 0], 0.5)]


def test_recurrent_state_real_nbxtensor_pad_prefill_and_decode_on_device():
    from nbxtensor.memory.allocator import DeviceAllocator

    if DeviceAllocator.device_count() <= 0:
        pytest.skip("requires GPU device for real nbxtensor.pad execution")

    spec = _conv_spec(k_size=4)
    w = nbxtensor.Tensor.from_numpy(np.ones((2, 1, 4), dtype=np.float32))
    state = TritonHybridRecurrentState(spec)
    conv_fn = state._make_conv_pad_and_slice_interceptor(spec.conv_ops[0])

    x_short = nbxtensor.Tensor.from_numpy(np.ones((1, 2, 2), dtype=np.float32))
    y_short = conv_fn(x_short, w, None, 1, 3, 1, 2)
    assert tuple(state.conv_states["conv_0"].shape) == (1, 2, 3)
    assert y_short.shape[0] == 1 and y_short.shape[1] == 2

    x_dec = nbxtensor.Tensor.from_numpy(np.ones((1, 2, 1), dtype=np.float32))
    y_dec = conv_fn(x_dec, w, None, 1, 0, 1, 2)
    assert tuple(y_dec.shape) == (1, 2, 4)
    assert tuple(state.conv_states["conv_0"].shape) == (1, 2, 3)

    state.reset()
    x_long = nbxtensor.Tensor.from_numpy(np.ones((1, 2, 5), dtype=np.float32))
    _ = conv_fn(x_long, w, None, 1, 3, 1, 2)
    assert tuple(state.conv_states["conv_0"].shape) == (1, 2, 3)

    lp_spec = _left_pad_spec(k_size=4)
    lp_state = TritonHybridRecurrentState(lp_spec)
    lp_fn = lp_state._make_explicit_left_pad_interceptor(lp_spec.conv_ops[0])

    out_short = lp_fn(x_short, [3, 0], 0.0)
    assert tuple(out_short.shape) == (1, 2, 5)
    assert tuple(lp_state.conv_states["conv_0"].shape) == (1, 2, 3)

    out_dec = lp_fn(x_dec, [3, 0], 0.0)
    assert tuple(out_dec.shape) == (1, 2, 4)
    assert tuple(lp_state.conv_states["conv_0"].shape) == (1, 2, 3)

    lp_state.reset()
    out_long = lp_fn(x_long, [3, 0], 0.0)
    assert tuple(out_long.shape) == (1, 2, 8)
    assert tuple(lp_state.conv_states["conv_0"].shape) == (1, 2, 3)
