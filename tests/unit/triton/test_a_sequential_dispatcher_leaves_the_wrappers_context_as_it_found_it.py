"""The Triton-sequential dispatcher sets the wrappers' per-component context only while it runs.

`kernels.wrappers` carries a process-wide context the self-managed wrappers read at call time - the component's compute
dtype (`conv2d_wrapper` sizes its output from it) and the activations-fp16-safe flag. `TritonSequence.run` sets both at
entry and restores them at exit. The sequential dispatcher set them in its CONSTRUCTOR and restored nothing: after one
dispatcher had existed in a process, every later fp32 convolution run outside a sequence was computed under an fp16
compute dtype - the unit suite of 2026-10-18 saw 27 conv kernels red (an fp32 conv2d returning inf above the fp16 range,
depthwise and transposed convs at 3e-4) with every one of them green alone; the leak was
`test_every_triton_site_asks_its_engine`, which merely constructs a dispatcher.

What this test would do if the code were wrong: construction changes the context (red at the first assertion), or the
context is not restored after the run (red at the last).
"""
from __future__ import annotations

import pytest

from nbxtensor.dtype import policy as P
from tests.unit._compute_kept import set_for_test
from nbxtensor import DType

pytest.importorskip("triton")


def test_construction_leaves_the_context_and_the_run_restores_it(monkeypatch):
    from neurobrix.triton.sequential import TritonSequentialDispatcher
    set_for_test(monkeypatch, dtype=DType.float32)
    disp = TritonSequentialDispatcher(0, DType.float16, precision_contract=(True, (), ()), stores_fp64=True)
    assert P.compute().dtype is DType.float32, "constructing a dispatcher changed the wrappers' compute dtype"
    with disp:
        assert P.compute().dtype is DType.float16
    assert P.compute().dtype is DType.float32, "the run did not restore the compute dtype it found"


def test_the_context_is_restored_when_the_run_raises(monkeypatch):
    from neurobrix.triton.sequential import TritonSequentialDispatcher
    set_for_test(monkeypatch, dtype=None)
    disp = TritonSequentialDispatcher(0, DType.float16, stores_fp64=True)
    with pytest.raises(RuntimeError, match="op failed"):
        with disp:
            raise RuntimeError("op failed")
    assert P.compute().dtype is None


def test_an_rms_norm_runs_at_the_epsilon_its_graph_states(monkeypatch):
    """The wrapper's own default (1e-6) is not every model's: a graph that states none is refused, never run at it."""
    from neurobrix.triton import sequential
    disp = sequential.TritonSequentialDispatcher(0, DType.float32, stores_fp64=True)
    monkeypatch.setattr(sequential, "kernel_dispatch", lambda name: lambda *fed, **stated: (name, fed, stated))
    monkeypatch.setattr(disp._dtype_engine, "wrap_op", lambda name, func, op_record=None: func)
    assert disp.dispatch("custom::rms_norm", ["x", "w"], {"kwargs": {"epsilon": 1e-5}}) == (
        "rms_norm", ("x", "w"), {"epsilon": 1e-5})
    with pytest.raises(KeyError, match="epsilon"):
        disp.dispatch("custom::rms_norm", ["x", "w"], {"kwargs": {}})
