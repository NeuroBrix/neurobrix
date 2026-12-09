"""Replay signature must accept an nbxtensor.Tensor whose .dtype is a Triton dtype object.

On Mac Metal (TinyLlama-1.1B-Chat-v1.0 --triton), signature() called int(t.dtype),
raising TypeError because Tensor.dtype returns a triton.language.dtype rather than an int.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from nbxtensor import Tensor

from neurobrix.triton import replay


def _seq_with_input(arr: np.ndarray):
    t = Tensor.from_numpy(arr, device="cpu")
    return SimpleNamespace(
        dag={"component_name": "model"},
        _is_multi_device=False,
        _replay_ineligible=False,
        _op_uid_interceptors={},
        _op_interceptors={},
        _ops=[SimpleNamespace(op_type="aten::mm")],
        _num_weights=0,
        _num_inputs=1,
        _arena=[t],
        _symbol_resolver=None,
    )


def test_replay_signature_accepts_cpu_nbxtensor_and_distinguishes_dtypes():
    sig_f32 = replay.signature(_seq_with_input(np.zeros((2, 4), dtype=np.float32)))
    sig_f16 = replay.signature(_seq_with_input(np.zeros((2, 4), dtype=np.float16)))
    assert sig_f32 is not None and sig_f16 is not None
    assert sig_f32 != sig_f16
    assert replay.signature(_seq_with_input(np.zeros((2, 4), dtype=np.float32))) == sig_f32


def test_replay_signature_requires_nbx_dtype():
    import pytest
    bad = SimpleNamespace(
        dag={"component_name": "model"},
        _is_multi_device=False,
        _replay_ineligible=False,
        _op_uid_interceptors={},
        _op_interceptors={},
        _ops=[SimpleNamespace(op_type="aten::mm")],
        _num_weights=0,
        _num_inputs=1,
        _arena=[SimpleNamespace(shape=(2, 4), dtype="float32")],
        _symbol_resolver=None,
    )
    with pytest.raises(AttributeError):
        replay.signature(bad)
