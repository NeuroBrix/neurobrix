"""Contract test: triton input_synthesizer recognizes torch.Tensor inputs without importing torch,
while ignoring non-Tensor torch objects such as torch.Size."""
from __future__ import annotations

import sys
from types import SimpleNamespace

from neurobrix.triton.core.runtime.resolution.input_synthesizer import (
    device_and_dtype,
    is_branch_tensor,
    is_torch_input,
)


class _FakeTorchTensor:
    def __init__(self, shape=(3, 8), device="cuda:1", dtype="torch.float16"):
        self.shape = shape
        self.device = device
        self.dtype = dtype


class _FakeTorchSize(tuple):
    __module__ = "torch"


def test_triton_input_synthesizer_recognizes_torch_tensor_and_skips_torch_size(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=_FakeTorchTensor, Size=_FakeTorchSize))
    fake = _FakeTorchTensor(shape=(4, 16), device="cuda:2", dtype="torch.bfloat16")
    size = _FakeTorchSize((4, 16))
    assert is_torch_input(fake) is True
    assert is_branch_tensor(fake) is True
    assert device_and_dtype({"hidden": fake}) == ("cuda:2", "torch.bfloat16")
    assert is_torch_input(size) is False
    assert is_branch_tensor(size) is False
    assert device_and_dtype({"shape": size}) == (None, None)


def test_triton_input_synthesizer_preserves_nbx_device_kind(monkeypatch):
    from nbxtensor import Tensor
    from nbxtensor.dtype import DType

    host = Tensor.empty_host((2, 4), DType.float32)
    dev = type("_Dev", (), {"kind": "metal", "index": 1, "__str__": lambda self: "metal:1"})()
    monkeypatch.setattr(type(host), "device", property(lambda self: dev))
    assert device_and_dtype({"x": host}) == ("metal:1", "fp32")
