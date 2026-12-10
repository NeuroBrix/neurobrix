"""Contract test: triton input_synthesizer recognizes torch-typed inputs without importing torch."""
from __future__ import annotations

from neurobrix.triton.core.runtime.resolution.input_synthesizer import (
    device_and_dtype,
    is_branch_tensor,
    is_torch_input,
)


def _make_fake_torch_tensor(shape=(3, 8), device="cuda:1", dtype="torch.float16"):
    cls = type("Tensor", (), {"__module__": "torch"})
    inst = cls()
    inst.shape = shape
    inst.device = device
    inst.dtype = dtype
    return inst


def test_triton_input_synthesizer_recognizes_torch_typed_input_without_torch():
    fake = _make_fake_torch_tensor(shape=(4, 16), device="cuda:2", dtype="torch.bfloat16")
    assert is_torch_input(fake) is True
    assert is_branch_tensor(fake) is True
    assert device_and_dtype({"hidden": fake}) == ("cuda:2", "torch.bfloat16")
