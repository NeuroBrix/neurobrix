"""The NBX->torch bridge must name the device it is actually on.

It named `cuda:{idx}` on every machine. On Apple that is
`AssertionError: Torch not compiled with CUDA enabled`, raised at the
boundary before any number is compared - which is why 161 oracle tests in
this directory failed here without ever running their kernel.

Fixing the name then exposed a second defect the first one hid: the copy
wrote into the torch tensor's `data_ptr()`, which is valid only when torch's
allocator and ours sit on the same device heap. On Metal it is a SIGSEGV.
Both are settled by declared tables, not by asking which vendor we are on.
"""
import numpy as np
import pytest

from nbxtensor import tensor as nt
import nbxtensor.backend.runtime as _nbx_runtime

pytest.importorskip("torch")
import tools.nbx_torch_bridge as _ti


def test_every_backend_has_a_torch_name_and_a_heap_answer():
    """The two tables must cover the same backends - a backend named but not
    answered (or the reverse) is the shape of a silent guess."""
    assert set(_ti._TORCH_DEVICE_BY_BACKEND) == set(_ti._TORCH_SHARES_DEVICE_HEAP)


def test_the_internal_token_is_not_what_torch_is_told():
    """`Tensor._device` is the string "cuda" on every backend by design.
    The bridge must not pass that token through."""
    assert _ti._TORCH_DEVICE_BY_BACKEND["metal"] == "mps"
    # torch's ROCm build answers to "cuda"; only Apple differs
    assert _ti._TORCH_DEVICE_BY_BACKEND["hip"] == "cuda"


def test_only_a_shared_heap_may_be_written_into():
    assert _ti._TORCH_SHARES_DEVICE_HEAP["metal"] is False, (
        "writing into a torch MPS tensor's data_ptr from our allocator "
        "segfaults; measured rc=139")
    assert _ti._TORCH_SHARES_DEVICE_HEAP["cuda"] is True
    assert _ti._TORCH_SHARES_DEVICE_HEAP["hip"] is True


def test_an_unknown_backend_refuses_by_name(monkeypatch):
    monkeypatch.setattr(_nbx_runtime, "gpu_backend", lambda: "quantum")
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK.*'quantum'"):
        _ti.torch_device_str(0)


def test_the_bridge_carries_the_values_on_this_machine():
    """The real call, on whatever backend this machine has."""
    a = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
    t = nt.Tensor.from_numpy(np.ascontiguousarray(a))
    out = _ti.nbx_to_torch(t)
    assert out.flatten().tolist() == a.ravel().tolist()
    assert str(out.device).startswith(
        _ti._TORCH_DEVICE_BY_BACKEND[_nbx_runtime.gpu_backend()])


def test_an_empty_tensor_still_crosses():
    t = nt.Tensor.from_numpy(np.zeros((0, 4), dtype=np.float32))
    out = _ti.nbx_to_torch(t)
    assert tuple(out.shape) == (0, 4)


def test_every_dtype_crosses_including_the_one_numpy_cannot_name():
    """The host path goes through raw bytes, not `.numpy()`.

    `_DTYPE_TYPESTR` maps bfloat16 to '<V2' - an opaque 2-byte void, because
    numpy has no bfloat16 - and `numpy()` falls back to '<f4' for anything
    absent from that table. Either way a bf16 tensor would not arrive, and
    bf16 is what most of the hub runs in.
    """
    from nbxtensor import DType

    a = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
    src = nt.Tensor.from_numpy(np.ascontiguousarray(a))
    expected = a.ravel().tolist()

    for nbx_dt in (DType.float32, DType.float16, DType.bfloat16):
        out = _ti.nbx_to_torch(src.to(nbx_dt))
        assert out.float().flatten().tolist() == expected, f"{nbx_dt} lost its values"
        assert out.dtype == _ti.nbx_dtype_to_torch(nbx_dt)


def test_bool_survives_the_crossing():
    b = nt.Tensor.from_numpy(np.array([[True, False], [False, True]]))
    assert _ti.nbx_to_torch(b).flatten().tolist() == [True, False, False, True]


def test_a_tensor_of_no_element_crosses_as_one(monkeypatch):
    """A mask that keeps no row makes a [0, 4] tensor: no byte to copy, its shape and its dtype still cross."""
    from types import SimpleNamespace

    import torch
    monkeypatch.setattr(_nbx_runtime, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(_ti, "torch_device_str", lambda index: "cpu")
    empty = SimpleNamespace(device=SimpleNamespace(index=0), nbx_dtype=_ti.DType.float16,
                            nbytes=lambda: 0, shape=(0, 4))
    out = _ti.nbx_to_torch(empty)
    assert tuple(out.shape) == (0, 4) and out.dtype == torch.float16
