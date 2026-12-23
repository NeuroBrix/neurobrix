"""A numpy stand-in for the library's tensor: what the Triton stepper and the Triton denoising loops call on one, so
they run with no card. bfloat16 is held as float32 rounded to 8 significant bits; an arithmetic between two tensors of
different dtypes is refused, as nothing here should rely on a promotion."""
from types import SimpleNamespace

import numpy as np

_DTYPES = {
    "float32": np.float32,
    "float64": np.float64,
    "float16": np.float16,
    "bfloat16": np.float32,
    "int64": np.int64,
    "bool": np.bool_,
}
_FLOATS = ("float32", "float64", "float16", "bfloat16")


def _rounded(array, dtype):
    if dtype == "bfloat16":
        f32 = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
        u = f32.view(np.uint32)
        lsb = (u >> np.uint32(16)) & np.uint32(1)
        u_bf16 = np.where(
            np.isnan(f32),
            u | np.uint32(0x00400000),
            (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000),
        )
        return u_bf16.view(np.float32)
    return np.asarray(array, dtype=_DTYPES[dtype])


def _name(dtype):
    dtype = str(getattr(dtype, "name", dtype)).rstrip("_")
    return {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "fp64": "float64"}.get(dtype, dtype)


class HostTensor:

    def __init__(self, array, dtype="float32", device=None):
        self.array, self.dtype = _rounded(array, dtype), dtype
        self.device = device if device is not None else HOST

    shape = property(lambda self: self.array.shape)
    nbx_dtype = property(lambda self: self.dtype)

    def _like(self, array):
        return HostTensor(array, self.dtype, self.device)

    def dim(self):
        return self.array.ndim

    def is_floating_point(self):
        return self.dtype in _FLOATS

    def to(self, target):
        if _name(target) not in _DTYPES:                                         # a device
            return HostTensor(self.array, self.dtype, target)
        # the same dtype is the same tensor, as in the library
        return self if _name(target) == self.dtype else HostTensor(self.array, _name(target), self.device)

    def float(self):
        return self.to("float32")

    def numpy(self):
        return self.array

    def item(self):
        return self.array.item()

    def clone(self):
        return self._like(self.array.copy())

    def detach(self):
        return self._like(self.array)

    contiguous = detach

    def reshape(self, *shape):
        return self._like(self.array.reshape(*shape))

    def permute(self, *axes):
        return self._like(self.array.transpose(*axes))

    def unsqueeze(self, axis):
        return self._like(np.expand_dims(self.array, axis))

    def squeeze(self, axis):
        return self._like(np.squeeze(self.array, axis))

    def narrow(self, axis, start, length):
        return self._like(np.take(self.array, range(start, start + length), axis))

    def __getitem__(self, key):
        return self._like(self.array[key])

    def _with(self, other, apply):
        if isinstance(other, HostTensor):
            assert self.dtype == other.dtype, f"{self.dtype} with {other.dtype}"
            return self._like(apply(self.array, other.array))
        return self._like(apply(self.array, self.array.dtype.type(other)))

    def __mul__(self, other):
        return self._with(other, np.multiply)

    def __add__(self, other):
        return self._with(other, np.add)

    def __sub__(self, other):
        return self._with(other, np.subtract)

    def __truediv__(self, other):
        return self._with(other, np.divide)

    __rmul__, __radd__ = __mul__, __add__

    def __neg__(self):
        return self._like(-self.array)

    @staticmethod
    def from_numpy(array, dtype=None, device=None):
        arr = np.asarray(array)
        if arr.dtype == np.uint16:                        # bfloat16 bits
            f32 = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
            return HostTensor(f32, "bfloat16", device)
        return HostTensor(arr, str(arr.dtype), device)


HOST = SimpleNamespace(index=0, type="cpu", kind="cpu")


def cat(parts, dim=0):
    assert len({part.dtype for part in parts}) == 1
    return parts[0]._like(np.concatenate([part.array for part in parts], axis=dim))


def put_under_the_triton_stepper(monkeypatch):
    """The Triton stepper and its draws on `HostTensor`."""
    from neurobrix.triton import run_stream
    from neurobrix.triton.scheduler import stepper
    monkeypatch.setattr(stepper, "Tensor", HostTensor)
    monkeypatch.setattr(run_stream, "Tensor", HostTensor)
    monkeypatch.setattr(stepper.nbxtensor, "clamp", lambda x, low, high: HostTensor(
        np.clip(x.array, low, high), x.dtype, x.device), raising=False)
