"""The tensor primitives the invariant state (core/state/invariant.InvariantState) asks of the PyTorch branch: compare,
copy, and tell where a tensor lies."""

import torch

_BITS_OF_ITEMSIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def same_bits(a, b) -> bool:
    """Bitwise equality (shape, dtype, device and every bit: -0.0 is not 0.0, a NaN equals its own bits) - the
    invariant state's reuse test (core/state/invariant.py)."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.is_complex():
        a, b = torch.view_as_real(a), torch.view_as_real(b)
    if a.dtype != torch.bool:
        bits = _BITS_OF_ITEMSIZE[a.element_size()]
        a, b = a.contiguous().view(bits), b.contiguous().view(bits)
    return bool(torch.equal(a, b))


def keep(t):
    """The copy the state holds between runs."""
    return t.clone()


def address(t) -> int:
    """Where the first element of `t` lies in memory."""
    return t.untyped_storage().data_ptr() + t.storage_offset() * t.element_size()


def shares_storage(a, b) -> bool:
    """Whether `a` and `b` view one storage."""
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
