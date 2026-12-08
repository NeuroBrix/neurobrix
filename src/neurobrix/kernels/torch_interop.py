"""The engine's torch boundary for NBXTensor: dtype and device names handed to torch, the device made current for torch,
and the copy of an NBXTensor into a torch tensor (D2D where torch shares the device heap, through the host where it
does not). These are the engine's, not the tensor library's: nbxtensor never imports torch (R-NBXT 6); exchange with
another tensor library goes through DLPack. Moved here from kernels/nbx_tensor.py when nbx_tensor.py entered nbxtensor
(M1, 2026-10-29), unchanged.
"""
from __future__ import annotations

from neurobrix import branch_door
from typing import Any


# ============================================================================
# TORCH DTYPE BOUNDARY — converts NBXDtype ↔ torch.dtype at system edges
# ============================================================================

def nbx_dtype_to_torch(d: Any):
    """Convert NBXDtype to torch.dtype. Used at NBXTensor↔torch boundaries."""
    NBXDtype = branch_door.library("nbxtensor.dtype.nbx_dtype", "NBXDtype")
    torch = branch_door.library("torch")
    _MAP = {
        NBXDtype.float16: torch.float16, NBXDtype.bfloat16: torch.bfloat16,
        NBXDtype.float32: torch.float32, NBXDtype.float64: torch.float64,
        NBXDtype.int8: torch.int8, NBXDtype.int16: torch.int16,
        NBXDtype.int32: torch.int32, NBXDtype.int64: torch.int64,
        NBXDtype.uint8: torch.uint8, NBXDtype.bool_: torch.bool,
        NBXDtype.complex64: torch.complex64, NBXDtype.complex128: torch.complex128,
    }
    return _MAP[d]


# How each detected backend is named to TORCH. The engine's internal token
# for device memory is the string "cuda" on every backend (see
# `device_label`), and that token is deliberate — but it is not a name to
# hand to torch, which resolves it against the build it was compiled with.
# Torch's ROCm build also answers to "cuda"; only Apple differs.
_TORCH_DEVICE_BY_BACKEND = {"cuda": "cuda", "hip": "cuda", "metal": "mps"}

# Whether a torch tensor's `data_ptr()` is a pointer OUR allocator may write
# into. On CUDA and ROCm both allocators sit on the same driver heap, so a
# device-to-device copy straight into the torch tensor is valid and is what
# this bridge has always done. On Metal, torch owns its own MTLBuffers and
# ours are not those: writing there is not slow, it is a SIGSEGV (measured
# 2026-09-10, rc=139 at the first `nbx_to_torch` on this machine).
#
# This is a capability, not a vendor test — adding a backend is adding a row.
_TORCH_SHARES_DEVICE_HEAP = {"cuda": True, "hip": True, "metal": False}





def torch_device_str(device_idx: int) -> str:
    """The torch device string for the backend this process actually detected.

    Was `f"cuda:{idx}"`, written at the one place where the internal token
    crosses into torch. On Apple that asked torch for a CUDA device and got
    `AssertionError: Torch not compiled with CUDA enabled` — which is why
    every oracle test in tests/unit/kernels (161 of them, 13 files) failed
    here without ever comparing a number.
    """
    _nbx_runtime = branch_door.library("nbxtensor.backend.runtime")
    backend = _nbx_runtime.gpu_backend()
    name = _TORCH_DEVICE_BY_BACKEND.get(backend)
    if name is None:
        raise RuntimeError(
            f"ZERO FALLBACK: backend {backend!r} has no torch device name in "
            f"_TORCH_DEVICE_BY_BACKEND ({sorted(_TORCH_DEVICE_BY_BACKEND)}). "
            f"Adding a backend is adding a row, not guessing a name.")
    return f"{name}:{device_idx}"


def torch_to_nbx(tensor, device=None):
    """A torch tensor (or a numpy array) as an NBXTensor, through DLPack (`nbxtensor.interop.from_dlpack`: strides,
    bfloat16 and the producer's lifetime handled there). The engine's part is torch's names: an MPS tensor's buffer
    is torch's on Metal, never this runtime's, so it travels as a host copy; a tensor needing grad is detached. An
    NBXTensor, None or a non-tensor value passes through unchanged."""
    NBXTensor = branch_door.library("nbxtensor.tensor", "NBXTensor")
    if tensor is None or isinstance(tensor, NBXTensor) or not hasattr(tensor, "__dlpack__"):
        return tensor
    from_dlpack = branch_door.library("nbxtensor.interop", "from_dlpack")
    if getattr(getattr(tensor, "device", None), "type", "cpu") == "mps":
        tensor = tensor.cpu()
    return from_dlpack(tensor.detach() if hasattr(tensor, "detach") else tensor, device=device)


def nbx_to_torch(tensor: 'Any'):
    """Convert NBXTensor to torch.Tensor via D2D copy.

    Used at the boundary between triton execution and torch-based pipeline.
    """
    _nbx_runtime = branch_door.library("nbxtensor.backend.runtime")
    copy_to_address, host_bytes = branch_door.library("nbxtensor.interop", "copy_to_address", "host_bytes")
    torch = branch_door.library("torch")
    backend = _nbx_runtime.gpu_backend()
    device = torch_device_str(tensor._device_idx)
    shares_heap = _TORCH_SHARES_DEVICE_HEAP.get(backend)
    if shares_heap is None:
        raise RuntimeError(
            f"ZERO FALLBACK: backend {backend!r} does not say whether torch "
            f"shares its device heap "
            f"({sorted(_TORCH_SHARES_DEVICE_HEAP)}). Copying into a foreign "
            f"allocator's pointer on a guess is how this crashed.")

    if shares_heap:
        t = torch.empty(tensor.shape, dtype=nbx_dtype_to_torch(tensor._dtype),
                        device=device)
        copy_to_address(tensor, t.data_ptr())   # C order into torch's buffer: the library's copy
        return t

    # Separate heaps: the values travel through the host. On unified memory
    # that is a RAM copy, not a bus transfer.
    #
    # Through RAW BYTES, not through `.numpy()`: numpy has no bfloat16, so
    # `_DTYPE_TYPESTR` maps it to '<V2' (opaque 2-byte void) and a bf16
    # tensor would arrive as something torch cannot take — on the dtype most
    # of the hub runs in. `torch.frombuffer` knows bfloat16, so the bytes
    # are typed once, correctly, by the same table that named the device.
    torch_dtype = nbx_dtype_to_torch(tensor._dtype)
    if tensor._nbytes == 0:
        return torch.empty(tuple(tensor.shape), dtype=torch_dtype,
                           device=device)
    flat = torch.frombuffer(host_bytes(tensor), dtype=torch_dtype)
    return flat.reshape(tuple(tensor.shape)).to(device=device)


