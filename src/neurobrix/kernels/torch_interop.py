"""The engine's torch entry for NBXTensor: a torch tensor (or a numpy array) handed to the Triton branch as an
NBXTensor, through DLPack. It never imports torch: it reads the tensor's own names (`__dlpack__`, `device.type`,
`detach`). The reverse direction (an NBXTensor copied into torch, with torch's dtype and device names) is the tests'
and tools' (`tools/nbx_torch_bridge.py`): the engine never needs it. nbxtensor never imports torch (R-NBXT 6).
"""
from __future__ import annotations

from neurobrix import branch_door


def torch_to_nbx(tensor, device=None):
    """A torch tensor (or a numpy array) as an NBXTensor, through DLPack (`nbxtensor.interop.from_dlpack`: strides,
    bfloat16 and the producer's lifetime handled there). The engine's part is torch's names: an MPS tensor's buffer
    is torch's on Metal, never this runtime's, so it travels as a host copy; a tensor needing grad is detached. An
    NBXTensor, None or a non-tensor value passes through unchanged."""
    Tensor = branch_door.library("nbxtensor", "Tensor")
    if tensor is None or isinstance(tensor, Tensor) or not hasattr(tensor, "__dlpack__"):
        return tensor
    from_dlpack = branch_door.library("nbxtensor.interop", "from_dlpack")
    if getattr(getattr(tensor, "device", None), "type", "cpu") == "mps":
        tensor = tensor.cpu()
    return from_dlpack(tensor.detach() if hasattr(tensor, "detach") else tensor, device=device)
