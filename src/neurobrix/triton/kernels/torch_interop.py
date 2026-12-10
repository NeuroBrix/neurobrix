"""The Triton branch's torch entry for NBXTensor: a torch tensor (or a numpy array) handed to
the Triton branch as an NBXTensor, through DLPack. Never imports torch: it reads the tensor's own
names (`__dlpack__`, `device.type`, `detach`)."""
from __future__ import annotations

from nbxtensor import Tensor
from nbxtensor.interop import from_dlpack


def torch_to_nbx(tensor, device=None):
    """A torch tensor (or a numpy array) as an NBXTensor, through DLPack (`nbxtensor.interop.from_dlpack`).
    An NBXTensor, None or a non-tensor value passes through unchanged."""
    if tensor is None or isinstance(tensor, Tensor) or not hasattr(tensor, "__dlpack__"):
        return tensor
    if getattr(getattr(tensor, "device", None), "type", "cpu") == "mps":
        tensor = tensor.cpu()
    return from_dlpack(tensor.detach() if hasattr(tensor, "detach") else tensor, device=device)
