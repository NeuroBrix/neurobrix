"""Two reads of a value the Triton flows share."""

def is_nbx_value(val) -> bool:
    """True when `val` is an `nbxtensor.Tensor` (delegates to the Triton branch's single predicate)."""
    from neurobrix.triton.core.runtime.resolution.list_batched_denoiser import is_nbx_tensor
    return is_nbx_tensor(val)


def float32_host(value):
    """`value` as a numpy array: an NBXTensor cast to float32 then read with `numpy()`, a numpy array
    as it is, or anything else via `np.array`."""
    import numpy as np
    from nbxtensor import Tensor
    if isinstance(value, Tensor):
        return value.to("float32").numpy()
    if isinstance(value, np.ndarray):
        return value
    return np.array(value)
