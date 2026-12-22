"""torchvision's antialiased bicubic resize, by the tensor library's own function of the same result. The PyTorch branch
has the same function of its own (`neurobrix.pytorch.vision_resize`)."""
import numpy as np
from nbxtensor import vision


def bicubic(pixels: np.ndarray, height: int, width: int, *, in_float32: bool) -> np.ndarray:
    """`pixels` [C, H, W], 8-bit or float32, at `height` x `width`, on the host and in the type they came in.
    8-bit pixels are resized in integers (`transforms.v2.functional.resize`), or, `in_float32`, in float32, kept within
    0 and 255 and rounded back (`transforms.functional.resize`)."""
    return vision.resize_bicubic(pixels, height, width, in_float32=in_float32)
