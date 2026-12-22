"""torchvision's antialiased bicubic resize, by the PyTorch kernel torchvision itself calls. The Triton branch has the same
function of its own (`neurobrix.triton.vision_resize`)."""
import numpy as np
import torch
from torch.nn.functional import interpolate


def bicubic(pixels: np.ndarray, height: int, width: int, *, in_float32: bool) -> np.ndarray:
    """`pixels` [C, H, W], 8-bit or float32, at `height` x `width`, on the host and in the type they came in.
    8-bit pixels are resized in integers (`transforms.v2.functional.resize`), or, `in_float32`, in float32, kept within
    0 and 255 and rounded back (`transforms.functional.resize`)."""
    given = torch.from_numpy(np.ascontiguousarray(pixels))[None]
    back = in_float32 and given.dtype == torch.uint8
    out = interpolate(given.float() if back else given, size=(height, width), mode="bicubic", antialias=True)[0]
    return (out.clamp_(0, 255).round_().to(torch.uint8) if back else out).numpy()
