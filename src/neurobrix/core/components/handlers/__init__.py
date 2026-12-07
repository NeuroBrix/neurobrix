"""
Component Handlers

Each handler implements component-specific behavior driven by config.

ZERO HARDCODE: All constants are read from profile.json / runtime.json.
"""

from .default_handler import DefaultComponentHandler
from ..registry import register_door_handler

# the VAE handler lives in the PyTorch branch: registered by name, read through the branch door at lookup (SEP-b)
register_door_handler("vae", "handlers.vae_handler", "VAEComponentHandler", mode="compiled")
from .transformer_handler import TransformerComponentHandler  # noqa: E402
from .text_encoder_handler import TextEncoderComponentHandler  # noqa: E402

__all__ = [
    "DefaultComponentHandler",
    "VAEComponentHandler",
    "TransformerComponentHandler",
    "TextEncoderComponentHandler",
]


# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward   # noqa: E402

__getattr__ = forward(__name__, "pytorch", members={"VAEComponentHandler": "vae_handler"})
