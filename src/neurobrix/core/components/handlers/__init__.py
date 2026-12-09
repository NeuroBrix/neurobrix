"""
Component Handlers

Each handler implements component-specific behavior driven by config.

ZERO HARDCODE: All constants are read from profile.json / runtime.json.
"""

from .default_handler import DefaultComponentHandler
from ..registry import register_door_handler

# the VAE handler lives in both branches: registered by name, resolved on the active branch at lookup
register_door_handler("vae", "handlers.vae_handler", "VAEComponentHandler")
from .transformer_handler import TransformerComponentHandler  # noqa: E402
from .text_encoder_handler import TextEncoderComponentHandler  # noqa: E402

__all__ = [
    "DefaultComponentHandler",
    "TransformerComponentHandler",
    "TextEncoderComponentHandler",
]
