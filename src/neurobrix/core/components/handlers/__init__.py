"""
Component Handlers

Each handler implements component-specific behavior driven by config.

ZERO HARDCODE: All constants are read from profile.json / runtime.json.
"""

from ..registry import register_door_handler
from .default_handler import DefaultComponentHandler

# the VAE handler lives in both branches: registered by name, resolved on the active branch at lookup
register_door_handler("vae", "handlers.vae_handler", "VAEComponentHandler")
from .text_encoder_handler import TextEncoderComponentHandler
from .transformer_handler import TransformerComponentHandler

__all__ = [
    "DefaultComponentHandler",
    "TextEncoderComponentHandler",
    "TransformerComponentHandler",
]
