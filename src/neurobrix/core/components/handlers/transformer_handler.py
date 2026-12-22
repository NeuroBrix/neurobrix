"""
Transformer Component Handler

Handles DiT-style transformers: Transformer2DModel, SanaTransformer2DModel, etc.

Responsibilities:
- Report the VAE's spatial scale (`ComponentHandler.get_latent_scale`: the VAE components' declared
  `config.vae_scale_factor`, contract 2.2)

A positional table is never resized at load: the graph reads it symbolically, and a computable
table is built by the executor from the graph's own spec.

ZERO HARDCODE: All values from config (patch_size, sample_size, interpolation_scale).
"""
from __future__ import annotations

from ..base import ComponentHandler
from ..registry import register_handler


@register_handler("transformer")
class TransformerComponentHandler(ComponentHandler):
    """
    Handles DiT-style transformers.

    The VAE scale is the container's (`ComponentHandler.get_latent_scale`).
    """

    # Supported transformer class names
    SUPPORTED_CLASSES = {
        "Transformer2DModel",
        "SanaTransformer2DModel",
        "DiTTransformer2DModel",
        "PixArtTransformer2DModel",
    }

    @classmethod
    def can_handle(cls, class_name: str, component_type: str) -> bool:
        """Check if this handler supports the component."""
        if component_type == "transformer":
            return True
        if class_name in cls.SUPPORTED_CLASSES:
            return True
        # Handle class name variations
        class_lower = class_name.lower()
        return "transformer" in class_lower or "dit" in class_lower
