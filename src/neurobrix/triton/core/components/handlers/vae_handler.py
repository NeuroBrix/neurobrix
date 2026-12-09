"""Triton-branch VAE Component Handler (scaling_factor / shift_factor without Torch)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from neurobrix.core.components.base import ComponentHandler
from neurobrix.core.runtime.tensor_compat import is_tensor as _is_tensor


class VAEComponentHandler(ComponentHandler):
    """Handles all VAE variants on the Triton branch without importing torch."""

    SUPPORTED_CLASSES = {
        "AutoencoderKL",
        "AutoencoderDC",
        "AutoencoderTiny",
        "AsymmetricAutoencoderKL",
    }

    @classmethod
    def can_handle(cls, class_name: str, component_type: str) -> bool:
        """Check if this handler supports the component."""
        if component_type == "vae" or class_name in cls.SUPPORTED_CLASSES:
            return True
        class_lower = class_name.lower()
        return "autoencoder" in class_lower or "vae" in class_lower

    def transform_inputs(self, inputs: Dict[str, Any], phase: str) -> Dict[str, Any]:
        """Apply scaling_factor and shift_factor before VAE decode at post_loop."""
        if phase != "post_loop":
            return inputs
        latent_key = self._find_latent_key(inputs)
        if not latent_key:
            return inputs
        latent = inputs[latent_key]
        if not _is_tensor(latent):
            return inputs
        scaling_factor = self.config.scaling_factor
        if scaling_factor is not None and scaling_factor != 0 and scaling_factor != 1.0:
            latent = latent / scaling_factor
        shift_factor = self.config.shift_factor
        if shift_factor is not None and shift_factor != 0.0:
            latent = latent + shift_factor
        inputs[latent_key] = latent
        return inputs

    def get_latent_scale(self) -> int:
        """Return VAE spatial compression factor."""
        if self.config.vae_scale_factor is not None:
            return self.config.vae_scale_factor
        blocks = self.config.block_out_channels
        if blocks:
            return 2 ** (len(blocks) - 1)
        raise RuntimeError(
            f"ZERO FALLBACK: Cannot determine VAE scale factor for {self.config.class_name}. "
            "Missing both 'vae_scale_factor' and 'block_out_channels' in profile.json."
        )

    def _find_latent_key(self, inputs: Dict[str, Any]) -> Optional[str]:
        """Find the 4D/5D latent tensor key in inputs."""
        for key in ("z", "latent", "latents", "hidden_states", "args"):
            if key in inputs and _is_tensor(inputs[key]) and inputs[key].dim() in (4, 5):
                return key
        for key, value in inputs.items():
            if _is_tensor(value) and value.dim() in (4, 5):
                return key
        return None
