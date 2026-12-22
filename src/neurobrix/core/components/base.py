"""
Component Handler Base Classes

Defines the ComponentConfig dataclass and ComponentHandler ABC that all
component-specific handlers must implement.

ZERO HARDCODE: All values come from config, never hardcoded.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class ComponentConfig:
    """
    Normalized config loaded from profile.json `config` (contract 2.2).

    All fields are optional except class_name and component_type.
    This dataclass serves as the single source of truth for component metadata.

    ZERO HARDCODE: Values are loaded from cache, not hardcoded defaults.
    """
    # Required fields
    class_name: str           # e.g., "AutoencoderDC", "Transformer2DModel"
    component_type: str       # "vae", "transformer", "text_encoder", "unet"

    # === VAE-specific fields ===
    scaling_factor: Optional[float] = None      # From profile.json (e.g., 0.41407)
    shift_factor: Optional[float] = None        # From profile.json (e.g., 0.1159)
    latent_channels: Optional[int] = None       # From profile.json (e.g., 32 for DC-AE, 4 for KL)

    # === Transformer-specific fields ===
    patch_size: Optional[int] = None            # From profile.json (e.g., 2 for PixArt, 1 for Sana)
    sample_size: Optional[int] = None           # From profile.json (e.g., 128, 32)
    interpolation_scale: Optional[float] = None  # From profile.json (e.g., 2.0 for 4K models)
    attention_head_dim: Optional[int] = None    # From profile.json
    num_attention_heads: Optional[int] = None   # From profile.json
    num_layers: Optional[int] = None            # From profile.json

    # === Text encoder-specific fields ===
    hidden_size: Optional[int] = None           # From profile.json (e.g., 4096 for T5-XXL)
    max_position_embeddings: Optional[int] = None
    vocab_size: Optional[int] = None

    # === Raw config for extension ===
    raw_profile: Dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from the profile's config."""
        if key in self.raw_profile.get("config", {}):
            return self.raw_profile["config"][key]
        return default


class ComponentHandler(ABC):
    """
    Abstract base class for component-specific behavior.

    Each component type (VAE, Transformer, TextEncoder) has a handler that:
    - Transforms inputs before execution (e.g., latent scaling)
    - Modifies weights after loading (e.g., pos_embed scaling)
    - Decides when to use special execution (e.g., tiled decoding)
    - Transforms outputs after execution

    ZERO HARDCODE: All behavior is driven by ComponentConfig.
    """

    def __init__(self, config: ComponentConfig, cache_path: str):
        """
        Initialize handler with config.

        Args:
            config: Normalized component configuration
            cache_path: Path to extracted NBX cache
        """
        self.config = config
        self.cache_path = cache_path
        # Runtime state (set by executor before execution)
        self._runtime_height: Optional[int] = None
        self._runtime_width: Optional[int] = None

    @classmethod
    @abstractmethod
    def can_handle(cls, class_name: str, component_type: str) -> bool:
        """
        Check if this handler supports the given component.

        Args:
            class_name: Component class name (e.g., "AutoencoderDC")
            component_type: Component type (e.g., "vae")

        Returns:
            True if this handler can handle the component
        """
        pass

    # =========================================================================
    # Runtime Resolution (called by executor)
    # =========================================================================

    def set_runtime_resolution(self, height: int, width: int) -> None:
        """
        Set runtime resolution for dynamic calculations.

        Called by RuntimeExecutor before execution to inform handler
        of the current generation resolution.

        Args:
            height: Runtime pixel height
            width: Runtime pixel width
        """
        self._runtime_height = height
        self._runtime_width = width

    # =========================================================================
    # Pre-execution Hooks
    # =========================================================================

    def transform_inputs(self, inputs: Dict[str, Any], phase: str) -> Dict[str, Any]:
        """
        Transform inputs before execution.

        Override in subclass for component-specific input transformations.
        For example, VAE applies scaling_factor to latents in post_loop phase.

        Args:
            inputs: Input dictionary
            phase: Execution phase ("pre_loop", "loop", "post_loop")

        Returns:
            Transformed inputs dictionary
        """
        return inputs

    # =========================================================================
    # Metadata Getters (DATA-DRIVEN)
    # =========================================================================

    def get_latent_scale(self) -> int:
        """The VAE's spatial compression: the VAE components' declared `config.vae_scale_factor` (contract 2.2,
        `resolution.container_size`, the reader the executor and the plan use), refused by name when the container
        states none. Never derived from a block count."""
        from neurobrix.core.runtime.resolution.container_size import vae_scale_factor
        scale = vae_scale_factor(self.cache_path)
        if scale is None:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): component {self.config.class_name} needs the VAE "
                                  f"scale and no VAE component of {self.cache_path} declares config.vae_scale_factor.")
        return scale
