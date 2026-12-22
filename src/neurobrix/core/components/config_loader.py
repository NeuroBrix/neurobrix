"""
Component Config Loader

Loads and normalizes component configuration from cache files.

Source: components/{name}/profile.json `config` (contract 2.2). The runtime.json `attributes` copies are gone
(amendment 17) and the VAE scale is the VAE components' declared `config.vae_scale_factor`
(`core/runtime/resolution/container_size`), never derived from the block count here.

ZERO FALLBACK: Raises explicit errors if required files are missing.
"""

import json
from pathlib import Path

from .base import ComponentConfig


def load_component_config(cache_path: str, component_name: str) -> ComponentConfig:
    """
    Load and normalize config from cache.

    This function reads profile.json for a component
    and creates a normalized ComponentConfig with all relevant fields.

    Args:
        cache_path: Path to extracted NBX cache
        component_name: Name of the component (e.g., "vae", "transformer")

    Returns:
        ComponentConfig with normalized values

    Raises:
        RuntimeError: If profile.json is missing (ZERO FALLBACK)
    """
    cache = Path(cache_path)
    profile_path = cache / "components" / component_name / "profile.json"

    # Load profile.json (REQUIRED)
    if not profile_path.exists():
        raise RuntimeError(
            f"ZERO FALLBACK: Missing profile.json for component '{component_name}' "
            f"at {profile_path}. Re-import: neurobrix remove <model> && neurobrix import <org>/<model>"
        )

    with open(profile_path, encoding="utf-8") as f:
        profile = json.load(f)

    # Extract config section from profile
    cfg = profile.get("config", {})

    # Determine component type
    class_name = cfg.get("_class_name", "Unknown")
    comp_type = _infer_component_type(component_name, class_name)

    return ComponentConfig(
        # Required
        class_name=class_name,
        component_type=comp_type,

        # VAE fields
        scaling_factor=cfg.get("scaling_factor"),
        shift_factor=cfg.get("shift_factor"),
        latent_channels=cfg.get("latent_channels"),

        # Transformer fields
        patch_size=cfg.get("patch_size"),
        sample_size=cfg.get("sample_size"),
        interpolation_scale=cfg.get("interpolation_scale"),
        attention_head_dim=cfg.get("attention_head_dim"),
        num_attention_heads=cfg.get("num_attention_heads"),
        num_layers=cfg.get("num_layers"),

        # Text encoder fields
        hidden_size=cfg.get("hidden_size") or cfg.get("d_model"),
        max_position_embeddings=cfg.get("max_position_embeddings"),
        vocab_size=cfg.get("vocab_size"),

        # Raw config for extension
        raw_profile=profile,
    )


def _infer_component_type(name: str, class_name: str) -> str:
    """
    Infer component type from name or class.

    Uses heuristics based on naming conventions to determine
    the component type when not explicitly specified.

    Args:
        name: Component name (e.g., "vae", "transformer")
        class_name: Class name from config (e.g., "AutoencoderDC")

    Returns:
        Component type string ("vae", "transformer", "text_encoder", "unet", "unknown")
    """
    name_lower = name.lower()
    class_lower = class_name.lower()

    # VAE detection
    if "vae" in name_lower or "autoencoder" in class_lower or "decoder" in class_lower:
        return "vae"

    # Transformer detection
    if "transformer" in class_lower or "dit" in class_lower or "sana" in class_lower:
        return "transformer"

    # Text encoder detection
    if ("encoder" in name_lower and "text" in name_lower) or "t5" in class_lower or "clip" in class_lower:
        return "text_encoder"

    # UNet detection
    if "unet" in class_lower:
        return "unet"

    return "unknown"
