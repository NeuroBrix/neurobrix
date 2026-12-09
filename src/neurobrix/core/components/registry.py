"""
Component Handler Registry

Provides a factory for creating component handlers based on
component type and class name.

Pattern follows the existing SchedulerFactory and FlowHandler registry.

ZERO FALLBACK: Unknown components get DefaultComponentHandler.
"""

from typing import Dict, Type, Optional

from .base import ComponentHandler, ComponentConfig
from .config_loader import load_component_config


# Global registry of component handlers
HANDLER_REGISTRY: Dict[str, Type[ComponentHandler]] = {}


def register_handler(handler_type: str):
    """
    Decorator to register a component handler.

    Usage:
        @register_handler("vae")
        class VAEComponentHandler(ComponentHandler):
            ...

    Args:
        handler_type: The type string to register (e.g., "vae", "transformer")

    Returns:
        Decorator function
    """
    def decorator(cls: Type[ComponentHandler]):
        HANDLER_REGISTRY[handler_type] = cls
        return cls
    return decorator


def register_door_handler(handler_type: str, sub: str, name: str, mode: Optional[str] = None) -> None:
    """Register a handler whose module lives in an engine branch, by name: the entry is read through the branch
    door (`neurobrix.<side>.core.components.<sub>`) at lookup time, so registering imports no branch."""
    HANDLER_REGISTRY.setdefault(handler_type, _DoorHandler(sub, name, mode))


class _DoorHandler:
    """A registry entry resolved through the branch door at lookup time."""

    def __init__(self, sub: str, name: str, mode: Optional[str] = None):
        self.sub, self.name, self.mode = sub, name, mode

    def resolve(self) -> Type[ComponentHandler]:
        from neurobrix import branch_door
        if self.mode is not None and branch_door.side_of(self.mode) != branch_door.side():
            raise branch_door.BranchNotInstalled(
                f"ZERO FALLBACK: component handler {self.name} requires the {branch_door.side_of(self.mode)} "
                f"branch, but the active branch is {branch_door.side()}"
            )
        return getattr(branch_door.module("core.components", self.sub, mode=self.mode), self.name)


def _handler(handler_type: str) -> Type[ComponentHandler]:
    entry = HANDLER_REGISTRY[handler_type]
    if isinstance(entry, _DoorHandler):
        return entry.resolve()
    return entry


def get_component_handler(
    component_name: str,
    component_type: str,
    cache_path: str
) -> ComponentHandler:
    """
    Factory to create appropriate handler for a component.

    Strategy:
    1. Load config from cache (profile.json + runtime.json)
    2. Match handler by can_handle() on class_name
    3. Match handler by component_type
    4. Fall back to DefaultComponentHandler

    Args:
        component_name: Name of the component (e.g., "vae", "transformer")
        component_type: Type hint (e.g., "vae", "transformer", "text_encoder")
        cache_path: Path to extracted NBX cache

    Returns:
        Configured ComponentHandler instance

    Raises:
        RuntimeError: If config loading fails (ZERO FALLBACK)
    """
    # Load normalized config from cache
    config = load_component_config(cache_path, component_name)

    # Strategy 1: Check can_handle() for each registered handler
    for handler_type in list(HANDLER_REGISTRY):
        handler_class = _handler(handler_type)
        if handler_class.can_handle(config.class_name, config.component_type):
            return handler_class(config, cache_path)

    # Strategy 2: Direct match by component_type
    if component_type in HANDLER_REGISTRY:
        handler_class = _handler(component_type)
        return handler_class(config, cache_path)

    # Strategy 3: Match by inferred component_type from config
    if config.component_type in HANDLER_REGISTRY:
        handler_class = _handler(config.component_type)
        return handler_class(config, cache_path)

    # Strategy 4: Fall back to DefaultComponentHandler
    from .handlers.default_handler import DefaultComponentHandler
    return DefaultComponentHandler(config, cache_path)
