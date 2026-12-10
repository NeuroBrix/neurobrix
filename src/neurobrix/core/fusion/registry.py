"""Fusion pass gate reader backed by `neurobrix.core.optim.policy.PASS_REGISTRY`."""
from __future__ import annotations

import os
from typing import Mapping, Optional

from neurobrix.core.optim.policy import PASS_REGISTRY

_OPTIM_ENV = {
    "fusion_horizontal": "NBX_OPTIM_FUSION_HORIZONTAL",
    "fusion_vertical": "NBX_OPTIM_FUSION_VERTICAL",
}


class FusionPassRegistry:
    """Evaluates opt-in/disable gates for the lowered fusion passes against `PASS_REGISTRY`."""

    def __init__(self, passes: Mapping[str, str] = _OPTIM_ENV) -> None:
        self._passes = dict(passes)

    def is_enabled(self, name: str, env: Optional[Mapping[str, str]] = None) -> bool:
        """Return True when `name` is a lowered pass enabled by policy and environment."""
        opt_env = self._passes.get(name)
        policy = PASS_REGISTRY.get(name)
        if opt_env is None or policy is None:
            return False
        environ = os.environ if env is None else env
        if environ.get("NBX_DISABLE_FUSION") == "1":
            return False
        if environ.get(f"NBX_DISABLE_{name.upper()}") == "1":
            return False
        val = environ.get(opt_env)
        return (val == "1") if not policy.default_on else (val != "0")


FUSION_REGISTRY = FusionPassRegistry()
