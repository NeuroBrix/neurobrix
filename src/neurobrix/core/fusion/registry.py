"""Fusion pass gate reader backed by `neurobrix.core.optim.policy.PASS_REGISTRY`."""
from __future__ import annotations

import os
from typing import Mapping, Optional

from neurobrix.core.optim.policy import PASS_REGISTRY, GateClass

_OPTIM_ENV = {
    "fusion_horizontal": "NBX_OPTIM_FUSION_HORIZONTAL",
    "fusion_vertical": "NBX_OPTIM_FUSION_VERTICAL",
}


class FusionPassRegistry:
    """Evaluates opt-in/disable gates for the lowered fusion passes against `PASS_REGISTRY`.

    The default is the pass's `default_on`, for an EXACT pass only; `NBX_OPTIM_<PASS>=1` turns a pass on,
    `=0` turns an on-by-default pass off, and `NBX_DISABLE_FUSION=1` / `NBX_DISABLE_<PASS>=1` turn it off."""

    def is_enabled(self, name: str, env: Optional[Mapping[str, str]] = None) -> bool:
        """Return True when `name` is a lowered pass enabled by policy and environment."""
        opt_env = _OPTIM_ENV.get(name)
        policy = PASS_REGISTRY.get(name)
        if opt_env is None or policy is None:
            return False
        environ = os.environ if env is None else env
        if environ.get("NBX_DISABLE_FUSION") == "1":
            return False
        if environ.get(f"NBX_DISABLE_{name.upper()}") == "1":
            return False
        val = environ.get(opt_env)
        # A FLOATING pass changes floating-point results: it joins only when named, whatever its default_on says.
        on_by_default = policy.default_on and policy.gate_class is GateClass.EXACT
        return (val == "1") if not on_by_default else (val != "0")


FUSION_REGISTRY = FusionPassRegistry()
