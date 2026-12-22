"""What the compiled CFG engine (core/cfg/engine.CFGEngine) and the Triton one (triton/cfg/engine.TritonCFGEngine) ran
alike, body for body - written once. Torch-free at import (the Triton engine inherits it, R33; the core/cfg package
loads torch); the tensors `apply_guidance` combines are each branch's own.
"""
from __future__ import annotations

import json
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable

#: contract 2.2 `config.cfg_formula`: how a component's two guidance branches combine (closed set)
CFG_FORMULAS = ("uncond_plus_scale_diff", "pos_plus_scale_diff")
#: contract 2.2 `config.guidance_mode` of a diffusion denoiser (closed set): `cfg` runs the two guidance passes
#: [uncond, cond], `embedded` takes the scale as an input of one pass (Flux-style), `none` runs one unguided pass
GUIDANCE_MODES = ("cfg", "embedded", "none")
#: the flow whose loop components are the diffusion denoisers contract 2.2 gives a `guidance_mode`
DIFFUSION_FLOW = "iterative_process"


def _component_fact(cache_path: Any, component: str, key: str, allowed: tuple) -> str:
    """Contract 2.2 `config.<key>` of `component` (`components/<component>/profile.json`), in its closed set, or a
    refusal naming the component and the key. (The contract reader is imported here: this module loads standalone,
    with no package import, test-proved.)"""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    path = Path(cache_path) / "components" / component / "profile.json"
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {path} does not exist; contract 2.2 places "
                              f"'{component}' config.{key} in it.")
    with open(path, encoding="utf-8") as f:
        profile = json.load(f)
    where = f"components/{component}/profile.json"
    config = read_fact(profile, "config", where=where, kind=dict)
    return read_fact(config, key, where=f"{where} config", kind=str, allowed=allowed)


def cfg_formula_of(cache_path: Any, component: str) -> str:
    """Contract 2.2 `config.cfg_formula` of `component`: a guidance combination is the creator's fact, never
    assumed."""
    return _component_fact(cache_path, component, "cfg_formula", CFG_FORMULAS)


def guidance_mode_of(cache_path: Any, topology: dict) -> str:
    """Contract 2.2 `config.guidance_mode` of a diffusion flow's denoisers (`topology.flow.loop.components`), or a
    refusal by name: a flow with no loop component, a denoiser that declares none, two denoisers that disagree (one
    run takes one guidance decision for its whole loop)."""
    from neurobrix.core.config.container_contract import ContractRefusal
    denoisers = list(((topology.get("flow") or {}).get("loop") or {}).get("components") or [])
    if not denoisers:
        raise ContractRefusal("ZERO FALLBACK (red line 23): topology.json flow.loop.components names no denoiser; "
                              "contract 2.2 reads config.guidance_mode from each.")
    modes = {c: _component_fact(cache_path, c, "guidance_mode", GUIDANCE_MODES) for c in denoisers}
    if len(set(modes.values())) != 1:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): the denoisers declare different config.guidance_mode "
                              f"{modes}; one run guides its whole loop one way.")
    return next(iter(modes.values()))


class CFGMode(Enum):
    """CFG execution mode."""
    DISABLED = auto()     # No CFG pass (guidance_mode embedded or none)
    BATCHED = auto()      # Batch [cond, uncond] together (default)
    SEQUENTIAL = auto()   # Run cond/uncond separately (TP strategy)


class CFGSteps:
    """The CFG engine's state and the steps both branches share; each engine inherits it."""

    def __init__(
        self,
        ctx,
        execute_component_fn: Callable[[str, str], Any],
        extract_primary_output_fn: Callable[[str, Any], Any],
        guidance_scale: float = 7.5,
        mode: CFGMode = CFGMode.BATCHED,
    ):
        self._ctx = ctx
        self._execute_component = execute_component_fn
        self._extract_primary_output = extract_primary_output_fn
        self.guidance_scale = guidance_scale
        self.mode = mode
        self._cfg_formulas: dict = {}

    def _cfg_formula(self, comp_name: str) -> str:
        """The loop component's declared guidance combination (`cfg_formula_of`), read once per engine."""
        if comp_name not in self._cfg_formulas:
            self._cfg_formulas[comp_name] = cfg_formula_of(self._ctx.pkg.cache_path, comp_name)
        return self._cfg_formulas[comp_name]

    @property
    def is_enabled(self) -> bool:
        """Check if CFG is enabled (two guidance passes)."""
        return self.mode != CFGMode.DISABLED

    def _split_components(self) -> frozenset:
        """The loop components the plan runs one guidance branch at a time - the plan's decision
        (`ExecutionPlan.cfg_split_components`), never this engine's."""
        return frozenset(getattr(self._ctx.plan, "cfg_split_components", None) or ())

    @staticmethod
    def apply_guidance(cond_output, uncond_output, guidance_scale: float, formula: str):
        """The two guidance branches combined by the component's declared formula (`cfg_formula_of`):
        `uncond_plus_scale_diff` = uncond + scale * (cond - uncond), `pos_plus_scale_diff` = cond + scale * (cond -
        uncond). Pure arithmetic on whatever the branch hands in (torch, nbxtensor or numpy)."""
        if formula == "uncond_plus_scale_diff":
            return uncond_output + guidance_scale * (cond_output - uncond_output)
        if formula == "pos_plus_scale_diff":
            return cond_output + guidance_scale * (cond_output - uncond_output)
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): cfg_formula {formula!r} is not in {CFG_FORMULAS}.")


def guidance_embedding_component(topology: dict):
    """The first loop component that takes a `guidance` input (a guidance-embedding model,
    Flux-style): classifier-free guidance then runs NO batch-2 pass - the scale is embedded. None
    when no loop component declares one. Both Prism twins and the guidance conditioning spec ask it."""
    loop_components = topology.get("flow", {}).get("loop", {}).get("components", [])
    components_data = topology.get("components", {})
    for comp_name in loop_components:
        if "guidance" in components_data.get(comp_name, {}).get("interface", {}).get("inputs", []):
            return comp_name
    return None
