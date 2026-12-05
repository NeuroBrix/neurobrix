"""Slow-plan detection and honest duration/rate estimation for Prism plans (PyTorch twin).

A plan requires explicit user consent (`requires_slow_consent = True`) when Prism
selects a last-resort offload strategy (`cpu_offload`, `zero3`, `layer_streaming`),
when a machine with an accelerator falls back to CPU execution (`cpu_execution`,
`full_cpu`, `cpu_only`, `cpu_streaming`, or a component placed on `"cpu"`), or when
Prism's estimated wall-clock duration reaches at least 3600 seconds (1 hour).
On a CPU-only machine (no accelerator devices), only the 1-hour threshold triggers
consent. Estimates come strictly from Prism's own `plan.estimated_s` and report
`"unknown"` whenever Prism has no estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

SLOW_ESTIMATE_THRESHOLD_S: float = 3600.0

SLOW_STRATEGIES = frozenset({
    "cpu_offload",
    "zero3",
    "layer_streaming",
    "full_cpu",
    "cpu_only",
    "cpu_execution",
    "cpu_streaming",
})

OFFLOAD_STRATEGIES = frozenset({"cpu_offload", "zero3", "layer_streaming"})
CPU_STRATEGIES = frozenset({"full_cpu", "cpu_only", "cpu_execution", "cpu_streaming"})

STRATEGY_LABELS: Dict[str, str] = {
    "cpu_offload": "CPU offload (weights streamed from system RAM)",
    "zero3": "CPU offload (weights streamed from system RAM)",
    "layer_streaming": "Layer streaming (weights streamed from disk)",
    "full_cpu": "Full CPU execution",
    "cpu_only": "Full CPU execution",
    "cpu_execution": "Full CPU execution",
    "cpu_streaming": "Full CPU execution (streamed from disk)",
    "single_gpu": "Single GPU",
    "single_gpu_lifecycle": "Single GPU (lifecycle)",
    "vmm_unified": "Unified GPU memory",
    "multi_gpu": "Multi-GPU",
    "component_placement": "Multi-GPU component placement",
    "component_placement_lazy": "Multi-GPU lazy component placement",
    "pipeline_parallel": "Pipeline parallel",
    "block_scatter": "Multi-GPU block scatter",
    "weight_sharding": "Multi-GPU weight sharding",
    "lazy_sequential": "Lazy sequential GPU loading",
}


@dataclass(frozen=True)
class SlowPlanAssessment:
    """Consent decision and honest timing estimate derived from a Prism plan."""

    requires_slow_consent: bool
    strategy: str
    strategy_label: str
    estimate_s: Optional[float]
    estimate_rate: Optional[Dict[str, Any]]
    estimate_display: Optional[str]     # None: the plan holds no estimate (said as "no estimate", never a placeholder)


def strategy_label(strategy: str) -> str:
    """Plain-English label suitable for CLI and UI display."""
    key = str(strategy or "").strip()
    if key in STRATEGY_LABELS:
        return STRATEGY_LABELS[key]
    if not key:
        return "Unknown strategy"
    return key.replace("_", " ").capitalize()


def format_duration(seconds: float) -> str:
    """Format a non-negative duration in seconds as a concise human-readable string."""
    total = max(0.0, float(seconds))
    if total >= 3600.0:
        total_mins = int(round(total / 60.0))
        hours, mins = divmod(total_mins, 60)
        return f"~{hours}h {mins:02d}m"
    if total >= 60.0:
        mins = int(round(total / 60.0))
        return f"~{mins}m"
    return f"~{int(round(total))}s"


def format_rate(rate: Dict[str, Any]) -> str:
    """Format an estimate_rate dict (`{"value", "unit"}`) for display."""
    val = float(rate["value"])
    unit = str(rate["unit"])
    if val >= 10.0:
        num = f"{val:.0f}"
    elif val >= 0.1:
        num = f"{val:.1f}"
    else:
        num = f"{val:.2f}"
    return f"~{num} {unit}"


def format_estimate_display(
    estimate_s: Optional[float],
    estimate_rate: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Combine duration and optional rate into the contract `estimate_display` string; None when there is neither."""
    if estimate_s is None and estimate_rate is None:
        return None
    if estimate_s is not None and estimate_rate is not None:
        return f"{format_duration(estimate_s)} ({format_rate(estimate_rate)})"
    if estimate_s is not None:
        return format_duration(estimate_s)
    return format_rate(estimate_rate)


def estimate_rate_from_duration(
    estimate_s: Optional[float],
    *,
    tokens: Optional[int] = None,
    steps: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Derive tok/s or s/step when a finite positive duration and work count exist."""
    if estimate_s is None or estimate_s <= 0.0:
        return None
    if tokens is not None and int(tokens) > 0:
        return {"value": round(float(tokens) / float(estimate_s), 3), "unit": "tok/s"}
    if steps is not None and int(steps) > 0:
        return {"value": round(float(estimate_s) / float(steps), 3), "unit": "s/step"}
    return None


def _has_accelerator(hw_profile: Any) -> bool:
    """Return True when `hw_profile` exposes at least one accelerator device."""
    return bool(getattr(hw_profile, "devices", None))


def _slow_component_strategy(plan: Any) -> Optional[str]:
    """Return a slow strategy key if any component allocation uses offload or CPU compute."""
    comps = getattr(plan, "components", None) or {}
    for alloc in comps.values():
        alloc_strat = str(getattr(alloc, "strategy", "") or "")
        dev = str(getattr(alloc, "device", "") or "")
        if alloc_strat in SLOW_STRATEGIES:
            return alloc_strat
        if dev.startswith("zero3:"):
            return "cpu_offload"
        if dev == "cpu":
            return "full_cpu"
    return None


def _plan_estimated_seconds(plan: Any) -> Optional[float]:
    """Read Prism's own finite non-negative duration estimate from `plan`, if present."""
    for attr in ("estimated_s", "estimate_s"):
        val = getattr(plan, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0:
            return float(val)
    return None


def assess_slow_plan(
    plan: Any,
    hw_profile: Any = None,
    *,
    tokens: Optional[int] = None,
    steps: Optional[int] = None,
) -> SlowPlanAssessment:
    """Assess whether `plan` requires explicit slow-plan consent and compute honest timing."""
    strat = str(getattr(plan, "strategy", "") or "")
    effective = strat if strat in SLOW_STRATEGIES else (_slow_component_strategy(plan) or strat)
    estimate_s = _plan_estimated_seconds(plan)
    rate = estimate_rate_from_duration(estimate_s, tokens=tokens, steps=steps)
    display = format_estimate_display(estimate_s, rate)
    strategy_is_slow = (effective in OFFLOAD_STRATEGIES) or (
        effective in CPU_STRATEGIES and _has_accelerator(hw_profile)
    )
    requires = strategy_is_slow or (
        estimate_s is not None and estimate_s >= SLOW_ESTIMATE_THRESHOLD_S
    )
    return SlowPlanAssessment(
        requires_slow_consent=bool(requires),
        strategy=effective,
        strategy_label=strategy_label(effective),
        estimate_s=estimate_s,
        estimate_rate=rate,
        estimate_display=display,
    )


def stamp_plan(
    plan: Any,
    hw_profile: Any = None,
    *,
    tokens: Optional[int] = None,
    steps: Optional[int] = None,
) -> SlowPlanAssessment:
    """Assess `plan` and stamp slow-plan metadata fields onto it."""
    assessment = assess_slow_plan(plan, hw_profile, tokens=tokens, steps=steps)
    plan.requires_slow_consent = assessment.requires_slow_consent
    plan.strategy_label = assessment.strategy_label
    plan.estimate_s = assessment.estimate_s
    plan.estimate_rate = assessment.estimate_rate
    plan.estimate_display = assessment.estimate_display
    return assessment


def strategy_run(plan: Any, on_card: bool) -> str:
    """The strategy a plan runs, as a user reads it: its own, unless every component computes on the host — the CPU's
    ("cpu_execution", "Full CPU execution" as the consent says it), whatever rung placed it there. `on_card`: the
    engine computes on the card whatever the placement (the Triton engine): the plan's own strategy."""
    comps = list((getattr(plan, "components", None) or {}).values())
    if on_card or not comps or any(str(getattr(a, "device", "")) != "cpu" for a in comps):
        return str(getattr(plan, "strategy", ""))
    return "cpu_execution"


def busy_refusal(door: str, held_mb: float, fast: str, need: tuple, refusal: BaseException,
                 on_card: bool) -> RuntimeError:
    """The refusal of a busy re-plan that found no plan on the memory free now. `need`: (MB the fast plan `fast` needs,
    MB free, where). `on_card`: the engine computes on the card in every plan (the Triton engine): its figures and the
    engine whose CPU plan runs it, typed (`CpuPlanUnderPyTorch`: the command's door answers it), never "cannot run on
    this machine" — it runs, under the PyTorch engine."""
    said = f"{door}\nRe-planned on the memory free now (machine busy: {held_mb:.0f} MB taken by other applications)"
    if not on_card:
        return RuntimeError(f"{said} — no plan fits it either:\n{str(refusal).splitlines()[0]}")
    from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
    return CpuPlanUnderPyTorch(
        f"{said}: the Triton engine computes on the card in every plan, and its plan {fast} needs {need[0]:,.0f} MB "
        f"{need[2]} while {need[1]:,.0f} MB are free now. The CPU plan runs under the PyTorch engine (`--compiled`).",
        strategy="cpu_execution", strategy_label=strategy_label("cpu_execution"))
