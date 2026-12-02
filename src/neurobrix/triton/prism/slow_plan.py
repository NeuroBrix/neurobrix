"""Slow-plan detection and honest duration/rate estimation for Prism plans (Triton twin — zero Torch).

A plan requires explicit user consent (`requires_slow_consent = True`) when Prism
selects a last-resort slow path (CPU offload, layer streaming, or full CPU execution)
or when the estimated wall-clock duration reaches at least 3600 seconds (1 hour).
Estimates come only from measured hardware profile facts and never fabricate numbers.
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
    "layer_streaming": "Layer streaming (weights streamed from system RAM)",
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
    estimate_display: str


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
) -> str:
    """Combine duration and optional rate into the contract `estimate_display` string."""
    if estimate_s is None and estimate_rate is None:
        return "unknown"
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
    """Derive tok/s or s/step from an honest duration estimate when request counts are known."""
    if estimate_s is None or not math.isfinite(estimate_s) or estimate_s <= 0.0:
        return None
    if tokens is not None and int(tokens) > 0:
        return {"value": round(float(tokens) / float(estimate_s), 3), "unit": "tok/s"}
    if steps is not None and int(steps) > 0:
        return {"value": round(float(estimate_s) / float(steps), 3), "unit": "s/step"}
    return None


def _plan_weight_bytes(plan: Any) -> float:
    """Total weight bytes carried by the plan, or 0.0 when unavailable."""
    comp_mem = getattr(plan, "component_memory", None) or {}
    total = sum(float(getattr(m, "weight_bytes", 0.0) or 0.0) for m in comp_mem.values())
    if total > 0.0:
        return total
    total_mb = float(getattr(plan, "total_memory_mb", 0.0) or 0.0)
    return total_mb * 1e6 if total_mb > 0.0 else 0.0


def _measured_gbps(strategy: str, hw_profile: Any) -> Optional[float]:
    """Read the relevant measured bandwidth (GB/s) from `hw_profile`, or None if absent."""
    if hw_profile is None:
        return None
    devices = list(getattr(hw_profile, "devices", None) or [])
    dev_measured = (getattr(devices[0], "measured", None) or {}) if devices else {}
    host_measured = getattr(hw_profile, "host_measured", None) or {}
    if strategy in OFFLOAD_STRATEGIES:
        raw = dev_measured.get("h2d_gbps") or host_measured.get("host_memory_gbps")
    elif strategy in CPU_STRATEGIES:
        raw = host_measured.get("host_memory_gbps")
    else:
        raw = dev_measured.get("memory_gbps")
    if raw is None:
        return None
    val = float(raw)
    return val if math.isfinite(val) and val > 0.0 else None


def _estimate_from_hardware_facts(
    plan: Any,
    strategy: str,
    hw_profile: Any,
    *,
    tokens: Optional[int] = None,
    steps: Optional[int] = None,
) -> Optional[float]:
    """Compute a lower-bound duration from measured hardware facts; returns None if facts are absent."""
    weight_bytes = _plan_weight_bytes(plan)
    gbps = _measured_gbps(strategy, hw_profile)
    if weight_bytes <= 0.0 or gbps is None:
        return None
    passes = int(tokens) if (tokens is not None and int(tokens) > 0) else (
        int(steps) if (steps is not None and int(steps) > 0) else 1
    )
    return (weight_bytes * float(passes)) / (gbps * 1e9)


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
    """Read an existing finite non-negative duration estimate from `plan`, if present."""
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
    if estimate_s is None and hw_profile is not None:
        estimate_s = _estimate_from_hardware_facts(plan, effective, hw_profile, tokens=tokens, steps=steps)
    rate = estimate_rate_from_duration(estimate_s, tokens=tokens, steps=steps)
    display = format_estimate_display(estimate_s, rate)
    requires = (effective in SLOW_STRATEGIES) or (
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
