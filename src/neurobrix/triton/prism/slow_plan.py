"""Slow-plan detection and honest duration/rate estimation for Prism plans (Triton twin).

A plan requires explicit user consent (`requires_slow_consent = True`) only when it falls to
the host: Prism selects a last-resort offload strategy (`OFFLOAD_STRATEGIES`), or a machine with
an accelerator falls back to CPU execution (`CPU_STRATEGIES`, or a component placed on `"cpu"`).
A plan that computes on the cards never asks, whatever its estimate; on a CPU-only machine (no
accelerator devices) CPU execution is the plan, not a fall, and asks nothing either. Estimates
come strictly from Prism's own `plan.estimated_s` for the work count the caller states (`tokens`
or `steps`), said with their rate; without that count the figure is not a request's cost (a
daemon's plan is priced at its session's reach) and the assessment holds no estimate (`None`,
said as "no estimate").
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

_log = logging.getLogger(__name__)

OFFLOAD_STRATEGIES = frozenset({"cpu_offload", "zero3", "layer_streaming"})
CPU_STRATEGIES = frozenset({"full_cpu", "cpu_only", "cpu_execution", "cpu_streaming"})
#: the strategies that fall to the host: the only ones the slow-plan consent is asked for
SLOW_STRATEGIES = OFFLOAD_STRATEGIES | CPU_STRATEGIES

STRATEGY_LABELS: Dict[str, str] = {
    "cpu_offload": "CPU offload (weights streamed from system RAM)",
    "zero3": "GPU compute with its weights streamed from system RAM",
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


def _streamed_weights(plan: Any) -> Optional[str]:
    """Where a layer-streaming plan's weights come from, read from the plan itself: a piece held loaded between runs
    (`layer_stream_resident`) is on the accelerator, one held in host memory (`layer_stream_host_held`) comes from the
    system RAM, any other from disk. None when the plan records no pieces (the strategy's fixed label stands)."""
    pieces = getattr(plan, "layer_stream_plan", None) or {}
    if not isinstance(pieces, dict) or not pieces:
        return None
    resident = getattr(plan, "layer_stream_resident", None) or {}
    host_held = getattr(plan, "layer_stream_host_held", None) or {}
    from_disk = from_host = False
    for component, segments in pieces.items():
        streamed = set(range(len(segments or ()))) - set(resident.get(component) or ())
        on_host = set((host_held.get(component) or {}).get("pieces") or ())
        from_disk = from_disk or bool(streamed - on_host)
        from_host = from_host or bool(streamed & on_host)
    if from_disk:
        return "weights streamed from disk"
    if from_host:
        return "weights streamed from system RAM"
    return "weights held on the accelerator"


def _sliced_stretches(plan: Any) -> int:
    """How many stretches of the plan run in slices of a token axis (`layer_stream_chunks`); 0 for any other plan."""
    chunks = getattr(plan, "layer_stream_chunks", None) or {}
    return sum(len(v or ()) for v in chunks.values()) if isinstance(chunks, dict) else 0


def plan_strategy_label(plan: Any, strategy: str) -> str:
    """The label of the strategy `plan` runs, as the plan places it: a layer-streaming plan says where its weights
    come from and how many stretches run in slices of a token axis, read from the plan (never the fixed "weights
    streamed from disk" of a plan that holds them, nor silence on the slices); any other strategy its fixed label."""
    if strategy != "layer_streaming":
        return strategy_label(strategy)
    parts = [w for w in (_streamed_weights(plan),) if w]
    sliced = _sliced_stretches(plan)
    if sliced:
        parts.append(f"{sliced} stretch{'es' if sliced != 1 else ''} in slices of a token axis")
    return f"Layer streaming ({', '.join(parts)})" if parts else strategy_label(strategy)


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
            return "zero3"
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
    request_priced: bool = False,
) -> SlowPlanAssessment:
    """Assess whether `plan` requires explicit slow-plan consent and compute honest timing. The consent keys on the
    strategy alone: a plan on the cards never asks, however long its estimate. The estimate is kept with the rate of
    the request's work count (`tokens`, `steps`), or without a rate where the caller planned for this very request
    (`request_priced`: a one-shot run, the plan command - an upscale has no tokens nor steps, and its plan's figure is
    its cost); otherwise (a daemon's plan, priced at its session's reach) Prism's figure is not a request's cost, and
    a null rate never reads as hours."""
    strat = str(getattr(plan, "strategy", "") or "")
    effective = strat if strat in SLOW_STRATEGIES else (_slow_component_strategy(plan) or strat)
    priced = _plan_estimated_seconds(plan)
    rate = estimate_rate_from_duration(priced, tokens=tokens, steps=steps)
    estimate_s = priced if (rate is not None or request_priced) else None
    display = format_estimate_display(estimate_s, rate)
    requires = (effective in OFFLOAD_STRATEGIES) or (effective in CPU_STRATEGIES and _has_accelerator(hw_profile))
    return SlowPlanAssessment(
        requires_slow_consent=bool(requires),
        strategy=effective,
        strategy_label=plan_strategy_label(plan, effective),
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
    request_priced: bool = False,
) -> SlowPlanAssessment:
    """Assess `plan` and stamp slow-plan metadata fields onto it (`request_priced`: `assess_slow_plan`)."""
    assessment = assess_slow_plan(plan, hw_profile, tokens=tokens, steps=steps, request_priced=request_priced)
    plan.requires_slow_consent = assessment.requires_slow_consent
    plan.strategy_label = assessment.strategy_label
    plan.estimate_s = assessment.estimate_s
    plan.estimate_rate = assessment.estimate_rate
    plan.estimate_display = assessment.estimate_display
    return assessment


def strategy_run(plan: Any, on_card: bool) -> str:
    """The strategy a plan runs, as a user reads it: its own, unless every component computes on the host - the CPU's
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
    engine whose CPU plan runs it, typed (`cpu_plan_refusal`), never a sentence saying the model does not run on the
    machine - it runs, under the PyTorch engine - where `refusal` (the solve's) established that plan; any other
    refusal stays what it is. The typed refusal is what the user reads: the door's own text (the
    pool's figures) stays at the debug level."""
    said = f"Re-planned on the memory free now (machine busy: {held_mb:.0f} MB taken by other applications)"
    from neurobrix.core.runtime.replan import first_in_chain
    from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
    # the engine switch only where the failed solve established the CPU plan (its capacity refusal, typed): a refusal
    # that found the CPU plan over the host RAM, or any other, stays what it is
    if not on_card or first_in_chain(refusal, lambda e: isinstance(e, CpuPlanUnderPyTorch)) is None:
        return RuntimeError(f"{door}\n{said} - no plan fits it either:\n{str(refusal).splitlines()[0]}")
    _log.debug(f"   [Prism] the plan's door before the re-plan: {door}")
    return cpu_plan_refusal(
        f"{said}: the Triton engine computes on the card in every plan, and its plan {fast} needs {need[0]:,.0f} MB "
        f"{need[2]} while {need[1]:,.0f} MB are free now.")


def cpu_plan_refusal(said: str, details: str = "") -> RuntimeError:
    """The Triton engine's refusal where none of its plans fits the card while the PyTorch engine's CPU plan runs the
    model: the busy re-plan's (`busy_refusal`) and the last rung's on an idle card (`PrismSolver._fail_error`). Typed
    (`core/slow_consent.CpuPlanUnderPyTorch`): the command's door answers it - refused when `--triton` was forced, else
    the slow-plan consent asked for that plan. `said`: what the plan needs on the card against what is free; the path
    that runs it follows, said here once; `details`: what comes after (the ladder's record)."""
    from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
    return CpuPlanUnderPyTorch(f"{said} The CPU plan runs under the PyTorch engine (`--compiled`).{details}",
                               strategy="cpu_execution", strategy_label=strategy_label("cpu_execution"))


def room_said(usable: float, free: Optional[float]) -> str:
    """What a component may use on a card, as a user reads it: the usable figure when there is one, never a negative
    figure - when what the run keeps aside (the runtime's growth during a run, its reserves) exceeds what is free, what
    is free and what is kept aside. `free`: the card's free figure the plan was sized on (None: not known)."""
    if usable > 0:
        return f"{usable:,.0f} MB are usable there"
    if free is None:
        return "nothing is usable there: what the run keeps aside exceeds what is free"
    return (f"nothing is usable there: {max(free, 0.0):,.0f} MB are free and the run keeps {free - usable:,.0f} MB "
            f"aside for the runtime's growth during a run and its reserves")


def unmeasured_said(names) -> str:
    """What frees memory on a card that computes in fp16 when the magnitudes of the components `names` were never measured:
    their results are held in fp32, twice as wide, until one run measured them. The record holds whatever the size of
    the request, so a smaller one measures it. Nothing to say of no component."""
    if not names:
        return ""
    return (f"  0. `neurobrix calibrate` on a smaller request of this model: {', '.join(sorted(names))} held in fp32 until "
            f"their magnitudes are measured, then in fp16 at any size\n")


def capacity_refusal(details: str, *, on_card: bool, unified: bool, devices: list, sorted_comps: list,
                     host_mb: Optional[float], overflow: Dict[str, tuple], biggest: tuple) -> RuntimeError:
    """Prism's capacity refusal (`PrismSolver._fail_error`, every rung declined): it opens "No plan fits", gives what
    binds against what is free there and the path that runs it - never that the model does not run on this machine
    (it runs, where the other engine runs it). `on_card`: the engine computes on the card in every plan, its host rungs
    included (the Triton engine); `overflow`: what a host-placed component needs on the card, per rung (card, MB
    usable, {component: MB}); `host_mb`: the host budget, None where nothing gives it (a budget read as zero is
    known: the CPU plan does not fit it); `biggest`: (name, MB) of the largest component the plan did not tile; `details`: the
    ladder's record, after the headline. Under the Triton engine on a discrete card, with the PyTorch engine's CPU plan
    within the host RAM (one component at a time there), typed (`cpu_plan_refusal`): the command's door answers it."""
    card = max(devices, key=lambda d: d.capacity_mb) if devices else None
    name = card.device_string if card is not None else "the device"
    peak_comp, peak = max(((n, m.total_mb) for n, m in sorted_comps), key=lambda x: x[1], default=("?", 0.0))
    host = f"{host_mb:,.0f} MB are available" if host_mb is not None else "the host RAM available is not measured"
    cpu_plan = f"{peak:,.0f} MB of host RAM for {peak_comp}, the CPU plan's largest component, and {host}"
    if unified:      # the host IS the device's memory: no host rung frees a byte of it
        return RuntimeError(
            f"No plan fits the memory of {name}: {biggest[0]} needs {biggest[1]:,.0f} MB and "
            f"{sum(d.capacity_mb for d in devices):,.0f} MB are usable; the last rung, streaming it one segment at a "
            f"time, declined (below). It runs with more memory free or a smaller input.{details}")
    if not on_card:
        return RuntimeError(f"No plan fits the memory free: the last rung, the CPU plan, needs {cpu_plan}. It runs "
                            f"with that much host RAM free or a smaller input.{details}")
    over = [(mb, c, on, usable) for on, usable, comps in overflow.values() for c, mb in comps.items()]
    need, comp, on, usable = max(over) if over else (biggest[1], biggest[0], name, card.capacity_mb if card else 0.0)
    # what is free as the user reads it: the live reading where the plan took one (a busy card's budget is what is free
    # less the runtime's growth, `busy_rung_mb`: said as free, the growth went missing from what the run keeps aside)
    free = next((d.capacity_mb if getattr(d, "live_free_mb", None) is None else d.live_free_mb
                 for d in devices if d.device_string == on), None)
    head = (f"No plan fits the card under the Triton engine: it computes on the card in every plan, its host rungs "
            f"included, and {comp} needs {need:,.0f} MB on {on} while {room_said(usable, free)}.")
    if host_mb is None or peak <= host_mb:
        return cpu_plan_refusal(f"{head} Under the PyTorch engine the CPU plan needs {cpu_plan}.", details)
    return RuntimeError(f"{head} The PyTorch engine's CPU plan (`--compiled`) needs {cpu_plan}: it runs with that "
                        f"much host RAM free, a card with more memory or a smaller input.{details}")
