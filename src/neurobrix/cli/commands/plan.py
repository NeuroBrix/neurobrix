"""neurobrix plan - Pre-download execution plan & memory estimation command.

Computes a Prism execution plan from a local `.nbx` archive, an installed model,
a compact `plan-inputs` JSON file/URL, or a Hub `<org>/<name>` slug without
downloading or loading `.safetensors` weights. Shares `plan_container` with `run`.
"""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from neurobrix import branch_door as _branch_door
from neurobrix.cli.engine_choice import choose_engine
from neurobrix.cli.json_out import emit, human_lines_to_stderr, wants_json
from neurobrix.cli.utils import find_model, format_size, resolve_model_arg
from neurobrix.core.module.vision.visual_detail import DETAIL
from neurobrix.nbx.plan_inputs import (
    extract_plan_inputs,
    fetch_hub_plan_inputs,
    fetch_plan_inputs_url,
    fetch_remote_nbx_plan_inputs,
    materialize_plan_inputs,
)

log = logging.getLogger(__name__)

_PARTIAL_OFFLOAD_STRATEGIES = frozenset({"expert_store", "component_placement_lazy", "lazy_sequential"})
_HOST_ALLOC_STRATEGIES = frozenset({"expert_store", "zero3", "layer_streaming"})


def _read_plan_inputs_file(path_str: str) -> Tuple[Dict[str, Any], Optional[int]]:
    p = Path(path_str).expanduser()
    pi = json.loads(p.read_text(encoding="utf-8"))
    raw_sz = pi.get("download_size_bytes") or pi.get("fileSize")
    return pi, int(raw_sz) if raw_sz is not None else None


def _resolve_plan_source(
    target: Optional[str],
    *,
    plan_inputs_ref: Optional[str] = None,
    registry: Optional[str] = None,
    force_hub: bool = False,
) -> Tuple[str, Any, Optional[int]]:
    """Resolve CLI input source into `('dir'|'inputs', payload_or_path, source_label, dl_size)`."""
    from neurobrix.cli import utils as _cli_utils
    reg_url = registry or _cli_utils.REGISTRY_URL
    if plan_inputs_ref:
        if plan_inputs_ref.startswith(("http://", "https://")):
            pi, dl_size = fetch_plan_inputs_url(plan_inputs_ref)
            return "plan_inputs_url", pi, dl_size
        pi, dl_size = _read_plan_inputs_file(plan_inputs_ref)
        return "plan_inputs_file", pi, dl_size

    if not target:
        raise ValueError("A model target, .nbx path, or --plan-inputs is required.")
    if target.startswith(("http://", "https://")):
        if urlparse(target).path.endswith(".nbx"):
            pi, dl_size = fetch_remote_nbx_plan_inputs(target)
        else:
            pi, dl_size = fetch_plan_inputs_url(target)
        return "hub", pi, dl_size

    p = Path(target).expanduser()
    if p.is_file():
        if p.suffix == ".json":
            pi, dl_size = _read_plan_inputs_file(str(p))
            return "plan_inputs_file", pi, dl_size
        return "local_nbx", extract_plan_inputs(p), p.stat().st_size

    if p.is_dir() and (p / "manifest.json").is_file():
        return "local_cache", p, None

    if not force_hub:
        try:
            installed_dir = find_model(resolve_model_arg(target))
            return "local_cache", installed_dir, None
        except FileNotFoundError:
            pass

    pi, dl_size = fetch_hub_plan_inputs(reg_url, target)
    return "hub", pi, dl_size


def _build_plan_args(overrides: Dict[str, Any], hardware: Optional[str] = None) -> SimpleNamespace:
    """Build a request namespace forwarding explicit user overrides without inventing defaults."""
    return SimpleNamespace(
        hardware=hardware,
        height=overrides.get("height"),
        width=overrides.get("width"),
        steps=overrides.get("steps"),
        guidance_scale=overrides.get("guidance_scale"),
        num_frames=overrides.get("num_frames"),
        fps=overrides.get("fps"),
        **{name: overrides.get(name) for name in DETAIL if name != "fps"},
        input=overrides.get("input"),
        input_image=overrides.get("input_image"),
        last_image=overrides.get("last_image"),
        seed=None,                                          # sizes nothing
        video=overrides.get("video"),
        video_at=overrides.get("video_at"),
        video_frames=overrides.get("video_frames"),
        audio=overrides.get("audio"),
        input_video=overrides.get("input_video"),
        messages=overrides.get("messages"),
        prompt=overrides.get("prompt"),
        max_tokens=overrides.get("max_tokens"),
        max_context=overrides.get("max_context"),
        rope_factor=overrides.get("rope_factor"),
        batch_size=overrides.get("batch_size"),
        speaker=overrides.get("speaker"),
        mode=overrides.get("mode"),
        no_resolution_binning=bool(overrides.get("no_resolution_binning", False)),
        scoring=overrides.get("scoring"),
        duplex=bool(overrides.get("duplex", False)),
        duplex_window=overrides.get("duplex_window"),
        ssd_stream_budget_mb=int(overrides.get("ssd_stream_budget_mb", 0) or 0),
    )


def _gpu_records(hw_profile: Any) -> Tuple[List[Dict[str, Any]], Optional[float], Optional[float]]:
    """Collect GPU memory facts from `hw_profile` without probing devices when unavailable."""
    devices = list(getattr(hw_profile, "devices", None) or [])
    if not devices:
        return [], None, None
    read_device_sharing = _branch_door.names("prism", "memory_budget", "read_device_sharing")[0]
    gpus: List[Dict[str, Any]] = []
    for dev in devices:
        total_mb = float(getattr(dev, "runtime_total_mb", None) or getattr(dev, "memory_mb", 0) or 0)
        free_mb: Optional[float] = total_mb if getattr(dev, "has_unified_memory", False) else None
        if free_mb is None:
            try:
                reading = read_device_sharing(int(dev.index))
                if getattr(reading, "capacity_mb", 0):
                    total_mb = float(reading.capacity_mb)
                free_mb = float(reading.free_mb)
            except Exception:
                free_mb = None
        gpus.append({
            "index": int(dev.index),
            "name": str(getattr(dev, "model", "")),
            "brand": str(getattr(getattr(dev, "brand", ""), "value", getattr(dev, "brand", ""))),
            "architecture": str(getattr(dev, "architecture", "")),
            "unified_memory": bool(getattr(dev, "has_unified_memory", False)),
            "total_mb": total_mb,
            "free_mb": free_mb,
            "memory_bytes": int(round(total_mb * (1 << 20))),
        })
    card_memory_mb = max((g["total_mb"] for g in gpus), default=None)
    free_vals = [g["free_mb"] for g in gpus if g["free_mb"] is not None]
    return gpus, card_memory_mb, (max(free_vals) if free_vals else None)


def _strategy_tier(plan: Any, assessment: Any, hw_profile: Any) -> str:
    """Map Prism's placement + slow-plan assessment to Studio's user-facing tier."""
    if bool(getattr(assessment, "requires_slow_consent", False)):
        return "slow_consent"
    if not getattr(hw_profile, "devices", None):
        return "cpu"
    if str(getattr(plan, "strategy", "") or "") in _PARTIAL_OFFLOAD_STRATEGIES:
        return "partial_offload"
    for alloc in (getattr(plan, "components", None) or {}).values():
        alloc_strat = str(getattr(alloc, "strategy", "") or "")
        dev = str(getattr(alloc, "device", "") or "")
        if alloc_strat in _HOST_ALLOC_STRATEGIES or dev == "cpu" or dev.startswith("zero3:"):
            return "partial_offload"
    return "all_gpu"


def _format_plan_record(
    *,
    model_name: str,
    family: Any,
    source: str,
    hw_profile: Any,
    resolved_mode: str,
    dl_size: Optional[int],
    total_weights_bytes: int,
    plan: Any,
    prec: Dict[str, Any],
    assessment: Any,
    gpu_info: Tuple[List[Dict[str, Any]], Optional[float], Optional[float]],
) -> Dict[str, Any]:
    gpus, card_memory_mb, card_free_mb = gpu_info
    memory_need_mb = float(prec["planned_memory_mb"])
    return {
        "model": model_name,
        "family": family,
        "source": source,
        "hardware_id": str(getattr(hw_profile, "id", "")),
        "mode": resolved_mode,
        "gpus": gpus,
        "card_memory_mb": card_memory_mb,
        "card_free_mb": card_free_mb,
        "download_size_bytes": dl_size,
        "download_size_mb": (round(dl_size / (1 << 20), 2) if dl_size is not None else None),
        "total_weights_bytes": total_weights_bytes,
        "total_weights_mb": round(total_weights_bytes / (1 << 20), 2),
        "memory_need_bytes": int(round(memory_need_mb * (1 << 20))),
        "memory_need_mb": memory_need_mb,
        "strategy": str(prec["strategy"]),
        "strategy_label": str(assessment.strategy_label),
        "strategy_tier": _strategy_tier(plan, assessment, hw_profile),
        "needs_consent": bool(assessment.requires_slow_consent),
        "estimate_s": assessment.estimate_s,
        "estimate_display": assessment.estimate_display,
        # the re-plan on the memory free now (`PrismSolver.solve_smart`): {"from", "free_now_mb", "held_by_others_mb",
        # "said"} where the machine was busy and the plan run takes is not the plan of the pool's facts; None otherwise
        "busy_replan": getattr(plan, "busy_replan", None),
        "why": prec.get("why"),
        "dtype": prec.get("dtype"),
        "components": prec.get("components") or [],
        "plan_summary": prec,
    }


def _finalize_plan_record(
    planned: Dict[str, Any],
    req_args: SimpleNamespace,
    *,
    source: str,
    dl_size: Optional[int],
    execution_mode: str,
    total_weights_hint: Optional[int],
) -> Dict[str, Any]:
    plan_record = _branch_door.names("prism", "solver", "plan_record")[0]
    stamp_plan = _branch_door.names("prism", "slow_plan", "stamp_plan")[0]
    plan, prof, manifest = planned["execution_plan"], planned["hw_profile"], planned["manifest"]
    model_name = manifest.get("model_name")
    if not model_name:
        raise ValueError("Container manifest declares no 'model_name'.")
    prec = plan_record(plan)
    assessment = stamp_plan(plan, prof, tokens=getattr(req_args, "max_tokens", None), steps=getattr(req_args, "steps", None),
                            request_priced=True)       # planned for this very request: its figure is its cost
    total_weights = (
        int(total_weights_hint)
        if total_weights_hint is not None
        else sum(int(sz) for comp in planned["container"].get_shard_sizes().values() for sz in comp.values())
    )
    return _format_plan_record(
        model_name=str(model_name), family=planned["family"], source=source, hw_profile=prof,
        resolved_mode=execution_mode, dl_size=dl_size, total_weights_bytes=total_weights,
        plan=plan, prec=prec, assessment=assessment, gpu_info=_gpu_records(prof),
    )


def _run_shared_plan(
    container_or_path: Any,
    *,
    source: str,
    dl_size: Optional[int],
    execution_mode: str,
    overrides: Dict[str, Any],
    hardware: Optional[str] = None,
    hw_profile: Any = None,
    total_weights_hint: Optional[int] = None,
    live: bool = False,
) -> Dict[str, Any]:
    """Run the shared `plan_container` brick. `live`: the plan is for this
    machine as it is now (the CLI's `neurobrix plan` without `--hardware`), re-planned on the memory free now as
    `neurobrix run` re-plans (`replan`), so both answer the same strategy on a busy machine; a plan for another
    profile (`--hardware`) or the daemon's read-only door stays the plan of the pool's facts."""
    from neurobrix.cli.commands.run import plan_container

    req_args = _build_plan_args(overrides, hardware=hardware)
    try:
        planned = plan_container(
            container_or_path, req_args, execution_mode,
            hw_profile=hw_profile,
            validate_inputs=False, replan=live,
            check_execution_door=False,
        )
    except FileNotFoundError as exc:
        raise ValueError(
            f"Cannot plan {source} inputs: missing required graph file ({exc.filename or exc})."
        ) from exc
    return _finalize_plan_record(
        planned, req_args, source=source, dl_size=dl_size,
        execution_mode=execution_mode, total_weights_hint=total_weights_hint,
    )


def _plan_materialized_in_scope(
    plan_inputs: Dict[str, Any],
    *,
    source: str,
    dl_size: Optional[int],
    execution_mode: str,
    overrides: Dict[str, Any],
    hardware: Optional[str] = None,
    hw_profile: Any = None,
    live: bool = False,
) -> Dict[str, Any]:
    """Materialize the plan inputs in a temporary container and plan it (`live`: `_run_shared_plan`). The
    container's values are read from its own files, so no process-wide state is set or scoped here."""
    with tempfile.TemporaryDirectory() as td:
        container, _ = materialize_plan_inputs(plan_inputs, Path(td))
        return _run_shared_plan(
            container,
            source=source,
            dl_size=dl_size,
            execution_mode=execution_mode,
            overrides=overrides,
            hardware=hardware,
            hw_profile=hw_profile,
            total_weights_hint=plan_inputs.get("total_weight_bytes"),
            live=live,
        )


def resolve_local_installed_for_plan(target: Any) -> Optional[Path]:
    """Resolve a safe model name (short name or recorded `<org>/<name>`) to an installed cache directory, or None.

    Only inspects entries directly inside `get_cache_dir()`; rejects paths, URLs, traversal segments, and null bytes.
    """
    if not isinstance(target, str):
        return None
    name = target.strip()
    if not name or "\x00" in name or ".." in name or "\\" in name or ":" in name:
        return None
    if name.startswith("/") or name.endswith("/") or name.count("/") > 1:
        return None
    from neurobrix.cli.utils import get_cache_dir
    from neurobrix.nbx.names import recorded_name

    cache_dir = get_cache_dir()
    if not cache_dir.is_dir():
        return None
    short_matches: List[Path] = []
    for entry in sorted(cache_dir.iterdir()):
        if not entry.is_dir() or not (entry / "manifest.json").is_file():
            continue
        try:
            rec = recorded_name(entry)
        except RuntimeError:
            rec = None
        if rec is not None and rec == name:
            return entry
        if "/" not in name:
            if entry.name == name:
                return entry
            if rec is not None and rec.split("/", 1)[1] == name:
                short_matches.append(entry)
    return short_matches[0] if len(short_matches) == 1 else None


def plan_local_installed(
    installed_dir: Path,
    *,
    execution_mode: str,
    hw_profile: Any,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """HTTP-safe entry point: plan an already-installed local cache entry using the daemon read-only profile."""
    if hw_profile is None:
        raise RuntimeError("Daemon hardware profile is not loaded.")
    return _run_shared_plan(
        installed_dir,
        source="local_cache",
        dl_size=None,
        execution_mode=execution_mode,
        overrides=overrides or {},
        hw_profile=hw_profile,
        live=False,
    )


def plan_hub_slug(
    slug: str,
    *,
    execution_mode: str,
    hw_profile: Any,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """HTTP-safe entry point: plan strictly from a validated Hub `<org>/<name>` slug and read-only daemon profile."""
    if hw_profile is None:
        raise RuntimeError("Daemon hardware profile is not loaded.")
    from neurobrix.cli import utils as _cli_utils
    pi, dl_size = fetch_hub_plan_inputs(_cli_utils.REGISTRY_URL, slug)
    return _plan_materialized_in_scope(
        pi,
        source="hub",
        dl_size=dl_size,
        execution_mode=execution_mode,
        overrides=overrides or {},
        hw_profile=hw_profile,
    )


def validate_http_plan_target(slug: Any, *, force_hub: bool = False) -> None:
    """Accept an installed local model name (unless `force_hub`), else require a valid Hub `<org>/<name>` slug."""
    from neurobrix.nbx.plan_inputs import validate_hub_slug
    if force_hub or resolve_local_installed_for_plan(slug) is None:
        validate_hub_slug(slug)


def plan_http_target(
    slug: str,
    *,
    execution_mode: str,
    hw_profile: Any,
    overrides: Optional[Dict[str, Any]] = None,
    force_hub: bool = False,
) -> Dict[str, Any]:
    """HTTP `/v1/plan` dispatcher: resolve locally installed model first (unless `force_hub`), else Hub `<org>/<name>`."""
    local_dir = None if force_hub else resolve_local_installed_for_plan(slug)
    if local_dir is not None:
        return plan_local_installed(local_dir, execution_mode=execution_mode, hw_profile=hw_profile, overrides=overrides)
    return plan_hub_slug(slug, execution_mode=execution_mode, hw_profile=hw_profile, overrides=overrides)


def plan_model(
    target: Optional[str] = None,
    *,
    plan_inputs_ref: Optional[str] = None,
    registry: Optional[str] = None,
    hardware: Optional[str] = None,
    execution_mode: str,
    force_hub: bool = False,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """CLI entry point: compute a `neurobrix.plan/1` record using the shared `plan_container` brick. Without
    `hardware` the plan is this machine's as it is now (`live`): the strategy `neurobrix run` takes."""
    source, payload, dl_size = _resolve_plan_source(
        target, plan_inputs_ref=plan_inputs_ref, registry=registry, force_hub=force_hub,
    )
    live = hardware is None
    if isinstance(payload, Path):
        return _run_shared_plan(
            payload,
            source=source,
            dl_size=dl_size,
            execution_mode=execution_mode,
            overrides=overrides or {},
            hardware=hardware,
            live=live,
        )
    return _plan_materialized_in_scope(
        payload,
        source=source,
        dl_size=dl_size,
        execution_mode=execution_mode,
        overrides=overrides or {},
        hardware=hardware,
        live=live,
    )


def _overrides_from_args(args: Any) -> Dict[str, Any]:
    keys = (
        "height", "width", "steps", "num_frames", "fps", "max_tokens", "max_context",
        "batch_size", "mode", "prompt", "input", "input_image", "last_image", "video", "video_at",
        "video_frames", "audio", "input_video", "messages", "no_resolution_binning",
        "duplex", "duplex_window", "ssd_stream_budget_mb", *(name for name in DETAIL if name != "fps"),
    )
    return {k: getattr(args, k, None) for k in keys if getattr(args, k, None) is not None}


def engine_switch_offer(exc: BaseException, model: Optional[str], execution_mode: str, *, forced: bool,
                        accept_slow: bool, as_data: bool) -> Optional[Dict[str, Any]]:
    """The engine switch `neurobrix run` offers, at the plan's door: no plan of the resolved engine fits the card while
    another engine has the CPU plan (`cli/slow_consent.offer_the_cpu_plan`, the one door of every command). None when
    `exc` carries no such plan. Else, on a console, it does not return (refused when the engine was forced, else the
    consent asked and the plan started again under that engine); asking nothing (`as_data`: `--json`, `/v1/plan`) and
    without the consent, the plan's record of the offer: the engine and plan it names (`engine_switch`), consent needed."""
    from neurobrix.cli.slow_consent import offer_the_cpu_plan
    offer = offer_the_cpu_plan(exc, forced=forced, accept_slow=accept_slow, model=model, as_data=as_data)
    if offer is None:
        return None
    return {"model": model, "mode": execution_mode, "needs_consent": True, "engine_switch": offer}


def cmd_plan(args: Any) -> int:
    """CLI handler for `neurobrix plan`."""
    from neurobrix.cli.commands.run import explicit_engine_mode
    json_mode = wants_json(args)
    execution_mode = None
    try:
        with human_lines_to_stderr(json_mode):
            execution_mode = choose_engine(args, log)
            if execution_mode is None:
                return 1
            rec = plan_model(
                getattr(args, "target", None),
                plan_inputs_ref=getattr(args, "plan_inputs", None),
                registry=getattr(args, "registry", None),
                hardware=getattr(args, "hardware", None),
                execution_mode=execution_mode,
                force_hub=bool(getattr(args, "hub", False)),
                overrides=_overrides_from_args(args),
            )
    except Exception as exc:
        # the engine switch, as `run` offers it (does not return on a console; under --json, the offer as data)
        offer = engine_switch_offer(exc, getattr(args, "target", None), str(execution_mode),
                                    forced=explicit_engine_mode(args) is not None,
                                    accept_slow=bool(getattr(args, "accept_slow", False)), as_data=json_mode)
        if offer is None:
            log.error(f"Error: {exc}")
            return 1
        emit("plan", offer)
        return 0

    if json_mode:
        emit("plan", rec)
        return 0

    print(f"Plan: {rec['model']} ({rec['family'] or 'unknown'})  [{rec['mode']} · {rec['hardware_id']}]")
    if rec["download_size_bytes"] is not None:
        print(f"  Download: {format_size(rec['download_size_bytes'])}")
    print(f"  Weights:  {format_size(rec['total_weights_bytes'])}  |  Planned memory: {rec['memory_need_mb']:.0f} MB")
    if rec["card_memory_mb"] is not None:
        free_txt = f" ({rec['card_free_mb']:.0f} MB free)" if rec["card_free_mb"] is not None else ""
        print(f"  Card:     {rec['card_memory_mb']:.0f} MB{free_txt}")
    print(f"  Strategy: {rec['strategy']} ({rec['strategy_tier']}: {rec['strategy_label']})")
    for comp in rec["components"]:
        if comp["dtype_reason"]:
            print(f"  Dtype:    {comp['name']} in {comp['dtype']}: {comp['dtype_reason']}")
    if rec["needs_consent"]:
        est = f" ({rec['estimate_display']})" if rec["estimate_display"] else ""
        print(f"  Consent:  slow plan - requires user confirmation{est}")
    return 0
