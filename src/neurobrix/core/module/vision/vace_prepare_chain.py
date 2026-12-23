"""Sequential VACE `prepared_by` container chaining (Amendment 69, contract f1cd0a09).

Runs each container in `vace_control_conditioning.prepared_by[task].containers` one at a time,
releasing its executor and device memory before loading the next container and before VACE runs.
"""
from __future__ import annotations

import atexit
import gc
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision.picture_preparation import (
    compute_opencv_bgr_to_grey,
    parse_prepared_by,
    read_preparation_media,
    write_preparation_media,
)
from neurobrix.core.runtime.resolution.vace_spec import declaration as vace_declaration


def resolve_prepared_by_task(
    cache_path: Any,
    topology: Mapping[str, Any],
    model: str,
    control_task: str,
) -> Dict[str, Any]:
    """Return the `prepared_by[control_task]` entry for a VACE container, refusing unknown tasks."""
    decl = vace_declaration(cache_path, topology, model)
    if decl is None:
        raise ContractRefusal(f"ZERO FALLBACK: {model} does not declare vace_control_conditioning.")
    _denoiser, spec = decl
    tasks = parse_prepared_by(spec, model=model)
    if not tasks:
        raise ContractRefusal(f"ZERO FALLBACK: {model} does not declare vace_control_conditioning.prepared_by.")
    if control_task not in tasks:
        raise ValueError(
            f"Unknown --control-task {control_task!r} for {model}; declared tasks: {sorted(tasks)}."
        )
    return tasks[control_task]


def resolve_companion_container(container_name: str, parent_cache_path: Any) -> Path:
    """Locate a companion container directory or `.nbx` file by name (sibling or local store)."""
    cand = Path(container_name)
    if cand.exists():
        return cand
    parent = Path(str(parent_cache_path))
    for base in (parent.parent, parent.parent.parent):
        for name in (container_name, f"{container_name}.nbx"):
            p = base / name
            if p.exists():
                return p
    from neurobrix.core.paths import cache_dir, store_dir
    from neurobrix.nbx.names import NameRefused, resolve
    cdir = cache_dir(create=False)
    try:
        entry, _ = resolve(cdir, container_name)
    except NameRefused:
        entry = container_name
    for base in (cdir, store_dir(create=False)):
        cand = base / entry
        if cand.is_dir() and (cand / "manifest.json").exists():
            nbx = cand / "model.nbx"
            return nbx if nbx.exists() else cand
        nbx_f = base / f"{entry}.nbx"
        if nbx_f.is_file():
            return nbx_f
    raise FileNotFoundError(
        f"ZERO FALLBACK: companion container {container_name!r} required by prepared_by was not found "
        f"beside {parent} or in the local container store."
    )


def _companion_input_hw(inputs: Mapping[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    orig = inputs.get("global.orig_image")
    if isinstance(orig, np.ndarray) and orig.ndim >= 2:
        return int(orig.shape[0]), int(orig.shape[1])
    frames = inputs.get("global.preparation_frames")
    if isinstance(frames, (list, tuple)) and frames and isinstance(frames[0], np.ndarray) and frames[0].ndim >= 2:
        return int(frames[0].shape[0]), int(frames[0].shape[1])
    return None, None


def open_companion_executor(
    container_path: Any,
    plan_hw: Tuple[Optional[int], Optional[int]],
    *,
    mode: str = "compiled",
    hardware_id: Optional[str] = None,
) -> Tuple[Any, Any, Any, Any]:
    """Load & plan one companion container via NBXContainer + PrismSolver + NBXRuntimeLoader + RuntimeExecutor."""
    from neurobrix import branch_door
    from neurobrix.core.runtime.loader import NBXRuntimeLoader
    from neurobrix.nbx import NBXContainer

    branch_door.choose(mode)
    container = NBXContainer.load(str(container_path))
    get_default_hw = branch_door.names("prism", "autodetect", "get_or_create_default_profile", mode=mode)[0]
    launch_profile = branch_door.names("prism", "loader", "launch_profile", mode=mode)[0]
    InputConfig, PrismSolver = branch_door.names("prism", "", "InputConfig", "PrismSolver", mode=mode)
    RuntimeExecutor = branch_door.names("core.runtime", "executor", "RuntimeExecutor", mode=mode)[0]

    hw_profile = launch_profile(hardware_id or get_default_hw(), mode, container_dir=container.cache_path)
    execution_plan = PrismSolver().solve_smart(
        container, hw_profile, InputConfig(batch_size=1, height=plan_hw[0], width=plan_hw[1]), mode=mode,
    )
    if mode in ("triton", "triton_sequential"):
        branch_door.module("dtype", mode="triton").declare_hardware_profile(hw_profile)
    pkg = NBXRuntimeLoader().load(str(container_path))
    executor = RuntimeExecutor(pkg, execution_plan, mode=mode)
    return container, pkg, executor, getattr(executor, "primary_device", None)


def close_companion_executor(executor: Any, mode: str, primary_device: Any) -> None:
    """Unload all companion component weights and release device memory for `mode`."""
    from neurobrix import branch_door
    if executor is not None:
        hold = getattr(executor, "hold_components", None)
        if callable(hold):
            hold(False)
        unload = getattr(executor, "_unload_component_weights", None)
        if callable(unload):
            for name in list(getattr(executor, "executors", {}).keys()):
                unload(name)
        rel_host = getattr(executor, "release_host_tiers", None)
        if callable(rel_host):
            rel_host()
    gc.collect()
    release_fn = branch_door.names("core.runtime", "executor", "release_device_memory", mode=mode)[0]
    if mode in ("triton", "triton_sequential"):
        release_fn(mode, primary_device)
    else:
        release_fn(primary_device)


def run_companion_container(
    container_path: Any,
    inputs: Dict[str, Any],
    *,
    mode: str = "compiled",
    hardware_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Load one companion container via NBXContainer + PrismSolver + NBXRuntimeLoader, execute it, and release memory."""
    container = pkg = executor = primary_device = None
    try:
        container, pkg, executor, primary_device = open_companion_executor(
            container_path, _companion_input_hw(inputs), mode=mode, hardware_id=hardware_id,
        )
        return executor.execute(inputs)
    finally:
        ex, dev = executor, primary_device
        executor = pkg = container = None
        close_companion_executor(ex, mode, dev)


def run_vace_preparation_task(
    cache_path: Any,
    topology: Mapping[str, Any],
    model: str,
    control_task: str,
    media_path: Any,
    *,
    mode: str = "compiled",
    hardware_id: Optional[str] = None,
) -> Tuple[List[np.ndarray], Optional[float], bool, Path]:
    """Execute a VACE `prepared_by[control_task]` pipeline sequentially and write its control media."""
    entry = resolve_prepared_by_task(cache_path, topology, model, control_task)
    frames_rgb, fps, is_video = read_preparation_media(media_path)

    if entry["computes"] is not None:
        comp = entry["computes"]
        if comp != "opencv_bgr_to_grey":
            raise ContractRefusal(
                f"ZERO FALLBACK: unknown prepared_by.computes {comp!r} for task {control_task!r}; "
                f"expected 'opencv_bgr_to_grey'."
            )
        prepared_frames = compute_opencv_bgr_to_grey(frames_rgb)
    else:
        resolver = resolve_companion_container
        runner = run_companion_container
        boxes_per_frame: Optional[List[np.ndarray]] = None
        prepared_frames = []
        containers = entry["containers"]
        for idx, cid in enumerate(containers):
            cpath = resolver(cid, cache_path)
            step_inputs: Dict[str, Any] = {
                "global.preparation_frames": frames_rgb,
                "global.preparation_fps": fps,
                "global.preparation_is_video": is_video,
            }
            if boxes_per_frame is not None:
                step_inputs["global.preparation_boxes"] = boxes_per_frame
            if idx == len(containers) - 1 and entry["draws"] is not None:
                step_inputs["global.preparation_draws"] = entry["draws"]
            out = runner(cpath, step_inputs, mode=mode, hardware_id=hardware_id)
            if "global.prepared_boxes" in out:
                boxes_per_frame = out["global.prepared_boxes"]
            elif "global.prepared_frames" in out:
                prepared_frames = out["global.prepared_frames"]
            else:
                raise RuntimeError(
                    f"ZERO FALLBACK: preparation container {cid!r} produced neither "
                    f"global.prepared_frames nor global.prepared_boxes."
                )
        if not prepared_frames:
            raise RuntimeError(
                f"ZERO FALLBACK: prepared_by.{control_task} produced no prepared control frames."
            )

    out_root = Path(tempfile.mkdtemp(prefix="nbx_vace_prep_"))
    atexit.register(shutil.rmtree, str(out_root), True)
    suffix = ".mp4" if is_video else ".png"
    out_path = out_root / f"prepared_{control_task}{suffix}"
    write_preparation_media(prepared_frames, out_path, fps=fps, is_video=is_video)
    return prepared_frames, fps, is_video, out_path


def apply_vace_control_task(
    cache_path: Any,
    topology: Mapping[str, Any],
    model: str,
    control_task: Optional[str],
    inputs: Dict[str, Any],
    *,
    video_path: Any,
    image_path: Any,
    mode: str,
    hardware_id: Optional[str] = None,
) -> Any:
    """If `control_task` is set, run `prepared_by[control_task]` and return updated `video_path` (or update `inputs`)."""
    if not control_task:
        return video_path
    media = video_path or image_path
    if not media:
        raise ValueError("--control-task / control_task requires --video or --input-image")
    frames, fps, is_vid, out_path = run_vace_preparation_task(
        cache_path, topology, model, control_task, media, mode=mode, hardware_id=hardware_id,
    )
    if is_vid:
        return str(out_path)
    # Control task on a still image: wrap as a 1-frame control clip (mask=1) instead of global.image (mask=0)
    clip_path = out_path.parent / "prepared_control_clip.mp4"
    write_preparation_media(frames, clip_path, fps=fps or 16.0, is_video=True)
    inputs.pop("global.image", None)
    inputs.pop("global.image_path", None)
    return str(clip_path)
