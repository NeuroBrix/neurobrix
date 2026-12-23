"""Sequential VACE `prepared_by` container chaining (Amendment 69, contract f1cd0a09).

Runs each container in `vace_control_conditioning.prepared_by[task].containers` one at a time,
releasing its executor and device memory before loading the next container and before VACE runs.
"""
from __future__ import annotations

import gc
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
    try:
        from neurobrix.core.storage.store import find_container
        found = find_container(container_name)
        if found is not None and Path(found).exists():
            return Path(found)
    except Exception:
        pass
    raise FileNotFoundError(
        f"ZERO FALLBACK: companion container {container_name!r} required by prepared_by was not found "
        f"beside {parent} or in the local container store."
    )


def _run_one_preparer_container(
    container_path: Path,
    inputs: Dict[str, Any],
    *,
    mode: str,
    device: str,
) -> Dict[str, Any]:
    """Load one `picture_preparation` container, execute it, and release its executor & GPU memory."""
    from neurobrix import branch_door
    from neurobrix.core.format.container import NBXContainer

    container = NBXContainer.open(str(container_path))
    executor = None
    try:
        ExecutorCls = branch_door.names("core.runtime", "executor", "RuntimeExecutor")[0]
        executor = ExecutorCls(container, mode=mode, device=device)
        return executor.execute(inputs)
    finally:
        if executor is not None:
            close_fn = getattr(executor, "close", None) or getattr(executor, "unload", None)
            if callable(close_fn):
                close_fn()
            del executor
        close_c = getattr(container, "close", None)
        if callable(close_c):
            close_c()
        del container
        gc.collect()
        if mode == "triton":
            from nbxtensor.memory import release_flow_memory
            release_flow_memory(device)
        else:
            from neurobrix.core.memory.manager import release_flow_memory
            release_flow_memory(device)


def run_vace_preparation_task(
    cache_path: Any,
    topology: Mapping[str, Any],
    model: str,
    control_task: str,
    media_path: Any,
    *,
    mode: str = "compiled",
    device: str = "cpu",
    container_resolver: Optional[Callable[[str, Any], Path]] = None,
    run_container_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    output_dir: Optional[Path] = None,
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
        resolver = container_resolver or resolve_companion_container
        runner = run_container_fn or _run_one_preparer_container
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
            out = runner(cpath, step_inputs, mode=mode, device=device)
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

    out_root = output_dir or Path(tempfile.mkdtemp(prefix="nbx_vace_prep_"))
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
    device: str,
) -> Any:
    """If `control_task` is set, run `prepared_by[control_task]` and return updated `video_path` (or update `inputs`)."""
    if not control_task:
        return video_path
    media = video_path or image_path
    if not media:
        raise ValueError("--control-task / control_task requires --video or --input-image")
    _, _, is_vid, out_path = run_vace_preparation_task(
        cache_path, topology, model, control_task, media, mode=mode, device=device,
    )
    if is_vid:
        return str(out_path)
    from neurobrix.core.module.vision.photo import read_photo
    arr = np.asarray(read_photo(str(out_path), False), dtype=np.float32) / 127.5 - 1.0
    inputs["global.image"] = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, :, None])
    return video_path
