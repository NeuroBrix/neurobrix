"""Shared torch-free execution steps for `flow.type: picture_preparation` (Amendment 69).

Subclassed by `pytorch/core/flow/picture_preparation.py` and `triton/flow/picture_preparation.py`,
which supply only `_to_device_tensor`, `_to_host_numpy`, and `_release_memory`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from neurobrix.core.module.vision.picture_preparation import (
    parse_preparation_spec,
    read_preparation_media,
    run_preparation_sequence,
)


def _component_io_names(topology: Dict[str, Any], comp_name: str, comp_exec: Any) -> tuple[List[str], List[str]]:
    """Resolve input and non-null output variable names for a preparation component."""
    comp_cfg = (topology.get("components") or {}).get(comp_name) or {}
    iface = comp_cfg.get("interface") or {}
    in_names = list(comp_cfg.get("inputs") or iface.get("inputs") or [])
    out_names = [n for n in (comp_cfg.get("outputs") or iface.get("outputs") or []) if n]
    if not in_names:
        prefix = f"{comp_name}."
        for conn in topology.get("connections") or ():
            tgt = conn.get("to") if isinstance(conn, dict) else None
            if isinstance(tgt, str) and tgt.startswith(prefix):
                name = tgt[len(prefix):]
                if name not in in_names:
                    in_names.append(name)
    if not in_names and comp_exec is not None:
        graph = getattr(comp_exec, "graph", None)
        if graph is not None and getattr(graph, "inputs", None):
            in_names = [getattr(x, "name", str(x)) for x in graph.inputs]
    if not out_names and comp_exec is not None:
        graph = getattr(comp_exec, "graph", None)
        if graph is not None and getattr(graph, "outputs", None):
            out_names = [getattr(x, "name", str(x)) for x in graph.outputs if x]
    return in_names, out_names


class PicturePreparationSteps:
    """Shared mixin for `picture_preparation` flow handlers (both PyTorch and Triton branches)."""

    def _to_device_tensor(self, arr: np.ndarray, comp_name: str) -> Any:
        raise NotImplementedError

    def _to_host_numpy(self, tensor: Any) -> np.ndarray:
        raise NotImplementedError

    def _release_memory(self) -> None:
        raise NotImplementedError

    def _run_component_step(
        self, comp_name: str, in_names: Sequence[str], out_names: Sequence[str],
        gives_method: str, np_tensors: Sequence[np.ndarray],
    ) -> Any:
        resolved = self.ctx.variable_resolver.resolved
        if len(np_tensors) != len(in_names):
            raise RuntimeError(
                f"ZERO FALLBACK: picture_preparation component {comp_name!r} expects "
                f"{len(in_names)} input(s) ({list(in_names)}), got {len(np_tensors)}."
            )
        for name, arr in zip(in_names, np_tensors):
            t = self._to_device_tensor(arr, comp_name)
            resolved[f"{comp_name}.{name}"] = t
            resolved[f"global.{name}"] = t
        exec_out = self._execute_component(comp_name, "forward", None)
        if gives_method == "skeleton":
            if len(out_names) >= 2:
                sx, sy = resolved.get(f"{comp_name}.{out_names[0]}"), resolved.get(f"{comp_name}.{out_names[1]}")
                if sx is not None and sy is not None:
                    return (self._to_host_numpy(sx), self._to_host_numpy(sy))
            out = exec_out if exec_out is not None else getattr(self, "_get_component_output", lambda _: None)(comp_name)
            if isinstance(out, dict):
                out = list(out.values())
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                return (self._to_host_numpy(out[0]), self._to_host_numpy(out[1]))
            raise RuntimeError(f"ZERO FALLBACK: skeleton component {comp_name!r} must produce (simcc_x, simcc_y).")
        out = next((resolved[f"{comp_name}.{n}"] for n in reversed(out_names) if resolved.get(f"{comp_name}.{n}") is not None), None)
        if out is None:
            out = exec_out if exec_out is not None else getattr(self, "_get_component_output", lambda _: None)(comp_name)
        if out is None:
            raise RuntimeError(f"ZERO FALLBACK: picture_preparation component {comp_name!r} produced no output.")
        if isinstance(out, dict):
            out = list(out.values())[-1]
        return self._to_host_numpy(out[-1] if isinstance(out, (tuple, list)) else out)

    def execute(self) -> Dict[str, Any]:
        topology = self.ctx.pkg.topology
        order = (topology.get("flow") or {}).get("order") or []
        if not order:
            raise RuntimeError("ZERO FALLBACK: picture_preparation requires topology.flow.order.")
        comp_name = order[0]
        if comp_name not in self.ctx.executors:
            raise RuntimeError(f"ZERO FALLBACK: picture_preparation component {comp_name!r} has no executor.")
        model = (self.ctx.pkg.manifest or {}).get("model_name", "the container")
        prep = parse_preparation_spec(topology, model=model)
        resolved = self.ctx.variable_resolver.resolved
        frames = resolved.get("global.preparation_frames")
        fps: Optional[float] = resolved.get("global.preparation_fps")
        is_video = bool(resolved.get("global.preparation_is_video", False))
        if frames is None:
            media_path = resolved.get("global.video_path") or resolved.get("global.image_path") or resolved.get("global.input_path")
            if not media_path:
                raise RuntimeError("ZERO FALLBACK: picture_preparation requires --input-image, --video, or global.preparation_frames.")
            frames, fps, is_video = read_preparation_media(media_path)
        in_names, out_names = _component_io_names(topology, comp_name, self.ctx.executors[comp_name])
        if not in_names:
            in_names = ["image1", "image2"] if prep["pictures"] == 2 else ["pixel_values"]
        self._ensure_weights_loaded(comp_name)
        try:
            results = run_preparation_sequence(
                frames, prep,
                lambda ts: self._run_component_step(comp_name, in_names, out_names, prep["gives"]["method"], ts),
                boxes_per_frame=resolved.get("global.preparation_boxes"),
                draws=resolved.get("global.preparation_draws"),
            )
        finally:
            if not self.ctx.persistent_mode:
                self._unload_component_weights(comp_name)
                self._release_memory()
        out_key = "global.prepared_boxes" if prep["gives"]["method"] == "boxes" else "global.prepared_frames"
        resolved[out_key] = results
        resolved["global.output"] = results
        resolved["global.preparation_fps"] = fps
        resolved["global.preparation_is_video"] = is_video
        return self.ctx.variable_resolver.resolve_all()
