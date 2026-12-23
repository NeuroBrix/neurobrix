"""Shared torch-free execution steps for `flow.type: face_restoration` (Amendment 69).

Subclassed by `pytorch/core/flow/face_restoration.py` and `triton/flow/face_restoration.py`,
which supply `_to_device_tensor`, `_to_host_numpy`, `_make_noise_drawer`, and `_release_memory`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.module.vision.face_restoration import (
    parse_face_restoration_spec,
    run_face_restoration_pipeline,
)
from neurobrix.core.module.vision.picture_preparation import cv2_interp
from neurobrix.core.runtime.request_options import MissingInput


def _graph_noise_inputs(gpath: Path) -> List[Tuple[str, Tuple[int, ...]]]:
    gdata = json.loads(gpath.read_text(encoding="utf-8"))
    tensors = gdata.get("tensors") if isinstance(gdata.get("tensors"), dict) else {}
    out: List[Tuple[str, Tuple[int, ...]]] = []
    for tid in (gdata.get("input_tensor_ids") or [])[1:]:
        tinfo = tensors.get(tid) if isinstance(tensors.get(tid), dict) else None
        if tinfo and isinstance(tinfo.get("shape"), list) and len(tinfo["shape"]) == 4:
            out.append((str(tinfo.get("input_name") or tid), tuple(int(d) for d in tinfo["shape"])))
    if out:
        return out
    return [
        (str(inp.get("name") or f"noise.{i}"), tuple(int(d) for d in inp["shape"]))
        for i, inp in enumerate((gdata.get("inputs") or [])[1:])
        if isinstance(inp, dict) and isinstance(inp.get("shape"), list) and len(inp["shape"]) == 4
    ]


def _resolve_standalone_inputs(
    resolved: Dict[str, Any],
    defaults: Optional[Dict[str, Any]],
    spec: Dict[str, Any],
    model: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    orig_im = resolved.get("global.orig_image")
    bg_im = resolved.get("global.background_image")
    outscale = resolved.get("global.outscale")
    if orig_im is None:
        image_path = resolved.get("global.image_path") or resolved.get("global.input_path")
        if not image_path:
            raise MissingInput(
                "--input-image",
                f"{model}: face_restoration requires global.orig_image or --input-image.",
            )
        import cv2
        orig_im = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if orig_im is None:
            raise RuntimeError(f"ZERO FALLBACK: face_restoration could not read image {str(image_path)!r}.")
    if outscale is None:
        if defaults is not None and "outscale" in defaults and defaults["outscale"] is not None:
            outscale = read_fact(defaults, "outscale", where=f"{model} runtime/defaults.json", kind=(int, float))
        else:
            raise MissingInput(
                "--outscale",
                f"{model}: face_restoration requires --outscale (or runtime/defaults.json outscale); no default is invented.",
            )
    outscale = float(outscale)
    if bg_im is None:
        th, tw = int(orig_im.shape[0] * outscale), int(orig_im.shape[1] * outscale)
        if (th, tw) == orig_im.shape[:2]:
            bg_im = orig_im.copy()
        else:
            import cv2
            bg_im = cv2.resize(orig_im, (tw, th), interpolation=cv2_interp(spec["paste"]["background_resample"]))
    return orig_im, bg_im, outscale


class FaceRestorationSteps:
    """Shared mixin for `face_restoration` flow handlers (both PyTorch and Triton branches)."""

    def _to_device_tensor(self, arr: np.ndarray, comp_name: str) -> Any:
        raise NotImplementedError

    def _to_host_numpy(self, tensor: Any) -> np.ndarray:
        raise NotImplementedError

    def _make_noise_drawer(
        self,
        seed: Optional[int],
        noise_inputs: Sequence[Tuple[str, Tuple[int, ...]]],
        *,
        keep_stream: bool = False,
    ):
        raise NotImplementedError

    def _restorer_noise_inputs(self, rest_comp: str, noise_kind: Optional[str]) -> List[Tuple[str, Tuple[int, ...]]]:
        if noise_kind is None:
            return []
        comp_cfg = (self.ctx.pkg.topology.get("components") or {}).get(rest_comp) or {}
        if isinstance(comp_cfg.get("noise_inputs"), list):
            return [(str(n), tuple(int(d) for d in sh)) for n, sh in comp_cfg["noise_inputs"]]
        cache_path = getattr(self.ctx.pkg, "cache_path", None)
        gpath = (Path(cache_path) / "components" / rest_comp / "graph.json") if cache_path is not None else None
        out = _graph_noise_inputs(gpath) if (gpath is not None and gpath.exists()) else []
        if out:
            return out
        raise ContractRefusal(
            f"ZERO FALLBACK: face_restoration.restoration.noise={noise_kind!r} requires noise input shapes "
            f"in components/{rest_comp}/graph.json."
        )

    def _release_memory(self) -> None:
        raise NotImplementedError

    def _read_single_output(self, comp_name: str, exec_out: Any = None) -> np.ndarray:
        resolved = self.ctx.variable_resolver.resolved
        comp_cfg = (self.ctx.pkg.topology.get("components") or {}).get(comp_name) or {}
        iface = comp_cfg.get("interface") or {}
        out_names = [n for n in (comp_cfg.get("outputs") or iface.get("outputs") or []) if n]
        for n in out_names:
            val = resolved.get(f"{comp_name}.{n}")
            if val is not None:
                return self._to_host_numpy(val)
        out = exec_out if exec_out is not None else getattr(self, '_get_component_output', lambda _: None)(comp_name)
        if out is None:
            raise RuntimeError(f"ZERO FALLBACK: face_restoration component {comp_name!r} produced no output.")
        if isinstance(out, dict):
            out = next(iter(out.values()))
        elif isinstance(out, (tuple, list)):
            out = out[0]
        return self._to_host_numpy(out)

    def _read_detector_outputs(self, comp_name: str, exec_out: Any = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        resolved = self.ctx.variable_resolver.resolved
        comp_cfg = (self.ctx.pkg.topology.get("components") or {}).get(comp_name) or {}
        iface = comp_cfg.get("interface") or {}
        out_names = [n for n in (comp_cfg.get("outputs") or iface.get("outputs") or []) if n]
        if len(out_names) >= 3:
            vals = [resolved.get(f"{comp_name}.{n}") for n in out_names[:3]]
            if all(v is not None for v in vals):
                return (self._to_host_numpy(vals[0]), self._to_host_numpy(vals[1]), self._to_host_numpy(vals[2]))
        out = exec_out if exec_out is not None else getattr(self, '_get_component_output', lambda _: None)(comp_name)
        vals = list(out.values()) if isinstance(out, dict) else (list(out) if isinstance(out, (tuple, list)) else [])
        if len(vals) >= 3:
            return (self._to_host_numpy(vals[0]), self._to_host_numpy(vals[1]), self._to_host_numpy(vals[2]))
        raise RuntimeError(f"ZERO FALLBACK: face detector {comp_name!r} must produce (boxes, scores, landmarks).")

    def _run_detector(self, det_comp: str, det_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        resolved = self.ctx.variable_resolver.resolved
        self._ensure_weights_loaded(det_comp)
        try:
            t = self._to_device_tensor(det_in, det_comp)
            resolved[f"{det_comp}.image"] = t
            resolved["global.picture"] = t
            exec_out = self._execute_component(det_comp, "forward", None)
            return self._read_detector_outputs(det_comp, exec_out)
        finally:
            if not self.ctx.persistent_mode:
                self._unload_component_weights(det_comp)
                self._release_memory()

    def _run_restorer(
        self,
        rest_comp: str,
        face_in: np.ndarray,
        noises: List[np.ndarray],
        noise_names: Sequence[str],
    ) -> np.ndarray:
        resolved = self.ctx.variable_resolver.resolved
        self._ensure_weights_loaded(rest_comp)
        t = self._to_device_tensor(face_in, rest_comp)
        resolved[f"{rest_comp}.image"] = t
        resolved["global.face"] = t
        for idx, n_arr in enumerate(noises):
            nt = self._to_device_tensor(n_arr, rest_comp)
            gname = noise_names[idx] if idx < len(noise_names) else f"noise.{idx}"
            resolved[f"{rest_comp}.{gname}"] = nt
            resolved[f"{rest_comp}.noise.{idx}"] = nt
            resolved[f"global.face_noise.{idx}"] = nt
        exec_out = self._execute_component(rest_comp, "forward", None)
        return self._read_single_output(rest_comp, exec_out)

    def _run_parser(self, parse_comp: str, face_in: np.ndarray) -> np.ndarray:
        resolved = self.ctx.variable_resolver.resolved
        self._ensure_weights_loaded(parse_comp)
        t = self._to_device_tensor(face_in, parse_comp)
        resolved[f"{parse_comp}.image"] = t
        resolved["global.restored_face"] = t
        exec_out = self._execute_component(parse_comp, "forward", None)
        return self._read_single_output(parse_comp, exec_out)

    def execute(self) -> Dict[str, Any]:
        topology = self.ctx.pkg.topology
        model = (self.ctx.pkg.manifest or {}).get("model_name", "the container")
        spec = parse_face_restoration_spec(topology, model=model)
        resolved = self.ctx.variable_resolver.resolved
        orig_im, bg_im, outscale = _resolve_standalone_inputs(resolved, getattr(self.ctx.pkg, "defaults", None), spec, model)
        det_comp, rest_comp, parse_comp = spec["detection"]["component"], spec["restoration"]["component"], spec["parsing"]["component"]
        for c in (det_comp, rest_comp, parse_comp):
            if c not in self.ctx.executors:
                raise RuntimeError(f"ZERO FALLBACK: face_restoration component {c!r} has no executor.")
        noise_inputs = self._restorer_noise_inputs(rest_comp, spec["restoration"]["noise"])
        noise_names = [n for n, _ in noise_inputs]
        seed = resolved.get("global.seed")
        keep_stream = bool(resolved.get("global.keep_run_stream", False))
        drawer = resolved.get("global.face_noise_drawer") or self._make_noise_drawer(
            int(seed) if seed is not None else None, noise_inputs, keep_stream=keep_stream,
        )
        try:
            result = run_face_restoration_pipeline(
                orig_im, bg_im, float(outscale), spec,
                run_detector=lambda x: self._run_detector(det_comp, x),
                run_restorer=lambda x, ns: self._run_restorer(rest_comp, x, ns, noise_names),
                run_parser=lambda x: self._run_parser(parse_comp, x),
                seed=int(seed) if seed is not None else None,
                noise_drawer=drawer,
            )
        finally:
            if not self.ctx.persistent_mode:
                for c in (rest_comp, parse_comp):
                    self._unload_component_weights(c)
                self._release_memory()
        resolved["global.restored_image"] = result
        resolved["global.output"] = result
        return self.ctx.variable_resolver.resolve_all()
