"""List-batched denoiser I/O (NextDiT / Lumina2 / Z-Image).

The step convention (timestep, prediction sign, guidance formula) is the denoiser's declared one
(`core.runtime.resolution.denoiser_step`).

Pure, torch-free brick (R33): works identically on torch.Tensor (compiled branch)
and NBXTensor (Triton branch) through their shared tensor methods (`narrow`,
`unsqueeze`, `squeeze`, `contiguous`, `__neg__`, `__mul__`, `__add__`, `__sub__`).

100 % data-driven - zero model-name branching:
1. `list_batched_spec(ctx, comp_name)` inspects the denoiser graph / topology inputs
   for dot-indexed list slots (`x.0`, `x.1`, ..., `cap_feats.0`, `cap_feats.1`, ...).
   Returns None for every standard batched denoiser (Flux, SD3, SDXL, Wan, Sana, ...).
2. `trim_caption_embedding`, `build_list_batched_passes`, `unpack_list_batched_output`
   handle unbatched `[C, 1, H, W]` state slices, mask-trimmed `[L_i, D]` captions,
   1-slot or 2-slot graphs, with or without CFG, and output reassembly to `[B, C, H, W]`.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from neurobrix import branch_door as _branch_door

_INDEXED_RE = re.compile(r"^(.+)\.(\d+)$")


def _component_dag(ctx: Any, comp_name: str) -> Optional[Dict[str, Any]]:
    """Return the component DAG dict (from executor._dag or on-disk graph.json)."""
    executors = getattr(ctx, "executors", None) or {}
    executor = executors.get(comp_name)
    dag = getattr(executor, "_dag", None) if executor is not None else None
    if isinstance(dag, dict):
        return dag
    pkg = getattr(ctx, "pkg", None)
    cache_path = getattr(pkg, "cache_path", None) if pkg is not None else None
    if cache_path is not None:
        gp = cache_path / "components" / comp_name / "graph.json"
        if gp.exists():
            try:
                return json.loads(gp.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def _input_shapes_for(ctx: Any, comp_name: str, dag: Optional[Dict[str, Any]]) -> Dict[str, List[int]]:
    """Collect input_name -> shape from the DAG tensors, falling back to topology shapes."""
    shapes: Dict[str, List[int]] = {}
    comp_info = ctx.pkg.topology.get("components", {}).get(comp_name, {})
    for name, shp in (comp_info.get("shapes") or {}).items():
        if isinstance(shp, (list, tuple)):
            shapes[str(name)] = [int(d) for d in shp]
    if dag:
        tensors = dag.get("tensors") or {}
        for tid in dag.get("input_tensor_ids") or []:
            spec = tensors.get(tid) or {}
            iname = spec.get("input_name")
            if not iname and isinstance(tid, str) and tid.startswith("input::"):
                iname = tid[len("input::"):]
            if iname:
                shp = spec.get("shape")
                if isinstance(shp, (list, tuple)):
                    shapes[str(iname)] = [int(d) for d in shp]
                elif str(iname) not in shapes:
                    shapes[str(iname)] = []
    return shapes


def _collect_indexed_groups(all_names: List[str]) -> Dict[str, List[int]]:
    grouped: Dict[str, List[int]] = {}
    for name in all_names:
        m = _INDEXED_RE.match(str(name))
        if m:
            grouped.setdefault(m.group(1), []).append(int(m.group(2)))
    for indices in grouped.values():
        indices.sort()
    return grouped


def _select_state_prefix(
    grouped: Dict[str, List[int]], shapes: Dict[str, List[int]], state_input: Optional[str],
) -> Optional[str]:
    if state_input and state_input in grouped:
        return str(state_input)
    for prefix, indices in grouped.items():
        if 0 in indices and len(shapes.get(f"{prefix}.0", [])) >= 3:
            return prefix
    return None


def _resolve_list_output_names(dag: Optional[Dict[str, Any]], slot_count: int) -> List[str]:
    output_names: List[str] = []
    if dag:
        tensors = dag.get("tensors") or {}
        for oid in dag.get("output_tensor_ids") or []:
            oname = (tensors.get(oid) or {}).get("output_name")
            if oname:
                output_names.append(str(oname))
    if len(output_names) < slot_count:
        return [f"output_{i}" for i in range(slot_count)]
    return output_names[:slot_count]


def _resolve_timestep_input_name(loop_def: Dict[str, Any], all_names: List[str]) -> Optional[str]:
    index_var = str(loop_def.get("index_variable") or "")
    ts_candidate = index_var.split(".", 1)[1] if index_var.startswith("global.") else index_var
    if ts_candidate in all_names:
        return ts_candidate
    for cand in ("t", "timestep", "timesteps"):
        if cand in all_names:
            return cand
    return None


def list_batched_spec(ctx: Any, comp_name: str) -> Optional[Dict[str, Any]]:
    """Detect dot-indexed list-batched denoiser inputs (e.g. x.0 / cap_feats.0)."""
    dag = _component_dag(ctx, comp_name)
    shapes = _input_shapes_for(ctx, comp_name, dag)
    comp_info = ctx.pkg.topology.get("components", {}).get(comp_name, {})
    all_names = list(shapes.keys()) + [
        n for n in (comp_info.get("interface", {}).get("inputs", []) or []) if n not in shapes
    ]
    grouped = _collect_indexed_groups(all_names)
    if not grouped:
        return None
    loop_def = ctx.pkg.topology.get("flow", {}).get("loop", {})
    state_prefix = _select_state_prefix(grouped, shapes, loop_def.get("state_input"))
    if state_prefix is None:
        return None
    state_indices = grouped[state_prefix]
    slot_count = len(state_indices)
    if state_indices != list(range(slot_count)):
        raise RuntimeError(
            f"ZERO FALLBACK: list-batched denoiser '{comp_name}' has non-contiguous "
            f"state slots for '{state_prefix}': {state_indices}."
        )
    state0_shape = shapes.get(f"{state_prefix}.0", [])
    frame_axis: Optional[int] = 1 if (len(state0_shape) == 4 and state0_shape[1] == 1) else None
    cond_prefix = next(
        (p for p, idx in grouped.items() if p != state_prefix and idx == list(range(slot_count))),
        None,
    )
    return {
        "state_prefix": state_prefix,
        "cond_prefix": cond_prefix,
        "slot_count": slot_count,
        "frame_axis": frame_axis,
        "timestep_input": _resolve_timestep_input_name(loop_def, all_names),
        "output_names": _resolve_list_output_names(dag, slot_count),
        "state0_shape": state0_shape,
    }


def resolve_state_variable_alias(ctx: Any, state_key: str) -> Any:
    """Resolve `state_key`, aliasing to the declared `state_tensor` variable when absent.

    Some topologies name `flow.loop.state_variable` after the denoiser argument
    (e.g. `global.x` or `global.img`) while `runtime/variables.json` allocates the
    latent under `global.latents` (`role: "state_tensor"`).
    """
    vr = ctx.variable_resolver
    try:
        val = vr.get(state_key)
        if val is not None:
            return val
    except Exception:
        pass

    variables = getattr(ctx.pkg, "variables", None) or {}
    for var_name, spec in variables.items():
        if isinstance(spec, dict) and spec.get("role") == "state_tensor" and var_name != state_key:
            val = vr.get(var_name)
            if val is not None:
                vr.set(state_key, val)
                return val

    # Final lookup raises the original ZERO FALLBACK error from VariableResolver.
    return vr.get(state_key)


def resolve_caption_source_key(
    ctx: Any,
    enc_name: str,
    comp_name: Optional[str] = None,
    cond_prefix: Optional[str] = None,
) -> Optional[str]:
    """Return the topology-declared hidden-state output key for `enc_name` (e.g. `text_encoder.output_35`)."""
    topo = getattr(ctx.pkg, "topology", None) or {}
    conns = topo.get("connections") or []
    prefix = f"{enc_name}."
    loop_comps = set((topo.get("flow", {}) or {}).get("loop", {}).get("components", []) or [])

    if comp_name and cond_prefix:
        slot_prefix = f"{comp_name}.{cond_prefix}."
        exact_target = f"{comp_name}.{cond_prefix}"
        for conn in conns:
            src = str(conn.get("from") or "")
            dst = str(conn.get("to") or "")
            if src.startswith(prefix) and (dst.startswith(slot_prefix) or dst == exact_target):
                return src

    for conn in conns:
        src = str(conn.get("from") or "")
        dst = str(conn.get("to") or "")
        if not src.startswith(prefix) or "pooled" in src.lower():
            continue
        dst_comp = dst.split(".", 1)[0]
        if not loop_comps or dst_comp in loop_comps:
            return src
    return None


def resolve_encoder_hidden_key(ctx: Any, enc_name: str) -> str:
    """Return the resolved variable key holding `enc_name` hidden states (declared connection or `last_hidden_state`)."""
    decl = resolve_caption_source_key(ctx, enc_name)
    if decl and decl in ctx.variable_resolver.resolved:
        return decl
    return f"{enc_name}.last_hidden_state"


def extract_caption_embeddings(
    ctx: Any,
    do_cfg: bool,
    comp_name: Optional[str] = None,
    cond_prefix: Optional[str] = None,
) -> Tuple[List[Any], Optional[List[Any]]]:
    """Locate pre-loop text encoder outputs + masks and trim them for list-batched denoisers."""
    vr = ctx.variable_resolver
    pre_loop = ctx.pkg.topology.get("flow", {}).get("pre_loop", []) or []

    pos_emb = None
    enc_name = None
    for comp in pre_loop:
        candidates: List[str] = []
        declared = resolve_caption_source_key(ctx, comp, comp_name=comp_name, cond_prefix=cond_prefix)
        if declared:
            candidates.append(declared)
        for suffix in ("last_hidden_state", "output_0"):
            cand = f"{comp}.{suffix}"
            if cand not in candidates:
                candidates.append(cand)
        for cand in candidates:
            if cand in vr.resolved and vr.resolved[cand] is not None:
                pos_emb = vr.resolved[cand]
                enc_name = comp
                break
        if pos_emb is not None:
            break

    if pos_emb is None:
        raise RuntimeError(
            "ZERO FALLBACK: list-batched denoiser found no pre-loop text encoder hidden state."
        )

    # Batched `[B, L_pad, D]` (or unbatched `[L_pad, D]`) embeddings become a list of unbatched `[L_i, D]`
    # tensors, their padding stripped through the mask, by the active branch's trim.
    trim_caption_embedding = _branch_door.module(
        "core", "runtime.resolution.list_batched_denoiser").trim_caption_embedding
    pos_mask = vr.resolved.get("global.attention_mask")
    pos_caps = trim_caption_embedding(pos_emb, mask=pos_mask)

    neg_caps: Optional[List[Any]] = None
    if do_cfg and enc_name is not None:
        neg_emb = vr.resolved.get(f"{enc_name}.negative_hidden_state")
        if neg_emb is None:
            raise RuntimeError(
                f"ZERO FALLBACK: CFG enabled for list-batched denoiser, but {enc_name}.negative_hidden_state is missing."
            )
        neg_mask = vr.resolved.get(f"{enc_name}.negative_attention_mask")
        neg_caps = trim_caption_embedding(neg_emb, mask=neg_mask)

    return pos_caps, neg_caps


def nbx_device_arg(tensor: Any) -> Any:
    """Return a device specifier accepted by Tensor.from_numpy (int index or 'cuda:N')."""
    dev = getattr(tensor, "device", None)
    if dev is None:
        return None
    dev_idx = getattr(dev, "index", None)
    if isinstance(dev_idx, int) and not isinstance(dev_idx, bool) and dev_idx >= 0:
        return dev_idx
    kind = getattr(dev, "kind", None)
    if kind == "cuda":
        return None
    return kind


def prepare_state_slot(state_item: Any, frame_axis: Optional[int]) -> Any:
    """Convert `[C, H, W]` -> `[C, 1, H, W]` when the graph expects a unit frame axis."""
    if frame_axis is not None and len(state_item.shape) == 3:
        return state_item.unsqueeze(frame_axis).contiguous()
    return state_item.contiguous()


def _extract_slot_tensor(raw_output: Any, output_name: str, fallback_idx: int) -> Any:
    if isinstance(raw_output, dict):
        if output_name in raw_output:
            return raw_output[output_name]
        # Fall back to positional non-T_ semantic key
        sem = [v for k, v in raw_output.items() if not str(k).startswith("T_")]
        if fallback_idx < len(sem):
            return sem[fallback_idx]
        raise RuntimeError(
            f"ZERO FALLBACK: list-batched output {output_name} missing from {list(raw_output.keys())}."
        )
    return raw_output


def _restore_batched_state(slot_tensor: Any, frame_axis: Optional[int]) -> Any:
    """Restore `[C, 1, H, W]` -> `[1, C, H, W]` (or `[C, H, W]` -> `[1, C, H, W]`)."""
    t = slot_tensor
    if frame_axis is not None and len(t.shape) == 4 and int(t.shape[frame_axis]) == 1:
        t = t.squeeze(frame_axis)
    if len(t.shape) == 3:
        t = t.unsqueeze(0)
    return t


def _clamp_norm_per_image(pos: Any, guided: Any, norm_cap: float, from_numpy_fn=None) -> Any:
    """Clamp each image in `guided` so `||guided[b]||_2 <= norm_cap * ||pos[b]||_2` (Z-Image pipeline.py:255-268)."""
    import math
    b = int(guided.shape[0])
    if b <= 1:
        pos_f = pos.float()
        g_f = guided.float()
        if hasattr(pos_f, "sum"):
            ori_norm = math.sqrt(float((pos_f * pos_f).sum().item()))
            new_norm = math.sqrt(float((g_f * g_f).sum().item()))
        else:
            import numpy as np
            ori_norm = float(np.linalg.norm(pos_f.numpy()))
            new_norm = float(np.linalg.norm(g_f.numpy()))
        max_norm = ori_norm * float(norm_cap)
        if new_norm > max_norm and new_norm > 0.0:
            return guided * (max_norm / new_norm)
        return guided
    import numpy as np
    pos_np = pos.detach().float().cpu().numpy() if hasattr(pos, "cpu") else pos.float().numpy()
    g_np = guided.detach().float().cpu().numpy() if hasattr(guided, "cpu") else guided.float().numpy()
    axes = tuple(range(1, g_np.ndim))
    ori_norm = np.linalg.norm(pos_np, axis=axes, keepdims=True)
    new_norm = np.linalg.norm(g_np, axis=axes, keepdims=True)
    max_norm = ori_norm * float(norm_cap)
    scale = np.where((new_norm > max_norm) & (new_norm > 0.0), max_norm / np.maximum(new_norm, 1e-12), 1.0).astype(np.float32)
    return from_numpy_fn((g_np * scale).astype(np.float32), guided)


def unpack_list_batched_output(
    pass_outputs: List[Any],
    spec: Dict[str, Any],
    do_cfg: bool,
    guidance_scale: float,
    cfg_formula: str,
    cfg_normalization: float = 0.0,
    from_numpy_fn=None,
) -> Any:
    """Unpack list-batched denoiser output(s) back to `[1, C, H, W]` and apply CFG."""
    out_names = spec["output_names"]
    frame_axis = spec.get("frame_axis")
    slot_count = int(spec["slot_count"])

    if not do_cfg:
        pos = _restore_batched_state(_extract_slot_tensor(pass_outputs[0], out_names[0], 0), frame_axis)
        return pos

    if slot_count >= 2:
        pos = _restore_batched_state(_extract_slot_tensor(pass_outputs[0], out_names[0], 0), frame_axis)
        neg = _restore_batched_state(_extract_slot_tensor(pass_outputs[0], out_names[1], 1), frame_axis)
    else:
        pos = _restore_batched_state(_extract_slot_tensor(pass_outputs[0], out_names[0], 0), frame_axis)
        neg = _restore_batched_state(_extract_slot_tensor(pass_outputs[1], out_names[0], 0), frame_axis)

    diff = pos - neg
    guided = (pos + diff * float(guidance_scale)) if cfg_formula == "pos_plus_scale_diff" else (neg + diff * float(guidance_scale))
    if float(cfg_normalization or 0.0) > 0.0:
        guided = _clamp_norm_per_image(pos, guided, float(cfg_normalization), from_numpy_fn=from_numpy_fn)
    return guided
