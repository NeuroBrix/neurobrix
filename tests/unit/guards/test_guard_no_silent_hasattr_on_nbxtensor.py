"""Guard (#4076, etat_laisse 3rd recurrence): forbid silent `hasattr(obj, "<attr>")` or
`getattr(obj, "<attr>", <default>)` in `src/neurobrix/triton/` that masks a missing guaranteed public
method or attribute of `nbxtensor` (`PagedKVCache`, `HostSpill`, `HostPages`, `Tensor`, `nbxtensor.*`).

A missing public door on `nbxtensor` must raise loudly by name, never be skipped silently under `hasattr`.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
TRITON_ROOT = REPO_ROOT / "src" / "neurobrix" / "triton"

# Guaranteed public methods/attributes of nbxtensor KV/host objects: NEVER allowed under hasattr/getattr-default!
NBXTENSOR_KV_AND_HOST_API: frozenset[str] = frozenset({
    # PagedKVCache
    "release", "tier_resume", "tier_offload", "tier_restore", "tier_layout", "tier_length",
    "held_bytes", "capacity_for", "decode_attention",
    # HostPages / HostSpill
    "page_view", "page_bytes",
})

# Guaranteed Tensor public methods that may only appear in hasattr/getattr-default at explicitly justified
# polymorphic boundaries (e.g. Tensor vs numpy.ndarray vs Python scalar/list/dict).
NBXTENSOR_TENSOR_API: frozenset[str] = frozenset({
    "to_device", "to_host", "with_pretransposed", "contiguous", "is_contiguous",
    "data_ptr", "numel", "nbx_dtype", "numpy", "narrow", "repeat", "reshape",
    "new_full", "new_empty", "unsqueeze", "float", "dim", "item", "to",
})

ALL_GUARDED_API: frozenset[str] = NBXTENSOR_KV_AND_HOST_API | NBXTENSOR_TENSOR_API

# Minimal, explicitly justified polymorphic boundaries where the variable can legitimately be a non-Tensor
# (Python scalar, numpy array, list, dict, or foreign DLPack object). NEVER add PagedKVCache/HostSpill/HostPages here!
_POLYMORPHIC_ALLOWLIST: Dict[Tuple[str, str], str] = {
    ("cfg/engine.py", "nbx_dtype"): "CFG hidden states may be host numpy arrays or nbxtensor Tensors",
    ("complex_ops.py", "nbx_dtype"): "complex ops accept Tensor or host numpy array",
    ("complex_ops.py", "numel"): "complex ops inspect Tensor or host numpy array",
    ("core/runtime/executor.py", "unsqueeze"): "loop_timestep may be Tensor or scalar/ndarray",
    ("core/runtime/graph_executor_triton.py", "numpy"): "array_to_engine/conversion accepts Tensor or ndarray",
    ("flow/iterative_process.py", "nbx_dtype"): "scheduler state conversion accepts Tensor or ndarray",
    ("fusion_store.py", "nbx_dtype"): "fusion kernel lookup checks Tensor or non-Tensor arg",
    ("gated_delta_rule.py", "nbx_dtype"): "gated delta rule inspects Tensor or ndarray inputs",
    ("cfg/engine.py", "numpy"): "debug stats accept Tensor or numpy array",
    ("core/runtime/executor.py", "data_ptr"): "generic value predicate distinguishing Tensors from scalars/lists",
    ("core/runtime/executor.py", "dim"): "generic value predicate supporting Tensor (.dim) and ndarray (.ndim)",
    ("core/runtime/executor.py", "float"): "generic numpy conversion accepting Tensor or ndarray",
    ("core/runtime/executor.py", "to"): "generic device cast accepting Tensor or ndarray",
    ("core/runtime/graph_executor_triton.py", "data_ptr"): "debug fingerprint/dump skips non-Tensor graph values",
    ("core/runtime/resolution/list_batched_denoiser.py", "narrow"): "mask may be Tensor or numpy array",
    ("core/runtime/resolution/list_batched_denoiser.py", "new_empty"): "state may be Tensor or numpy array",
    ("core/runtime/resolution/list_batched_denoiser.py", "new_full"): "state may be Tensor or numpy array",
    ("core/runtime/resolution/list_batched_denoiser.py", "numpy"): "timestep may be Tensor or scalar/ndarray",
    ("core/runtime/resolution/list_batched_denoiser.py", "repeat"): "timestep/tensor may be Tensor or ndarray",
    ("core/runtime/resolution/list_batched_denoiser.py", "reshape"): "timestep may be Tensor or scalar",
    ("dtype.py", "contiguous"): "op wrapper args mix Tensors, scalars, lists, and None",
    ("dtype.py", "data_ptr"): "scalar saturation skips Tensors in mixed op args",
    ("dtype.py", "is_contiguous"): "op wrapper args mix Tensors, scalars, lists, and None",
    ("dtype.py", "nbx_dtype"): "dtype helper inspects mixed Tensor/ndarray/scalar arguments",
    ("flow/decode_topk.py", "numpy"): "logits helper accepts Tensor or numpy array",
    ("flow/iterative_process.py", "item"): "timestep may be Tensor, numpy scalar, or Python float/int",
    ("flow/iterative_process.py", "narrow"): "state slice accepts Tensor or numpy array",
    ("flow/iterative_process.py", "numpy"): "latents/preview accept Tensor or numpy array",
    ("flow/latent_conditioning.py", "to"): "latents/noise may be Tensor or numpy array",
    ("flow/next_token_diffusion.py", "numpy"): "conditioning helper accepts Tensor or numpy array",
    ("sequence.py", "data_ptr"): "debug trace/fingerprint skips non-Tensor slot values",
    ("sequence.py", "numel"): "debug trace formats mixed Tensor/scalar slot values",
    ("sequence.py", "with_pretransposed"): "weight view helper checks pretransposed Tensor capability",
    ("sequential.py", "contiguous"): "sequential op inputs mix Tensors and non-Tensor values",
    ("sequential.py", "nbx_dtype"): "index dtype check on mixed Tensor/scalar inputs",
    ("strategies/async_prefetch.py", "to"): "prefetched weight may be Tensor or host array",
    ("strategies/async_prefetch.py", "to_device"): "prefetched weight may be Tensor or host array",
    ("strategies/base.py", "to_device"): "strategy value transfer handles mixed Tensor/scalar/dict values",
    ("strategies/base.py", "to_host"): "strategy value transfer handles mixed Tensor/scalar/dict values",
    ("strategies/layer_streaming.py", "numpy"): "input_ids may be Tensor, ndarray, or Python list",
    ("strategies/value_parking.py", "to"): "value parking handles arbitrary flow values (Tensor/ndarray/scalar)",
    ("strategies/value_parking.py", "to_device"): "value parking handles arbitrary flow values",
    ("strategies/value_parking.py", "to_host"): "value parking handles arbitrary flow values",
}


def _collect_nbxtensor_module_aliases(tree: ast.AST) -> Set[str]:
    """Return local names bound directly to `nbxtensor` or `nbxtensor.*` modules."""
    aliases: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "nbxtensor" or alias.name.startswith("nbxtensor."):
                    aliases.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "nbxtensor" or node.module.startswith("nbxtensor.")
        ):
            for alias in node.names:
                if alias.name in ("memory", "ops", "nn", "random", "linalg", "fft"):
                    aliases.add(alias.asname or alias.name)
    return aliases


def scan_source_for_silent_nbxtensor_hasattr(
    source: str,
    rel_path: str,
    *,
    allowlist: Dict[Tuple[str, str], str] = _POLYMORPHIC_ALLOWLIST,
) -> List[str]:
    """Return violation messages for any forbidden `hasattr`/`getattr(..., default)` on nbxtensor public API."""
    tree = ast.parse(source, filename=rel_path)
    mod_aliases = _collect_nbxtensor_module_aliases(tree)
    violations: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        fn = node.func.id
        if fn == "hasattr" and len(node.args) == 2:
            target, attr_node = node.args[0], node.args[1]
        elif fn == "getattr" and len(node.args) == 3:
            target, attr_node = node.args[0], node.args[1]
        else:
            continue
        if not (isinstance(attr_node, ast.Constant) and isinstance(attr_node.value, str)):
            continue
        attr = attr_node.value
        # 1. Any hasattr/getattr-default directly on an imported nbxtensor module is always forbidden
        if isinstance(target, ast.Name) and target.id in mod_aliases:
            violations.append(
                f"{rel_path}:{node.lineno}: forbidden {fn}({target.id}, {attr!r}) on nbxtensor module"
            )
            continue
        # 2. Any hasattr/getattr-default on a guaranteed nbxtensor public API method/attr
        if attr in ALL_GUARDED_API:
            if attr in NBXTENSOR_KV_AND_HOST_API or (rel_path, attr) not in allowlist:
                violations.append(
                    f"{rel_path}:{node.lineno}: forbidden silent {fn}(..., {attr!r}) masking nbxtensor public API"
                )
    return violations


def test_no_silent_hasattr_or_getattr_default_on_nbxtensor_in_triton():
    """Every file under src/neurobrix/triton/ must call nbxtensor public API directly without silent hasattr."""
    violations: List[str] = []
    for py_file in sorted(TRITON_ROOT.rglob("*.py")):
        rel = py_file.relative_to(TRITON_ROOT).as_posix()
        violations.extend(scan_source_for_silent_nbxtensor_hasattr(py_file.read_text("utf-8"), rel))
    assert violations == [], "Silent hasattr/getattr-default on nbxtensor public API:\n" + "\n".join(violations)


def test_allowlist_contains_no_kv_or_host_api_and_no_stale_entries():
    """Allowlist must never exempt PagedKVCache/HostSpill/HostPages methods and must stay minimal (no dead entries)."""
    for (rel, attr), reason in _POLYMORPHIC_ALLOWLIST.items():
        assert attr not in NBXTENSOR_KV_AND_HOST_API, f"KV/Host API {attr!r} cannot be allowlisted"
        assert reason.strip(), f"Empty justification for {(rel, attr)}"
        p = TRITON_ROOT / rel
        assert p.is_file(), f"Stale allowlist file: {rel}"
        found = scan_source_for_silent_nbxtensor_hasattr(p.read_text("utf-8"), rel, allowlist={})
        assert any(f"{attr!r}" in v for v in found), f"Stale allowlist entry {(rel, attr)}: no longer present"


def test_guard_mutants_catch_silent_hasattr_on_kv_cache_and_nbxtensor_module():
    """Mutant proof: re-introducing hasattr(cache, 'release'), hasattr(kv_session.cache, 'tier_resume'),
    getattr(cache, 'release', None), or hasattr(nbx_memory, 'weight_bytes') makes the guard fail loudly."""
    mutants = [
        ("core/runtime/executor.py", "if hasattr(cache, 'release'):\n    cache.release()\n"),
        ("flow/autoregressive.py", "if hasattr(kv_session.cache, 'tier_resume'):\n    pass\n"),
        ("core/runtime/executor.py", "fn = getattr(cache, 'release', None)\n"),
        ("core/runtime/executor.py", "from nbxtensor import memory as nbx_memory\nif hasattr(nbx_memory, 'weight_bytes'): pass\n"),
    ]
    for rel, code in mutants:
        hits = scan_source_for_silent_nbxtensor_hasattr(code, rel)
        assert hits, f"Mutant escaped guard for {rel}: {code!r}"
