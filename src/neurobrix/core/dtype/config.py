# core/dtype/config.py
"""
Dtype Configuration - Single Source of Truth

Consolidates dtype constants previously duplicated across:
- pytorch/prism/common/dtype_resolver.py
- pytorch/prism/common/allocation.py
- core/runtime/weight_loader.py

ZERO HARDCODE: All dtype-related constants defined here.
"""
from __future__ import annotations

from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # R33: torch is the ATen branch's; this table is shared
    import torch

# The torch views of the dtype table are built on first use, by the ATen
# branch. A --triton process reads the string helpers only and never imports
# torch (R33). Widths come from each engine's own dtype reader (pytorch/torch_dtypes, or the library's table on the
# Triton branch); `DTYPE_MAP` / `DTYPE_TO_STR` stay importable
# through the module __getattr__ below.
_DTYPE_NAMES = ("bfloat16", "float16", "float32", "float64",
                "complex64", "complex128",
                "int8", "int16", "int32", "int64", "uint8", "bool")
_TORCH_MAPS = None


def _torch_maps():
    global _TORCH_MAPS
    if _TORCH_MAPS is None:
        import torch
        dtype_map = {name: getattr(torch, name) for name in _DTYPE_NAMES}
        _TORCH_MAPS = (dtype_map, {v: k for k, v in dtype_map.items()})
    return _TORCH_MAPS


def __getattr__(name):
    if name == "DTYPE_MAP":
        return _torch_maps()[0]
    if name == "DTYPE_TO_STR":
        return _torch_maps()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """
    Convert dtype string to torch.dtype.

    Args:
        dtype_str: Dtype string (e.g., "float16", "bfloat16")

    Returns:
        torch.dtype (defaults to float32 if unknown)
    """
    import torch
    return _torch_maps()[0].get(dtype_str, torch.float32)


def parse_dtype(dtype_str: str, compute_dtype: Optional[torch.dtype] = None) -> torch.dtype:
    """
    Parse dtype string to torch.dtype with optional Prism remap.

    Handles both "float16" and "torch.float16" formats.
    When compute_dtype is provided, remaps half-precision dtypes:
    bf16→fp16 when Prism wants fp16 (and vice versa).

    This is the SINGLE implementation of dtype parsing + Prism remap.
    All runtime code must use this instead of inline dicts or ad-hoc remaps.

    Args:
        dtype_str: Dtype string ("float16", "torch.float16", etc.)
        compute_dtype: Prism compute dtype for half-precision remap (optional)

    Returns:
        Resolved torch.dtype
    """
    # Strip "torch." prefix
    import torch
    clean = dtype_str[6:] if dtype_str.startswith("torch.") else dtype_str
    parsed = _torch_maps()[0].get(clean, torch.float32)

    # Prism remap: bf16↔fp16 when hardware wants a different half-precision
    if compute_dtype is not None:
        if parsed == torch.bfloat16 and compute_dtype == torch.float16:
            return torch.float16
        if parsed == torch.float16 and compute_dtype == torch.bfloat16:
            return torch.bfloat16

    return parsed


def is_floating_name(name: str) -> bool:
    """`torch.dtype.is_floating_point` on a dtype NAME, torch-free: every `float*` and `bfloat16`
    (the fp8 formats included), never a complex or an integer. A test holds it equal to torch's
    own predicate over every dtype torch defines."""
    return name.startswith("float") or name == "bfloat16"


def compiled_weight_dtype(stored: str, compute: str) -> str:
    """The dtype (a name) the COMPILED engine holds a weight loaded from the container's shards in,
    under the compute dtype `compute` — the dtype the DtypeEngine's placement decision gives the
    component (`engine.compute_dtype_for_placement`, `GraphExecutor._placement_torch_dtype`).

    THE rule of the ATen loader (`core/io/weight_loader.WeightLoader`, every tensor of every shard),
    read by Prism's width pass (`runtime_widths._AtenRules`) and by the expert-file views
    (`expert_files.held_dtype`): every floating weight is converted to the compute dtype, whatever
    it was stored in — an fp16 weight under an fp32 plan is held fp32 — and every other weight
    keeps its stored dtype. The Triton engine's loader has its own rule
    (`triton/weight_loader.stored_dtype_in_compute`: a half or fp32 weight follows the compute
    half, anything else is kept), so the two engines' widths differ where their loaders do."""
    return compute if is_floating_name(stored) else stored


def compiled_constant_dtype(built: str, compute: str, graph: Optional[str]) -> str:
    """The dtype (a name) the COMPILED engine binds a constant embedded in graph.json in
    (`DtypeEngine.convert_constant`, which calls this): a floating constant whose dtype is the
    component's GRAPH dtype `graph` (or any floating one when the graph states none) is converted
    to the compute dtype; a floating constant in another dtype is the vendor's own choice (an fp32
    `inv_freq` in a half graph) and is kept; a non-floating one is kept. `built` is the dtype as
    the device stores it (the caller narrows float64 where the device has no fp64)."""
    if not is_floating_name(built) or built == compute:
        return built
    if graph is not None and built != graph:
        return built
    return compute


def strip_aten_prefix(op_type: str) -> str:
    """
    Strip 'aten::' prefix and variant suffix from op_type string.

    "aten::_softmax" → "_softmax"
    "aten::mm"       → "mm"
    "custom::rms_norm" → "rms_norm"

    SINGLE implementation — all runtime code must use this.
    """
    # Strip namespace prefix (aten::, custom::, etc.)
    if "::" in op_type:
        op_name = op_type.split("::", 1)[1]
    else:
        op_name = op_type
    # Strip variant suffix (.default, .int, etc.)
    return op_name.split(".")[0]


# ============================================================================
# Hardware Support Mapping
# ============================================================================

# Which architectures support which dtypes
HARDWARE_DTYPE_SUPPORT: Dict[str, list] = {
    # NVIDIA
    "volta": ["float32", "float16"],  # V100
    "turing": ["float32", "float16"],  # RTX 20xx
    "ampere": ["float32", "float16", "bfloat16"],  # A100, RTX 30xx
    "hopper": ["float32", "float16", "bfloat16", "fp8"],  # H100

    # AMD
    "cdna": ["float32", "float16"],  # MI100
    "cdna2": ["float32", "float16", "bfloat16"],  # MI200
    "cdna3": ["float32", "float16", "bfloat16", "fp8"],  # MI300

    # CPU fallback
    "cpu": ["float32", "float64"],
}


def architecture_supports_dtype(arch: str, dtype_str: str) -> bool:
    """
    Check if a hardware architecture supports a dtype.

    Args:
        arch: Architecture string (e.g., "volta", "ampere")
        dtype_str: Dtype string (e.g., "bfloat16")

    Returns:
        True if supported, False otherwise
    """
    supported = HARDWARE_DTYPE_SUPPORT.get(arch.lower(), ["float32"])
    return dtype_str in supported


def device_supports_fp64(device: str, vendor: str, architecture: str) -> bool:
    """Whether the compiled branch computes and stores float64 / complex128 on `device` — the host's
    from this module's own table (`HARDWARE_DTYPE_SUPPORT["cpu"]`), an accelerator's from its vendor
    profile: the device's (`precision.supports_fp64`) AND ATen's kernels' there
    (`precision.kernels_carry_fp64.compiled`, a capability) AND the compiled branch's storage policy
    (`precision.stores_fp64.compiled`), all required, a missing key refused. False on Apple GPUs:
    MPS refuses a float64 tensor outright, and the vendor's own code narrows to float32 there
    (diffusers' RoPE, 2026-10-08). The Triton branch reads its own keys the same way
    (`triton.dtype.triton_stores_fp64`)."""
    if str(device).split(":")[0] == "cpu":
        return architecture_supports_dtype("cpu", "float64")
    from neurobrix.core.config import loader
    precision = loader.get_vendor_config(vendor, architecture).get("precision") or {}
    carry = (precision.get("kernels_carry_fp64") or {}).get("compiled")
    stores = (precision.get("stores_fp64") or {}).get("compiled")
    if not all(isinstance(v, bool) for v in (precision.get("supports_fp64"), carry, stores)):
        raise ValueError(f"ZERO FALLBACK: the {vendor}/{architecture} profile does not declare "
                         f"precision.supports_fp64, precision.kernels_carry_fp64.compiled and "
                         f"precision.stores_fp64.compiled (found {precision!r}); a device's fp64 "
                         f"is never assumed")
    return precision["supports_fp64"] and carry and stores


def profile_device_supports_fp64(profile) -> bool:
    """`device_supports_fp64` of a hardware profile (a PrismProfile) for the compiled branch: every
    device's, refused if they disagree (one plan prices one answer). A profile with NO device
    (`config/hardware/cpu-only-x86.yml`, `devices: []`) runs every component on the host
    (`cpu_execution`), so it answers the host's own (`device_supports_fp64("cpu", ...)`); no profile
    at all is refused. The mirror of `triton.dtype.profile_triton_stores_fp64`."""
    if profile is None:
        raise ValueError("ZERO FALLBACK: no hardware profile; the compiled branch's fp64 is read "
                         "from its vendor profile, never assumed")
    if not getattr(profile, "devices", None):
        return device_supports_fp64("cpu", None, None)
    answers = {}
    for dev in profile.devices:
        key = (getattr(dev.brand, "value", dev.brand), dev.architecture)
        answers[key] = device_supports_fp64("gpu", *key)
    if len(set(answers.values())) > 1:
        raise ValueError(f"ZERO FALLBACK: the profile's devices disagree on the compiled branch's "
                         f"fp64 ({answers!r}); one plan prices one answer, so a mixed profile is "
                         f"refused rather than decided by its first device")
    return next(iter(answers.values()))


def graph_dtype_name(graph_dtype) -> Optional[str]:
    """The component's graph dtype as a plain name ("bfloat16"), from what the container
    carries (`torch_dtype`, "torch."-prefixed or not); None when it states none."""
    if graph_dtype is None or graph_dtype == "":
        return None
    if hasattr(graph_dtype, "name") and type(graph_dtype).__name__ == "NBXDtype":
        return graph_dtype.name
    return str(graph_dtype).rsplit(".", 1)[-1]


def profile_attention_operand_alignment(profile, alignment_reader) -> Optional[str]:
    """`precision.attention_operands` of the hardware profile a plan TARGETS (a PrismProfile),
    read via `alignment_reader(vendor_cfg)` from every device's vendor profile and refused if
    they disagree; None for a profile with no device."""
    if profile is None or not getattr(profile, "devices", None):
        return None
    from neurobrix.core.config import loader
    answers = {}
    for dev in profile.devices:
        key = (getattr(dev.brand, "value", dev.brand), dev.architecture)
        answers[key] = alignment_reader(loader.get_vendor_config(*key))
    if len(set(answers.values())) > 1:
        raise ValueError(f"ZERO FALLBACK: the profile's devices disagree on "
                         f"precision.attention_operands ({answers!r}); one plan prices one "
                         f"answer, so a mixed profile is refused rather than decided by its "
                         f"first device")
    return next(iter(answers.values()))
