"""NeuroBrix Prism - the price of a request that quantizes its weights (`--quantize-weights`), PyTorch engine.

A weight the run's cast takes is held at its quantized width (`core.state.price.quantized_weight_bytes`), never at
its stored one: a 7B int8 priced at its fp16 14 974 MB was planned zero3 on a 16 GB card its 7 788 MB fit whole.
Which weights the cast takes is THIS branch's loader rule, read here and never written again: the GEMM-only weights
of the graph (`runtime_quant.collect_linear_weight_ids`), whose dtype once loaded is floating (the loader converts
every floating weight to the compute dtype, `core.dtype.config.compiled_weight_dtype`), with the quantizer's int4
group (`runtime_quant.default_group_size`) and the output rows torch's int4 packing tiles (`weight_quant.
INT4_ROW_MULTIPLE`: any other int4 weight stays dense). Where an int8 GEMM takes the gpt-fast route
(`weight_quant.int8_gemm_route`: a CUDA device, or one whose torch registers no int8 kernel reading the activation),
the GEMM holds its weight cast in `weight_quant.cast_slices` row slices while it runs, and on the "cast_fp32_out"
route (a GEMV, at most `weight_quant.int8_gemv_rows()` rows) its [M, N] product in fp32: every route the device takes
(`weight_quant.int8_gemm_transients`) is priced, the largest GEMM beside the held ones (`gemm_transient_bytes`). An
int4 GEMM whose kernel runs the activation in another dtype, or that rotates it first (int4_hadamard), holds a row
block's copies, at most the packed codes' bytes (`weight_quant.int4_gemm_transients`). The Triton twin reads the Triton loader.
"""

from typing import Dict, List, NamedTuple, Optional


class WeightQuant(NamedTuple):
    """A request's weight cast: its mode, the input columns one int4 scale covers, the weights it may take, the
    compute dtype the loader holds them in before it casts, the bytes an int4 group keeps beside its codes, and the
    output rows an int4 weight must divide by to be quantized. `held` and `loaded` are what `priced_weight_bytes`
    priced, kept for the reads that place the component's weights by block (`blocks_at_held_width`, `held_apart_bytes`).
    `transients`: what the GEMM over a cast weight holds while it runs, one entry a route the planned device takes
    (`weight_quant.int8_gemm_transients`, `weight_quant.int4_gemm_transients`): (the row slices it casts the weight in, one held at a time; the bytes an
    element of a slice holds; the bytes an output column holds in fp32 before it is rounded), empty where no GEMM
    casts its weight."""
    mode: str
    group_size: int
    names: frozenset
    compute_dtype: str
    group_bytes: int
    row_multiple: int
    held: dict
    loaded: dict
    transients: tuple = ()


def weight_quant(comp, input_config, compute_dtype: str, device_type: Optional[str] = None) -> Optional[WeightQuant]:
    """The cast the request `input_config` asks of component `comp` (its graph as executed) under `compute_dtype`
    (`InputConfig.quantize_weights`, as the request gave it: validated here), on devices of the torch `device_type`
    (`planned_device_type`), or None when it asks for none (absent or "none"). Its `held` and `loaded` maps are new on
    every call: `priced_weight_bytes` fills them for the one component priced, and `blocks_at_held_width` /
    `held_apart_bytes` read them back from its `ComponentMemory`."""
    from neurobrix.core.state.price import requested_weight_quant
    norm = requested_weight_quant(getattr(input_config, "quantize_weights", None))
    if norm is None:
        return None
    from neurobrix.core.state.price import QUANT_SCALE_BYTES
    from neurobrix.pytorch.core.dtype.config import parse_dtype
    from neurobrix.pytorch.core.dtype.weight_quant import (INT4_ROW_MULTIPLE, int4_gemm_transients,
                                                           int8_gemm_transients)
    from neurobrix.pytorch.core.runtime.runtime_quant import collect_linear_weight_ids, default_group_size
    names = frozenset(collect_linear_weight_ids(getattr(comp, "graph", None)))
    # what the quantized GEMM holds while it runs, a route the planned device takes (none named: no route to price)
    dtype = parse_dtype(compute_dtype)
    transients = (() if device_type is None else int8_gemm_transients(device_type, dtype) if norm == "int8"
                  else int4_gemm_transients(device_type, dtype, norm))
    # an int4 group keeps a float32 scale and a float32 zero beside its codes (`weight_quant.QuantizedWeight.to`)
    return WeightQuant(norm, int(default_group_size()), names, compute_dtype, 2 * QUANT_SCALE_BYTES,
                       INT4_ROW_MULTIPLE, {}, {}, transients)


def planned_device_type(profile) -> Optional[str]:
    """The torch device type the plan's devices run as: the smallest device's brand, as every other per-device figure
    of the plan is read (a HIP device is torch's "cuda"); "cpu" for a profile with no device; None with no profile."""
    if profile is None:
        return None
    if not getattr(profile, "devices", None):
        return "cpu"
    from neurobrix.pytorch.prism.structure import DeviceBrand
    brand = getattr(min(profile.devices, key=lambda d: d.memory_mb), "brand", None)
    prefix = DeviceBrand(getattr(brand, "value", brand)).to_device_prefix()
    return "cuda" if prefix == "hip" else prefix


def casts_dtype(stored, compute_dtype) -> bool:
    """A weight stored as `stored` is one the cast takes under `compute_dtype`: the dtype the loader holds it in
    (`compiled_weight_dtype`, through this branch's dtype reader) is floating - fp8 included, every floating
    weight is converted to the compute dtype first. A weight stating no dtype is not counted as taken (priced at its
    stored width: the safe direction)."""
    if stored is None:
        return False
    from neurobrix.core.dtype.config import is_floating_name
    from neurobrix.core.runtime.expert_files import held_dtype
    from neurobrix.pytorch.strategies.expert_store import expert_dtype_reader
    return is_floating_name(held_dtype(stored, compute_dtype, expert_dtype_reader()))


def quantized_held_bytes(entries, quant: Optional[WeightQuant]) -> Dict[str, int]:
    """{name: bytes held} of the consumed weights `entries` (`solver._consumed_weights`) that `quant` casts: a weight
    it names, of a dtype it takes, at the width `quantized_weight_bytes` gives; a weight the cast cannot take (not 2D,
    an int4 group that does not divide its columns) keeps its own width and is left out. Empty when `quant` is None."""
    if quant is None:
        return {}
    from neurobrix.core.state.price import quantized_weight_bytes
    held = {}
    for name, _stored, shape, dtype in entries:
        if name not in quant.names or not casts_dtype(dtype, quant.compute_dtype):
            continue
        if quant.mode != "int8" and shape and isinstance(shape[0], int) and shape[0] % quant.row_multiple:
            continue
        nbytes = quantized_weight_bytes(shape, quant.mode, quant.group_size, quant.group_bytes)
        if nbytes is not None:
            held[name] = nbytes
    return held


def priced_weight_bytes(entries, dtype_mult: float, quant: Optional[WeightQuant]) -> int:
    """The bytes `entries` are held in: each at `dtype_mult` of its stored bytes, but a weight `quant` casts at its
    quantized width."""
    held = quantized_held_bytes(entries, quant)
    if quant is not None:
        quant.held.update(held)
        quant.loaded.update({e[0]: (held[e[0]] / dtype_mult if e[0] in held else e[1]) for e in entries if dtype_mult})
    return (int(sum(e[1] for e in entries if e[0] not in held) * dtype_mult) + sum(held.values())
            + gemm_transient_bytes(entries, quant, held))


def gemm_transient_bytes(entries, quant: Optional[WeightQuant], held: Dict[str, int]) -> int:
    """The bytes the largest GEMM over a cast weight of `entries` holds while it runs (one GEMM, one slice at a time):
    under the route that holds most (`quant.transients`): its largest row slice and its widened [M, N] output.
    Qwen2.5-7B's lm_head 152064 x 3584 under fp16 holds about 1 040 MiB of slice and, as a GEMV of 4 rows, 2.3 MiB
    of fp32 output. 0 where no GEMM casts its weight or nothing is cast."""
    if quant is None or not quant.transients:
        return 0
    return max((-(-int(shape[0]) // int(slices)) * int(shape[1]) * int(item) + int(shape[0]) * int(out_col)
                for name, _stored, shape, _dtype in entries if name in held
                for slices, item, out_col in quant.transients), default=0)


def unquantized(entries, quant: Optional[WeightQuant]) -> List[tuple]:
    """`entries` less the weights `quant` casts (a quantized weight is held apart from a component's dense weights)."""
    held = quantized_held_bytes(entries, quant)
    return [e for e in entries if e[0] not in held]


def blocks_at_held_width(blocks: dict, quant: Optional[WeightQuant]) -> dict:
    """`blocks` (`block_parser.parse_blocks`: on-disk MB a block and its non-block weights, every key of the shards)
    rebuilt from the weights the run loads (`quant.loaded`, the set `priced_weight_bytes` priced): a cast weight at
    the stored bytes its held width stands for, a dense one at its stored bytes, a weight the graph never reads at
    none. The one ratio a block placement scales them by (the component's priced bytes over these) then prices every
    block at what it holds: a quantized block at its cast width, a dense weight (an embedding table) at its own, and
    no unread weight dilutes the rest. `blocks` itself is never changed; unchanged where the request casts nothing."""
    if quant is None or not quant.loaded:
        return blocks
    mib = 1024 * 1024
    out = dict(blocks)
    out["block_sizes"] = {b: sum(quant.loaded.get(k, 0.0) for k in blocks["blocks"].get(b, ())) / mib
                          for b in (blocks.get("block_sizes") or {})}
    out["non_block_mb"] = sum(quant.loaded.get(k, 0.0) for k in blocks.get("non_block_keys") or ()) / mib
    return out


def held_apart_bytes(quant: Optional[WeightQuant]) -> int:
    """The bytes the cast weights are held in, apart from the component's dense weights (0 where nothing is cast)."""
    return int(sum(quant.held.values())) if quant is not None else 0
