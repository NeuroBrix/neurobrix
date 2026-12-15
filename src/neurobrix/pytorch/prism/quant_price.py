"""NeuroBrix Prism - the price of a request that quantizes its weights (`--quantize-weights`), PyTorch engine.

A weight the run's cast takes is held at its quantized width (`core.state.price.quantized_weight_bytes`), never at
its stored one: a 7B int8 priced at its fp16 14 974 MB was planned zero3 on a 16 GB card its 7 788 MB fit whole.
Which weights the cast takes is THIS branch's loader rule, read here and never written again: the GEMM-only weights
of the graph (`quant_cache.eligible_linear_weight_ids`), whose dtype once loaded is floating (the loader converts
every floating weight to the compute dtype, `core.dtype.config.compiled_weight_dtype`, then
`quant_cache.quantize_loaded_linear_weights` casts a floating tensor). The Triton twin reads the Triton loader.
"""

from typing import Dict, List, NamedTuple, Optional


class WeightQuant(NamedTuple):
    """A request's weight cast: its mode, the input columns one int4 scale covers, the weights it may take, the
    compute dtype the loader holds them in before it casts, the bytes an int4 group keeps beside its codes, and the
    output rows an int4 weight must divide by to stay packed. `held` and `loaded` are what `priced_weight_bytes`
    priced, kept for the reads that place the component's weights by block (`blocks_at_held_width`, `held_apart_bytes`)."""
    mode: str
    group_size: int
    names: frozenset
    compute_dtype: str
    group_bytes: int
    row_multiple: int
    held: dict
    loaded: dict


def weight_quant(comp, input_config, compute_dtype: str) -> Optional[WeightQuant]:
    """The cast the request `input_config` asks of component `comp` (its graph as executed) under `compute_dtype`
    (`InputConfig.quantize_weights`, as the request gave it: validated here), or None when it asks for none (absent
    or "none"). Its `held` and `loaded` maps are new on every call: `priced_weight_bytes` fills them for the one
    component priced, and `blocks_at_held_width` / `held_apart_bytes` read them back from its `ComponentMemory`."""
    from neurobrix.core.state.price import requested_weight_quant
    norm = requested_weight_quant(getattr(input_config, "quantize_weights", None))
    if norm is None:
        return None
    from neurobrix.pytorch.core.dtype.quant_cache import eligible_linear_weight_ids
    from neurobrix.pytorch.core.dtype.runtime_quant import INT4_GROUP_SIZE, int4_row_multiple
    from neurobrix.pytorch.torch_dtypes import itemsize
    names = frozenset(eligible_linear_weight_ids(getattr(comp, "graph", None), norm))
    # an int4 group binds a scale and a zero in the compute dtype (`bind_fused_gemm`); an int4 weight whose rows the
    # kernel cannot tile is restored dense, so it is priced at its own width
    return WeightQuant(norm, int(INT4_GROUP_SIZE), names, compute_dtype, 2 * itemsize(compute_dtype),
                       int4_row_multiple(), {}, {})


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
    return int(sum(e[1] for e in entries if e[0] not in held) * dtype_mult) + sum(held.values())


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
