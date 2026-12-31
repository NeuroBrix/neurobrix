"""The scores a device's compiled attention writes - priced by Prism, cut by the compiled engine, one definition.

On CUDA PyTorch runs `scaled_dot_product_attention` on its flash or memory-efficient kernels: the full
[B, H, Tq, Tk] scores are never written, and Prism prices the memory-efficient workspace
(`memory_estimator.estimate_op_workspace_bytes`). On a device whose vendor file states
`memory.compiled_sdpa_full_scores: true` (MPS: "just the math implementation, fused", pytorch/pytorch#179294) the scores
ARE written: Allegro at 79 200 tokens added ~13 GB in one second on an M4 Pro (2026-10-15). There, the compiled engine
runs the attention in query chunks whose fp32 scores stay within `compiled_sdpa_scores_device_fraction` of the device's
memory (exact: each query row's softmax is its own), and Prism prices exactly what a chunk writes.

ONE budget: Prism computes it from the profile (`PrismSolver._attention_budget`), prices with it and states it on every
component it places on such a device (`ComponentAllocation.attention_scores_budget_bytes`); the engine cuts with the
figure the plan states, never with a reading of its own. The chunk sizes are the TilingEngine's (`tiling_sizes.
sdpa_chunk_plan`), the row block the vendor's `memory.sdpa_math_min_chunk_rows`. The Triton engines run their own
attention: what their route holds is `triton_scratch`; a serving session's chunk meets every key length `keys_met`.
What the compiled engine's attention holds, its scores and a served chunk's gathered keys, is `compiled_scratch`.
Torch-free (Prism imports it).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

_MIB = 1024 * 1024


def vendor_memory_of(brand, architecture) -> Dict[str, Any]:
    """The `memory:` section of a vendor file, by the device's brand and architecture."""
    from neurobrix.core.config.loader import get_vendor_config
    brand = getattr(brand, "value", brand)
    return dict((get_vendor_config(brand, architecture) or {}).get("memory") or {})


def vendor_memory(device) -> Dict[str, Any]:
    """The `memory:` section of the vendor file of a profile device."""
    return vendor_memory_of(getattr(device, "brand", None), device.architecture)


def writes_full_scores(memory: Dict[str, Any]) -> bool:
    """Whether the vendor file states that the compiled attention writes its full scores. A vendor file that does not
    state it is refused by name (no default)."""
    if "compiled_sdpa_full_scores" not in memory:
        raise KeyError("ZERO FALLBACK: the vendor file states no memory.compiled_sdpa_full_scores - whether this "
                       "device's compiled attention writes its full scores is a stated fact, never a default")
    return bool(memory["compiled_sdpa_full_scores"])


def scores_budget(memory: Dict[str, Any], device_memory_mb) -> Optional[int]:
    """The bytes of scores a chunk may write on this device, or None where the compiled attention writes none."""
    if not writes_full_scores(memory):
        return None
    if device_memory_mb is None:
        raise ValueError("ZERO FALLBACK: the device states no memory: the attention scores budget is a fraction of it")
    return int(float(device_memory_mb) * _MIB * float(memory["compiled_sdpa_scores_device_fraction"]))


def chunks_in_flight(memory: Dict[str, Any]) -> int:
    """How many chunks the device holds at once: the engine waits for it every that many chunks (the vendor's
    `memory.compiled_sdpa_chunks_in_flight`, refused by name when a device writing full scores does not state it)."""
    if "compiled_sdpa_chunks_in_flight" not in memory:
        raise KeyError("ZERO FALLBACK: the vendor file states compiled_sdpa_full_scores and no "
                       "memory.compiled_sdpa_chunks_in_flight - how many chunks its device holds at once is stated")
    n = int(memory["compiled_sdpa_chunks_in_flight"])
    if n < 1:
        raise ValueError(f"ZERO FALLBACK: memory.compiled_sdpa_chunks_in_flight is {n}; at least one chunk runs")
    return n


def chunk_plan(memory: Dict[str, Any], budget: int, batch: int, heads: int, tq: int, tk: int):
    """(slices per chunk, query rows per chunk), or None when the whole attention's scores fit the budget
    (`tiling_sizes.sdpa_chunk_plan`). A chunk is sized at the budget shared by the chunks in flight. Refused by name
    when one slice of one row block exceeds that share."""
    from nbxtensor import tuning as _tuning
    _ts = _tuning.tiling_sizes()
    if _ts.sdpa_scores_bytes(batch, heads, tq, tk) <= budget:
        return None
    block = int(memory["sdpa_math_min_chunk_rows"])
    share = int(budget) // chunks_in_flight(memory)
    group, rows = _ts.sdpa_chunk_plan(share, batch, heads, tq, tk, block)
    if rows == 0:
        raise ValueError(f"ZERO FALLBACK: one head's {block}-row block of an attention over {tk} keys writes "
                         f"{block * tk * 4 / 2**20:.0f} MiB of scores, over the {share / 2**20:.0f} MiB share of "
                         f"each chunk in flight")
    return group, rows


def scratch_bytes(memory: Dict[str, Any], budget: Optional[int], batch: int, heads: int, tq: int, tk: int) -> int:
    """The scores the compiled attention holds while it runs: none where the device writes none; the whole scores
    where they fit the budget; one chunk's otherwise."""
    from nbxtensor import tuning as _tuning
    sdpa_scores_bytes = _tuning.tiling_sizes().sdpa_scores_bytes
    if budget is None:
        return 0
    plan = chunk_plan(memory, budget, batch, heads, tq, tk)
    if plan is None:
        return sdpa_scores_bytes(batch, heads, tq, tk)
    group, rows = plan
    return chunks_in_flight(memory) * sdpa_scores_bytes(1, group, rows, tk)


def keys_met(tk: int, keys_upto: Optional[int]) -> range:
    """The key lengths an attention meets: its own `tk` alone, or - a serving session's prefill chunk, which attends over
    the cache's keys gathered as whole pages (`nbxtensor.memory.paged_kv.chunk_attention`) - every length from its own
    rows up to the cache's reach `keys_upto` as the session grows. Prism prices the dearest of them: priced at its own
    rows, Qwen3-Coder-30B-A3B's 1 024-row chunk wrote 256 MB of scores over 2 048 cached keys on a V100-32GB where the
    plan held room for those of 1 024."""
    return range(int(tk), max(int(tk), int(keys_upto or 0)) + 1)


def compiled_scratch(memory: Optional[Dict[str, Any]], budget: Optional[int]):
    """(batch, heads, Tq, Tk, D=, Dv=, Hk=, keys_upto=, key_dtype=) -> what the compiled engine's attention holds while
    it runs beside its inputs and its output, on every device: the scores it writes (`scratch_bytes`; none where the
    device writes none, `budget` None) and, for a serving session's prefill chunk over the cached keys (`keys_upto`),
    the keys and values it gathers from the pages at the cache's dtype `key_dtype` (`paged_kv_cache.whole_pages`):
    each sequence's pages indexed, laid out as [heads, keys, dim], then stacked - at the stack the sequences' copies
    and the stacked ones are held together, twice the gathered keys and values; once stacked, the attention runs beside
    them. Priced at the dearest key length the chunk meets (`keys_met`). The chunk's dense mask is its own reserve
    (`served_prefill.chunk_mask_bytes`), never here; the Triton engines price their own gather (`triton_scratch`)."""
    import nbxtensor.dtype.itemsize as _itemsize

    def scratch(b, h, tq, tk, D=None, Dv=None, Hk=None, keys_upto=None, key_dtype=None, **_):
        if not keys_upto:
            return scratch_bytes(memory, budget, b, h, tq, tk)
        if key_dtype is None:
            raise ValueError("ZERO FALLBACK: a served prefill chunk over the cached keys states no cache dtype "
                             "(InputConfig.prefill_key_dtype): the keys and values it gathers are priced at it")
        per_key = int(b) * int(Hk or h) * (int(D) + int(Dv)) * _itemsize.itemsize(key_dtype)
        lengths = keys_met(tk, keys_upto)
        # beside the scores at each key length it meets; a device that writes none holds the gathered keys alone
        beside = (max(per_key * n + scratch_bytes(memory, budget, b, h, tq, n) for n in lengths)
                  if budget is not None else per_key * lengths[-1])
        return max(beside, 2 * per_key * lengths[-1])
    return scratch


def triton_scratch(routes, native_bf16, dtype: str):
    """(batch, heads, Tq, Tk, D=, Dv=, Hk=, mask=, keys_upto=, operand_dtype=, mask_dtype=, mask_shape=) -> what the
    Triton engines' attention holds while it runs beside its inputs and its output: what THEIR route writes - the
    wrappers' own `launch_keys.sdpa_route` over each device's facts - the deterministic math route's fp32 scores and
    their softmax at the value's width, a chunked route one chunk of them, and on the flash route the library's
    `nbxtensor.tuning.flash_attention_cost` when a boolean mask is converted to an additive bias (none without a mask
    or for a floating mask already at a floating dtype); priced at the dearest device the plan may run on. Unpriced,
    Wan2.2-I2V-A14B's cross-attention (q 2 x 40 x 4 680, k 512, under the V100's math budget) wrote its 731 MB of
    scores beside a piece cut to the card's edge and ran out of memory (2026-10-28).

    `routes`: per device, (its math scores budget, row block, chunk ceiling, matrix unit); `native_bf16` per device the
    run's flag, `dtype` the run dtype's name. `operand_dtype`: the dtype the wrapper runs the query, key and value at,
    where the runtime's widths state it (`ExecutedWidths.dtypes`), `dtype` otherwise. `mask_dtype` / `mask_shape`: the
    explicit mask's dtype and shape when known from the graph (`"bool"` triggers the flash route's additive-bias cost;
    a floating mask costs nothing on flash). `keys_upto`: a serving session's prefill chunk over the cached keys
    (`keys_met`), at the dearest key length: one evaluation per route step when the mask is floating (monotonic in keys),
    and every flash key length when the mask is boolean (where `flash_attention_cost` drops when row-slicing begins)."""
    from nbxtensor import DType, shape as _shape, tuning as _tuning
    _spec = lambda sh, dt: _tuning.OperandSpec(tuple(sh), _shape.contiguous_strides(tuple(sh)), dt)
    takes, dearest = {}, {}                   # (device route, head dim, dtype) -> the unit runs its flash; chunk prices

    def way(i, b, h, tq, tk, D, Dv, run):
        budget, min_rows, max_chunks, unit = routes[i]
        if (i, D, run) not in takes:
            takes[(i, D, run)] = _tuning.unit_flash_takes(D, DType[run], DType[run], DType[run], unit)
        return _tuning.sdpa_route(b, h, tq, tk, D, Dv, budget, min_rows, max_chunks, unit_flash=takes[(i, D, run)])

    def at(b, h, tq, tk, D, Dv, hk, mask, gathered, run, mask_dtype=None, mask_shape=None):
        q, k, v = _spec((b, h, tq, D), run), _spec((b, hk, tk, D), run), _spec((b, hk, tk, Dv), run)
        m = _spec(mask_shape if mask_shape is not None else (b, 1, tq, tk), mask_dtype or run) if mask else None
        worst = 0
        for i, (budget, min_rows, max_chunks, unit) in enumerate(routes):
            route, rows = way(i, b, h, tq, tk, D, Dv, run)
            facts = dict(native_bf16=native_bf16[i], force_accum=False, contract_half=False, unit=unit)
            if route == "flash":
                if m is None or m.dtype != "bool":
                    continue
                cost = _tuning.flash_attention_cost(q, k, v, budget, m, False,
                                                    min_chunk_rows=min_rows, max_chunks=max_chunks, **facts)
            elif route == "math":
                cost = _tuning.math_attention_cost(q, k, v, m, False, **facts)
            else:
                cost = _tuning.chunked_math_attention_cost(q, k, v, rows, m, False, **facts)
            worst = max(worst, cost.peak_bytes - sum(x.nbytes for x in cost.outputs))
        return worst + (k.nbytes + v.nbytes if gathered else 0)

    def scratch(b, h, tq, tk, D, Dv, Hk=None, mask=False, keys_upto=None, key_dtype=None, operand_dtype=None,
                mask_dtype=None, mask_shape=None):
        run, hk = operand_dtype or dtype, int(Hk or h)
        s = None if mask_dtype is None else (mask_dtype.name if isinstance(getattr(mask_dtype, "name", None), str)
                                             else str(mask_dtype).rsplit(".", 1)[-1])
        m_dt = "bool" if s == "bool_" else s
        m_sh = tuple(int(d) for d in mask_shape) if (mask and mask_shape is not None) else None
        if not keys_upto:
            return at(b, h, tq, tk, D, Dv, hk, mask, False, run, m_dt, m_sh)
        eff_dt = m_dt or run
        key = (b, h, tq, tk, D, Dv, hk, int(keys_upto), run, eff_dt, m_sh)
        if key not in dearest:
            last, flash_ns = {}, []
            for n in keys_met(tk, keys_upto):
                step = tuple(way(i, b, h, tq, n, D, Dv, run) for i in range(len(routes)))
                if eff_dt == "bool" and any(r == "flash" for r, _ in step):
                    flash_ns.append(n)
                else:
                    last[step] = n
            dearest[key] = max(at(b, h, tq, n, D, Dv, hk, True, True, run, eff_dt,
                                  None if m_sh is None else (*m_sh[:-1], 1 if m_sh[-1] == 1 else n))
                               for n in (*last.values(), *flash_ns))
        return dearest[key]
    return scratch
