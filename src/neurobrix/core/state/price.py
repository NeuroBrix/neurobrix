"""The state engine's price - the one place the bytes of a model's kept state are computed (docs/design/state-engine.md
§4.2, step 1, validated 2026-10-15).

Pure arithmetic over the container's declaration (`topology.json` `state`, written by the build: the KV its decoder keeps,
its layers, key-value heads, k and v head dims, window) and the request. Prism asks it; the engines size what they
allocate from the plan it produced. Torch-free and library-free: Prism and both engines import it, and each branch
hands in its own width reader where a dtype is priced (`itemsize`: a dtype name -> bytes per element).

A flow that decodes with a component the container declares no state for is refused by name: the state is the
container's fact, never re-derived from a model's config at run time (the config said 1 500 positions for Whisper's
decoder; its graph reads a 448-row position table).
"""
from __future__ import annotations

from typing import List, Any, Callable, Dict, Mapping, Optional, Sequence, Tuple


class StateUndeclared(RuntimeError):
    pass


def kv_declaration(topology: Mapping[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """(decoder, its `kv` entry) of a container whose flow decodes, or None when the flow decodes nothing. Refused by
    name when the flow decodes with a component the container declares no KV for."""
    from neurobrix.core.runtime.lm_facts import decode_lm_component
    decoder = decode_lm_component(topology)
    state = topology.get("state") or {}
    if decoder is None:
        return None
    entries = [e for e in (state.get(decoder) or []) if e.get("kind") == "kv"]
    if not entries:
        raise StateUndeclared(
            f"ZERO FALLBACK: the flow decodes with '{decoder}' and the container declares no KV state for it "
            f"(topology.json `state`, written by the build) - its cache cannot be priced; the container's single "
            f"write declares it (done by the container builder)")
    entry = entries[0]
    missing = [k for k in ("layers", "kv_heads", "k_dim", "v_dim") if not entry.get(k)]
    if missing:
        raise StateUndeclared(f"ZERO FALLBACK: '{decoder}' declares a KV state without {', '.join(missing)}")
    return decoder, entry


def kv_row_bytes(width: int, dtype: str, kv_quant: str, itemsize: Callable[[str], int]) -> int:
    """Bytes one head's row of `width` values takes in the cache at the format the user chose (`--kv-quant`): "none" at
    the cache's `dtype`; "int8" and "fp8" one byte a value and the row's float32 scale; "int4_asymmetric" half a byte a
    value, the row's float32 scale and its float32 zero point. The same row costs the same bytes on the card and in the
    host tier, which keeps the format."""
    mode = str(kv_quant or "none")
    if mode == "none":
        return int(width) * itemsize(dtype)
    if mode in ("int8", "fp8"):
        return int(width) + QUANT_SCALE_BYTES
    if mode == "int4_asymmetric":
        if int(width) % 2:
            raise ValueError(f"ZERO FALLBACK: --kv-quant=int4_asymmetric stores two values a byte and this decoder's "
                             f"head dim {width} is odd")
        return int(width) // 2 + 2 * QUANT_SCALE_BYTES
    raise ValueError(f"ZERO FALLBACK: unsupported kv_quant mode {kv_quant!r}; allowed={ALLOWED_KV_QUANT_MODES}")


def kv_layer_dims(entry: Mapping[str, Any]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """(k_dims, v_dims) declared for each layer of a KV cache state entry.

    When `per_layer` is present, validates that it has exactly `layers` entries, each with positive `k_dim` and `v_dim`
    not exceeding `entry["k_dim"]` / `entry["v_dim"]`. When `per_layer` is absent, every layer uses the declared
    `entry["k_dim"]` / `entry["v_dim"]`."""
    for field in ("layers", "k_dim", "v_dim"):
        val = entry.get(field)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise StateUndeclared(f"ZERO FALLBACK: KV state declares invalid {field!r}={val!r}")
    layers, max_k, max_v = int(entry["layers"]), int(entry["k_dim"]), int(entry["v_dim"])
    per_layer = entry.get("per_layer")
    if per_layer is None:
        return (max_k,) * layers, (max_v,) * layers
    if not isinstance(per_layer, (list, tuple)):
        raise StateUndeclared(f"ZERO FALLBACK: KV state 'per_layer' must be a list of {layers} dicts, got {type(per_layer).__name__}")
    if len(per_layer) != layers:
        raise StateUndeclared(
            f"ZERO FALLBACK: KV state 'per_layer' has {len(per_layer)} entries, expected 'layers'={layers}"
        )
    k_dims: List[int] = []
    v_dims: List[int] = []
    for i, layer in enumerate(per_layer):
        if not isinstance(layer, Mapping):
            raise StateUndeclared(f"ZERO FALLBACK: KV state 'per_layer[{i}]' must be a mapping with k_dim/v_dim")
        for key, bound in (("k_dim", max_k), ("v_dim", max_v)):
            val = layer.get(key)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise StateUndeclared(
                    f"ZERO FALLBACK: KV state 'per_layer[{i}].{key}' missing or invalid ({val!r})"
                )
            if val > bound:
                raise StateUndeclared(
                    f"ZERO FALLBACK: KV state 'per_layer[{i}].{key}' ({val}) exceeds declared '{key}' ({bound})"
                )
        k_dims.append(int(layer["k_dim"]))
        v_dims.append(int(layer["v_dim"]))
    return tuple(k_dims), tuple(v_dims)


def kv_token_bytes(entry: Mapping[str, Any], dtype: str, sequences: int, itemsize: Callable[[str], int],
                   kv_quant: str = "none") -> int:
    """Bytes one cached position costs across the `sequences` the cache holds at once:
    sum over layers of key-value heads x (a K row + a V row, `kv_row_bytes` at the cache's format) x sequences."""
    k_dims, v_dims = kv_layer_dims(entry)
    per_head = sum(
        kv_row_bytes(kd, dtype, kv_quant, itemsize) + kv_row_bytes(vd, dtype, kv_quant, itemsize)
        for kd, vd in zip(k_dims, v_dims)
    )
    return int(entry["kv_heads"]) * per_head * int(sequences)


#: the prompt positions a cache is sized for beside the generated tokens when the package declares no `prompt_margin`
#: (runtime/defaults.json) - ONE figure for the cache's price and for the language model's prefill pass
#: (`flow_bindings.FlowBindings.prompt_prefill_length`)
DEFAULT_PROMPT_MARGIN = 128


def prompt_margin_of(container: Any, defaults: Mapping[str, Any]) -> int:
    """The prompt positions a cache is priced with: the container's default, plus the places of an image of a model that
    answers about images (`visual_facts.image_places`), and never less than the text a model carries from one window of a
    recording to the next (`stt_longform.prompt_margin`)."""
    import json
    from pathlib import Path
    from neurobrix.core.module.audio.stt_longform import prompt_margin as before_a_window
    margin = int(defaults.get("prompt_margin", DEFAULT_PROMPT_MARGIN))
    topo = getattr(container, "topology", None)
    cpath = getattr(container, "cache_path", None)
    if topo is None and cpath is not None:
        tpath = Path(cpath) / "topology.json"
        if tpath.exists():
            topo = json.loads(tpath.read_text(encoding="utf-8"))
    if ((topo or {}).get("flow") or {}).get("vlm") and cpath is not None:
        from neurobrix.core.module.vision.visual_facts import image_places
        margin += image_places(cpath)
    return max(margin, before_a_window(defaults))


UNNAMED_ANSWER_TOKENS = 4096
"""The answer a streamed decoder keeps cache room for before it holds pieces between runs, when neither the request nor the
container names a length: the length the command's own help offers for `--max-context`. A preference, never a refusal
(`prism/per_card_kv.cut_beside_the_cache`): a request that names its length is reserved exactly that."""


def kv_min_tokens(max_tokens: int, prompt_margin: int, serve: bool, prompt_rows: int = 0, answer: int = 1) -> int:
    """The fewest cached positions a plan is accepted with: one turn (max_tokens + margin), two when serving;
    64 when the container declares no max_tokens (or `prompt_margin + answer` when serving a container whose margin
    exceeds `DEFAULT_PROMPT_MARGIN`, such as a VLM image prompt), and never fewer than `prompt_rows` + `answer`."""
    if not max_tokens:
        base = max(64, int(prompt_margin) + int(answer)) if (serve and int(prompt_margin) > DEFAULT_PROMPT_MARGIN) else 64
        return max(base, int(prompt_rows) + int(answer))
    floor = int(max_tokens) * (2 if serve else 1) + int(prompt_margin)
    return max(floor, int(prompt_rows) + int(max_tokens)) if (serve and int(prompt_rows) > 0) else floor


def validate_max_context(max_context: Optional[int]) -> Optional[int]:
    """Validate an explicit --max-context cap (>= 1) or None (uncapped). ZERO FALLBACK."""
    if max_context is None:
        return None
    if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1:
        raise ValueError(f"ZERO FALLBACK: --max-context must be a positive integer (>= 1), got {max_context!r}")
    return int(max_context)


def effective_kv_window(declared_window: int, max_context: Optional[int]) -> int:
    """Effective KV context window: min(declared_window, max_context) when both > 0, else whichever is set."""
    cap = validate_max_context(max_context)
    win = int(declared_window or 0)
    if cap is None:
        return win
    return min(win, cap) if win > 0 else cap


def kv_estimate_tokens(entry: Mapping[str, Any], max_tokens: int, prompt_margin: int,
                       max_context: Optional[int] = None, prompt_rows: int = 0) -> int:
    """The positions a strategy is priced for before the cache is sized: max_tokens + margin when max_tokens is
    set, else the admission floor (`kv_min_tokens(0, ...)`) so `kv_cache_size` sizes `max_cache_len`
    dynamically to the remaining device memory instead of refusing GPU strategies up front for an uncapped
    64K/128K window, clamped by the declared window and explicit --max-context when set."""
    cap = validate_max_context(max_context)
    if max_tokens:
        est = int(max_tokens) + int(prompt_margin)
    else:
        window = entry.get("window")
        if not window and cap is None:
            raise StateUndeclared("ZERO FALLBACK: no max_tokens and the KV state declares no window - nothing bounds it")
        est = kv_min_tokens(0, prompt_margin, False, prompt_rows)
    eff = effective_kv_window(int(entry.get("window") or 0), cap)
    return min(est, eff) if eff else est


def kv_cache_size(entry: Mapping[str, Any], token_bytes: int, max_tokens: int, prompt_margin: int, serve: bool,
                  remaining_bytes: int, floor_max_tokens: Optional[int] = None,
                  max_context: Optional[int] = None,
                  prompt_rows: int = 0, page: Optional[Callable[[], int]] = None,
                  target_upper: Optional[int] = None) -> Dict[str, int]:
    """{max_cache_len, initial_cache_len, memory_bytes}: as many positions as the remaining bytes afford, bounded by the
    request (run: the larger of the package's max_tokens and the request's own `floor_max_tokens`, + margin; a package
    without max_tokens: the request + margin when the run's prompt is counted, `prompt_rows` > 0, else the window) or the
    effective window (serve: min(declared window, --max-context)), never beyond the window. Refused by name below the
    minimum. The cache allocates whole pages (`page()`: the positions of one, read once the room holds the minimum), so
    the room affords whole pages: a length the room cuts ends on one, never below the minimum."""
    cap = validate_max_context(max_context)
    raw_window = int(entry.get("window") or 0)
    if serve and not raw_window and cap is None:
        raise StateUndeclared("ZERO FALLBACK: serving plans the decoder's whole window, and its KV state declares none")
    window = effective_kv_window(raw_window, cap)
    if target_upper is not None:
        upper = int(target_upper)
    else:
        upper = window if (serve or not max_tokens) else int(max_tokens) + int(prompt_margin)
        if not serve and floor_max_tokens:
            asked = kv_min_tokens(floor_max_tokens, prompt_margin, False)
            if not max_tokens and int(prompt_rows) > 0:
                upper = asked
            else:
                upper = max(upper, asked)
    upper = min(upper, window) if window else upper
    grown = max(int(remaining_bytes), 0) // int(token_bytes) if token_bytes > 0 else 0
    # the floor is the request's when it names fewer tokens than the package (a run's --max-tokens)
    floor = min(kv_min_tokens(floor_max_tokens if floor_max_tokens else max_tokens, prompt_margin, serve, prompt_rows), upper)
    if grown < floor:
        hint = (
            " Pass --max-context <N> (e.g. --max-context 4096) to cap the serving KV cache context window."
            if cap is None else ""
        )
        raise RuntimeError(
            f"ZERO FALLBACK: KV cache budget too small: {floor} positions need {floor * token_bytes / 1e6:.0f} MB of cache, "
            f"{remaining_bytes / 1e6:.0f} MB left.{hint}")
    if page is not None:
        rows = int(page())
        grown = max(grown // rows * rows, floor)
    length = min(grown, upper)
    initial = min(int(max_tokens) + int(prompt_margin), length) if (serve and max_tokens) else 0
    return {"max_cache_len": length, "initial_cache_len": initial, "memory_bytes": length * int(token_bytes)}


def page_tokens(token_bytes_per_layer: int, tile_candidates, granule_bytes: int, rung_bytes: int) -> int:
    """Positions per state page (step 2; owner 2026-10-15 Q2: derived, never a hand value; agreed with the reference GPU host 10:16).
    Every input is named and sourced, no constant inside:
    - `tile_candidates`: the position tiles the paged attention read declares (a kernel fact, one source for every
      backend). The page starts at the largest, so every candidate divides it and a tile never straddles two pages; the
      tile is then the read's certified configuration among them.
    - `granule_bytes`: the backend's allocation granule (a cited vendor fact per backend).
    - `token_bytes_per_layer`: kv_heads x (a K row + a V row, `kv_row_bytes`) of the declared KV, one layer's position.
    The page is that largest tile doubled until one layer's page reaches the granule; refused by name when one page of
    every layer exceeds the rung."""
    tiles = [int(c) for c in tile_candidates]
    if not tiles or min(tiles) <= 0 or token_bytes_per_layer <= 0 or granule_bytes <= 0 or rung_bytes <= 0:
        raise ValueError(f"page_tokens: token_bytes_per_layer {token_bytes_per_layer}, tile_candidates {tiles}, "
                         f"granule_bytes {granule_bytes}, rung_bytes {rung_bytes}")
    tokens = max(tiles)
    if any(tokens % c for c in tiles):
        raise ValueError(f"page_tokens: the tile candidates {tiles} do not all divide the largest")
    while tokens * int(token_bytes_per_layer) < int(granule_bytes):
        tokens *= 2
    if tokens * int(token_bytes_per_layer) > int(rung_bytes):
        raise StateUndeclared(
            f"ZERO FALLBACK: one state page ({tokens} positions x {token_bytes_per_layer} B) exceeds the rung's "
            f"{rung_bytes / 1e6:.0f} MB")
    return tokens


def paged_cache_params(num_kv_heads: int, k_head_dim: int, v_head_dim: int, dtype: str, vendor_memory,
                       cache_bytes: int, tile_candidates, itemsize: Callable[[str], int],
                       kv_quant: str = "none") -> Tuple[int, bool]:
    """(positions per page, whether a released page waits for a fence) of a paged KV cache - the one derivation both
    engines take (step 2): one layer's position bytes from the declared geometry and the cache's format
    (`kv_row_bytes`: the compute dtype, its width read by the caller's `itemsize`, or `kv_quant`), the paged read's
    tile candidates, the card's page granule (vendor file memory.state_page_granule_bytes) and the cache's bytes as the
    bound; the release rule is the vendor file's memory.async_release. A key the vendor file does not state is refused
    by name."""
    memory = vendor_memory or {}
    missing = [k for k in ("state_page_granule_bytes", "async_release") if k not in memory]
    if missing:
        raise StateUndeclared(f"ZERO FALLBACK: the executing card's vendor file states no memory."
                              f"{', memory.'.join(missing)} - the paged KV cache's page size and release rule are vendor "
                              f"facts, never assumed")
    token_bytes = int(num_kv_heads) * sum(kv_row_bytes(d, dtype, kv_quant, itemsize) for d in (k_head_dim, v_head_dim))
    tokens = page_tokens(token_bytes, tile_candidates, int(memory["state_page_granule_bytes"]), int(cache_bytes))
    return tokens, bool(memory["async_release"])


def prefill_chunk_candidates(page: int, priced_rows: int) -> List[int]:
    """The prefill chunk sizes a serving session may run (docs/design/prism_kv.md §5bis), in rows: whole pages (a chunk
    ends on a page, so the next attends over whole pages and a turn's bytes do not depend on where it ended), at most
    the prefill rows the plan prices a session's activations at (`priced_rows`: its prompt margin) rounded down to
    pages - a chunk never asks activations the plan did not price - and at least one page. Prism and the derived
    census both read this one list."""
    if int(page) <= 0 or int(priced_rows) <= 0:
        raise ValueError(f"prefill_chunk_candidates: page {page}, priced rows {priced_rows}")
    return [int(page) * k for k in range(1, max(1, int(priced_rows) // int(page)) + 1)]


def tail_chunk_rows(page: int, chunk: int, remaining: int) -> int:
    """The rows the next prefill chunk runs: the plan's `chunk` while at least that many positions remain, else the
    smallest of `prefill_chunk_candidates(page, chunk)` that holds the `remaining` ones. The tail then pads to a page
    multiple and no further: a 13-row tail ran a whole 32 768-row forward (54 s on a V100) when the chunk was padded to
    the plan's. Every size is a candidate the plan priced (whole pages, at most the plan's chunk)."""
    if int(remaining) <= 0:
        raise ValueError(f"tail_chunk_rows: {remaining} positions remain")
    if int(remaining) >= int(chunk):
        return int(chunk)
    return next(c for c in prefill_chunk_candidates(page, chunk) if c >= int(remaining))


def session_prefill_rows(defaults: Mapping[str, Any]) -> int:
    """The prefill rows the plan prices a serving session's activations at: the container's prompt margin, the state
    engine's prompt budget (`flow_bindings.FlowBindings.prompt_prefill_length` when the request states no prompt)."""
    return int(defaults.get("prompt_margin", DEFAULT_PROMPT_MARGIN))


def session_chunk_attention_bytes(rows: int, keys: int, kv_dtype: str, engine: str,
                                  itemsize: Callable[[str], int], *, masks: int) -> int:
    """The ONE reserve a serving session's prefill chunk has for its attention over the cached keys, read by Prism
    (which prices it into the decoder's activations, pytorch/prism/served_prefill.py) and by both engines' KV wrappers
    (which spend it): `masks` times rows x keys at the item size of the chunk's dense additive mask - the cache's dtype
    on the compiled engine (`engine` "compiled"), float32 on the Triton engine. A plain chunk holds one such mask per
    read pattern of the decoder's layers (`kv_mask_facts.mask_patterns`: 2 when some slide and some do not); a chunk over
    positions spilled to host memory cuts its query rows to the same bytes: the compiled engine's holds no mask and
    writes its scores in spans, the Triton engine's runs fewer rows (`spilled_chunk_rows`).
    `rows` and `keys` are the plan's own: `KVCachePlan.prefill_chunk` and `max_cache_len`; `itemsize` is the calling
    branch's width reader.

    Unpriced, both ran a card out of memory once the plan stopped over-pricing the head (2026-11-10, Qwen3-Coder-30B-A3B
    on two V100-32GB, a 79 931-token turn): the 480 MiB mask of a 4 096-row chunk at 61 440 keys, then the 3.2 GB of
    scores a spilled chunk wrote at one page of rows."""
    if int(rows) <= 0 or int(keys) <= 0 or int(masks) <= 0:
        raise ValueError(f"session_chunk_attention_bytes: rows {rows}, keys {keys}, masks {masks}")
    return int(masks) * int(rows) * int(keys) * itemsize("float32" if engine == "triton" else kv_dtype)


def spilled_chunk_rows(chunk: int, page: int, card_keys: int, windows: Sequence[Optional[int]]) -> int:
    """The rows of a Triton prefill chunk that runs over positions spilled to host memory: the largest of the plan's own
    sizes (`prefill_chunk_candidates`) whose masks fit the reserve the plan priced for `chunk` rows, one page at least.
    That reserve is one mask of `card_keys` (what the card holds) per read pattern, `windows` naming each pattern's key
    window (None: every key). Over a spill a pattern keeps for the whole pass the mask of the card's keys and one per
    host block it reads - a block holds at most the card's keys, a full one and the short last one for every key, those
    a window and its two ends reach for a sliding one (nbxtensor `memory.chunk_attention`)."""
    held = sum(3 * int(card_keys) + int(window or 0) for window in windows)
    fits = int(chunk) * int(card_keys) * len(windows) // held
    return max((rows for rows in prefill_chunk_candidates(page, chunk) if rows <= fits), default=int(page))


def validate_ssd_stream_budget_mb(ssd_stream_budget_mb: int) -> int:
    """Validate `ssd_stream_budget_mb`, refusing negative budgets (`ZERO FALLBACK`)."""
    val = int(ssd_stream_budget_mb or 0)
    if val < 0:
        raise ValueError(f"ZERO FALLBACK: ssd_stream_budget_mb must be >= 0, got {ssd_stream_budget_mb}")
    return val


ALLOWED_KV_QUANT_MODES = ("none", "int8", "fp8", "int4_asymmetric")
#: the modes the Triton branch's paged KV pool stores (nbxtensor's `VALID_KV_QUANT_MODES`); `fp8` is its e4m3fn pool
TRITON_EXECUTION_MODES = ("triton", "triton-sequential", "triton_sequential")
ALLOWED_TRITON_KV_QUANT_MODES = ("none", "int8", "int4_asymmetric", "fp8")


def validate_kv_runtime_options(
    *,
    kv_quant: str = "none",
    hicache_l2_mb: int = 0,
    hicache_l3_dir: object = None,
    chunked_prefill_tokens: int = 0,
    no_compact: bool = False,
    execution_mode: Optional[str] = None,
) -> dict:
    """Validate KV quantization, HiCache L2/L3, chunked prefill and `--no-compact` options (`ZERO FALLBACK`). With the request's
    `execution_mode` a KV mode the branch cannot store is refused here, by name, before any weight is loaded (the
    Triton branch's pool holds `ALLOWED_TRITON_KV_QUANT_MODES`; the library would refuse it only when the cache is built)."""
    norm_q = str(kv_quant or "none").strip().lower()
    if "2" in norm_q and ("bit" in norm_q or norm_q == "int2"):
        raise ValueError(f"ZERO FALLBACK: 2-bit/int2 kv_quant mode {kv_quant!r} is refused")
    if norm_q not in ALLOWED_KV_QUANT_MODES:
        raise ValueError(
            f"ZERO FALLBACK: unsupported kv_quant mode {kv_quant!r}; allowed={ALLOWED_KV_QUANT_MODES}"
        )
    if execution_mode in TRITON_EXECUTION_MODES and norm_q not in ALLOWED_TRITON_KV_QUANT_MODES:
        raise ValueError(
            f"ZERO FALLBACK: --kv-quant={kv_quant!r} is not supported on the Triton branch (its paged KV pool has no "
            f"{norm_q} storage); expected one of {ALLOWED_TRITON_KV_QUANT_MODES}, or run with --compiled"
        )
    l2_mb = int(hicache_l2_mb or 0)
    if l2_mb < 0:
        raise ValueError(f"ZERO FALLBACK: hicache_l2_mb must be >= 0, got {hicache_l2_mb}")
    cp_tokens = int(chunked_prefill_tokens or 0)
    if cp_tokens < 0:
        raise ValueError(
            f"ZERO FALLBACK: chunked_prefill_tokens must be >= 0, got {chunked_prefill_tokens}"
        )
    l3_dir = str(hicache_l3_dir).strip() if hicache_l3_dir is not None and str(hicache_l3_dir).strip() else None
    return {
        "kv_quant": norm_q,
        "hicache_l2_mb": l2_mb,
        "hicache_l3_dir": l3_dir,
        "chunked_prefill_tokens": cp_tokens,
        "no_compact": bool(no_compact),
    }


def require_ssd_stream_support(target, execution_mode: str, ssd_stream_budget_mb: int) -> dict:
    """Validate `ssd_stream_budget_mb` and return kwargs if positive, refusing unsupported targets cleanly."""
    import inspect
    budget_mb = validate_ssd_stream_budget_mb(ssd_stream_budget_mb)
    if budget_mb == 0:
        return {}
    if "ssd_stream_budget_mb" not in inspect.signature(target).parameters:
        raise ValueError(
            f"--ssd-stream-budget-mb is not supported by mode {execution_mode!r} on this branch yet"
        )
    return {"ssd_stream_budget_mb": budget_mb}


ALLOWED_SPECULATIVE_MODES = ("none", "ngram")
ALLOWED_WEIGHT_QUANT_MODES = ("none", "int8", "int4", "int4_hadamard")


def validate_speculative_option(mode: Optional[str], *, execution_mode: Optional[str] = None) -> str:
    """Validate `--speculative` option (`none` or `ngram` on PyTorch and compiled Triton; `none` only on triton-sequential).

    The Triton verify pass is a decode step of several rows on the paged KV cache (`TritonLMSession.decode_multi_step`), so it needs
    the compiled Triton branch; the op-by-op sequential branch has no paged cache path and refuses by name."""
    norm = str("none" if mode is None else mode).strip().lower()
    is_triton_sequential = execution_mode in ("triton-sequential", "triton_sequential")
    allowed = ("none",) if is_triton_sequential else ALLOWED_SPECULATIVE_MODES
    if norm not in allowed:
        hint = " (the op-by-op sequential branch has no paged KV cache; use --triton or --compiled)" if (norm == "ngram" and is_triton_sequential) else ""
        raise ValueError(
            f"ZERO FALLBACK: unsupported --speculative={mode!r} for {execution_mode or 'default'!r}; "
            f"expected one of {allowed}{hint}"
        )
    return norm


def validate_weight_quant_option(mode: Optional[str]) -> str:
    """Validate `--quantize-weights` (`none`/`int8`/`int4`/`int4_hadamard`, both branches). Whether the device runs the mode
    is decided where its weights meet their GEMM, from the device and the activation dtype: on the PyTorch branch an int4
    mode runs only through torch's int4 GEMM and is refused by name where the device has none (`weight_quant.
    int4_kernel_for`)."""
    norm = str("none" if mode is None else mode).strip().lower()
    if norm in ("2-bit", "2bit", "int2") or "2bit" in norm or "2-bit" in norm:
        raise ValueError(
            f"ZERO FALLBACK: 2-bit weight quantization ({mode!r}) is explicitly refused; "
            f"expected one of {ALLOWED_WEIGHT_QUANT_MODES}"
        )
    if norm not in ALLOWED_WEIGHT_QUANT_MODES:
        raise ValueError(
            f"ZERO FALLBACK: unsupported --quantize-weights={mode!r}; "
            f"expected one of {ALLOWED_WEIGHT_QUANT_MODES}"
        )
    return norm


def requested_weight_quant(mode: Optional[str]) -> Optional[str]:
    """The weight quantization a request asks the planner to price (`InputConfig.quantize_weights`): the validated mode,
    or None where it asks for none."""
    norm = validate_weight_quant_option(mode)
    return None if norm == "none" else norm


#: The bytes of one quantization scale: both branches keep their scales in float32 (the PyTorch twin's
#: `weight_quant.quantize_tensor`, the library's `quantize_weight_2d`).
QUANT_SCALE_BYTES = 4


def quantized_weight_bytes(shape, mode: str, group_size: int, group_bytes: int = QUANT_SCALE_BYTES) -> Optional[int]:
    """The bytes a 2D weight `[N, K]` is held in once `--quantize-weights` casts it: `int8` one byte per element and one
    scale per row; `int4` / `int4_hadamard` half a byte per element and `group_bytes` per row and group of `group_size`
    input columns (one float32 scale on the Triton side; a float32 scale and a float32 zero beside the PyTorch branch's
    packed int4 codes). None where the cast does not take the weight (not 2D, a symbolic dimension, or an int4 mode whose
    input columns do not divide by the group): it is then held at its own width. The one arithmetic both branches'
    planners price a quantized request by, so the plan sizes what the run holds (a 7B int8 priced at its fp16 bytes
    was planned zero3 on a 16 GB card it fits whole)."""
    norm = validate_weight_quant_option(mode)
    if norm == "none":
        raise ValueError("ZERO FALLBACK: quantized_weight_bytes asks for a quantized mode, got 'none'")
    if shape is None or len(shape) != 2 or not all(isinstance(d, int) and d > 0 for d in shape):
        return None
    n, k = int(shape[0]), int(shape[1])
    if norm == "int8":
        return n * k + n * QUANT_SCALE_BYTES
    g = int(group_size)
    if g <= 0 or k % g or k % 2:
        return None
    return n * k // 2 + n * (k // g) * int(group_bytes)
def kv_declarations(topology: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """All components declaring a `kind == "kv"` state entry in `topology.json :: state`."""
    state = topology.get("state") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for comp, entries in state.items():
        kv_entries = [e for e in (entries or []) if isinstance(e, Mapping) and e.get("kind") == "kv"]
        if not kv_entries:
            continue
        entry = kv_entries[0]
        missing = [k for k in ("layers", "kv_heads", "k_dim", "v_dim") if not entry.get(k)]
        if missing:
            raise StateUndeclared(f"ZERO FALLBACK: '{comp}' declares a KV state without {', '.join(missing)}")
        out[str(comp)] = dict(entry)
    return out


def _read_audio_mel_rate(
    cache_path: Any = None, audio_cfg: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, int]:
    """Return (sample_rate, hop_length) from `audio_cfg` or `modules/processor/preprocessor_config.json :: audio`."""
    import json
    from pathlib import Path
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact

    cfg = audio_cfg
    if cfg is None and cache_path is not None:
        pp = Path(cache_path) / "modules" / "processor" / "preprocessor_config.json"
        if not pp.is_file():
            raise ContractRefusal(f"ZERO FALLBACK: duplex audio timing requires {pp} (missing)")
        data = json.loads(pp.read_text(encoding="utf-8"))
        cfg = read_fact(data, "audio", where=str(pp), kind=dict)
    if not isinstance(cfg, Mapping):
        raise ContractRefusal(
            "ZERO FALLBACK: duplex audio frame rate requires preprocessor_config.json :: audio (sample_rate, hop_length)"
        )
    sr = int(read_fact(cfg, "sample_rate", where="preprocessor_config.json :: audio", kind=int))
    hop = int(read_fact(cfg, "hop_length", where="preprocessor_config.json :: audio", kind=int))
    if sr <= 0 or hop <= 0:
        raise ContractRefusal(f"ZERO FALLBACK: invalid audio sample_rate={sr}, hop_length={hop}")
    return sr, hop


def _duplex_unit_audio_frames(duplex: Any, sample_rate: int, hop_length: int) -> Tuple[int, int]:
    """Return (mel_frames, downsampled_audio_tokens) for the largest duplex hearing unit."""
    unit_ms = max(int(duplex.hearing.first_unit_ms), int(duplex.hearing.unit_ms))
    base_frames = max(1, (unit_ms * int(sample_rate)) // (1000 * int(hop_length)))
    t_frames = max(1, base_frames + 2 * int(duplex.hearing.extra_frames))
    return t_frames, (t_frames - 1) // 2 + 1


def duplex_ref_mel_frames(
    topology: Mapping[str, Any],
    cache_path: Any,
    graph_fn: Callable[[str], Mapping[str, Any]],
    resolved: Optional[Mapping[str, Any]] = None,
) -> int:
    """Reference voice mel frame count `r`: explicit override, `--reference-audio`, or container default voice."""
    res = dict(resolved or {})
    explicit = res.get("global.duplex_ref_mel_frames")
    if explicit is not None:
        return max(int(explicit), 0)
    if not cache_path:
        return 0
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.flow.audio_utils import reference_audio_path
    from neurobrix.core.flow.speech_cfm import constant_shapes, speaker_key

    path = reference_audio_path(res)
    if path is not None:
        import numpy as np
        from neurobrix.core.flow.speech_ref_dsp import ReferenceVoice
        from neurobrix.core.runtime.heard_sounds import code_counts

        voice = ReferenceVoice(path, topology, cache_path)
        codes = voice.joined_tokens([np.zeros((1, n), np.int64) for n in code_counts(topology, graph_fn, voice)])
        mel, _ = voice.fitted_mel(codes)
        return int(len(mel))
    shapes = constant_shapes(cache_path)
    if not shapes:
        return 0
    speech = read_fact(read_fact(topology, "flow", where="topology.json", kind=dict), "speech", where="topology.json flow", kind=dict)
    default = read_fact(speech, "default_speaker", where="topology.json flow.speech", kind=str, nullable=True)
    if res.get("global.speaker") or default:
        keys = [speaker_key(speech, res, shapes)[0]]
    else:
        keys = [name[:-len(".prompt_mel")] for name in shapes if name.endswith(".prompt_mel")]
    return max((int(shapes[f"{key}.prompt_mel"][0]) for key in keys if f"{key}.prompt_mel" in shapes), default=0)


def duplex_window_tokens(
    duplex: Any,
    llm_entry: Mapping[str, Any],
    *,
    window_mode: Optional[str] = None,
    half_duplex: bool = False,
    max_context: Optional[int] = None,
    prompt_margin: int = 0,
    unit_audio_tokens: int = 0,
    half_max_tokens: Optional[int] = None,
) -> int:
    """Effective primary LLM KV peak ceiling before eviction for a duplex or half-duplex session."""
    import math
    ceiling = effective_kv_window(int(llm_entry.get("window") or 0), max_context)
    margin = max(int(prompt_margin or 0), 0)
    unit_in = max(int(unit_audio_tokens or 0), 1)
    if half_duplex:
        step = max(1, int(duplex.half_duplex.text_chunk_tokens))
        limit = max(1, int(half_max_tokens if half_max_tokens is not None else duplex.half_duplex.max_tokens))
        gen_peak = max(1, math.ceil(limit / step)) * step + 1
        tokens = int(duplex.half_duplex.window.high_tokens) + gen_peak + max(margin, unit_in)
        return min(tokens, ceiling) if ceiling > 0 else tokens
    mode = str(window_mode or duplex.window.mode)
    if mode == "basic":
        tokens = int(duplex.window.high_tokens) + int(duplex.drawing.max_tokens_per_unit) + 1 + max(margin, unit_in)
        return min(tokens, ceiling) if ceiling > 0 else tokens
    if mode == "context":
        unit_span = int(duplex.drawing.max_tokens_per_unit) + 1 + unit_in
        marker_guard = max(len(str(duplex.window.previous_marker)), 1)
        tokens = (int(duplex.window.max_units) + 1) * unit_span + int(duplex.window.previous_max_tokens) + marker_guard + max(margin, unit_in)
        return min(tokens, ceiling) if ceiling > 0 else tokens
    if mode == "off":
        if ceiling <= 0:
            raise StateUndeclared(
                "ZERO FALLBACK: duplex window mode is 'off' and neither llm KV window nor --max-context bounds it"
            )
        return ceiling
    raise ValueError(f"ZERO FALLBACK: unsupported duplex window mode {mode!r}")


def _stream_input_records(graph: Mapping[str, Any], comp: str, required: Sequence[str]) -> Dict[str, Mapping[str, Any]]:
    from neurobrix.core.config.container_contract import ContractRefusal
    by_name = {
        str(t["input_name"]): t
        for t in (graph.get("tensors") or {}).values()
        if isinstance(t, Mapping) and t.get("input_name")
    }
    for name in required:
        if name not in by_name:
            raise ContractRefusal(
                f"ZERO FALLBACK: stream component '{comp}' graph is missing required input tensor '{name}'"
            )
    return by_name


def _resolve_stream_shape(
    raw_shape: Sequence[Any], overrides: Mapping[int, int], comp: str, name: str
) -> Tuple[int, ...]:
    from neurobrix.core.config.container_contract import ContractRefusal
    dims: List[int] = []
    for idx, dim in enumerate(raw_shape):
        if idx in overrides:
            dims.append(int(overrides[idx]))
        elif isinstance(dim, int) and not isinstance(dim, bool) and dim > 0:
            dims.append(int(dim))
        else:
            raise ContractRefusal(
                f"ZERO FALLBACK: stream component '{comp}' input '{name}' has unresolved dim {idx}={dim!r}"
            )
    return tuple(dims)


def _shape_bytes(shape: Sequence[int], dtype: str, itemsize: Callable[[str], int]) -> int:
    elems = 1
    for d in shape:
        elems *= int(d)
    return elems * int(itemsize(dtype))


def _stream_input_dtype(graph: Mapping[str, Any], name: str, override: Optional[str] = None) -> str:
    if override:
        return str(override)
    for t in (graph.get("tensors") or {}).values():
        if isinstance(t, Mapping) and t.get("input_name") == name:
            dt = t.get("dtype") or graph.get("torch_dtype")
            if dt:
                return str(dt)
    raise StateUndeclared(f"ZERO FALLBACK: stream input '{name}' declares no dtype")


def _duplex_ae_fe_shapes(
    duplex: Any, graph_fn: Callable[[str], Mapping[str, Any]], att_time: int, t_frames: int, seq_len: int,
) -> Dict[str, Dict[str, Tuple[int, ...]]]:
    ae_comp = duplex.components.audio_encoder
    ae_inp = _stream_input_records(
        graph_fn(ae_comp), ae_comp, ("input_features", "frame_index", "position_ids", "key_cache", "value_cache")
    )
    max_pos = int(duplex.hearing.max_positions)
    ae_shapes = {
        "input_features": _resolve_stream_shape(ae_inp["input_features"]["shape"], {0: 1, 2: t_frames}, ae_comp, "input_features"),
        "frame_index": _resolve_stream_shape(ae_inp["frame_index"]["shape"], {0: 1, 1: seq_len}, ae_comp, "frame_index"),
        "position_ids": _resolve_stream_shape(ae_inp["position_ids"]["shape"], {0: 1, 1: seq_len}, ae_comp, "position_ids"),
        "key_cache": _resolve_stream_shape(ae_inp["key_cache"]["shape"], {1: 1, 3: max_pos}, ae_comp, "key_cache"),
        "value_cache": _resolve_stream_shape(ae_inp["value_cache"]["shape"], {1: 1, 3: max_pos}, ae_comp, "value_cache"),
    }
    fe_comp = duplex.components.flow_encoder
    fe_inp = _stream_input_records(
        graph_fn(fe_comp), fe_comp, ("token", "token_mask", "embedding", "cnn_cache", "att_cache")
    )
    tok_len = int(duplex.voice.chunk_tokens) + int(duplex.voice.pre_lookahead_len)
    fe_shapes = {
        "token": _resolve_stream_shape(fe_inp["token"]["shape"], {0: 1, 1: tok_len}, fe_comp, "token"),
        "token_mask": _resolve_stream_shape(fe_inp["token_mask"]["shape"], {0: 1, 1: tok_len}, fe_comp, "token_mask"),
        "embedding": _resolve_stream_shape(fe_inp["embedding"]["shape"], {0: 1}, fe_comp, "embedding"),
        "cnn_cache": _resolve_stream_shape(fe_inp["cnn_cache"]["shape"], {0: 1}, fe_comp, "cnn_cache"),
        "att_cache": _resolve_stream_shape(fe_inp["att_cache"]["shape"], {1: 1, 3: att_time}, fe_comp, "att_cache"),
    }
    return {ae_comp: ae_shapes, fe_comp: fe_shapes}


def _duplex_fd_voc_shapes(duplex: Any, vocoder: Mapping[str, Any], graph_fn: Callable[[str], Mapping[str, Any]], att_time: int) -> Dict[str, Dict[str, Tuple[int, ...]]]:
    from neurobrix.core.config.container_contract import read_fact
    w = "topology.json flow.speech.vocoder"
    mel_bins = int(duplex.mel_bins)
    up_rate = int(read_fact(vocoder, "up_rate", where=w, kind=int))
    b_dit = 2 if float(read_fact(vocoder, "inference_cfg_rate", where=w, kind=float)) > 0.0 else 1
    chunk_mel = int(duplex.voice.chunk_tokens) * up_rate
    fd_comp = duplex.components.flow_decoder
    fd_inp = _stream_input_records(
        graph_fn(fd_comp), fd_comp, ("x", "mu", "cond", "spks", "t", "cnn_cache", "att_cache")
    )
    fd_shapes = {
        "x": (b_dit, mel_bins, chunk_mel), "mu": (b_dit, mel_bins, chunk_mel),
        "cond": (b_dit, mel_bins, chunk_mel), "spks": (b_dit, mel_bins), "t": (b_dit,),
        "cnn_cache": _resolve_stream_shape(fd_inp["cnn_cache"]["shape"], {1: b_dit}, fd_comp, "cnn_cache"),
        "att_cache": _resolve_stream_shape(fd_inp["att_cache"]["shape"], {1: b_dit, 3: att_time}, fd_comp, "att_cache"),
    }
    voc_comp = duplex.components.vocoder
    _stream_input_records(graph_fn(voc_comp), voc_comp, ("speech_feat", "cache_source"))
    voc_shapes = {
        "speech_feat": (1, mel_bins, chunk_mel + int(duplex.vocoder_cache.mel_frames)),
        "cache_source": (1, 1, int(duplex.vocoder_cache.source_cache_len)),
    }
    return {fd_comp: fd_shapes, voc_comp: voc_shapes}


def duplex_stream_shapes(
    topology: Mapping[str, Any],
    graph_fn: Callable[[str], Mapping[str, Any]],
    *,
    ref_mel_frames: int = 0,
    cache_path: Any = None,
    audio_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Tuple[int, ...]]]:
    """Exact runtime input shapes for the four duplex `*_stream` components from contract + graphs."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.config.duplex_contract import read_duplex_contract

    duplex = read_duplex_contract(topology, where="topology.json :: flow.duplex")
    flow = read_fact(topology, "flow", where="topology.json", kind=dict)
    speech = read_fact(flow, "speech", where="topology.json flow", kind=dict)
    vocoder = read_fact(speech, "vocoder", where="topology.json flow.speech", kind=dict)
    sr, hop = _read_audio_mel_rate(cache_path=cache_path, audio_cfg=audio_cfg)
    t_frames, seq_len = _duplex_unit_audio_frames(duplex, sr, hop)
    att_time = max(int(ref_mel_frames), 0) + int(duplex.vocoder_cache.attention_tail_frames)
    out = _duplex_ae_fe_shapes(duplex, graph_fn, att_time, t_frames, seq_len)
    out.update(_duplex_fd_voc_shapes(duplex, vocoder, graph_fn, att_time))
    return out


def _duplex_stream_cache_bytes(
    duplex: Any,
    shapes: Mapping[str, Mapping[str, Tuple[int, ...]]],
    graph_fn: Callable[[str], Mapping[str, Any]],
    itemsize: Callable[[str], int],
    *,
    audio_encoder_dtype: Optional[str],
    n_timesteps: Optional[int],
) -> Dict[str, int]:
    ae, fe, fd, voc = (
        duplex.components.audio_encoder, duplex.components.flow_encoder,
        duplex.components.flow_decoder, duplex.components.vocoder,
    )
    ae_g, fe_g, fd_g, voc_g = graph_fn(ae), graph_fn(fe), graph_fn(fd), graph_fn(voc)
    ae_bytes = (
        _shape_bytes(shapes[ae]["key_cache"], _stream_input_dtype(ae_g, "key_cache", audio_encoder_dtype), itemsize)
        + _shape_bytes(shapes[ae]["value_cache"], _stream_input_dtype(ae_g, "value_cache", audio_encoder_dtype), itemsize)
    )
    fe_bytes = 2 * (
        _shape_bytes(shapes[fe]["cnn_cache"], _stream_input_dtype(fe_g, "cnn_cache"), itemsize)
        + _shape_bytes(shapes[fe]["att_cache"], _stream_input_dtype(fe_g, "att_cache"), itemsize)
    )
    steps = int(duplex.n_timesteps if n_timesteps is None else n_timesteps)
    fd_bytes = 2 * steps * (
        _shape_bytes(shapes[fd]["cnn_cache"], _stream_input_dtype(fd_g, "cnn_cache"), itemsize)
        + _shape_bytes(shapes[fd]["att_cache"], _stream_input_dtype(fd_g, "att_cache"), itemsize)
    )
    f32 = int(itemsize("float32"))
    f64 = int(itemsize("float64"))
    noise_bytes = int(duplex.mel_bins) * int(duplex.vocoder_cache.noise_frames) * f32
    src_bytes = _shape_bytes(shapes[voc]["cache_source"], _stream_input_dtype(voc_g, "cache_source"), itemsize)
    mel_buf_bytes = int(duplex.mel_bins) * int(duplex.vocoder_cache.mel_frames) * f32
    speech_buf_bytes = int(duplex.vocoder_cache.source_cache_len) * f32
    voc_bytes = 2 * (src_bytes + mel_buf_bytes + speech_buf_bytes) + int(duplex.vocoder_cache.crossfade_samples) * f64
    return {
        "audio_encoder_kv_bytes": ae_bytes, "flow_encoder_cache_bytes": fe_bytes,
        "flow_decoder_cache_bytes": fd_bytes, "noise_table_bytes": noise_bytes,
        "vocoder_buffer_bytes": voc_bytes,
    }


def _duplex_tts_kv_bytes(
    topology: Mapping[str, Any], tts_dtype: Optional[str], kv_quant: str,
    itemsize: Callable[[str], int], tts_page_tokens: int,
) -> Tuple[str, int]:
    from neurobrix.core.config.container_contract import read_fact
    speech = read_fact(read_fact(topology, "flow", where="topology.json", kind=dict), "speech", where="topology.json flow", kind=dict)
    backbone = read_fact(read_fact(speech, "components", where="topology.json flow.speech", kind=dict), "backbone", where="topology.json flow.speech.components", kind=str)
    tts_entry = kv_declarations(topology).get(backbone)
    if tts_entry is None or not tts_entry.get("window"):
        raise StateUndeclared(f"ZERO FALLBACK: speech backbone '{backbone}' declares no KV state with window")
    tts_dt = str(tts_dtype or tts_entry.get("dtype") or "")
    if not tts_dt:
        raise StateUndeclared(f"ZERO FALLBACK: speech backbone '{backbone}' KV state declares no dtype")
    tts_page = max(1, int(tts_page_tokens or 1))
    tts_positions = -(-int(tts_entry["window"]) // tts_page) * tts_page
    return backbone, tts_positions * kv_token_bytes(tts_entry, tts_dt, 1, itemsize, kv_quant)


def duplex_session_state_bytes(
    topology: Mapping[str, Any],
    graph_fn: Callable[[str], Mapping[str, Any]],
    itemsize: Callable[[str], int],
    *,
    llm_dtype: Optional[str] = None,
    tts_dtype: Optional[str] = None,
    audio_encoder_dtype: Optional[str] = None,
    kv_quant: str = "none",
    sequences: int = 1,
    window_mode: Optional[str] = None,
    half_duplex: bool = False,
    max_context: Optional[int] = None,
    prompt_margin: int = 0,
    ref_mel_frames: int = 0,
    n_timesteps: Optional[int] = None,
    tts_page_tokens: int = 1,
    cache_path: Any = None,
    audio_cfg: Optional[Mapping[str, Any]] = None,
    half_max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Exact byte breakdown of all 7 simultaneous duplex session states (zero hardcoded dimensions)."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.config.duplex_contract import read_duplex_contract

    duplex = read_duplex_contract(topology, where="topology.json :: flow.duplex")
    primary = kv_declaration(topology)
    if primary is None:
        raise StateUndeclared("ZERO FALLBACK: duplex session requires a primary decoder KV declaration")
    _, llm_entry = primary
    sr, hop = _read_audio_mel_rate(cache_path=cache_path, audio_cfg=audio_cfg)
    _, unit_audio_tokens = _duplex_unit_audio_frames(duplex, sr, hop)
    llm_window = duplex_window_tokens(
        duplex, llm_entry, window_mode=window_mode, half_duplex=half_duplex,
        max_context=max_context, prompt_margin=prompt_margin,
        unit_audio_tokens=unit_audio_tokens, half_max_tokens=half_max_tokens,
    )
    llm_dt = str(llm_dtype or llm_entry.get("dtype") or "")
    if not llm_dt:
        raise StateUndeclared("ZERO FALLBACK: primary LLM KV state declares no dtype")
    llm_kv_bytes = llm_window * kv_token_bytes(llm_entry, llm_dt, sequences, itemsize, kv_quant)

    backbone, tts_kv_bytes = _duplex_tts_kv_bytes(topology, tts_dtype, kv_quant, itemsize, tts_page_tokens)

    shapes = duplex_stream_shapes(
        topology, graph_fn, ref_mel_frames=ref_mel_frames, cache_path=cache_path, audio_cfg=audio_cfg,
    )
    stream_bytes = _duplex_stream_cache_bytes(
        duplex, shapes, graph_fn, itemsize, audio_encoder_dtype=audio_encoder_dtype, n_timesteps=n_timesteps,
    )
    comp_bytes = {
        backbone: tts_kv_bytes,
        duplex.components.audio_encoder: stream_bytes["audio_encoder_kv_bytes"],
        duplex.components.flow_encoder: stream_bytes["flow_encoder_cache_bytes"],
        duplex.components.flow_decoder: stream_bytes["flow_decoder_cache_bytes"] + stream_bytes["noise_table_bytes"],
        duplex.components.vocoder: stream_bytes["vocoder_buffer_bytes"],
    }
    non_primary = tts_kv_bytes + sum(stream_bytes.values())
    return {
        "llm_window_tokens": llm_window, "llm_kv_bytes": llm_kv_bytes, "tts_kv_bytes": tts_kv_bytes,
        **stream_bytes, "non_primary_kv_bytes": non_primary, "total_bytes": llm_kv_bytes + non_primary,
        "component_state_bytes": comp_bytes,
    }


def duplex_request_breakdown(
    topology: Mapping[str, Any],
    container: Any,
    defaults: Mapping[str, Any],
    input_config: Any,
    itemsize: Callable[[str], int],
    *,
    llm_dtype: Optional[str],
    kv_quant: str,
    sequences: int,
    max_context: Optional[int],
    tts_dtype: Optional[str] = None,
    audio_encoder_dtype: Optional[str] = None,
    tts_page_tokens: int = 1,
) -> Optional[Dict[str, Any]]:
    """Return `duplex_session_state_bytes` when `input_config` requests duplex on a duplex container, else None."""
    import json
    from pathlib import Path
    from neurobrix.core.config.duplex_contract import has_duplex_contract

    resolved = getattr(input_config, "resolved", None) or {}
    if not resolved.get("global.duplex") or not has_duplex_contract(topology):
        return None
    cache_path = getattr(container, "cache_path", None)
    loader = getattr(container, "load_graph", None)
    graph_fn = (
        loader if callable(loader)
        else lambda n: json.loads((Path(cache_path) / "components" / n / "graph.json").read_text(encoding="utf-8"))
    )
    ref_mel = duplex_ref_mel_frames(topology, cache_path, graph_fn, resolved)
    return duplex_session_state_bytes(
        topology, graph_fn, itemsize, llm_dtype=llm_dtype,
        tts_dtype=resolved.get("global.duplex_tts_dtype") or tts_dtype,
        audio_encoder_dtype=resolved.get("global.duplex_audio_encoder_dtype") or audio_encoder_dtype,
        kv_quant=kv_quant, sequences=sequences,
        window_mode=resolved.get("global.duplex_window"),
        half_duplex=bool(resolved.get("global.half_duplex", False)),
        max_context=max_context,
        prompt_margin=prompt_margin_of(container, defaults),
        ref_mel_frames=ref_mel,
        n_timesteps=resolved.get("global.duplex_n_timesteps"),
        tts_page_tokens=tts_page_tokens,
        cache_path=cache_path,
        half_max_tokens=getattr(input_config, "max_tokens", None),
    )
