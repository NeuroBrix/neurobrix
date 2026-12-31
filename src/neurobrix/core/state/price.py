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
                  prompt_rows: int = 0, page: Optional[Callable[[], int]] = None) -> Dict[str, int]:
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
    upper = window if (serve or not max_tokens) else int(max_tokens) + int(prompt_margin)
    if not serve and floor_max_tokens:
        asked = kv_min_tokens(floor_max_tokens, prompt_margin, False)
        if not max_tokens and int(prompt_rows) > 0:
            # a package that names no max_tokens: a run whose prompt the plan counted (`floor_max_tokens` = prompt +
            # --max-tokens) holds what it asks, + margin, never the whole window; without a counted prompt (turns come
            # later, a conversation) the request alone would cut it, so the window stays
            upper = asked
        else:
            # a run's own request past the package's bound (a long prompt, an image's positions) is what it holds: the
            # package's max_tokens + margin never cuts it (a VLM's 680 positions were cut to 640 and refused at token 217)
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
