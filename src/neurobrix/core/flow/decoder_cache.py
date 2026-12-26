"""The KV cache a decoding flow opens on its decoder - ONE opener for every flow of the compiled engine.

A decoder's self-attentions, the positional op the cache offsets and the cache's geometry are read from
the decoder's GRAPH (`core/flow/decoder_kv.decoder_self_attention_plan`); the cache's length and page
size come from the PLAN (Prism priced it, `lm_facts.decoder_cache_from_plan`); the interceptors are
registered by op id on the executor the flow runs. The encoder-decoder flow carried this opener alone
(whisper-class, 2026-09); the state engine's step 3 (2026-10-18) hands it to the VLM, audio-LLM,
TTS-LLM and dual-AR flows, which re-forwarded their whole context at every token.

`NBX_KV_RECOMPUTE=1` keeps the recompute path: the O(n) oracle every cached decode is judged against
(tokens identical over a bounded decode). Mirror: `triton/flow/decoder_cache.py` (R30).
"""
from __future__ import annotations

import json
import os
import weakref
from pathlib import Path
from typing import Any, Dict, Optional
import logging
_log = logging.getLogger(__name__)


def claim_for_uid_hooks(ctx) -> None:
    """A decoder cache hooks the executor's ops by uid, a registration a request holds for its whole decode that the
    per-request swap (core/runtime/held_interceptors) does not carry: such a request needs the executor to itself
    (core/serving/request_scope.py). A request run outside the executor's steps has no scope and nothing to share."""
    if ctx.scope is not None:
        ctx.scope.demand_alone("a decoder cache hooks the executor's ops by uid for the whole decode")


def _interceptor_of_each_op(wrapper, plan: dict, dag: dict) -> dict:
    """{op uid: the wrapper's method that serves it}: the decoder's self-attentions by the attention op the graph names
    (one with no interceptor is refused), and its positional ops by how each one places a token."""
    by_type = wrapper.get_interceptors()
    per_uid = {}
    for uid in plan["self_attn_uids"]:
        fn = by_type.get(dag["ops"][uid]["op_type"])
        if fn is None:
            raise RuntimeError(f"ZERO FALLBACK: no KV interceptor for {dag['ops'][uid]['op_type']}")
        per_uid[uid] = fn
    per_uid.update(dict.fromkeys(plan["arange_uids"], wrapper.intercept_arange))
    per_uid.update(dict.fromkeys(plan["position_slice_uids"], wrapper.intercept_position_slice))
    per_uid.update(dict.fromkeys(plan["position_cumsum_uids"], wrapper.intercept_position_cumsum))
    return per_uid



def _bind_compiled_spill(wrapper, kv_tier, kv, window: int, spill_binding: tuple) -> None:
    """Attach host spill and chunk attention reserve on a compiled decoder wrapper without importing torch directly."""
    from neurobrix import branch_door
    from neurobrix.core.state.kv_tier import attach_spill, session_chunk_reserve
    itemsize = branch_door.names("torch_dtypes", "", "itemsize", mode="compiled")[0]
    if getattr(wrapper, "cache", None) is not None:
        _log.info(attach_spill(wrapper.cache, kv_tier, kv, window))
    wrapper.spill_scores_bytes = session_chunk_reserve(kv, itemsize)
    wrapper.spill_binding = spill_binding


def _compiled_cache_bounds(kv, reach: Optional[int], window: int) -> tuple:
    """Return `(ceiling, initial_cache_len, ceiling_is_window)` for a compiled decoder KV cache."""
    base_max = int(kv.max_cache_len)
    eff_reach = int(reach) if reach is not None else base_max
    ceiling = max(base_max, eff_reach, int(window)) if (eff_reach > base_max or window > base_max) else base_max
    initial = int(getattr(kv, "initial_cache_len", 0) or (base_max if ceiling > base_max else 0))
    return ceiling, initial, bool(window > base_max)


def _make_compiled_wrapper(ctx, executor, plan: dict, dec_name: str, kv, kv_plan,
                           ceiling: int, initial: int, ceiling_is_window: bool):
    """Build a compiled KVCacheAttentionWrapper from `kv` and the executing card's vendor page params."""
    from neurobrix import branch_door
    from neurobrix.core.runtime.lm_facts import decoder_masks
    KVCacheAttentionWrapper, KVCacheConfig = branch_door.names(
        "core.runtime.graph.kv_cache_wrapper", "", "KVCacheAttentionWrapper", "KVCacheConfig", mode="compiled"
    )
    dtype_name = str(ctx.compute_dtype(dec_name)).removeprefix("torch.")
    paged_params = branch_door.module("core", "module.cache.factory", mode="compiled").paged_params
    page_tokens, async_release = paged_params(
        kv.num_kv_heads, kv.k_head_dim, kv.v_head_dim, dtype_name,
        (getattr(executor, "vendor", None), getattr(executor, "arch", None)), kv_plan)
    config = KVCacheConfig(
        num_layers=kv.num_layers, num_kv_heads=kv.num_kv_heads,
        k_head_dim=kv.k_head_dim, v_head_dim=kv.v_head_dim,
        max_cache_len=ceiling, dtype=dtype_name, initial_cache_len=initial,
        ceiling_is_window=ceiling_is_window, page_tokens=page_tokens, async_release=async_release,
        kv_quant=str(getattr(ctx, "kv_quant", "none") or "none"))
    return KVCacheAttentionWrapper(config, num_heads=plan["num_heads"],
                                   masks=decoder_masks(ctx.pkg, dec_name, kv.num_layers))


def _refresh_compiled_wrapper(wrapper, kv, kv_tier, window: int, ceiling: int, ceiling_is_window: bool, spill_binding: tuple) -> None:
    """Raise ceiling and re-attach host spill on a warm compiled decoder wrapper when plan or window changed."""
    if ceiling > int(wrapper.config.max_cache_len):
        wrapper.config.max_cache_len = ceiling
        wrapper.config.ceiling_is_window = ceiling_is_window
    if getattr(wrapper, "spill_binding", None) != spill_binding:
        if getattr(wrapper.cache, "host_spill", None) is not None:
            wrapper.cache.host_spill.clear()
        wrapper.cache.card_pages = 0
        wrapper.cache.host_spill = None
        _bind_compiled_spill(wrapper, kv_tier, kv, window, spill_binding)


def _handoff_ar_cache(ctx, executor) -> None:
    from neurobrix import branch_door
    KV_MEMO, release_ar = branch_door.names(
        "core.runtime.executor", "", "KV_MEMO", "release_autoregressive_kv_on_executor", mode="compiled")
    ex_dict = getattr(executor, "__dict__", {})
    if ex_dict.get("_kv_served_wrapper") is not None or ex_dict.get(KV_MEMO) or ex_dict.get("_recurrent_state") is not None:
        release_ar(executor, kv_tier=getattr(ctx, "kv_tier", None))


def _ensure_compiled_uid_hooks(executor, wrapper, plan: dict, dag: dict) -> None:
    if hasattr(wrapper, "get_interceptors"):
        expected = _interceptor_of_each_op(wrapper, plan, dag)
        existing = getattr(executor, "_op_uid_interceptors", None) or {}
        if any(existing.get(u) != fn for u, fn in expected.items()):
            executor.register_op_uid_interceptors(expected)


def _reset_recurrent_state(executor, dag: dict) -> None:
    """Attach (once per executor) and reset the hybrid recurrent state on `executor`, if the graph carries one."""
    rec = getattr(executor, "_decoder_recurrent_state", None)
    if rec is None:
        from neurobrix import branch_door
        attach_torch_recurrent_state = branch_door.names(
            "core.runtime.graph.recurrent_state_torch", "", "attach_torch_recurrent_state", mode="compiled"
        )[0]
        rec = attach_torch_recurrent_state(executor, dag)
        if rec is not None:
            executor._decoder_recurrent_state = rec
    if rec is not None:
        rec.reset()


def open_decoder_cache(ctx, dec_name: str, max_tokens: int, image_spans=()):
    """Build (once per executor) and reset the decoder's KV cache, interceptors registered on its
    self-attentions and positional ops; None when the recompute oracle is requested, when the graph
    has no self-attention, or when nothing could place a decoded token at its position. `image_spans`: the request's
    images as position ranges (first, past_last), for a decoder whose layers read an image both ways."""
    if os.environ.get("NBX_KV_RECOMPUTE") == "1":
        return None
    executor = ctx.executors.get(dec_name)
    if executor is not None:
        executor.decode_step = False
    dag = getattr(executor, "_dag", None) if executor is not None else None
    if not dag:
        return None
    from neurobrix.core.flow.decoder_kv import decoder_self_attention_plan, positions_are_offset_by
    plan = decoder_self_attention_plan(dag)
    if plan is None:
        return None
    if not positions_are_offset_by(plan):
        _log.warning(f"[{dec_name}] KV cache REFUSED: the decoder graph takes no position_ids and carries no "
                     f"positional arange, table slice or count the cache could offset - recompute path "
                     f"(D-STT-KV-WHISPER-LARGE)")
        return None
    claim_for_uid_hooks(ctx)                 # on every open: the hooks of an earlier decode stay registered on the executor
    _handoff_ar_cache(ctx, executor)
    from neurobrix.core.runtime.lm_facts import decoder_cache_facts, decoder_cache_from_plan, decoder_cache_reach
    kv_plan = getattr(getattr(ctx, "plan", None), "kv_cache_plan", None)
    wrapper = getattr(executor, "_decoder_kv_wrapper", None)
    if wrapper is None or kv_plan is not None:
        window, reach = decoder_cache_reach(ctx)
        kv = (decoder_cache_from_plan(kv_plan, decoder_cache_facts(dag), max_tokens, dec_name)
              if reach is None else
              decoder_cache_from_plan(kv_plan, decoder_cache_facts(dag), max_tokens, dec_name, reach=reach))
        ceiling, initial, ceiling_is_window = _compiled_cache_bounds(kv, reach, window)
        from neurobrix.core.state.kv_tier import spill_binding_key
        kv_tier = getattr(ctx, "kv_tier", None)
        spill_binding = spill_binding_key(kv, kv_tier, window)
    if wrapper is None:
        wrapper = _make_compiled_wrapper(ctx, executor, plan, dec_name, kv, kv_plan, ceiling, initial, ceiling_is_window)
        _bind_compiled_spill(wrapper, kv_tier, kv, window, spill_binding)
        executor.register_op_uid_interceptors(_interceptor_of_each_op(wrapper, plan, dag))
        executor._decoder_kv_wrapper = wrapper
        _log.debug(f"   [{dec_name}] KV cache: {plan['num_layers']} self-attention layers cached, max={ceiling}")
    else:
        if kv_plan is not None:
            _refresh_compiled_wrapper(wrapper, kv, kv_tier, window, ceiling, ceiling_is_window, spill_binding)
        _ensure_compiled_uid_hooks(executor, wrapper, plan, dag)
    _reset_recurrent_state(executor, dag)
    wrapper.reset_for_new_sequence()
    wrapper.image_spans = tuple(image_spans)
    wrapper.decode_executor_ref = weakref.ref(executor)
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN
    executor.__dict__[KV_TAKEN] = wrapper
    return wrapper


def session_dag(executor, graph_path: Path, lm_name: str) -> Dict[str, Any]:
    """The DAG a session reads its input contract from: the executor's
    parsed DAG when the executor exists (warm serve, every request after
    the first), the graph.json file only when the executor has yet to be
    created (cold CLI path, first serve request). ZERO FALLBACK on a
    live executor without a DAG. Both branches' autoregressive handlers
    read it (it touches no tensor)."""
    if executor is not None:
        dag = getattr(executor, "dag", None)
        if dag is None:
            raise RuntimeError(
                f"ZERO FALLBACK: executor for '{lm_name}' holds no DAG "
                f"(load_graph_from_dict never ran) - cannot create a session.")
        return dag
    if not graph_path.exists():
        raise RuntimeError(
            f"ZERO FALLBACK: graph.json not found for '{lm_name}'.\n"
            f"Expected at: {graph_path}"
        )
    with open(graph_path, 'r', encoding="utf-8") as f:
        return json.load(f)


class DecodeSteps:
    """The step protocol of a cached decode loop, for one sequence of the cache (a branch).

    The first run sees the whole context (the prefill, through the cache's prefill mode); every later
    run sees the one new token - `feed(whole, last)` picks - placed at its absolute position by the
    cache (`update_position_offset` before the run) and, when the decoder takes its positions from the
    caller, by the positions the flow hands with it. Without a cache (`wrapper is None`: the recompute
    oracle) every run sees the whole context, as before.
    """

    def __init__(self, wrapper: Optional[Any], branch: Optional[Any] = None):
        self.wrapper = wrapper
        self.branch = branch
        self.runs = 0

    @property
    def cached(self) -> bool:
        return self.wrapper is not None

    @property
    def one_token(self) -> bool:
        """Whether the next run sees one token (a decode step) rather than the whole context."""
        return self.wrapper is not None and self.runs >= 1

    def feed(self, whole, last):
        return last if self.one_token else whole

    def _executor(self):
        ref = getattr(self.wrapper, "decode_executor_ref", None)
        if ref is not None:
            return ref()
        return getattr(self.wrapper, "decode_executor", None)

    def disarm(self) -> None:
        """Reset the executor's decode_step flag to False (safe cleanup after an interrupted run)."""
        ex = self._executor()
        if ex is not None:
            ex.decode_step = False

    def before_run(self) -> None:
        if self.wrapper is None:
            return
        if self.branch is not None:
            self.wrapper.use_branch(self.branch)
        if self.runs >= 1:
            # EVERY decode step, the first included: the offset the positional ops of the graph are shifted by is
            # the cache's length now. The first form shifted from the second step on and relied on `set_decode_mode`
            # for the first - the compiled wrapper sets the offset there, the Triton interceptor did not, so
            # openaudio's first cached token was rotated at position 0 on the Triton engine (4 % off the oracle at
            # its first step, 2026-10-19 02:46; the compiled step was bit-identical).
            self.wrapper.update_position_offset()
        ex = self._executor()
        if ex is not None:
            ex.decode_step = 1 if self.one_token else False

    def after_run(self) -> None:
        self.disarm()
        self.runs += 1
        if self.wrapper is not None and self.runs == 1:
            self.wrapper.set_decode_mode(actual_seq_len=1)

    def __enter__(self) -> "DecodeSteps":
        self.before_run()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.disarm()
        else:
            self.after_run()
        return False


class KeptRows:
    """The hidden rows of every position a decode has run, kept as each forward happens: a speech leg reads the whole
    span, and a cached step covers one position. A run over the whole context covers every position, so its rows
    REPLACE what was kept; a cached step's one row is APPENDED; `joined(cat)` hands them in position order."""

    def __init__(self):
        self.rows: list = []

    def keep(self, rows, whole: bool) -> None:
        if whole:
            self.rows = [rows]
        else:
            self.rows.append(rows)

    def __bool__(self) -> bool:
        return bool(self.rows)

    def joined(self, cat):
        """`cat(rows, dim=1)` of the kept rows (the one run's own tensor when only one was kept)."""
        return self.rows[0] if len(self.rows) == 1 else cat(self.rows, dim=1)
