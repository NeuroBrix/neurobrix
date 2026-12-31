"""The KV cache's host tier, the engine's policy (reste_apres_064 point 10).

A serving daemon's cache holds one conversation at a time. When its positions are about to be dropped - another session
takes the cache (`park` before the clear), or a request's ids leave the held ones (`prepare` before the truncation) -
the whole pages it holds are parked in host memory, indexed by their ids. When a request's ids continue a parked
prefix, those pages are copied back into the sequence's own pages and the session holds them again: the existing match
then prefills only what follows. A page enters whole and its bytes are copied: a restored prefix is exactly a held one.

The budget is the machine's (`budget_mb`, the serving layer's from the profile and the user's optional cap); below one
page the tier is off and said. Host pages are page-locked on a discrete card and pageable on unified memory or with no card (`pinned`).

Imports neither `nbxtensor` nor `torch`; the caller hands its branch's `backend` module/namespace in.
"""
from __future__ import annotations

import logging
import weakref
from typing import Any, List, Optional, Sequence

_log = logging.getLogger(__name__)

from neurobrix import branch_door as _branch_door

NATIVE_ROPE_REGIME: tuple = ("native",)


def rope_regime_key(plan: Optional[Any]) -> tuple:
    """Canonical immutable RoPE regime key for KV host tier indexing (L2 and L3).

    `None` maps to the native RoPE table; any active `YarnPlan` maps to a canonical tuple
    of all fields that define its RoPE table and attention scaling.
    """
    if plan is None:
        return NATIVE_ROPE_REGIME
    return (
        "yarn",
        str(plan.component),
        float(plan.factor),
        int(plan.window),
        float(plan.scale),
        str(plan.inv_freq),
        tuple(str(op) for op in plan.scale_ops),
        int(plan.original_max_position_embeddings),
        float(plan.beta_fast),
        float(plan.beta_slow),
        float(plan.rope_theta),
        None if plan.attention_factor is None else float(plan.attention_factor),
    )


class KVTier:
    def __init__(self, budget_mb: float, pinned: bool, source: str, slice_positions: int, *, backend: Any,
                 l3_store: Optional[Any] = None, rope_plan: Optional[Any] = None):
        self.budget_bytes = int(budget_mb * 2 ** 20)
        self.slice_positions = int(slice_positions)     # host memory grows by one conversation of the plan at a time
        self.pinned = bool(pinned)
        self.source = source
        self.backend = backend
        self.l3_store = l3_store
        self._rope_regime: tuple = rope_regime_key(rope_plan)
        self._indexes: dict = {}
        self._page_tokens: int = 0
        self._lru_clock: int = 0
        self._page_stamp: dict = {}
        self.pool: Optional[Any] = None
        self.host = None
        self.parked_pages = 0
        self.restored_pages = 0
        self.l3_spilled_pages = 0
        self.l3_restored_pages = 0
        self.requests = 0               # served requests that went through `note_request`
        self.hit_requests = 0           # ... of which reused at least one position
        self.prompt_positions = 0       # their prompt positions, summed
        self.reused_positions = 0       # positions not prefilled (held on the card or restored from the host)
        self.restored_positions = 0     # of those, the positions this tier copied back from host memory
        self._spill_group: Optional[_SpillGroup] = None

    @staticmethod
    def _node_prefix_ids(node) -> tuple:
        blocks = []
        cur = node
        while cur is not None and getattr(cur, "parent", None) is not None:
            blocks.append(cur.ids)
            cur = cur.parent
        out = []
        for blk in reversed(blocks):
            out.extend(blk)
        return tuple(out)

    @property
    def rope_regime(self) -> tuple:
        """Active canonical RoPE regime key."""
        return self._rope_regime

    def set_rope_regime(self, plan: Optional[Any]) -> tuple:
        """Select the active RoPE regime (`None` = native, else canonical `YarnPlan` key) without dropping parked pages."""
        self._rope_regime = rope_regime_key(plan)
        return self._rope_regime

    @property
    def index(self) -> Optional[Any]:
        """The active RoPE regime's `PrefixIndex`, or None before the host tier is initialized."""
        if self.host is None:
            return None
        return self._index_for(self._rope_regime)

    def _index_for(self, regime: tuple):
        idx = self._indexes.get(regime)
        if idx is None:
            idx = self.backend.PrefixIndex(self._page_tokens)
            self._indexes[regime] = idx
        return idx

    def _touch(self, nodes: Sequence) -> None:
        for nd in nodes:
            if nd.where == "host":
                self._lru_clock += 1
                self._page_stamp[nd.page] = self._lru_clock

    def _ready(self, cache) -> bool:
        """The host pages' shape from the cache's own layout at first use, NOTHING allocated: the budget is a ceiling and
        the memory grows by slices as parks need it (`_host_page`). False when the budget holds no page."""
        if self.host is not None:
            return True
        backend = self.backend
        layers, kb, vb = cache.tier_layout()
        pages = backend.host_tier_pages(self.budget_bytes, layers, kb, vb)
        if pages == 0:
            return False
        self._page_tokens = int(cache.page_tokens)
        slice_pages = max(1, -(-self.slice_positions // self._page_tokens))
        self.pool = backend.HostPagePool(0)
        self.host = backend.HostPages(slice_pages, pages, layers, kb, vb, self.pinned)
        self._indexes[self._rope_regime] = backend.PrefixIndex(self._page_tokens)
        return True

    def _evict_victim(self, keep: Sequence) -> None:
        best = None
        for regime, idx in self._indexes.items():
            for leaf in idx.host_victims(self.pool.capacity):
                if leaf in keep:
                    continue
                stamp = self._page_stamp.get(leaf.page, leaf.stamp)
                if best is None or stamp < best[0]:
                    best = (stamp, regime, idx, leaf)
                break
        if best is None:
            return
        _, regime, idx, leaf = best
        if self.l3_store is not None:
            self.l3_store.put(self._node_prefix_ids(leaf), self.host.page_view(leaf.page), rope_regime=regime)
            self.l3_spilled_pages += 1
            _log.info(f"[KVTier] L3 spill: l3_spilled={self.l3_spilled_pages}")
        hp = idx.drop(leaf)
        self._page_stamp.pop(hp, None)
        self.pool.give(hp)

    def _host_page(self, keep: Sequence) -> Optional[int]:
        """A free host page: a new slice while under the ceiling, else the least recently used parked leaf not in `keep`
        dropped (a trailing slice left empty by drops is freed)."""
        if self.pool.free_pages == 0:
            added = self.host.grow()
            if added:
                self.pool.grow(added)
            else:
                self._evict_victim(keep)
        return self.pool.take() if self.pool.free_pages else None

    def host_bytes(self) -> int:
        """Host memory the parked pages' slices hold now."""
        return 0 if self.host is None else self.host.nbytes()

    def spill_budget(self) -> int:
        """The bytes a decoding sequence's mid-decode spill may hold now: the same host budget, less what the parked
        pages hold - one budget for both, never twice it. A spilled sequence is not parked, so the tier grows only once
        its spill is cleared."""
        return max(0, self.budget_bytes - self.host_bytes())

    def park(self, ids: Sequence[int], cache) -> int:
        """The whole pages of `ids` the cache holds, parked (those not parked yet). Returns how many were copied. A
        sequence that spilled mid-decode is not parked (its oldest positions are not in the card's pages): 0."""
        if cache.spilled:
            return 0
        tpp = cache.page_tokens
        whole = min(len(ids), cache.tier_length()) // tpp
        if whole == 0 or not self._ready(cache):
            return 0
        idx = self._index_for(self._rope_regime)
        known = idx.match(list(ids[:whole * tpp]))
        self._touch(known)
        pages = self.backend.sequence_pages(cache.tables, cache.batch)
        todo: List[tuple] = []
        held = 0                        # of `todo`, the host pages the index holds: the others are this park's to give
        try:
            for i in range(len(known), whole):
                hp = self._host_page(known)       # a slice grown, or a victim dropped (and spilled to L3)
                if hp is None:
                    break
                todo.append((i, hp))
            if not todo:
                return 0
            cache.tier_offload([pages[i] for i, _ in todo], self.host, [hp for _, hp in todo])
            chain = idx.insert(list(ids[:(todo[-1][0] + 1) * tpp]), pages[:todo[-1][0] + 1])
            for i, hp in todo:
                idx.offloaded(chain[i], hp)
                held += 1
                self._lru_clock += 1
                self._page_stamp[hp] = self._lru_clock
        except BaseException:
            # a slice the host could not grow, a disk full under the L3 spill, a copy that failed: every page this
            # park took and the index does not hold goes back to the pool, never lost to the budget
            for _, hp in todo[held:]:
                self.pool.give(hp)
            raise
        self.parked_pages += len(todo)
        return len(todo)

    def prepare(self, kv_session, cache, prompt_ids: Sequence[int], recurrent_state=None) -> int:
        """Before a session's prefill: the cache's held conversation parked where the request leaves it, then the
        parked continuation of `prompt_ids` restored. Returns the positions restored (0: none). A spilled held sequence
        is neither parked nor replaced by a parked one: the session's own prefix match keeps what it shares.
        The request is counted (`note_request`) with the positions its flow will not prefill: the session's match, none
        when a hybrid model's `recurrent_state` cannot rewind to it (`reusable_prefix`)."""
        from neurobrix.core.runtime.graph.recurrent_state import reusable_prefix
        restored = self._restore(kv_session, cache, prompt_ids)
        reused = reusable_prefix(kv_session.match(prompt_ids), recurrent_state)
        self.note_request(len(prompt_ids), reused, min(restored, reused))
        return restored

    def has_match(
        self, prompt_ids: Sequence[int], recurrent_state=None, *, page_tokens: Optional[int] = None,
    ) -> bool:
        """Allocation-free check: True iff L2 (when initialized) or L3 holds at least one full matching prefix page
        for `prompt_ids` under the active RoPE regime and `recurrent_state is None`."""
        if not prompt_ids or recurrent_state is not None:
            return False
        tpp = self._page_tokens if self._page_tokens > 0 else int(page_tokens or 0)
        if tpp <= 0 or (len(prompt_ids) - 1) // tpp < 1:
            return False
        regime = self._rope_regime
        if self.host is not None:
            idx = self._indexes.get(regime)
            max_whole = (len(prompt_ids) - 1) // tpp
            if idx is not None and idx.match(list(prompt_ids[:max_whole * tpp])):
                return True
        if self.l3_store is not None:
            first_page = tuple(int(t) for t in prompt_ids[:tpp])
            if self.l3_store.has(first_page, rope_regime=regime):
                return True
        return False

    def restore_into(self, cache, prompt_ids: Sequence[int], recurrent_state=None) -> int:
        """Before a stateless/batched request's prefill (no `kv_session`, e.g. `--max-concurrent > 1`): restore any
        parked prefix of `prompt_ids` from the host tier into `cache`, count the request (`note_request`), and return
        the starting position to prefill from (0: none). Skips the host copy when a hybrid model's `recurrent_state`
        cannot rewind (`reusable_prefix`)."""
        if cache.spilled or not prompt_ids or recurrent_state is not None:
            self.note_request(len(prompt_ids), 0, 0)
            return 0
        end = self._match_and_restore(cache, prompt_ids, common=0)
        self.note_request(len(prompt_ids), end, end)
        return end

    def _restore(self, kv_session, cache, prompt_ids: Sequence[int]) -> int:
        if cache.spilled:
            return 0
        held = list(kv_session.token_ids)
        common = 0
        while common < min(len(held), len(prompt_ids)) and held[common] == int(prompt_ids[common]):
            common += 1
        try:
            if len(held) > common:
                self.park(held, cache)
            end = self._match_and_restore(cache, prompt_ids, common=common)
        except BaseException:
            # the cache may hold fewer positions than the session's ids now (`_match_and_restore` truncated it): the
            # session keeps only the ids its cache still holds, so the next request matches what is really there
            kept = cache.tier_length()
            if len(kv_session.token_ids) > kept:
                kv_session.token_ids = [int(t) for t in held[:kept]]
            raise
        if end <= common:
            return 0
        kv_session.token_ids = [int(t) for t in prompt_ids[:end]]
        return end - common

    def _match_and_restore(self, cache, prompt_ids: Sequence[int], common: int) -> int:
        if self.host is None:
            return 0
        tpp = cache.page_tokens
        max_whole = (len(prompt_ids) - 1) // tpp
        regime = self._rope_regime
        idx = self._index_for(regime)
        chain = idx.match(list(prompt_ids[:max_whole * tpp]))   # its last position prefills
        self._touch(chain)
        if self.l3_store is not None and self._ready(cache):
            for p_idx in range(len(chain), max_whole):
                prefix_tuple = tuple(int(t) for t in prompt_ids[:(p_idx + 1) * tpp])
                if not self.l3_store.has(prefix_tuple, rope_regime=regime):
                    break
                hp = self._host_page(chain)
                if hp is None:
                    break
                try:
                    raw = self.l3_store.get(prefix_tuple, self.host.page_bytes, rope_regime=regime)
                    if raw is not None:
                        self.host.page_view(hp)[:] = raw
                except BaseException:
                    self.pool.give(hp)              # a page of the wrong size, a read that failed: the page is free
                    raise
                if raw is None:
                    self.pool.give(hp)
                    break
                new_chain = idx.insert(list(prefix_tuple), [0] * (p_idx + 1))
                idx.offloaded(new_chain[-1], hp)
                self._lru_clock += 1
                self._page_stamp[hp] = self._lru_clock
                chain = new_chain
                self.l3_restored_pages += 1
                _log.info(f"[KVTier] L3 restore: l3_restored={self.l3_restored_pages}")
        end = len(chain) * tpp
        if end <= common:
            return 0
        first = common // tpp
        kept = min(common, cache.tier_length())
        cache.truncate(kept)
        try:
            cache.tier_resume(end)            # moves the cache's length to `end` before the copy
            pages = self.backend.sequence_pages(cache.tables, cache.batch)
            cache.tier_restore(self.host, [n.page for n in chain[first:]], pages[first:len(chain)])
        except BaseException:
            # a copy that failed leaves positions the cache would announce and never wrote: back to what it held
            if cache.tier_length() > kept:
                cache.truncate(kept)
            raise
        self.restored_pages += len(chain) - first
        return end

    def note_request(self, prompt_positions: int, reused_positions: int, restored_positions: int = 0) -> None:
        """One session request's prefix reuse (`prepare` calls this, so only while the host tier is on), as its flow settled it: `reused_positions` of the `prompt_positions` were
        not prefilled (the cache's held ones after `prepare`, a hybrid state's rewind limit applied), `restored_positions`
        of them copied back from host memory by `prepare`. Counted, said on one line, and read from `status()`."""
        prompt, reused = int(prompt_positions), int(reused_positions)
        self.requests += 1
        self.hit_requests += 1 if reused > 0 else 0
        self.prompt_positions += prompt
        self.reused_positions += reused
        self.restored_positions += int(restored_positions)
        _log.info(f"[KVTier] prefix reuse: {reused} of {prompt} prompt positions not prefilled "
                  f"({int(restored_positions)} restored from host memory); "
                  f"{self.reused_positions}/{self.prompt_positions} positions over {self.requests} requests "
                  f"({self.hit_requests} with a hit)")

    def prefix_status(self) -> dict:
        """The prefix reuse the served requests that carry a KV session got while the host tier is on (the count lives in
        `prepare`, which only runs with a tier: with the tier off nothing is counted or reported, though the card still
        reuses what its session matches); a request with no session never consults the cache and is not counted: requests, requests with a hit, positions
        asked, reused and restored from host memory, and the share of asked positions that were reused (0.0 before
        the first)."""
        return {"requests": self.requests, "hit_requests": self.hit_requests, "prompt_positions": self.prompt_positions,
                "reused_positions": self.reused_positions, "restored_positions": self.restored_positions,
                "reuse_rate": round(self.reused_positions / self.prompt_positions, 4) if self.prompt_positions else 0.0}

    def status(self) -> dict:
        prefix = self.prefix_status()
        if self.host is None:
            return {"pages": 0, "mb": 0, "l3_spilled": self.l3_spilled_pages,
                    "l3_restored": self.l3_restored_pages, "source": self.source, **prefix}
        return {"pages": self.pool.capacity, "free": self.pool.free_pages, "mb": round(self.budget_bytes / 2 ** 20),
                "parked": self.parked_pages, "restored": self.restored_pages,
                "l3_spilled": self.l3_spilled_pages, "l3_restored": self.l3_restored_pages, "source": self.source,
                **prefix}

    def new_spill(self, num_layers: int, kv_heads: int, k_dim: int, v_dim: int, dtype="float32", kv_quant: str = "none",
                  *, layer_k_dims=None, layer_v_dims=None):
        """Create a HostSpill sharing this tier's single host budget across all live decode branches, its positions
        kept in `dtype` and `kv_quant`: the format of the cache it takes them from."""
        if self._spill_group is None:
            self._spill_group = _SpillGroup(self.spill_budget, self.backend.HostSpill)
        return self._spill_group.new_spill(
            num_layers, kv_heads, k_dim, v_dim, dtype, kv_quant,
            layer_k_dims=layer_k_dims, layer_v_dims=layer_v_dims,
        )

    def close(self) -> None:
        if self.l3_store is not None:
            self.l3_store.close()


def served_reach(kv_plan, tier: Optional[KVTier], window: int) -> "tuple[int, str]":
    """(positions, what they come from) a served session may hold - the ONE ceiling both doors read and the ready line
    states: the card's reach (serving.session.session_ceiling: the plan's session reach, else its cache), then, when
    the KV host tier serves and the model's window is longer, the host spill's reach on the tier's share now, never past
    the window. A request past it is refused before it runs."""
    from neurobrix.serving.session import session_ceiling
    from neurobrix.core.state.price import effective_kv_window
    window = effective_kv_window(window, getattr(kv_plan, "max_context", None))
    card, source = session_ceiling(kv_plan)
    if tier is None or not window or window <= card:
        return card, source
    lk = tuple(int(d) for d in (getattr(kv_plan, "layer_k_dims", None) or ()))
    lv = tuple(int(d) for d in (getattr(kv_plan, "layer_v_dims", None) or ()))
    k_arg = lk if lk else kv_plan.k_head_dim
    v_arg = lv if lv else kv_plan.v_head_dim
    spill_bpp = tier.backend.spill_bytes_per_position(
        kv_plan.num_layers, kv_plan.num_kv_heads, k_arg, v_arg,
        **_kept_format(kv_plan)
    )
    host = tier.spill_budget() // spill_bpp
    total = min(int(window), card + host)
    return total, (f"{card} positions on the card ({source}) + {total - card} in host memory (the mid-decode spill on "
                   f"the KV host tier's share of {tier.budget_bytes / 2 ** 20:.0f} MB), the model's window {window}")


def _kept_format(kv_plan) -> dict:
    """`{dtype, kv_quant}` of the plan's cache: the format its positions keep on the card and in host memory."""
    return {"dtype": str(kv_plan.dtype), "kv_quant": str(kv_plan.kv_quant)}


def session_chunk_reserve(kv_plan, itemsize) -> Optional[int]:
    """The bytes the plan reserved for a session chunk's attention over the cache, as the compiled wrapper spends them
    on a spilled chunk (`price.session_chunk_attention_bytes`, the figure Prism priced from the same three fields,
    with the caller's branch's `itemsize`) - ONE mask's worth: such a chunk writes one score matrix at a time and holds
    no mask, however many read patterns the plan priced a plain chunk's masks for;
    None for a plan with no session chunk (a run's one pass): the wrapper keeps its one page of rows."""
    if kv_plan is None or not getattr(kv_plan, "prefill_chunk", None):
        return None
    from neurobrix.core.state.price import session_chunk_attention_bytes
    return session_chunk_attention_bytes(kv_plan.prefill_chunk, kv_plan.max_cache_len, kv_plan.dtype, "compiled",
                                         itemsize, masks=1)


_SPILL_GROUPS: "weakref.WeakKeyDictionary[Any, _SpillGroup]" = weakref.WeakKeyDictionary()


class _SpillGroup:
    """One shared host spill budget across a cache and every decode branch created from it."""

    def __init__(self, base_budget, host_spill_cls):
        self._base_budget = base_budget
        self._cls = host_spill_cls
        self._spills: "weakref.WeakSet[Any]" = weakref.WeakSet()
        self._layer_dims: "weakref.WeakKeyDictionary[Any, tuple]" = weakref.WeakKeyDictionary()

    def track(self, spill, layer_dims=None) -> None:
        self._spills.add(spill)
        _SPILL_GROUPS[spill] = self
        if layer_dims is not None:
            self._layer_dims[spill] = layer_dims

    def layer_dims_of(self, spill):
        return self._layer_dims.get(spill, (None, None))

    def new_spill(self, num_layers: int, kv_heads: int, k_dim: int, v_dim: int, dtype="float32", kv_quant: str = "none",
                  *, layer_k_dims=None, layer_v_dims=None):
        holder: list = []

        def _budget() -> int:
            me = holder[0]() if holder else None
            others = sum(s.nbytes() for s in list(self._spills) if s is not me)
            return max(0, int(self._base_budget()) - others)

        spill = self._cls(num_layers, kv_heads, k_dim, v_dim, _budget, dtype=dtype, kv_quant=kv_quant)
        dims_pair = None
        if layer_k_dims and layer_v_dims:
            lk = tuple(int(d) for d in layer_k_dims)
            lv = tuple(int(d) for d in layer_v_dims)
            for i, (kd, vd) in enumerate(zip(lk, lv)):
                spill.fit(i, kd, vd)
            dims_pair = (lk, lv)
        holder.append(weakref.ref(spill))
        self.track(spill, dims_pair)
        return spill


def spill_binding_key(kv_plan, tier: Optional[KVTier], window: int) -> tuple:
    """Value key identifying a cache'''s host-spill binding (never `id(kv_plan)`, which Python can reuse after a re-plan)."""
    return (
        int(kv_plan.max_cache_len),
        int(getattr(kv_plan, "session_reach", 0) or 0),
        getattr(kv_plan, "max_context", None),
        getattr(kv_plan, "prefill_chunk", None),
        int(kv_plan.num_layers), int(kv_plan.num_kv_heads),
        int(kv_plan.k_head_dim), int(kv_plan.v_head_dim),
        tuple(int(d) for d in (getattr(kv_plan, "layer_k_dims", None) or ())),
        tuple(int(d) for d in (getattr(kv_plan, "layer_v_dims", None) or ())),
        str(getattr(kv_plan, "dtype", "")),
        str(getattr(kv_plan, "kv_quant", "none") or "none"),
        bool(getattr(kv_plan, "served", False)),
        weakref.ref(tier) if tier is not None else None,
        int(window),
    )


def clone_spill_policy(src_cache, dst_cache) -> None:
    """Copy `src_cache`'s card-page bound and attach a sibling HostSpill sharing its single host budget onto
    `dst_cache` so all live decode branches stay inside that one host budget together."""
    dst_cache.card_pages = int(getattr(src_cache, "card_pages", 0) or 0)
    src_spill = getattr(src_cache, "host_spill", None)
    if src_spill is None:
        dst_cache.host_spill = None
        return
    group = _SPILL_GROUPS.get(src_spill)
    if group is None:
        base = int(src_spill.budget_bytes)
        group = _SpillGroup(lambda b=base: b, type(src_spill))
        group.track(src_spill)
    lk, lv = group.layer_dims_of(src_spill)
    dst_cache.host_spill = group.new_spill(
        src_spill.num_layers, src_spill.kv_heads, src_spill.k_dim, src_spill.v_dim,
        src_spill.dtype, src_spill.kv_quant, layer_k_dims=lk, layer_v_dims=lv,
    )


def attach_spill(cache, tier: Optional[KVTier], kv_plan, window: int) -> str:
    """A served session's cache past the plan's: when the model's window exceeds what the plan's cache holds on the
    card (residency first, c957cee3), the cache keeps at most the plan's pages per sequence on the card and spills its
    oldest pages to host memory past them on the tier's share of the one host budget.
    Off (said) without a tier, or when the plan's cache already reaches the window. Returns the sentence that says it."""
    if tier is None or kv_plan is None:
        return "KV mid-decode spill: off (no KV host tier)"
    from neurobrix.serving.session import session_ceiling
    from neurobrix.core.state.price import effective_kv_window
    window = effective_kv_window(window, getattr(kv_plan, "max_context", None))
    card = session_ceiling(kv_plan)[0]                 # the card's figure the served reach adds the host's to
    if not window or window <= card:
        return f"KV mid-decode spill: off (the plan's cache of {card} positions reaches the model's window {window})"
    cache.card_pages = -(-card // cache.page_tokens)
    lk = tuple(int(d) for d in (getattr(kv_plan, "layer_k_dims", None) or ())) or None
    lv = tuple(int(d) for d in (getattr(kv_plan, "layer_v_dims", None) or ())) or None
    cache.host_spill = tier.new_spill(
        kv_plan.num_layers, kv_plan.num_kv_heads, kv_plan.k_head_dim, kv_plan.v_head_dim,
        **_kept_format(kv_plan), layer_k_dims=lk, layer_v_dims=lv,
    )
    on_card = cache.card_pages * cache.page_tokens
    return (f"KV mid-decode spill: on - {on_card} positions on the card, then up to "
            f"{min(cache.host_spill.reach(), window - on_card)} in host memory ({cache.host_spill.position_bytes()} "
            f"bytes each, the tier's share of {tier.budget_bytes / 2 ** 20:.0f} MB), the model's window {window}")


def host_pages_page_locked(profile) -> bool:
    """Whether the tier's host pages are page-locked: only when the profile holds a DISCRETE card, the one memory a
    page-locked buffer speeds the copies to and from. Pageable on unified memory (the host IS the card's memory) and on
    a host with no card at all (`devices: []`): page-locking is the GPU runtime's service, and a CPU-only host has no
    GPU runtime to ask (Windows ARM64, 2026-12-03: the second served request parked the first conversation, asked for
    page-locked memory and answered HTTP 500 "No GPU runtime found")."""
    return any(not getattr(d, "has_unified_memory", False) for d in (getattr(profile, "devices", None) or []))


def _measured_rate(table, engine: str, dtype: Optional[str] = None) -> "tuple[Optional[float], str]":
    """Read a measured rate for `(engine, dtype)` from a hardware profile table.
    Returns `(rate, note)`. For `bfloat16` on cards that only measure `float16`, uses the `float16` rate and names
    the substitution in `note`; never falls back silently to `float32`."""
    if table is None:
        return None, ""
    if isinstance(table, (int, float)):
        return (float(table), "") if table > 0 else (None, "")
    if not isinstance(table, dict):
        return None, ""
    sub = table.get(engine, table)
    if isinstance(sub, (int, float)):
        return (float(sub), "") if sub > 0 else (None, "")
    if not isinstance(sub, dict) or dtype is None:
        return None, ""
    val = sub.get(dtype)
    if isinstance(val, (int, float)) and val > 0:
        return float(val), ""
    if dtype == "bfloat16":
        fp16 = sub.get("float16")
        if isinstance(fp16, (int, float)) and fp16 > 0:
            return float(fp16), " (profile has no measured bf16 rate; using fp16 rate)"
    return None, ""


def host_tier_pays_off(plan, profile, *, pinned: bool, engine: str = "compiled",
                       lm_config: Optional[dict] = None, itemsize=None) -> "tuple[bool, str]":
    """Pure roofline break-even of the host KV tier from profile and plan facts (zero hardcode):
    compare per-position prefill recompute time (2 * active_params / matmul_flops) against measured round-trip host
    transfer time (kv_bytes_per_pos / d2h_bps + kv_bytes_per_pos / h2d_bps, parking D2H plus restoring H2D).
    Element width is read through the branch's `itemsize` table (unknown dtypes fail loudly).
    Returns `(True, reason)` when restoring pays off or when measured facts are absent, and `(False, reason)` when
    recomputing is faster than parking and restoring."""
    kv_plan = getattr(plan, "kv_cache_plan", None)
    kv_bpp = int(getattr(kv_plan, "per_token_bytes", 0) or 0)
    if kv_bpp <= 0:
        return True, ""
    devices = getattr(profile, "devices", None) or []
    measured = next((getattr(d, "measured", None) for d in devices if getattr(d, "measured", None)), None)
    if not isinstance(measured, dict):
        return True, ""
    raw_dtype = getattr(kv_plan, "dtype", None)      # the generating model's: the plan's own name is its widest component's
    if not raw_dtype:
        raise RuntimeError("ZERO FALLBACK: host_tier_pays_off requires kv_cache_plan.dtype; it is not set")
    dtype = str(raw_dtype)
    tflops, rate_note = _measured_rate(measured.get("matmul_tflops"), engine, dtype)
    h2d_key = "h2d_gbps" if pinned else "h2d_pageable_gbps"
    h2d_gbps, _ = _measured_rate(measured.get(h2d_key), engine)
    if not h2d_gbps:
        h2d_gbps, _ = _measured_rate(measured.get("h2d_gbps"), engine)
    d2h_gbps, _ = _measured_rate(measured.get("d2h_gbps"), engine)
    if not d2h_gbps:
        d2h_gbps = h2d_gbps
    if not tflops or not h2d_gbps or not d2h_gbps:
        return True, ""
    comp_mem = getattr(plan, "component_memory", None) or {}
    lm_mems = [m for m in comp_mem.values() if int(getattr(m, "kv_bytes", 0) or 0) > 0]
    lm_mem = max(lm_mems, key=lambda m: int(getattr(m, "weight_bytes", 0) or 0)) if lm_mems else (
        max(comp_mem.values(), key=lambda m: int(getattr(m, "weight_bytes", 0) or 0)) if comp_mem else None
    )
    weight_bytes = int(getattr(lm_mem, "weight_bytes", 0) or 0)
    if weight_bytes <= 0:
        return True, ""
    active_bytes = float(weight_bytes)
    cfg = lm_config if isinstance(lm_config, dict) else {}
    n_exp = int(cfg.get("num_local_experts") or cfg.get("num_experts") or 0)
    top_k = int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or 0)
    if n_exp > 1 and 0 < top_k < n_exp:
        dense = int(getattr(lm_mem, "dense_arena_bytes", 0) or 0)
        if 0 < dense < weight_bytes:
            active_bytes = float(dense) + float(weight_bytes - dense) * (top_k / n_exp)
        else:
            active_bytes = float(weight_bytes) * (top_k / n_exp)
    if not callable(itemsize):
        raise RuntimeError("ZERO FALLBACK: host_tier_pays_off requires a branch itemsize callable")
    width_fn = itemsize
    elem_bytes = int(width_fn(dtype))
    active_flops_per_pos = 2.0 * (active_bytes / elem_bytes)
    recompute_s = active_flops_per_pos / (tflops * 1e12)
    transfer_s = kv_bpp / (d2h_gbps * 1e9) + kv_bpp / (h2d_gbps * 1e9)
    recompute_us, transfer_us = recompute_s * 1e6, transfer_s * 1e6
    if recompute_s <= transfer_s:
        return False, f"recompute {recompute_us:.1f} us/pos{rate_note} <= host round-trip {transfer_us:.1f} us/pos"
    return True, f"recompute {recompute_us:.1f} us/pos{rate_note} > host round-trip {transfer_us:.1f} us/pos"


def host_tier_cap_mb() -> Optional[float]:
    """The user's cap on the KV host tier, `serving.kv_host_tier_mb` in system.yml: None (absent or null) for the
    computed budget, 0 for off, > 0 for an explicit cap that also forces the tier on. Anything else is refused by name.
    Read by the tier (`kv_tier_for`) and by Prism, which reserves the tier's staging buffer on the card unless it is 0."""
    import yaml
    from neurobrix.core.workspace import SYSTEM_YML
    cap = ((yaml.safe_load(SYSTEM_YML.read_text(encoding="utf-8")) or {}).get("serving") or {}).get("kv_host_tier_mb")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float)) or cap < 0):
        raise RuntimeError(f"ZERO FALLBACK: serving.kv_host_tier_mb in {SYSTEM_YML} is {cap!r}: a number of MB >= 0, "
                           f"or null for the computed budget")
    return cap


def _stage_kept(plan) -> str:
    """What an idle tier leaves on the card: the staging buffer Prism reserved for its copies (`KVCachePlan.stage_
    reserve`), which stays reserved when the tier then holds back - said, never hidden."""
    nb = sum((getattr(getattr(plan, "kv_cache_plan", None), "stage_reserve", None) or {}).values())
    return f"; the plan's {nb / 2 ** 20:.0f} MB staging buffer for its copies stays reserved on the card" if nb else ""


def kv_tier_for(plan, profile, *, backend: Any, hicache_l2_mb: Optional[int] = None,
                hicache_l3_dir: Optional[str] = None, engine: str = "compiled",
                lm_config: Optional[dict] = None) -> "tuple[Optional[KVTier], str]":
    """The serving daemon's tier for `plan` on `profile`, and the sentence that says it. The budget is the host law
    Prism plans by: the installed RAM less the system's measured share (PrismSolver._less_the_system_share), less the
    plan's whole host side (its host footprint, which on unified memory holds the device plan too); the user's
    `serving.kv_host_tier_mb` (system.yml) caps it when set (0: off; > 0: explicit cap that also forces the tier on;
    absent or null: the computed budget where `host_tier_pays_off` holds, else off by default). Explicit
    `--hicache-l2-mb > 0`, `serving.kv_host_tier_mb > 0`, or `--hicache-l3-dir` overrides the default break-even gate.
    Page-locked host pages on a discrete card, pageable on unified memory and on a host with no card
    (`host_pages_page_locked`). None (said) for a plan without a KV cache."""
    PrismSolver = _branch_door.names("prism", "solver", "PrismSolver")[0]
    if getattr(plan, "kv_cache_plan", None) is None:
        return None, "KV host tier: none (the plan holds no KV cache)"
    ram = float(getattr(getattr(profile, "cpu", None), "ram_mb", 0) or 0)
    if ram <= 0:
        raise RuntimeError("ZERO FALLBACK: the KV host tier sizes by the profile's installed RAM (cpu.ram_mb); "
                           "this profile states none")
    side = int((getattr(plan, "host_footprint", None) or {}).get("total_bytes", 0)) / 2 ** 20
    budget = max(0.0, PrismSolver._less_the_system_share(profile, ram) - side)
    cap = host_tier_cap_mb()
    source = (f"{ram:.0f} MB installed less the system's share less the plan's host side {side:.0f} MB"
              + (f", capped by serving.kv_host_tier_mb = {cap}" if cap is not None else ""))
    if cap is not None:
        budget = min(budget, float(cap))
    if hicache_l2_mb is not None:
        l2_req = int(hicache_l2_mb)
        if l2_req < 0:
            raise ValueError(f"ZERO FALLBACK: hicache_l2_mb must be >= 0, got {hicache_l2_mb}")
        if l2_req > 0:
            budget = min(budget, float(l2_req))
            source += f", capped by --hicache-l2-mb = {l2_req}"
    pinned = host_pages_page_locked(profile)
    if budget <= 0:
        return None, f"KV host tier: off ({source}){_stage_kept(plan)}"
    explicit = (cap is not None and cap > 0) or (hicache_l2_mb is not None and int(hicache_l2_mb) > 0) or bool(hicache_l3_dir)
    if not explicit:
        pays_off, why = host_tier_pays_off(
            plan, profile, pinned=pinned, engine=engine, lm_config=lm_config,
            itemsize=getattr(backend, "itemsize", None),
        )
        if not pays_off:
            return None, f"KV host tier: off by default ({why}; pass --hicache-l2-mb to force on){_stage_kept(plan)}"
    l3_store = backend.L3PageStore(
        str(hicache_l3_dir), "/".join(_kept_format(plan.kv_cache_plan).values())) if hicache_l3_dir else None
    l3_note = f", L3={hicache_l3_dir}" if l3_store is not None else ""
    tier_kind = "page-locked" if pinned else "pageable"
    return KVTier(budget, pinned, source, plan.kv_cache_plan.max_cache_len, backend=backend, l3_store=l3_store), (
        f"KV host tier: {budget:.0f} MB of {tier_kind} host memory ({source}{l3_note})"
    )


def stateless_text_prefix_allowed(gen_type: Optional[str], batch_size: int) -> bool:
    """Return True only for single-sequence autoregressive text requests (never batch > 1 or VQ image flows)."""
    return gen_type == "autoregressive_text" and int(batch_size) == 1


def is_split_lm_plan(plan, lm_name: Optional[str] = None) -> bool:
    """Return True when the execution plan splits the LM component across multiple devices (`plan.components`)."""
    comps = getattr(plan, "components", None) if plan is not None else None
    if not isinstance(comps, dict) or not comps:
        return False
    targets = [comps[lm_name]] if (lm_name and lm_name in comps) else list(comps.values())
    for alloc in targets:
        devs = getattr(alloc, "devices", None)
        if devs and len(devs) > 1:
            return True
    return False
