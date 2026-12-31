"""The triton engine's expert store: what the engine decides about the library's expert slots.

The slots themselves - the device arena, the side stream, the copies, the pointer tables, the in-place
unified binding - belong to `nbxtensor.memory.ExpertSlotStore` (R2). What lives here is the engine's
own policy over it:

  * the dtype conversion at copy time when a file-held expert is stored in another half than the
    slots' compute dtype (`_held`, `gates_read_in_held_dtype`);
  * the dynamic host RAM pool (`HostRamPool`) between SSD (`FILE`) and VRAM slots (disabled on
    `in_place=True` unified Metal for zero double copy);
  * L+1 / L+2 lookahead prefetch (`prefetch_lookahead`, `on_enqueued`) active by default behind
    the calibrated profitability gate (`LookaheadGate`, no `NBX_EXPERT_PREFETCH` opt-in guard);
  * the recording of the component's routing reuse curve and observed lookahead hit/waste rates
    (`trace`, `core/runtime/routing_reuse.py`).
"""
from __future__ import annotations

import logging

from nbxtensor.memory import ExpertSlotStore

from neurobrix.core.runtime.expert_residency import FILE


class NBXExpertStore(ExpertSlotStore):
    def __init__(self, residency, device_idx: int, like, in_place: bool = False,
                 ram_pool=None, lookahead_record=None):
        self.trace = None     # an ExpertTrace (core/runtime/routing_reuse.py) the store notes each decode call into
        self.hosts = {}       # layer -> host expert reader, registered by its call
        self.host_homes = {}  # {layer: {expert: "pinned" | "file"}}, set by its strategy: plan text and log only
        self.ram_pool = ram_pool
        self.lookahead_record = lookahead_record
        self.lookahead_driven = False
        self.lookahead_index = None  # True when sequence-level L+1/L+2 lookahead drives prefetch after execute_moe_fused
        self._held_dtypes = tuple(t.nbx_dtype for t in like)
        self._file_gates = {}  # {layer: its expert 0's gate as the files store it} (`gates_read_in_held_dtype`)
        super().__init__(residency, device_idx, like, in_place=in_place)

    def gates_read_in_held_dtype(self, layer, gates):
        """`gates`, the first of them of the dtype the slots hold: `fused_moe` reads the dtype it computes in and the
        gate's shape from that one before it asks the store for the routed experts. Expert 0 stored otherwise in the
        files is kept aside for its copy (`_held`), a slot of the same shape and the held dtype standing in the list."""
        if gates[0].nbx_dtype == self._held_dtypes[0]:
            return gates
        self._file_gates[layer] = gates[0]
        return [self.slots[0][0], *gates[1:]]

    def _held(self, layer, host):
        """The host reader `host`, each expert in the slots' dtypes, promoting SSD (`FILE`) reads through `ram_pool`
        on discrete devices (zero double copy on unified memory where `in_place=True`)."""
        from neurobrix.triton.strategies.expert_store import held_host_copy

        def read(e):
            use_pool = (
                not self.in_place
                and self.ram_pool is not None
                and self.ram_pool.capacity > 0
                and self.host_homes.get(layer, {}).get(int(e)) == FILE
            )
            if use_pool:
                cached = self.ram_pool.get(layer, e)
                if cached is not None:
                    return cached
            trip = host(e)
            if e == 0 and layer in self._file_gates:
                trip = (self._file_gates[layer], *trip[1:])
            out = tuple(t if t.nbx_dtype == d else held_host_copy(t, d) for t, d in zip(trip, self._held_dtypes))
            if use_pool:
                self.ram_pool.ssd_reads += 1
                self.ram_pool.put(
                    layer, e, out, prefer_pinned=self.ram_pool.pinned_cap > 0,
                    score_fn=self.residency.utility_score,
                )
            return out
        return read

    def _acquire(self, layer, routed, n_experts: int, host):
        if self.trace is not None:
            self.trace.note(layer, routed)      # the routing reuse curve (core/runtime/routing_reuse.py)
        return super()._acquire(layer, routed, n_experts, self._held(layer, host))

    def decodes_on_card(self, layer) -> bool:
        return self.trace is None and super().decodes_on_card(layer)    # a recorded routing is read on the host

    def on_routed(self, layer, routed, host) -> None:
        self.hosts[layer] = host    # the next layer's prefetch reads it (step 3)

    def _is_ssd_backed(self, layer, experts) -> bool:
        homes = self.host_homes.get(layer) or {}
        for e in experts:
            if homes.get(int(e)) == FILE:
                if self.ram_pool is None or self.ram_pool.tier_of(layer, int(e)) is None:
                    return True
        return False

    def should_lookahead(self, target_layer, protect) -> bool:
        """True when evaluating the lookahead router for `target_layer` can issue a profitable async copy."""
        if self.in_place or target_layer not in self.hosts:
            return False
        if len(protect) >= self.residency.n_slots:
            return False
        gate = self.residency.gate
        if gate is not None:
            homes = self.host_homes.get(target_layer) or {}
            from_ssd = any(h == FILE for h in homes.values()) and (self.ram_pool is None or self.ram_pool.capacity <= 0)
            if not gate.should_prefetch(target_layer, from_ssd=from_ssd):
                self.residency.prefetch_skipped["gate"] = self.residency.prefetch_skipped.get("gate", 0) + 1
                return False
        return True

    def prefetch_lookahead(self, layer, routed, predictions) -> int:
        """Copy ahead on the store's stream the experts predicted by L+1/L+2 lookahead routers.

        Active by default within Prism's budgets (disabled on `in_place=True` unified Metal). Filtered by
        `residency.gate` and never evicting `routed` (`protect`).
        """
        if self.in_place:
            return 0
        protect = {(layer, int(e)) for e in routed}
        total = 0
        gate = self.residency.gate
        for target_layer, predicted in predictions:
            if target_layer not in self.hosts or not predicted:
                continue
            if gate is not None and not gate.should_prefetch(
                target_layer, from_ssd=self._is_ssd_backed(target_layer, predicted)
            ):
                self.residency.prefetch_skipped["gate"] = self.residency.prefetch_skipped.get("gate", 0) + 1
                continue
            experts = self.residency.plan_lookahead(target_layer, predicted, protect)
            if not experts:
                continue
            n = self.prefetch(target_layer, experts, self._held(target_layer, self.hosts[target_layer]), protect)
            total += n
            protect |= {(target_layer, int(e)) for e in experts}
        return total

    # ── step 3: the prefetch of the next layer's predicted experts (mirror of the compiled store's `prefetch_next`) ──
    def on_enqueued(self, layer, routed) -> int:
        """The fused op's call at `layer` has its launches enqueued: copy ahead, on the store's stream, the
        predicted experts for the next layer (active by default when not driven by sequence lookahead; filtered
        by `residency.gate` when calibrated; 0 on `in_place=True` unified memory)."""
        if self.in_place or self.lookahead_driven:
            return 0
        nxt = self.residency.next_layer(layer)
        if nxt is None or nxt not in self.hosts:
            return 0
        protect = {(layer, int(e)) for e in routed}
        gate = self.residency.gate
        pred = self.residency.predicted(nxt)
        if gate is not None and pred and not gate.should_prefetch(nxt, from_ssd=self._is_ssd_backed(nxt, pred)):
            self.residency.prefetch_skipped["gate"] = self.residency.prefetch_skipped.get("gate", 0) + 1
            return 0
        experts = self.residency.plan_prefetch(nxt, protect)
        if not experts:
            return 0
        if gate is not None and pred:
            gate.record_prediction(nxt, pred)
        return self.prefetch(nxt, experts, self._held(nxt, self.hosts[nxt]), protect)

    def release(self) -> None:
        la_stats = self.residency.gate.stats() if self.residency.gate is not None else None
        src_note = f"recorded by the triton expert store's decode ({self.residency.summary()})"
        if self.trace is not None:
            self.trace.write(src_note, lookahead=la_stats) if la_stats is not None else self.trace.write(src_note)
            self.trace = None
        elif la_stats and self.lookahead_record is not None:
            from neurobrix.core.runtime.routing_reuse import record_lookahead
            record_lookahead(self.lookahead_record[0], self.lookahead_record[1], "triton", la_stats, src_note)
        if self.residency.hits or self.residency.misses:
            logging.getLogger(__name__).debug(f"   {self.summary()}")
        if self.ram_pool is not None:
            self.ram_pool.clear()
        self.hosts.clear()
        self._file_gates.clear()
        self.host_homes = {}
        super().release()
