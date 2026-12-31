"""The triton engine's expert store: what the engine decides about the library's expert slots.

The slots themselves - the device arena, the side stream, the copies, the pointer tables, the in-place
unified binding - belong to `nbxtensor.memory.ExpertSlotStore` (R2). What lives here is the engine's
own policy over it:

  * the dtype conversion at copy time when a file-held expert is stored in another half than the
    slots' compute dtype (`_held`, `gates_read_in_held_dtype`);
  * the recycling of the pinned host experts (`HostRamPool`) when the plan leaves others in the files, and
    the proof that a copy reading one is over: copies are numbered in the order of the store's one FIFO
    stream; the compute stream waits for a call's copies before its kernels, so once the host has read the
    next call's routing back (`on_routed`), every copy up to the last awaited one is finished. A copy no
    call has waited for yet keeps its host place; `settle` waits for them all;
  * the way of a predicted expert still in the files (`HostToCardChain`): the pool's reader thread brings it into
    its host place, and the first of `on_routed`, `prefetch_lookahead` and `prefetch_next` to find it there copies
    it to the card;
  * L+1 / L+2 lookahead prefetch (`prefetch_lookahead`, `on_enqueued`) active by default behind
    the calibrated profitability gate (`LookaheadGate`, no `NBX_EXPERT_PREFETCH` opt-in guard);
  * the recording of the component's routing reuse curve and observed lookahead hit/waste rates
    (`trace`).
"""
from __future__ import annotations

import logging

from nbxtensor.memory import ExpertSlotStore

from neurobrix.core.runtime.expert_residency import HostToCardChain, experts_in_files, is_ssd_backed


class NBXExpertStore(HostToCardChain, ExpertSlotStore):
    lookahead_record = None
    lookahead_driven = False
    lookahead_index = None
    _copy_seq = 0       # copies out of recycled host places handed to the library so far
    _awaited_seq = 0    # the last of them the compute stream waits for
    _done_seq = 0       # the last of them the host knows finished

    def __init__(self, residency, device_idx: int, like, in_place: bool = False,
                 ram_pool=None, lookahead_record=None):
        self.trace = None     # an ExpertTrace (core/runtime/routing_reuse.py) the store notes each decode call into
        self.hosts = {}       # layer -> host expert reader, registered by its call
        self.host_homes = {}  # {layer: {expert: "pinned" | "file"}}, set by its strategy: plan text and log only
        self.ram_pool = ram_pool
        self.lookahead_record = lookahead_record
        self.lookahead_driven = False
        self.lookahead_index = None  # True when sequence-level L+1/L+2 lookahead drives prefetch after execute_moe_fused
        self._ahead_seq = {}         # {(layer, expert): the number of its prefetch copy}, until a call waits for it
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

    def _held(self, layer, host, protect=()):
        """The host reader the library's copies call: each expert in the slots' dtypes, from the recycled pinned places
        and the files behind them when the plan mixes the two, else from `host`."""
        if self.recycles_host:
            def recycled(e):
                trip = self.ram_pool.get(layer, e, score_fn=self.residency.utility_score, protect=protect)
                self.ram_pool.check(layer, e, trip)
                self._copy_seq += 1     # the library enqueues this expert's copy next, on its one FIFO stream
                self.ram_pool.guard(layer, e, lambda n=self._copy_seq: self._done_seq >= n)
                return trip
            return recycled
        from neurobrix.triton.strategies.expert_store import held_host_copy

        def read(e):
            trip = host(e)
            if e == 0 and layer in self._file_gates:
                trip = (self._file_gates[layer], *trip[1:])
            return tuple(t if t.nbx_dtype == d else held_host_copy(t, d) for t, d in zip(trip, self._held_dtypes))
        return read

    def _acquire(self, layer, routed, n_experts: int, host):
        if self.trace is not None:
            self.trace.note(layer, routed)      # the routing reuse curve (core/runtime/routing_reuse.py)
        keys = [(layer, int(e)) for e in routed]
        waited = [n for key in keys if (n := self._ahead_seq.pop(key, None)) is not None and key in self._inflight]
        before = self._copy_seq
        out = super()._acquire(layer, routed, n_experts, self._held(layer, host, set(keys)))
        if self._copy_seq > before:
            waited.append(self._copy_seq)
        self._awaited_seq = max([self._awaited_seq, *waited])     # both stay empty when no host place is recycled
        return out

    def _copy_now(self, layer, experts, protect) -> int:
        """`prefetch` of `experts` through `_held`, noting each copy's number until the call that waits for it."""
        host = self._held(layer, self.hosts[layer], protect)
        if not self.recycles_host:
            return self.prefetch(layer, experts, host, protect)

        def noted(e):
            trip = host(e)
            self._ahead_seq[(layer, int(e))] = self._copy_seq
            return trip
        return self.prefetch(layer, experts, noted, protect)

    def settle(self) -> None:
        """Wait on the host for every copy the store's stream holds and every read ahead: no host place is read or
        written any more."""
        if self._stream:
            from nbxtensor.memory import Stream
            Stream(handle=self._stream).synchronize()
        self._done_seq = self._awaited_seq = self._copy_seq
        self.forget_ahead()

    def decodes_on_card(self, layer) -> bool:
        return self.trace is None and super().decodes_on_card(layer)    # a recorded routing is read on the host

    def on_routed(self, layer, routed, host) -> None:
        self.hosts[layer] = host    # the next layer's prefetch reads it (step 3)
        self._done_seq = self._awaited_seq      # the routing came back from behind those copies
        self.drain_ahead({(layer, int(e)) for e in routed}, reached=layer)

    def should_lookahead(self, target_layer, protect) -> bool:
        """True when evaluating the lookahead router for `target_layer` can issue a profitable async copy."""
        if self.in_place or target_layer not in self.hosts:
            return False
        if len(protect) >= self.residency.n_slots:
            return False
        gate = getattr(self.residency, "gate", None)
        if gate is not None:
            if not gate.should_prefetch(target_layer, from_ssd=experts_in_files(self.host_homes)):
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
        total = self.drain_ahead(protect)
        gate = getattr(self.residency, "gate", None)
        for target_layer, predicted in predictions:
            if target_layer not in self.hosts or not predicted:
                continue
            if gate is not None and not gate.should_prefetch(
                target_layer, from_ssd=is_ssd_backed(self.host_homes, self.ram_pool, target_layer, predicted)
            ):
                self.residency.prefetch_skipped["gate"] = self.residency.prefetch_skipped.get("gate", 0) + 1
                continue
            experts = self.residency.plan_lookahead(target_layer, predicted, protect)
            if not experts:
                continue
            n = self.send_ahead(target_layer, experts, protect)
            total += n
            protect |= {(target_layer, int(e)) for e in experts}
        return total

    # ── step 3: the prefetch of the next layer's predicted experts (mirror of the compiled store's `prefetch_next`) ──
    def on_enqueued(self, layer, routed) -> int:
        """The library's call once `layer`'s launches are enqueued: `prefetch_next`, unless the sequence's lookahead
        drives the copies itself."""
        return 0 if self.lookahead_driven else self.prefetch_next(layer, routed)

    def prefetch_next(self, layer, routed) -> int:
        """Copy ahead, on the store's stream, the predicted experts for the next layer (filtered by `residency.gate`
        when calibrated; 0 on `in_place=True` unified memory). Never evicts `routed`."""
        if self.in_place:
            return 0
        protect = {(layer, int(e)) for e in routed}
        drained = self.drain_ahead(protect)
        nxt = self.residency.next_layer(layer)
        if nxt is None or nxt not in self.hosts:
            return drained
        gate = getattr(self.residency, "gate", None)
        pred = self.residency.predicted(nxt)
        if gate is not None and pred and not gate.should_prefetch(nxt, from_ssd=is_ssd_backed(self.host_homes, self.ram_pool, nxt, pred)):
            self.residency.prefetch_skipped["gate"] = self.residency.prefetch_skipped.get("gate", 0) + 1
            return drained
        experts = self.residency.plan_prefetch(nxt, protect)
        if not experts:
            return drained
        if gate is not None and pred:
            gate.record_prediction(nxt, pred)
        return drained + self.send_ahead(nxt, experts, protect)

    def release(self) -> None:
        try:
            self._write_routing()
        finally:                    # a record that cannot be written leaves no recycled weight behind
            self._free()

    def _write_routing(self) -> None:
        la_stats = getattr(self.residency, "gate", None).stats() if getattr(self.residency, "gate", None) is not None else None
        src_note = f"recorded by the triton expert store's decode ({self.residency.summary()})"
        if self.trace is not None:
            self.trace.write(src_note, lookahead=la_stats) if la_stats is not None else self.trace.write(src_note)
            self.trace = None
        elif la_stats and self.lookahead_record is not None:
            from neurobrix.core.runtime.routing_reuse import record_lookahead
            record_lookahead(self.lookahead_record[0], self.lookahead_record[1], "triton", la_stats, src_note)

    def _free(self) -> None:
        if self.residency.hits or self.residency.misses:
            logging.getLogger(__name__).debug(f"   {self.summary()}")
        if self.recycles_host:
            self.settle()
            self.ram_pool.restore()     # the executor's weights name their own experts again
        self.hosts.clear()
        self._file_gates.clear()
        self.host_homes = {}
        super().release()
