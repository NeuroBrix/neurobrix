"""The compiled engine's expert store: device slots for routed experts, filled on a side stream.

Mode 1 (torch). The triton engine has its own (`triton/expert_store.py`, NBXTensor); the two share
the residency POLICY (`core/runtime/expert_residency.py`, no tensor library) and no compute code.

The component's expert weights stay on pinned host memory; the store preallocates `n_slots`
(gate, up, down) device triples at the experts' own shape and dtype. A fused MoE call names the
experts its tokens route to (`acquire`); every miss is copied into its slot on a side stream, one
event per expert, after that stream has waited for the compute stream - a slot is rewritten only
once the work reading its former expert has run. The dispatch then waits for each expert's event
just before computing that expert, so the copy of expert e+1 overlaps the matmuls of expert e.

Byte identity: a slot is a byte copy of the host weight at the same shape and contiguous layout as
the `.to(device)` the dispatch performs without a store, and the experts are computed in the same
ascending order - the output is the zero3 output. An expert read from the container's files in bf16 under an fp16
plan is copied as stored and converted in its slot, in place (the two are the same size): the slot then holds what
the loader's own conversion gives the host.

On a device without CUDA streams (MPS: the unified expert store, whose host experts are views of the
container's files, `core/runtime/expert_files.py`) the copies are queued on the device's one queue,
in order behind the work that read the slot's former expert, and no event is returned: the compiled
closure waits only on the events it is given.
"""
from __future__ import annotations

from typing import Optional, Callable, Dict, List, Tuple

import torch

from neurobrix.core.runtime.expert_residency import (
    ExpertResidency, HostRamPool, HostToCardChain, experts_in_files, is_ssd_backed)
import logging

Triple = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class TorchExpertStore(HostToCardChain):
    lookahead_record = None
    lookahead_index = None
    decode_on_host = False
    host_compute_max_tokens = 0
    def __init__(self, residency: ExpertResidency, device: torch.device, like: Triple, release=None, *,
                 host_compute_max_tokens: int, decode_on_host: bool = False,
                 ram_pool: Optional[HostRamPool] = None,
                 lookahead_record: Optional[Tuple[str, str]] = None):
        self.residency = residency
        self.trace = None     # an ExpertTrace (core/runtime/routing_reuse.py) the store notes each decode call into
        # A unified device (no CUDA streams): a missed expert is copied through ONE host staging
        # buffer per projection, allocated once, never through a device buffer over the file's own
        # pages, and `release(view)` gives the kernel back the expert's pages after each copy
        # (`GraphExecutor._release_expert_pages`). Apple silicon, 2026-10-14, Qwen3-30B-A3B-Thinking native:
        # the process's footprint flat, free memory gone and swap +7 GB during the first forward's
        # misses over 55 GB of mapped experts - memory outside the process, held by the copies.
        self._release = release
        self._staging: Optional[Triple] = None
        self.device = torch.device(device)
        self._shape = tuple((tuple(t.shape), t.dtype) for t in like)
        self.slots: List[Triple] = [
            tuple(torch.empty(s, dtype=d, device=self.device) for s, d in self._shape)
            for _ in range(residency.n_slots)]
        # CUDA: a side stream and one event per copied expert. Elsewhere (MPS) the one device queue
        # orders a slot's copy after the work that read its former expert (module docstring).
        self._stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.bytes_in = 0
        self.ram_pool: Optional[HostRamPool] = ram_pool
        self.lookahead_index = None
        self.lookahead_record: Optional[Tuple[str, str]] = lookahead_record
        # A dispatch of at most this many tokens (decode) computes its experts NOT in a slot on the host, from their
        # pinned host weights; a larger one uploads them (compiled_sequence.moe_fused_dispatch). The strategy hands the
        # policy value (`experts.host_compute_max_tokens`, config/system.yml; 0 = never: required, never defaulted).
        # The counts: `residency` hits and misses are the experts served from the card's slots (a miss = an upload);
        # a host-computed expert takes no slot and is counted in `cpu_experts` alone, so at decode the slots keep what
        # the last call above the threshold loaded. Prism prices every miss of the routing record as an upload (the
        # dearer of the two paths), and the record notes every routed expert (`note_routing`), wherever it computes.
        self.host_compute_max_tokens = int(host_compute_max_tokens)
        self.decode_on_host = bool(decode_on_host)
        self.cpu_experts = 0
        self._inflight: Dict[Tuple, torch.cuda.Event] = {}   # (layer, expert) -> its prefetch copy's event
        self.hosts: Dict = {}                                 # layer -> host expert reader, registered by its call
        self.host_homes: Dict = {}    # {layer: {expert: "pinned" | "file"}}, set by its strategy: plan text and log only

    def release_views(self, triple: Triple) -> None:
        """Give mapped host pages of `triple` back when this store tracks file-held views (`HostRamPool` returns its
        own once the copy reading them is over)."""
        if self._release is not None and not self.recycles_host:
            for t in triple:
                self._release(t)

    def run_host_expert(self, weights: Triple, hs_host, token_ids, scores_slice,
                        w_dtype, compute_dev, output, to_card, activation: str) -> None:
        """Compute one off-card expert on the host from its mapped/pinned triple and release file views."""
        xi = hs_host[token_ids.to("cpu")]
        gate, up, down = (t.to(w_dtype) for t in weights)
        eo = (apply_moe_activation(xi @ gate.t(), activation) * (xi @ up.t())) @ down.t()
        self.release_views(weights)
        if not self.cpu_experts:
            logging.getLogger(__name__).debug(
                f"[ExpertStore] decode: experts outside the slots compute on the host "
                f"(at most {self.host_compute_max_tokens} tokens a call)")
        self.cpu_experts += 1
        output.index_add_(0, token_ids, to_card(eo, compute_dev) * scores_slice.to(w_dtype))

    def note_routing(self, layer, routed) -> None:
        """The call's FULL routed set into the routing reuse curve (core/runtime/routing_reuse.py), once per call and
        before the card/host split: the one writer of that record, which is kept for good once written."""
        if self.trace is not None:
            self.trace.note(layer, routed)

    @property
    def weight_dtype(self) -> torch.dtype:
        """The dtype the experts compute in: the slots', whatever a host view is stored in."""
        return self._shape[0][1]

    @property
    def slot_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.slots[0]) if self.slots else 0

    def acquire(self, layer, routed, host: Callable[[int], Triple]
                ) -> Tuple[Dict[int, Triple], Dict[int, "torch.cuda.Event"]]:
        """({expert: device triple}, {expert: its copy's event}) for the experts `routed` names - an
        event for every miss copied now and for every hit a prefetch is still copying."""
        slots, missed = self.residency.assign(layer, routed)
        events: Dict[int, torch.cuda.Event] = {}
        for e in slots:
            ev = self._inflight.pop((layer, e), None)
            if ev is not None and e not in missed:
                events[e] = ev
        protect_now = {(layer, int(e)) for e in slots}
        if missed and self._stream is None:
            for e in missed:
                self._copy(layer, e, self.slots[slots[e]], self.host_expert(layer, e, host, protect_now))
                self.host_read(layer, e, lambda: True)
        elif missed:
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._stream):
                for e in missed:
                    self._copy(layer, e, self.slots[slots[e]], self.host_expert(layer, e, host, protect_now))
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                    self.host_read(layer, e, ev.query)
                    events[e] = ev
        return {e: self.slots[s] for e, s in slots.items()}, events

    def host_expert(self, layer, e: int, host: Callable[[int], Triple], protect=()) -> Triple:
        """The host weights of expert `e` of `layer`: from the recycled pinned places and the files behind them when
        the plan mixes the two, else `host(e)`. The reader calls `host_read` once its read is under way."""
        if not self.recycles_host:
            return host(e)
        return self.ram_pool.get(layer, e, score_fn=self.residency.utility_score, protect=protect)

    def host_read(self, layer, e: int, done: Callable[[], bool]) -> None:
        """The read of `(layer, e)`'s host weights is over once `done()`: until then its place is not reused."""
        if self.recycles_host:
            self.ram_pool.guard(layer, e, done)

    def run_off_card(self, layer, e: int, host: Callable[[int], Triple], *args) -> None:
        """Compute expert `e` of `layer` on the host (`run_host_expert`) from its host weights (`host_expert`)."""
        self.run_host_expert(self.host_expert(layer, e, host), *args)
        self.host_read(layer, e, lambda: True)

    def release_host(self, layer, e: int, host: Callable[[int], Triple]) -> None:
        """Give the file pages of a copied expert back; recycled places return their own (`HostRamPool.reap`)."""
        if not self.recycles_host:
            self.release_views(host(e))

    def checked(self, layer, e: int, triple: Triple) -> Triple:
        """`triple`, read by weight name; refused by name when its place now holds another expert."""
        if self.recycles_host:
            self.ram_pool.check(layer, e, triple)
        return triple

    # ── step 3: L+1 / L+2 lookahead prefetch behind the calibrated profitability gate ──────────────
    def should_lookahead(self, target_layer, protect) -> bool:
        """True when evaluating the lookahead router for `target_layer` can issue a profitable async copy."""
        if self._stream is None or target_layer not in self.hosts:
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
        """Copy ahead on the side stream the experts predicted by L+1/L+2 lookahead routers.

        Active by default within Prism's budgets; filtered by `residency.gate` (calibrated on hardware bandwidths).
        Never issued ahead of a synchronous demand read for `layer` and never evicting `routed` (`protect`).
        """
        if self._stream is None:
            return 0
        protect = {(layer, int(e)) for e in routed}
        total = self.drain_ahead(protect, reached=layer)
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

    def _copy_now(self, layer, experts, protect) -> int:
        return self.prefetch(layer, experts, self.hosts[layer], protect)

    def run_sequence_lookahead(self, dag, tid_to_slot, arena, layer, routed, output) -> int:
        """Evaluate L+1/L+2 routers (indexed once via NeuroTax `weight_residency_tier`) and issue gated prefetch."""
        if self._stream is None:
            return 0
        if self.decode_on_host and self.host_compute_max_tokens and output.shape[0] <= self.host_compute_max_tokens:
            return 0
        if self.lookahead_index is None:
            from neurobrix.core.runtime.expert_residency import index_lookahead_routers
            from neurobrix.pytorch.neurotax import weight_residency_tier
            self.lookahead_index = index_lookahead_routers(
                dag, weight_residency_tier, skips=self.residency.prefetch_skipped,
            )
        targets = self.lookahead_index.get(layer) or ()
        if not targets:
            return self.prefetch_next(layer, routed)
        protect = {(layer, int(e)) for e in routed}
        preds = []
        for tgt in targets:
            if not self.should_lookahead(tgt.target_layer, protect):
                continue
            pred_ids = _predict_torch_lookahead(
                tid_to_slot, arena, tgt, output, on_skip=self.residency.note_lookahead_skip,
            )
            if pred_ids:
                preds.append((tgt.target_layer, pred_ids))
        return self.prefetch_lookahead(layer, routed, preds)

    def prefetch_next(self, layer, routed) -> int:
        """Copy ahead, on the side stream, the predicted experts for the next layer (active by default;
        filtered by `residency.gate` when calibrated). Never evicts `routed`."""
        if self._stream is None:
            return 0
        protect = {(layer, int(e)) for e in routed}
        drained = self.drain_ahead(protect, reached=layer)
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
        if gate is not None:
            gate.record_prediction(nxt, experts)
        return drained + self.send_ahead(nxt, experts, protect)

    def prefetch(self, layer, experts, host: Callable[[int], Triple], protect) -> int:
        slots = self.residency.reserve(layer, experts, protect)
        if not slots:
            return 0
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._stream):
            for e, s in slots.items():
                self._copy(layer, e, self.slots[s], self.host_expert(layer, e, host, protect))
                ev = torch.cuda.Event()
                ev.record(self._stream)
                self.host_read(layer, e, ev.query)
                self._inflight[(layer, e)] = ev
        return len(slots)

    def summary(self) -> str:
        return f"[expert store] {self.residency.summary()} bytes_in={self.bytes_in / 1e9:.2f} GB host_computed={self.cpu_experts}"

    def _copy(self, layer, e: int, dst: Triple, src: Triple) -> None:
        self.checked(layer, e, src)
        for i, (d, s) in enumerate(zip(dst, src)):
            as_stored = s.dtype == torch.bfloat16 and self._shape[i][1] == torch.float16
            held = torch.float16 if as_stored else s.dtype
            if (tuple(s.shape), held) != self._shape[i] or not s.is_contiguous():
                raise RuntimeError(
                    f"ZERO FALLBACK: expert {e} of {layer!r} projection {i} is "
                    f"{tuple(s.shape)} {s.dtype} contiguous={s.is_contiguous()}; the store's "
                    f"slots are {self._shape[i]} contiguous - one geometry per component")
            if self._stream is None:
                if self._staging is None:
                    self._staging = tuple(torch.empty(sh, dtype=dt) for sh, dt in self._shape)
                st = self._staging[i]
                st.copy_(s)
                d.copy_(st)
                if self._release is not None:
                    self._release(s)
            else:
                (d.view(s.dtype) if as_stored else d).copy_(s, non_blocking=True)
                if as_stored:
                    d.copy_(d.view(s.dtype))
            self.bytes_in += s.numel() * s.element_size()

    def release(self) -> None:
        try:
            self._write_routing()
        finally:                    # a record that cannot be written leaves no recycled weight behind
            self._free()

    def _write_routing(self) -> None:
        la_stats = getattr(self.residency, "gate", None).stats() if getattr(self.residency, "gate", None) is not None else None
        src_note = f"recorded by the compiled expert store's decode ({self.residency.summary()})"
        if self.trace is not None:
            self.trace.write(src_note, lookahead=la_stats) if la_stats is not None else self.trace.write(src_note)
            self.trace = None
        elif la_stats and self.lookahead_record is not None:
            from neurobrix.core.runtime.routing_reuse import record_lookahead
            record_lookahead(self.lookahead_record[0], self.lookahead_record[1], "pytorch", la_stats, src_note)

    def _free(self) -> None:
        if self._stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
        if self.residency.hits or self.residency.misses:
            logging.getLogger(__name__).debug(f"   {self.summary()}")
        if self.recycles_host:
            if self._stream is not None:
                self._stream.synchronize()
            self.forget_ahead()
            self.ram_pool.restore()     # the executor's weights name their own experts again
        self.slots = []
        self._inflight.clear()
        self.residency.clear()


class TorchHeldExperts:
    """The routed experts of whole blocks held on ANOTHER card (S3, Prism's `ComponentAllocation.expert_cards`), the
    compiled engine's twin of the Triton engine's held experts: every expert of each held layer copied once into
    one buffer on that card, each projection a view of it, so the layer's fused op runs there against resident weights
    (its hidden state crosses to the card and back). `layers` maps a layer key to its host expert triples, `held` the
    dtype of a host view to the one its weight is held in."""

    def __init__(self, device: "torch.device", layers, held: Callable[[torch.dtype], torch.dtype]):
        self.device = torch.device(device)
        align = 256
        total = 0
        for key, triples in layers.items():
            for trip in triples:
                for t in trip:
                    if not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_contiguous():
                        raise RuntimeError(
                            f"ZERO FALLBACK: an expert of {key!r} held on {self.device} is {type(t).__name__} on "
                            f"{getattr(t, 'device', '?')}; the card is filled from contiguous host experts")
                    total += -(-t.numel() * t.element_size() // align) * align
        self._buf = torch.empty(total, dtype=torch.uint8, device=self.device)
        self.layers = {}
        off = 0
        for key, triples in layers.items():
            g, u, d = [], [], []
            for trip in triples:
                views = []
                for t in trip:
                    n = t.numel() * t.element_size()
                    v = self._buf[off:off + n].view(held(t.dtype)).view(t.shape)
                    v.copy_(t)
                    views.append(v)
                    off += -(-n // align) * align
                g.append(views[0]); u.append(views[1]); d.append(views[2])
            self.layers[key] = (g, u, d)
        from neurobrix.core.device_utils import device_sync
        device_sync(str(self.device))
        self.bytes = total

    def release(self) -> None:
        self.layers = {}
        self._buf = None


def apply_moe_activation(x, activation: str):
    """Apply the graph-declared MoE gate activation (`silu`, `gelu`, `gelu_tanh`), refusing unknown values."""
    if activation == "silu":
        return torch.nn.functional.silu(x)
    if activation == "gelu":
        return torch.nn.functional.gelu(x, approximate="none")
    if activation == "gelu_tanh":
        return torch.nn.functional.gelu(x, approximate="tanh")
    raise ValueError(f"ZERO FALLBACK: unsupported MoE activation {activation!r}")


_TORCH_LOOKAHEAD_DTYPES = {
    "float32": torch.float32, "fp32": torch.float32, "torch.float32": torch.float32,
    "float16": torch.float16, "fp16": torch.float16, "torch.float16": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "torch.bfloat16": torch.bfloat16,
    "float64": torch.float64, "fp64": torch.float64, "torch.float64": torch.float64,
}
_TORCH_HALF_DTYPES = (torch.float16, torch.bfloat16)


def _resolve_torch_step_dtype(
    name: Optional[str], held_half: Optional[torch.dtype], default: torch.dtype, on_skip,
) -> Optional[torch.dtype]:
    """Map a graph dtype name onto the card's held dtype (keeping fp32/fp64 upcasts, remapping half to `held_half`)."""
    if name is None:
        return default
    if isinstance(name, torch.dtype):
        dt = name
    else:
        dt = _TORCH_LOOKAHEAD_DTYPES.get(str(name).lower())
        if dt is None:
            if on_skip is not None:
                on_skip(f"step_dtype_unknown:{name}")
            return None
    return held_half if (dt in _TORCH_HALF_DTYPES and held_half is not None) else dt


def _torch_match(t: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if t.device != device:
        t = t.to(device=device)
    return t.to(dtype=dtype) if t.dtype != dtype else t


def _torch_rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    compute_dtype: Optional[str],
    out_dtype: Optional[str],
    held_half: Optional[torch.dtype],
    on_skip,
) -> Optional[torch.Tensor]:
    c_dt = _resolve_torch_step_dtype(compute_dtype, held_half, torch.float32, on_skip)
    if c_dt is None:
        return None
    o_dt = _resolve_torch_step_dtype(out_dtype, held_half, weight.dtype if weight is not None else x.dtype, on_skip)
    if o_dt is None:
        return None
    xc = x.to(dtype=c_dt) if x.dtype != c_dt else x
    y = xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * _torch_match(weight, y.device, c_dt)
    return y.to(dtype=o_dt) if y.dtype != o_dt else y


def _fetch_torch_card_tensor(tid_to_slot, arena, tid: Optional[str], missing_key: str, cpu_key: str, on_skip):
    slot = tid_to_slot.get(tid) if tid is not None else None
    t = arena[slot] if slot is not None else None
    if not isinstance(t, torch.Tensor):
        if on_skip is not None:
            on_skip(missing_key)
        return None
    if t.device.type == "cpu":
        if on_skip is not None:
            on_skip(cpu_key)
        return None
    return t


def _apply_torch_one_step(tid_to_slot, arena, step, x: torch.Tensor, held_half: Optional[torch.dtype], on_skip) -> Optional[torch.Tensor]:
    kind = step.kind
    if kind == "cast":
        o_dt = _resolve_torch_step_dtype(step.out_dtype, held_half, x.dtype, on_skip)
        return None if o_dt is None else (x.to(dtype=o_dt) if x.dtype != o_dt else x)
    if kind == "scale_scalar":
        o_dt = _resolve_torch_step_dtype(step.out_dtype, held_half, x.dtype, on_skip)
        if o_dt is None:
            return None
        y = x * float(step.scalar)
        return y.to(dtype=o_dt) if y.dtype != o_dt else y
    if kind == "scale_param":
        p_t = _fetch_torch_card_tensor(tid_to_slot, arena, step.tensor_tid, "step_tensor_missing", "step_tensor_not_on_card", on_skip)
        if p_t is None:
            return None
        tgt_dt = _resolve_torch_step_dtype(step.out_dtype, held_half or (p_t.dtype if p_t.dtype in _TORCH_HALF_DTYPES else None), p_t.dtype, on_skip)
        if tgt_dt is None:
            return None
        xc = x.to(dtype=tgt_dt) if x.dtype != tgt_dt else x
        return xc * _torch_match(p_t, xc.device, tgt_dt)
    if kind == "rms_norm":
        w_t = None
        if step.tensor_tid is not None:
            w_t = _fetch_torch_card_tensor(tid_to_slot, arena, step.tensor_tid, "step_tensor_missing", "step_tensor_not_on_card", on_skip)
            if w_t is None:
                return None
            if tuple(w_t.shape) != (x.shape[-1],):
                if on_skip is not None:
                    on_skip("step_tensor_shape")
                return None
        return _torch_rms_norm(x, w_t, float(step.scalar), step.compute_dtype, step.out_dtype, held_half, on_skip)
    if kind == "add_ready":
        other_t = _fetch_torch_card_tensor(tid_to_slot, arena, step.tensor_tid, "step_tensor_missing", "step_tensor_not_on_card", on_skip)
        if other_t is None:
            return None
        if other_t.numel() != x.numel() or other_t.shape[-1] != x.shape[-1]:
            if on_skip is not None:
                on_skip("step_tensor_shape")
            return None
        tgt_dt = _resolve_torch_step_dtype(step.out_dtype, held_half or (other_t.dtype if other_t.dtype in _TORCH_HALF_DTYPES else None), other_t.dtype, on_skip)
        if tgt_dt is None:
            return None
        xc = x.to(dtype=tgt_dt) if x.dtype != tgt_dt else x
        return _torch_match(other_t, xc.device, tgt_dt).reshape(xc.shape) + xc
    if on_skip is not None:
        on_skip(f"step_unknown:{kind}")
    return None


def _apply_torch_post_steps(tid_to_slot, arena, post_steps, output: torch.Tensor, on_skip=None) -> Optional[torch.Tensor]:
    """Execute graph-typed `post_steps` from `custom::moe_fused`'s output to block output `x_out`."""
    held_half = output.dtype if output.dtype in _TORCH_HALF_DTYPES else None
    x: Optional[torch.Tensor] = output
    for step in post_steps:
        x = _apply_torch_one_step(tid_to_slot, arena, step, x, held_half, on_skip)
        if x is None:
            return None
    return x


def _torch_prepare_router_input(tid_to_slot, arena, target, x: torch.Tensor, router_w: torch.Tensor, on_skip) -> Optional[torch.Tensor]:
    held_half = x.dtype if x.dtype in _TORCH_HALF_DTYPES else (router_w.dtype if router_w.dtype in _TORCH_HALF_DTYPES else None)
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.device != router_w.device:
        x = x.to(device=router_w.device)
    norm_tid, norm_eps = getattr(target, "norm_tid", None), getattr(target, "norm_eps", None)
    if norm_tid is not None or norm_eps is not None:
        norm_w = None
        if norm_tid is not None:
            norm_w = _fetch_torch_card_tensor(tid_to_slot, arena, norm_tid, "norm_missing", "norm_not_on_card", on_skip)
            if norm_w is None:
                return None
            if tuple(norm_w.shape) != (x.shape[-1],):
                if on_skip is not None:
                    on_skip("norm_shape")
                return None
        x = _torch_rms_norm(x, norm_w, float(norm_eps), getattr(target, "norm_compute_dtype", None),
                            getattr(target, "norm_out_dtype", None), held_half, on_skip)
        if x is None:
            return None
    scale_tid = getattr(target, "router_scale_tid", None)
    if scale_tid is not None:
        scale_w = _fetch_torch_card_tensor(tid_to_slot, arena, scale_tid, "scale_missing", "scale_not_on_card", on_skip)
        if scale_w is None:
            return None
        if tuple(scale_w.shape) not in ((), (1,), (x.shape[-1],)):
            if on_skip is not None:
                on_skip("scale_shape")
            return None
        x = x * _torch_match(scale_w, x.device, x.dtype)
    in_scalar = float(getattr(target, "router_input_scalar", 1.0))
    if in_scalar != 1.0:
        x = x * in_scalar
    return x.to(dtype=router_w.dtype) if x.dtype != router_w.dtype else x


def _predict_torch_lookahead(tid_to_slot, arena, target, output, on_skip=None) -> List[int]:
    """Evaluate resident L+1/L+2 router (post_steps + upstream norm/scale/projection) on GPU."""
    from neurobrix.core.runtime.expert_residency import PostStep

    def _abort(reason: str) -> List[int]:
        if on_skip is not None:
            on_skip(reason)
        return []

    router_w = _fetch_torch_card_tensor(tid_to_slot, arena, target.router_tid, "router_missing", "router_not_on_card", on_skip)
    if router_w is None:
        return []
    if not isinstance(output, torch.Tensor) or output.device.type == "cpu":
        return _abort("output_not_on_card")
    post_steps = getattr(target, "post_steps", ()) or ()
    if not post_steps and getattr(target, "residual_tid", None):
        scale = float(getattr(target, "residual_scale", 1.0))
        post_steps = ((PostStep("scale_scalar", scalar=scale),) if scale != 1.0 else ()) + (PostStep("add_ready", tensor_tid=target.residual_tid),)
    if not post_steps:
        return _abort("step_tensor_missing")
    x = _apply_torch_post_steps(tid_to_slot, arena, post_steps, output, on_skip=on_skip)
    if x is None:
        return []
    x = _torch_prepare_router_input(tid_to_slot, arena, target, x, router_w, on_skip)
    if x is None:
        return []
    transposed = bool(getattr(target, "router_transposed", False))
    if router_w.ndim != 2 or (router_w.shape[0] if transposed else router_w.shape[1]) != x.shape[-1]:
        return _abort("router_shape")
    logits = torch.matmul(x, router_w) if transposed else torch.nn.functional.linear(x, router_w)
    bias_w = None
    if target.bias_tid:
        bias_w = _fetch_torch_card_tensor(tid_to_slot, arena, target.bias_tid, "bias_missing", "bias_not_on_card", on_skip)
        if bias_w is None:
            return []
        if tuple(bias_w.shape) != (logits.shape[-1],):
            return _abort("bias_shape")
    k = min(int(target.top_k), int(logits.shape[-1]))
    if target.choice_routing:
        from neurobrix.pytorch.core.runtime.graph.moe_choice_routing import choice_route_torch
        _, chosen = choice_route_torch(logits, k, False, target.choice_routing, bias_w)
    else:
        if bias_w is not None:
            logits = logits + _torch_match(bias_w, logits.device, logits.dtype)
        chosen = torch.topk(logits, k, dim=-1).indices
    return sorted({int(e) for e in chosen.reshape(-1).tolist()})
