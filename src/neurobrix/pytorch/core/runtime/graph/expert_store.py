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

import os
from typing import Optional, Callable, Dict, List, Tuple

import torch

from neurobrix.core.runtime.expert_residency import ExpertResidency
import logging

Triple = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class TorchExpertStore:
    def __init__(self, residency: ExpertResidency, device: torch.device, like: Triple, release=None, *,
                 host_compute_max_tokens: int):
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
        # A dispatch of at most this many tokens (decode) computes its experts NOT in a slot on the host, from their
        # pinned host weights; a larger one uploads them (compiled_sequence.moe_fused_dispatch). The strategy hands the
        # policy value (`experts.host_compute_max_tokens`, config/system.yml; 0 = never: required, never defaulted).
        # The counts: `residency` hits and misses are the experts served from the card's slots (a miss = an upload);
        # a host-computed expert takes no slot and is counted in `cpu_experts` alone, so at decode the slots keep what
        # the last call above the threshold loaded. Prism prices every miss of the routing record as an upload (the
        # dearer of the two paths), and the record notes every routed expert (`note_routing`), wherever it computes.
        self.host_compute_max_tokens = int(host_compute_max_tokens)
        self.cpu_experts = 0
        self._inflight: Dict[Tuple, torch.cuda.Event] = {}   # (layer, expert) -> its prefetch copy's event
        self.hosts: Dict = {}                                 # layer -> host expert reader, registered by its call
        self.host_homes: Dict = {}    # {layer: {expert: "pinned" | "file"}}, set by its strategy: plan text and log only

    def release_views(self, triple: Triple) -> None:
        """Give mapped host pages of `triple` back when this store tracks file-held views."""
        if self._release is not None:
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
        if missed and self._stream is None:
            for e in missed:
                self._copy(layer, e, self.slots[slots[e]], host(e))
        elif missed:
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._stream):
                for e in missed:
                    self._copy(layer, e, self.slots[slots[e]], host(e))
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                    events[e] = ev
        return {e: self.slots[s] for e, s in slots.items()}, events

    # ── step 3: the prefetch of the next layer's predicted experts ─────────────────────────────────
    def prefetch_next(self, layer, routed) -> int:
        """Copy ahead, on the side stream, the experts the previous token routed to at the layer that
        follows `layer` - into slots the call at `layer` (`routed`) does not hold. Called once the
        call's compute is enqueued, so the copies run beside it. Returns how many were issued;
        0 unless NBX_EXPERT_PREFETCH=1 asks for it - OPT-IN since 2026-10-19: at token-by-token decode the
        prediction (the last routing seen at the layer) was right 21 % of the time on Ming and the copies it wasted
        cost 23 % on the Triton engine (78 GB moved for 48) - or when the order or the prediction is unknown, the
        slots too few, the next layer's host experts unregistered."""
        if os.environ.get("NBX_EXPERT_PREFETCH") != "1" or self._stream is None:
            return 0
        nxt = self.residency.next_layer(layer)
        if nxt is None or nxt not in self.hosts:
            return 0
        protect = {(layer, int(e)) for e in routed}
        experts = self.residency.plan_prefetch(nxt, protect)
        if not experts:
            return 0
        return self.prefetch(nxt, experts, self.hosts[nxt], protect)

    def prefetch(self, layer, experts, host: Callable[[int], Triple], protect) -> int:
        slots = self.residency.reserve(layer, experts, protect)
        if not slots:
            return 0
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._stream):
            for e, s in slots.items():
                self._copy(layer, e, self.slots[s], host(e))
                ev = torch.cuda.Event()
                ev.record(self._stream)
                self._inflight[(layer, e)] = ev
        return len(slots)

    def summary(self) -> str:
        return f"[expert store] {self.residency.summary()} bytes_in={self.bytes_in / 1e9:.2f} GB host_computed={self.cpu_experts}"

    def _copy(self, layer, e: int, dst: Triple, src: Triple) -> None:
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
        if self.trace is not None:
            self.trace.write(f"recorded by the compiled expert store's decode ({self.residency.summary()})")
            self.trace = None
        if self._stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
        if self.residency.hits or self.residency.misses:
            logging.getLogger(__name__).debug(f"   {self.summary()}")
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
