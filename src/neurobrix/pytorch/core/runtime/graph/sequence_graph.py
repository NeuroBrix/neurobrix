"""A compiled sequence's decode steps and prefill runs as device sequence graphs (`SequenceGraph`).

An autoregressive decode step runs the same ops on the same shapes token after token (the batch, one new token, the
shape symbols bound alike); only values move - the token, its position, the cache the attention reads. A prefill run
of one bucket does the same from request to request and from chunk to chunk: a prefill in chunks runs each full chunk
at the plan's chunk rows, its tail padded to whole cache pages, so the chunks of one size share their shapes.
Dispatched one Python call at a time, a run costs far more on a card than its kernels. The sequence graph records a
run's kernels once and replays them for every run of the same key after. One graph serves each phase of the sequence
(`DECODE`, `PREFILL`, said by the flow around the run), each with its own keys:

* The run is cut into SEGMENTS of capturable ops between EAGER ops: an intercepted op (the KV cache's attention and
  position ops keep Python state and read a cache that grows every run), the fused MoE (it routes on the host), a
  random op, a host read, an op writing in place into memory the run does not own, and any op a capture refused. What
  grows runs eagerly between replays, so no cache-length class is kept: one graph serves every length.
* A segment's inputs from outside it are copied into static buffers before its replay (a graph input, an eager op's
  output); the weights it reads are checked where they are (storage and offset in it, shape, strides, dtype - a moved
  weight drops the captured run and the next one captures again); its outputs read past it are the graph's own
  tensors, published into the arena after each replay.
* The key is the rows the step brings (for decode: one token, or a speculative verify step of n rows,
  `kept_step_rows`), the binding of the shape symbols and the shapes of the sequence's inputs. The first run of a
  key runs eagerly (the warm-up); the second is captured - each segment runs once more on a side stream, checked op
  by op, then is recorded and replayed; every later run of the key replays. For decode, one captured step is kept
  per row count sharing ONE memory pool (`SequenceGraph._pool`); for prefill, `PREFILL_KEYS_KEPT` keys are kept
  (least recent released first, except a shorter prefill runs eagerly while a larger captured prefill is kept). The run's steady step median reads the decode steps past this rule's warm-up and
  capture (core/runtime/run_timings.STEADY_FROM_STEP): a change here is a change there.
* A run's outputs that live in graph memory are cloned before they leave the sequence: the next replay never
  overwrites what a caller holds.

The replay launches the kernels the eager path launched, on the same shapes and in the same order, so its outputs are
the eager path's bytes. Every refusal is said once, by name, and the run keeps the eager path: a device whose torch
exposes no sequence-graph backend (the host, Apple silicon), the diagnostic switch NBX_DISABLE_SEQUENCE_GRAPH=1, a
sequence across cards, a per-op callback, an invariant partition, deferred inputs, a calibration, a per-op diagnostic
switch, run shapes that never repeat, a decode step of more rows than a verify step brings (`MAX_STEP_ROWS`).
A prefill is captured only in a served request (its executor held warm between requests, where a prompt length
comes back): a one-shot run, in one pass or in chunks, keeps the eager path for its prefill (`ONE_SHOT`) and Prism
prices no prefill key for it; a served key replays from its third run on.

The backend calls (`DeviceGraphBackend`) are torch's: `CUDAGraph`, `graph_pool_handle` and streams of the device's own
torch module, present where torch drives the device with sequence graphs (its CUDA and ROCm builds). Tests hand the
graph a backend of their own.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from neurobrix.pytorch.core.dtype.weight_quant import QuantizedWeight   # a bound quantized weight is a weight

from neurobrix.pytorch.core.runtime.graph.attention_mask import hold_fixed_content

_log = logging.getLogger(__name__)

#: the diagnostic switch that keeps every decode step and prefill run on the eager path
DISABLE_SWITCH = "NBX_DISABLE_SEQUENCE_GRAPH"
#: the rows a decode step brings at most: one token, or a speculative verify step of one token and the tokens drafted
#: (the n-gram flow drafts up to MAX_STEP_ROWS - 1, pytorch/core/flow/autoregressive.MAX_DRAFT)
MAX_STEP_ROWS = 5
#: the phases a sequence graph serves (`SequenceGraph`): one token's decode step, a prefill run (one pass or a chunk)
DECODE, PREFILL = "decode", "prefill"
#: decode-set multiplier Prism applies to `decode_reserve` (`pytorch/prism/sequence_graph_reserve.captured_reserve`):
#: `_capture` keeps one decode step per row count (`kept_step_rows`) in the sequence's one shared decode `_pool`,
#: releasing only the prior kept step of the same row count on re-capture
STEPS_KEPT = 1
#: captured prefill keys kept per sequence: the one Prism prices (`sequence_graph_reserve.prefill_reserve`, the planned
#: request's prompt rows); a prefill of another key (another length) releases it before its own pool is made
PREFILL_KEYS_KEPT = 1
#: why a prefill outside a served request is never captured: a one-shot run's prefill keys do not come back across
#: requests, and Prism prices no prefill key for it (`sequence_graph_reserve.captured_reserve`)
ONE_SHOT = "a one-shot run prefills each key once"
#: per phase: the keys kept, and what one run of it is called where a refusal or a capture is said
KEPT = {DECODE: STEPS_KEPT, PREFILL: PREFILL_KEYS_KEPT}
RUN_NAME = {DECODE: "decode step", PREFILL: "prefill run"}
#: distinct keys seen once before the graph decides the runs never repeat
KEYS_SEEN_MAX = 32
#: capture attempts per sequence before it stays eager
CAPTURE_ATTEMPTS = 24

#: ops whose result is drawn from a generator: a replay would not advance it as the eager path does
RANDOM_OPS = frozenset({
    "aten::rand", "aten::rand_like", "aten::randn", "aten::randn_like", "aten::randint", "aten::randint_like",
    "aten::randperm", "aten::normal", "aten::normal_", "aten::uniform", "aten::uniform_", "aten::bernoulli",
    "aten::bernoulli_", "aten::multinomial", "aten::dropout", "aten::native_dropout", "aten::exponential_",
    "aten::poisson", "aten::geometric_", "aten::cauchy_", "aten::log_normal_",
})
#: ops that read device values on the host (a recorded graph cannot)
HOST_READ_OPS = frozenset({
    "aten::item", "aten::_local_scalar_dense", "aten::nonzero", "aten::masked_select", "aten::unique",
    "aten::_unique", "aten::_unique2", "aten::unique_consecutive", "aten::unique_dim", "aten::equal",
    "aten::is_nonzero", "aten::allclose", "aten::tolist",
})


def kept_step_rows(speculative: Optional[str]) -> Tuple[int, ...]:
    """The row counts of the step keys a sequence keeps, one captured step each, for a request of the speculative mode
    `speculative` (`--speculative`): one token's step alone, or with a verify step of every row count the n-gram flow
    may bring (its token and 1 .. MAX_STEP_ROWS - 1 drafted). The engine keeps this set (`SequenceGraph`, its decode phase) and
    Prism prices it (pytorch/prism/sequence_graph_reserve.decode_reserve); the mode is read as the option's validator
    reads it (`core.state.price.validate_speculative_option`), a mode with no set refused by name."""
    from neurobrix.core.state.price import validate_speculative_option
    mode = validate_speculative_option(speculative)
    if mode == "none":
        return (1,)
    if mode == "ngram":
        return tuple(range(1, MAX_STEP_ROWS + 1))
    raise RuntimeError(f"ZERO FALLBACK: no captured decode step set for --speculative {mode!r} (none or ngram)")


def writes_in_place(op_type: str) -> bool:
    """Whether an op of `op_type` writes into its first argument (`aten::index_put_`, `aten::__iand__`)."""
    name = op_type.rpartition("::")[2]
    if name.startswith("__") and name.endswith("__"):
        return name.startswith("__i")
    return name.endswith("_")


def _dense(t: torch.Tensor) -> bool:
    """`t` covers its memory once, without gaps or overlaps (a static buffer of its strides can hold a copy of it)."""
    if t.is_contiguous():
        return True
    expected = 1
    for stride, size in sorted((st, sz) for st, sz in zip(t.stride(), t.shape) if sz != 1):
        if stride != expected:
            return False
        expected *= size
    return True


def _storage(t: torch.Tensor) -> int:
    return t.untyped_storage().data_ptr()


def _placement(t) -> tuple:
    """Where a recorded kernel reads `t`: its storage, its element offset in it, its shape, strides and dtype. Two
    tensors of one placement have one address: the storage's plus the offset times the dtype's size. A bound quantized
    weight (pytorch/core/dtype/weight_quant.QuantizedWeight) is read where its packed data and its scales are, by the
    kernel it is bound to."""
    if isinstance(t, QuantizedWeight):
        return ("quantized", t.mode, t.kernel, t.pretransposed, t.group_size, _placement(t.data), _placement(t.scale))
    return _storage(t), t.storage_offset(), t.shape, t.stride(), t.dtype


def _read_tensors(t) -> tuple:
    """The tensors a kernel reads through the value of a slot: a bound quantized weight's packed data and scales."""
    return (t.data, t.scale) if isinstance(t, QuantizedWeight) else (t,)


def _slots_of(spec, out: List[int]) -> None:
    """The arena slots a compiled argument reads (`compiled_sequence.TensorSlot`, in lists too)."""
    slot = getattr(spec, "slot", None)
    if isinstance(slot, int):
        out.append(slot)
        return
    for item in getattr(spec, "items", None) or ():
        _slots_of(item, out)


class DeviceGraphBackend:
    """The sequence-graph calls of a torch device module that exposes them: a graph per segment, one memory pool the
    captured steps of a sequence share, one side stream for the warm-up and the capture, the replay on the current
    stream."""

    def __init__(self, module, device: torch.device):
        self._m = module
        self.device = device
        self._side = module.Stream(device=device)

    def new_pool(self):
        return self._m.graph_pool_handle()

    def run_on_side_stream(self, fn: Callable[[], None]) -> None:
        current = self._m.current_stream(self.device)
        self._side.wait_stream(current)
        try:
            with self._m.stream(self._side):
                fn()
        finally:
            current.wait_stream(self._side)

    def capture(self, pool, fn: Callable[[], None]):
        """`fn`'s kernels recorded into a new graph that allocates from `pool`; a failure inside ends the capture and
        is raised."""
        graph = self._m.CUDAGraph()
        current = self._m.current_stream(self.device)
        self._side.wait_stream(current)
        try:
            with self._m.stream(self._side):
                graph.capture_begin(pool=pool)
                try:
                    fn()
                except BaseException:
                    try:
                        graph.capture_end()
                    except Exception:
                        pass            # the capture was invalidated by the failure raised below
                    raise
                graph.capture_end()
        finally:
            current.wait_stream(self._side)
        return graph

    @staticmethod
    def replay(graph) -> None:
        graph.replay()


def _graph_module(device_type: str):
    """torch's module for `device_type` when it exposes the sequence-graph calls, else None - read from what torch
    exposes for the type, never from a device or vendor name."""
    module = getattr(torch, device_type, None)
    if module is None or not all(hasattr(module, n) for n in ("CUDAGraph", "graph_pool_handle", "Stream")):
        return None
    return module


def _switched_off() -> str:
    """The diagnostic switch's refusal when it is on, else ''."""
    return f"{DISABLE_SWITCH}=1" if os.environ.get(DISABLE_SWITCH) == "1" else ""


def sequence_graph_refusal(device_type: str) -> str:
    """Why no run on a device of `device_type` is ever captured ('' when one may be): the diagnostic switch, or a
    torch with no sequence-graph backend for the type. The engine's gate (`SequenceGraph`) and the planner's
    price of the captured steps (pytorch/prism/sequence_graph_reserve.py) read this one answer; whether a device of the
    type is present is the engine's question alone (`device_graph_backend`)."""
    off = _switched_off()
    if off:
        return off
    if _graph_module(device_type) is None:
        return f"this torch has no sequence-graph backend for {device_type} devices"
    return ""


def device_graph_backend(device) -> Tuple[Optional[DeviceGraphBackend], str]:
    """The sequence-graph backend of `device`, or None and why not (`_graph_module`)."""
    device = torch.device(device)
    module = _graph_module(device.type)
    if module is None:
        return None, f"this torch has no sequence-graph backend for {device.type} devices"
    if not module.is_available():
        return None, f"no {device.type} device is available"
    if device.index is None:
        device = torch.device(device.type, module.current_device())
    return DeviceGraphBackend(module, device), ""


class _Refused(Exception):
    """An op of a segment that cannot be captured, found while the segment warms up."""

    def __init__(self, op_idx: int, why: str):
        super().__init__(why)
        self.op_idx = op_idx
        self.why = why


class _Segment:
    """A run of capturable ops [start, end) and what crosses its edges."""
    __slots__ = ("start", "end", "inputs", "exports", "ext_kills", "kills", "reads", "consts", "first_reader")

    def __init__(self, start, end, inputs, exports, ext_kills, kills, reads, consts, first_reader):
        self.start, self.end = start, end
        self.inputs = inputs            # slots read and not produced here, in first-read order
        self.exports = exports          # slots produced here and read past the segment (or a sequence output)
        self.ext_kills = ext_kills      # slots not produced here whose last reader is here: freed after the segment
        self.kills = kills              # per op: the slots produced here it frees
        self.reads = reads              # per op: the slots it reads
        self.consts = consts            # slots produced here from no input at all (a pure function of the step key)
        self.first_reader = first_reader  # input slot -> the first op of the segment reading it


class _Captured:
    """A captured segment: its graph, the static buffers its inputs are copied into, the weights it read where they
    were, the exports of earlier segments it reads, and its own exports."""
    __slots__ = ("seg", "graph", "copies", "weights", "owned", "exports")

    def __init__(self, seg, graph, copies, weights, owned, exports):
        self.seg, self.graph, self.copies, self.weights, self.owned, self.exports = (
            seg, graph, copies, weights, owned, exports)


class _Step:
    """A captured step: its rows, eager op indices and captured segments in op order, the pool its graphs record into
    (the sequence's one pool), the storages a caller must never be handed."""
    __slots__ = ("rows", "items", "pool", "storages")

    def __init__(self, rows, pool):
        self.rows = rows
        self.items: List[Any] = []
        self.pool = pool
        self.storages: set = set()


class _Partition:
    __slots__ = ("key", "items", "outputs", "n_eager")

    def __init__(self, key, items, outputs, n_eager):
        self.key, self.items, self.outputs, self.n_eager = key, items, outputs, n_eager


class SequenceGraph:
    """The sequence graph of one phase (`DECODE`, `PREFILL`) of a compiled sequence (module docstring). `step` runs a
    run of the phase and returns True, or returns False when the run must take the eager path (the refusal said
    once)."""

    def __init__(self, seq, phase: str, backend_of: Callable = device_graph_backend):
        self._seq = seq
        self._phase, self._kept, self._run_name = phase, KEPT[phase], RUN_NAME[phase]
        kept = getattr(seq, "captured_phases", None)       # what the plan priced and keeps; None: it states nothing
        self._backend, self._off = None, _switched_off() or (
            "" if kept is None or phase in kept else "the plan holds the model whole on its card without this capture")
        if not self._off:
            self._backend, self._off = backend_of(seq.device)
        self._said: set = set()
        self._learnt_eager: set = set()      # op indices a capture refused
        self._part: Optional[_Partition] = None
        self._part_key = None                # the partition the captured steps were recorded under
        self._seen: Dict[tuple, None] = {}
        self._steps: Dict[tuple, _Step] = {}
        self._pool = None                    # the one memory pool the kept steps record into (module docstring)
        self._attempts = 0
        self._capturing = -1
        self.captures = 0
        self.replays = 0

    # -- the run ---------------------------------------------------------------------------------------------------
    def step(self, arena, pre_op_callback=None, census=None, inv=None, rows: int = 1, served: bool = False) -> bool:
        """`rows`: the new positions a decode step brings (1, or n for a verify step); `served`: the run is a served
        request's (a prefill run outside one keeps the eager path, `ONE_SHOT`)."""
        one_shot = ONE_SHOT if self._phase == PREFILL and not served else ""
        why = self._off or one_shot or self._seq.eager_reason(pre_op_callback, census, inv)
        if why:
            self._say(f"{self._name()}: {self._run_name}s run eagerly - {why}")
            return False
        if self._phase == DECODE and not 1 <= rows <= MAX_STEP_ROWS:
            self._say(f"{self._name()}: a decode step of {rows} rows runs eagerly - no step of more than "
                      f"{MAX_STEP_ROWS} rows is kept or priced")
            return False
        part = self._partition()
        key = self._key(arena, rows)
        captured = self._steps.get(key)
        if captured is not None:
            self._replay(arena, key, captured)
            return True
        step_rows = self._prefill_length(arena, rows) if self._phase == PREFILL else rows
        if self._phase == PREFILL:
            kept_max = max((s.rows for s in self._steps.values()), default=0)
            if kept_max > step_rows:
                self._say(f"{self._name()}: a shorter prefill ({step_rows} rows) runs eagerly while a larger one ({kept_max} rows) is kept")
                return False
        if key not in self._seen:
            if len(self._seen) >= KEYS_SEEN_MAX:
                if not self._steps and not self.captures:
                    self._off = f"{KEYS_SEEN_MAX} {self._run_name}s of {KEYS_SEEN_MAX} different shapes, none repeated"
                    self._say(f"{self._name()}: {self._run_name}s run eagerly - {self._off}")
                    return False
                self._seen.pop(next(iter(self._seen)))
            self._seen[key] = None
            return False                # the warm-up: this step runs eagerly
        self._capture(arena, key, step_rows, part)
        return True

    def release(self) -> None:
        """Drop every captured step (its graphs, pool and buffers); what was learnt about the ops stays."""
        self._steps.clear()
        self._seen.clear()
        self._pool = None

    def _drop(self, key: tuple) -> None:
        """Drop the captured step of `key`; the pool goes with the last one."""
        self._steps.pop(key, None)
        if not self._steps:
            self._pool = None

    def interceptors_changed(self) -> None:
        """The sequence's intercepted ops may have changed: the partition is read again at the next step."""
        self._part = None

    # -- decisions -------------------------------------------------------------------------------------------------
    def _say(self, msg: str) -> None:
        if msg not in self._said:
            self._said.add(msg)
            _log.info(f"[{self._phase.capitalize()}SequenceGraph] {msg}")

    def _name(self) -> str:
        return str(self._seq.dag.get("component_name") or "sequence")

    def _prefill_length(self, arena, fallback: int) -> int:
        lo = arena.num_weights
        if arena.num_inputs > 0:
            first = arena.memory[lo]
            if isinstance(first, torch.Tensor) and first.ndim >= 2:
                return int(first.shape[1])
        return int(fallback)

    def _key(self, arena, rows: int) -> tuple:
        lo = arena.num_weights
        inputs = tuple((t.shape, t.dtype, t.stride()) if isinstance(t, torch.Tensor) else None
                       for t in arena.memory[lo:lo + arena.num_inputs])
        return (self._seq.binding_key(), inputs, rows)

    def _statically_eager(self, idx: int, op) -> bool:
        return (idx in self._learnt_eager or op.arg_specs is None or self._seq.intercepted(op)
                or op.op_type in RANDOM_OPS or op.op_type in HOST_READ_OPS)

    def _partition(self) -> _Partition:
        """The step's ops as eager op indices and segments, read again when the eager set or the protected outputs
        change (a changed partition drops the captured steps)."""
        ops = self._seq.ops
        outputs = self._seq.protected_slots()
        base_eager = frozenset(i for i, op in enumerate(ops) if self._statically_eager(i, op))
        key = (base_eager, outputs)
        if self._part is not None and self._part.key == key:
            return self._part
        if self._part_key is not None and self._part_key != key:
            self.release()
        self._part_key = key
        reads = []
        for op in ops:
            r: List[int] = []
            for spec in op.arg_specs or ():
                _slots_of(spec, r)
            for _, spec in op.kwarg_specs or ():
                _slots_of(spec, r)
            reads.append(r if op.arg_specs is not None else list(op.all_input_slots))
        last_reader: Dict[int, int] = {}
        for i, r in enumerate(reads):
            for s in r:
                last_reader[s] = i
        items: List[Any] = []
        n_eager = 0
        i = 0
        while i < len(ops):
            if i in base_eager:
                items.append(i)
                n_eager += 1
                i += 1
                continue
            start, produced, in_place_eager = i, set(), None
            while i < len(ops) and i not in base_eager:
                op = ops[i]
                target = reads[i][0] if reads[i] else None
                if writes_in_place(op.op_type) and target is not None and target not in produced:
                    in_place_eager = i          # it writes into a tensor this segment does not produce
                    break
                produced.update(op.output_slots)
                i += 1
            if i > start:
                items.append(self._segment(start, i, reads, last_reader, outputs))
            if in_place_eager is not None:
                items.append(in_place_eager)
                n_eager += 1
                i += 1
        self._part = _Partition(key, items, outputs, n_eager)
        return self._part

    def _segment(self, start: int, end: int, reads, last_reader, outputs) -> _Segment:
        ops = self._seq.ops
        produced: set = set()
        consts: set = set()
        inputs: List[int] = []
        first_reader: Dict[int, int] = {}
        for i in range(start, end):
            for s in reads[i]:
                if s not in produced and s not in first_reader:
                    first_reader[s] = i
                    inputs.append(s)
            if all(s in consts for s in reads[i]):
                consts.update(ops[i].output_slots)
            produced.update(ops[i].output_slots)
        exports = tuple(s for s in sorted(produced) if s in outputs or last_reader.get(s, -1) >= end)
        ext_kills = tuple(s for i in range(start, end) for s in ops[i].kill_slots if s not in produced)
        kills = tuple(tuple(s for s in ops[i].kill_slots if s in produced) for i in range(start, end))
        return _Segment(start, end, tuple(inputs), exports, ext_kills, kills,
                        tuple(tuple(reads[i]) for i in range(start, end)), frozenset(consts), first_reader)

    # -- capture ---------------------------------------------------------------------------------------------------
    def _capture(self, arena, key: tuple, rows: int, part: _Partition) -> None:
        seq = self._seq
        dispatch = seq.dispatch()
        if self._phase == DECODE:
            for kept in [k for k, s in self._steps.items() if s.rows == rows]:
                self._drop(kept)                            # one step per row count kept at once: the set the plan priced
            if self._pool is None:
                self._pool = self._backend.new_pool()
            step = _Step(rows, self._pool)
        else:
            while len(self._steps) >= self._kept:           # never more kept at once than the plan priced, least recent first
                self._drop(next(iter(self._steps)))
            step = _Step(rows, self._backend.new_pool())
        owned: Dict[int, torch.Tensor] = {}
        replayed = 0
        for item in part.items:
            if type(item) is int:
                seq.step_op(arena, item, dispatch)
                step.items.append(item)
                continue
            rec, why, bad = self._capture_segment(arena, item, step, dispatch, owned)
            if rec is None:
                self._attempts += 1
                culprit = seq.ops[bad] if bad is not None else None
                if culprit is not None:
                    self._learnt_eager.add(bad)
                    self._part = None
                    self._say(f"{self._name()}: {culprit.op_uid} ({culprit.op_type}) runs eagerly - {why}")
                else:
                    self._say(f"{self._name()}: a {self._run_name} was not captured - {why}")
                if self._attempts >= CAPTURE_ATTEMPTS:
                    self._off = f"{self._attempts} captures were refused"
                    self._say(f"{self._name()}: {self._run_name}s run eagerly - {self._off}")
                seq.run_from(arena, item.end)
                return
            step.items.append(rec)
            replayed += item.end - item.start
        self._steps[key] = step
        self._seen.pop(key, None)
        self.captures += 1
        self._finish(arena, step, part)
        segments = sum(1 for it in step.items if type(it) is not int)
        self._say(f"{self._name()}: {self._run_name} captured as a sequence graph - {segments} segments replay "
                  f"{replayed} of {len(seq.ops)} ops, {part.n_eager} run eagerly between them")

    def _capture_segment(self, arena, seg: _Segment, step: _Step, dispatch, owned):
        """The segment warmed up, captured and replayed: (its record, "", None); or (None, why, the op to run eagerly
        from now on or None) after the segment ran eagerly in its place."""
        mem = arena.memory
        nw = arena.num_weights
        copies, weights, reads_owned = [], [], []
        for s in seg.inputs:
            t = mem[s]
            if not isinstance(t, torch.Tensor) and not (s < nw and isinstance(t, QuantizedWeight)):
                self._run_eagerly(arena, seg, dispatch)
                return None, f"it reads {type(t).__name__} where a tensor was expected", seg.first_reader[s]
            if s in owned:
                reads_owned.append((s, t))
            elif s < nw:
                weights.append([s, t, _placement(t)])
            elif not _dense(t):
                self._run_eagerly(arena, seg, dispatch)
                return None, "it reads a tensor with overlapping or gapped memory", seg.first_reader[s]
            else:
                buf = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)
                buf.copy_(t)
                mem[s] = buf
                copies.append((s, buf))
        outside = {_storage(x) for s in seg.inputs for x in _read_tensors(mem[s])}
        try:
            self._backend.run_on_side_stream(lambda: self._run_segment(arena, seg, dispatch, outside))
        except _Refused as r:
            self._run_eagerly(arena, seg, dispatch)
            return None, r.why, r.op_idx
        try:
            graph = self._backend.capture(step.pool, lambda: self._run_segment(arena, seg, dispatch, None))
        except Exception as e:
            bad = self._capturing if seg.start <= self._capturing < seg.end else None
            self._run_eagerly(arena, seg, dispatch)
            first = str(e).strip().splitlines()[0] if str(e).strip() else ""
            return None, f"its capture failed ({type(e).__name__}: {first})", bad
        exports = tuple((s, mem[s]) for s in seg.exports)
        self._backend.replay(graph)
        for s in seg.ext_kills:
            mem[s] = None
        for s, t in exports:
            owned[s] = t
            if isinstance(t, torch.Tensor):
                step.storages.add(_storage(t))
                if s in seg.consts:
                    hold_fixed_content(t)       # replayed from the step key alone: one proof of it stands
        for _, buf in copies:
            step.storages.add(_storage(buf))
        return _Captured(seg, graph, tuple(copies), weights, tuple(reads_owned), exports), "", None

    def _run_segment(self, arena, seg: _Segment, dispatch, outside) -> None:
        """The segment's ops as the eager path runs them, freeing only the slots the segment produces (its inputs stay
        for a second pass). `outside`: the storages of its inputs - the warm-up checks each op against them; None
        (the capture) checks nothing."""
        seq = self._seq
        ops = seq.ops
        mem = arena.memory
        for n, i in enumerate(range(seg.start, seg.end)):
            op = ops[i]
            args_of, kwargs_of = dispatch[i]
            args = args_of(arena)
            kwargs = kwargs_of(arena)
            if outside is not None:
                self._check_before(i, op, seg, n, args, mem, outside)
            self._capturing = i
            result = seq.call_op(arena, op, args, kwargs)
            result = seq.store_result(arena, op, i, result, args)
            if outside is not None:
                self._check_after(i, result, seg, n)
            for s in seg.kills[n]:
                mem[s] = None
            # the op's result is dropped with its slots: an output no op reads is freed here, before the next op
            # allocates, as the price replays it (pytorch/prism/sequence_graph_reserve.step_events)
            result = args = kwargs = None
        self._capturing = -1

    def _check_before(self, i, op, seg, n, args, mem, outside) -> None:
        if args and (args[0] is None or any(isinstance(a, (list, tuple)) and any(x is None for x in a)
                                            for a in args)):
            raise _Refused(i, "it reads None (a dead path of a routed layer)")
        device = self._backend.device
        for s in seg.reads[n]:
            t = mem[s]
            if isinstance(t, torch.Tensor) and t.device != device and s not in seg.consts:
                raise _Refused(i, f"it reads a tensor on {t.device}")
        if writes_in_place(op.op_type) and args and isinstance(args[0], torch.Tensor) \
                and _storage(args[0]) in outside:
            raise _Refused(i, "it writes in place into memory the step does not own")

    def _check_after(self, i, result, seg, n) -> None:
        device = self._backend.device
        items = result if isinstance(result, (tuple, list)) else (result,)
        for t in items:
            if not isinstance(t, torch.Tensor):
                raise _Refused(i, f"it returns {type(t).__name__}")
            if t.device != device and not all(s in seg.consts for s in seg.reads[n]):
                raise _Refused(i, f"it returns a tensor on {t.device} from the step's values")

    def _run_eagerly(self, arena, seg: _Segment, dispatch) -> None:
        seq = self._seq
        for i in range(seg.start, seg.end):
            seq.step_op(arena, i, dispatch)

    # -- replay ----------------------------------------------------------------------------------------------------
    def _replay(self, arena, key: tuple, step: _Step) -> None:
        seq = self._seq
        mem = arena.memory
        dispatch = seq.dispatch()
        for item in step.items:
            if type(item) is int:
                seq.step_op(arena, item, dispatch)
                continue
            why = self._feed(mem, item)
            if why:
                self._drop(key)
                self._say(f"{self._name()}: a captured {self._run_name} was dropped - {why}")
                seq.run_from(arena, item.seg.start)
                return
            item.graph.replay()
            for s, t in item.exports:
                mem[s] = t
            for s in item.seg.ext_kills:
                mem[s] = None
        self._steps.pop(key, None)
        self._steps[key] = step
        self.replays += 1
        self._finish(arena, step, self._part)

    def _feed(self, mem, rec: _Captured) -> str:
        """The segment's inputs into its static buffers and its weights checked where it read them; a reason when the
        recorded graph no longer matches them."""
        for s, buf in rec.copies:
            t = mem[s]
            if t is buf:
                continue
            if not isinstance(t, torch.Tensor) or t.shape != buf.shape or t.dtype != buf.dtype \
                    or t.device != buf.device:
                return f"input slot {s} changed shape or type"
            buf.copy_(t)
        for w in rec.weights:
            t = mem[w[0]]
            if t is w[1]:
                continue
            if not isinstance(t, (torch.Tensor, QuantizedWeight)) or _placement(t) != w[2]:
                return f"weight slot {w[0]} moved or changed"
            w[1] = t
        for s, t in rec.owned:
            if mem[s] is not t:
                return f"slot {s} no longer holds the graph's tensor"
        return ""

    def _finish(self, arena, step: _Step, part: Optional[_Partition]) -> None:
        """A sequence output that lives in graph memory leaves as a copy of its own."""
        mem = arena.memory
        for s in (part.outputs if part is not None else ()):
            t = mem[s]
            if isinstance(t, torch.Tensor) and _storage(t) in step.storages:
                mem[s] = t.clone()
