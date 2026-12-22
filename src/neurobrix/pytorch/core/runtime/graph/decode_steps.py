"""The steps a compiled sequence runs one op at a time, and what its sequence graphs read of it (`DecodeSteps`, a base
of `compiled_sequence.CompiledSequence`).

* The dispatch per step shape: every op's (args, kwargs) resolvers for this run. A binding of the shape symbols seen
  again gets resolvers built once for it, its symbols and expressions as constants (`DecodeSteps.dispatch`); the
  closures read the arena's slots straight from its list (`join_list`).
* One op called, its result stored, its dead slots freed (`step_op`, `call_op`, `store_result`): the run loop's own
  steps, which a sequence graph (sequence_graph.SequenceGraph) also runs for its eager ops.
* The sequence graph of a run's phase, a decode step or a prefill run (`sequence_graph_of`), and what it asks of the
  sequence: its ops, the reason a run stays eager, the run's key, the slots a caller is handed, whether an op is
  intercepted, the rest of a run from an op on.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, List, Optional, Tuple

import torch

from neurobrix.pytorch.core.runtime.graph.sequence_graph import DECODE, PREFILL, SequenceGraph

# the run loop's own logger: the NaN guard's lines are read where the run loop says them
_log = logging.getLogger("neurobrix.pytorch.core.runtime.graph.compiled_sequence")

#: what `DecodeSteps.call_op` returns for an op on a dead MoE path: its outputs are None and its dead slots freed
NOP = object()
#: the kinds of a compiled argument's part (`CompiledSequence._arg_part`): a constant, an arena slot, a closure of the
#: arena
CONST, SLOT, FN = object(), object(), object()
#: the step shapes (bindings of the shape symbols) a sequence keeps a resolved dispatch for (`DecodeSteps.dispatch`)
DISPATCH_KEYS_KEPT = 16


def join_list(parts) -> Callable[[Any], List[Any]]:
    """The closure that builds a list of its own at each call from `parts` ((kind, payload) of `_arg_part`): constants
    copied from one template, arena slots read straight from the arena's list, closures called."""
    tmpl = [v if kind is CONST else None for kind, v in parts]
    slots = tuple((i, v) for i, (kind, v) in enumerate(parts) if kind is SLOT)
    fns = tuple((i, v) for i, (kind, v) in enumerate(parts) if kind is FN)
    if not slots and not fns:
        return lambda _arena: tmpl.copy()
    if not fns and len(slots) == len(tmpl):
        order = tuple(s for _, s in slots)
        if len(order) == 1:
            (s0,) = order
            return lambda arena: [arena.memory[s0]]
        if len(order) == 2:
            s0, s1 = order
            return lambda arena: [arena.memory[s0], arena.memory[s1]]
        return lambda arena: [arena.memory[s] for s in order]
    if not fns and len(slots) == 1:
        ((i0, s0),) = slots

        def one_slot(arena):
            out = tmpl.copy()
            out[i0] = arena.memory[s0]
            return out
        return one_slot

    def build(arena):
        out = tmpl.copy()
        if slots:
            mem = arena.memory
            for i, s in slots:
                out[i] = mem[s]
        for i, f in fns:
            out[i] = f(arena)
        return out
    return build


def _nan_guarded(item, args, op, op_idx: int, i: int, n_ops: int, verbose: bool, triggers):
    """Item `i` of a multi-output op's result under the run's NaN guard: its NaN replaced by zero, said when the guard
    is verbose and recorded in `triggers` when it collects them; the item as it came when it holds no NaN."""
    if not torch.isnan(item).any().item():
        return item
    nan_count = torch.isnan(item).sum().item()

    # Check if this op CREATED the NaN
    inputs_had_nan = any(
        isinstance(a, torch.Tensor) and a.is_floating_point() and torch.isnan(a).any().item()
        for a in args
    )
    is_creator = not inputs_had_nan

    # Replace NaN
    item = torch.nan_to_num(item, nan=0.0)

    if verbose:
        marker = "★ CREATOR" if is_creator else "propagator"
        _log.debug(f"[NaN-GUARD TUPLE] Op {op_idx}/{n_ops}: {op.op_type} output[{i}] [{marker}]")
        _log.debug(f"  UID: {op.op_uid}")
        _log.debug(f"  Output[{i}]: shape={list(item.shape)}, dtype={item.dtype}, NaN={nan_count}")
        # Show input info
        for j, a in enumerate(args):
            if isinstance(a, torch.Tensor) and a.is_floating_point():
                _log.debug(f"  Input[{j}]: shape={list(a.shape)}, "
                           f"range=[{a.min().item():.4g}, {a.max().item():.4g}], "
                           f"nan={torch.isnan(a).any().item()}, inf={torch.isinf(a).any().item()}")

    if triggers is not None:
        triggers.append({
            'op_idx': op_idx,
            'op_type': f"{op.op_type}[{i}]",
            'op_uid': op.op_uid,
            'nan_count': nan_count,
            'is_creator': is_creator,
        })
    return item


class DecodeSteps:
    """The op steps and the sequence graphs' view of a compiled sequence (module docstring). Its state lives in the
    sequence's own slots (`_generic_dispatch`, `_dispatch_seen`, `_dispatch_plans`, `_sequence_graph`,
    `_prefill_sequence_graph`, `_weights_placed`), set by `_init_decode_steps`."""

    def _init_decode_steps(self) -> None:
        # The resolved dispatch per step shape (`dispatch`): the compile-time resolvers, the bindings seen once,
        # the resolvers built for a binding seen again
        self._generic_dispatch = None
        self._dispatch_seen = {}
        self._dispatch_plans = {}
        # The device sequence graphs of the decode steps and of the prefill runs (sequence_graph.SequenceGraph), each
        # made at the first run of its phase
        self._sequence_graph = self._prefill_sequence_graph = None
        # The last weight map bound and the (slot, tensor) it placed (`bind_weights`)
        self._weights_placed = None

    # -- the dispatch ------------------------------------------------------------------------------------------------
    def dispatch(self) -> Tuple[Tuple[Callable, Callable], ...]:
        """The (args, kwargs) resolver of every op for this run. The first run of a binding of the shape symbols reads
        the compile-time resolvers (a symbol resolved at each call); a binding seen again gets resolvers built once for
        it, where every symbol and expression it binds is a constant and only the arena's slots are read per call - a
        decode step repeats one binding token after token. A binding that never repeats (each prefill length) pays
        nothing. Same values, same calls: only where they are computed moves."""
        if self._generic_dispatch is None:
            self._generic_dispatch = tuple((op.args_resolver, op.kwargs_resolver) for op in self._ops)
        r = self._shape_resolver
        if r is None:
            return self._generic_dispatch
        key = r.binding_key()
        plan = self._dispatch_plans.get(key)
        if plan is not None:
            return plan
        if key not in self._dispatch_seen:
            if len(self._dispatch_seen) >= DISPATCH_KEYS_KEPT:
                self._dispatch_seen.pop(next(iter(self._dispatch_seen)))
            self._dispatch_seen[key] = None
            return self._generic_dispatch
        plan = tuple(
            (self._make_args_resolver(op.arg_specs, r), self._make_kwargs_resolver(dict(op.kwarg_specs), r))
            if op.arg_specs is not None else (op.args_resolver, op.kwargs_resolver)
            for op in self._ops)
        if len(self._dispatch_plans) >= DISPATCH_KEYS_KEPT:
            self._dispatch_plans.pop(next(iter(self._dispatch_plans)))
        self._dispatch_plans[key] = plan
        return plan

    # -- one op ------------------------------------------------------------------------------------------------------
    def step_op(self, arena, op_idx: int, dispatch) -> None:
        """One op as the run loop runs it outside its per-op diagnostics: resolved by `dispatch`, called, stored, its
        dead slots freed (a sequence graph runs its eager ops through this)."""
        op = self._ops[op_idx]
        args_of, kwargs_of = dispatch[op_idx]
        args = args_of(arena)
        result = self.call_op(arena, op, args, kwargs_of(arena))
        if result is not NOP:
            self.store_result(arena, op, op_idx, result, args)
            self._kill(arena, op.kill_slots, op.op_uid)

    def call_op(self, arena, op, args, kwargs) -> Any:
        """One op's call on its resolved arguments: its result, or `NOP` when a dead MoE path set its outputs to None
        and freed its dead slots (`_recover_op`). A failure is raised with the op's name."""
        try:
            return op.func(*args, **kwargs)
        except Exception as e:
            return self._recover_op(arena, op, args, e)

    def store_result(self, arena, op, op_idx: int, result, args, nan_guard: bool = False,
                     nan_guard_verbose: bool = False, nan_guard_triggers=None, dump_tids: bool = False):
        """An op's result into its output slots (a one-slot op's 1-tuple unwrapped, a multi-output op's missing items
        None), under the run's NaN guard and tid dump when they are on; the result as stored is returned."""
        slots = op.output_slots
        if len(slots) == 1:
            # A multi-output op (split / chunk / unbind) can return a
            # 1-element tuple when a data-dependent split yields a single
            # chunk at the runtime resolution (e.g. HunyuanVAE
            # chunk_nearest_interpolate -> n_chunks == 1 -> torch.chunk
            # returns `(x,)`). The build recorded one output slot, so the
            # tuple must be unwrapped to the tensor - single-tensor ops never
            # return a tuple/list, so this is unambiguous. Reassign `result`
            # so the downstream NaN/range trace sees the real tensor.
            if isinstance(result, (tuple, list)):
                result = result[0] if len(result) >= 1 else None
            arena[slots[0]] = result
            # === TEMP TID DUMP: compare native vs triton per-op output ===
            if dump_tids:
                self._maybe_dump_tid_native(op, slots[0], result)
        elif len(slots) > 1:
            # NaN-GUARD for TUPLE outputs (split, chunk, attention, etc.)
            # Dynamic output: result may have fewer elements than slots
            # (e.g., MoE unbind with variable expert activation counts)
            result_len = len(result) if isinstance(result, (tuple, list)) else 0
            for i, s in enumerate(slots):
                if i >= result_len:
                    arena[s] = None  # Dynamic: fewer outputs than build-time
                    continue
                item = result[i]
                if nan_guard and isinstance(item, torch.Tensor) and item.is_floating_point():
                    item = _nan_guarded(item, args, op, op_idx, i, len(self._ops), nan_guard_verbose,
                                        nan_guard_triggers)
                arena[s] = item
        return result

    # -- the sequence graphs and what they read ----------------------------------------------------------------------
    @property
    def ops(self):
        """The compiled ops, in run order."""
        return self._ops

    def sequence_graph_of(self, decode_step: bool, prefill_step: bool) -> Optional[SequenceGraph]:
        """The sequence graph of this run's phase (sequence_graph.SequenceGraph), made at the phase's first run: the
        decode steps' for a decode step, the prefill runs' for a prefill run, None for a run the flow marks as
        neither."""
        if decode_step:
            if self._sequence_graph is None:
                self._sequence_graph = SequenceGraph(self, DECODE)
            return self._sequence_graph
        if prefill_step:
            if self._prefill_sequence_graph is None:
                self._prefill_sequence_graph = SequenceGraph(self, PREFILL)
            return self._prefill_sequence_graph
        return None

    def replayed(self, arena, decode_step, prefill_step: bool, served: bool, pre_op_callback, census,
                 inv) -> bool:
        """Whether the sequence graph of this run's phase (`sequence_graph_of`) ran it; False: the eager loop runs it.
        `served`: the run is a served request's (`SequenceGraph.step`)."""
        graph = self.sequence_graph_of(bool(decode_step), prefill_step)
        return graph is not None and graph.step(
            arena, pre_op_callback, census, inv,
            rows=int(decode_step) if decode_step else 1, served=served,
        )

    def sequence_graphs(self) -> Tuple[SequenceGraph, ...]:
        """The sequence graphs made so far (`sequence_graph_of`)."""
        return tuple(g for g in (self._sequence_graph, self._prefill_sequence_graph) if g is not None)

    def eager_reason(self, pre_op_callback, census, inv) -> str:
        """Why this run must take the eager path, or '' when its sequence graph may replay it."""
        if self._is_multi_device:
            return "the sequence runs across devices"
        if pre_op_callback is not None:
            return "a per-op callback streams its weights"
        if inv is not None:
            return "it holds an invariant partition"
        if getattr(self._shape_resolver, "waits_for_an_op", False):
            return "one of its lengths is known only when an op of the graph returned"
        if census is not None:
            return "a precision calibration observes every op"
        if getattr(self, "_deferred_at", None):
            return "it binds deferred inputs at their readers"
        switch = self.per_op_diagnostic()
        if switch:
            return f"the per-op diagnostic {switch} is on"
        return ""

    def binding_key(self) -> tuple:
        """The binding of the shape symbols as one key (`SymbolicShapeResolver.binding_key`), () with no resolver."""
        r = self._shape_resolver
        return r.binding_key() if r is not None else ()

    def protected_slots(self) -> frozenset:
        """The slots of the sequence's outputs and persistent tensors: what a caller is handed."""
        return frozenset(s for tid in list(self._output_tensor_ids) + sorted(self._persistent_tensor_ids)
                         for s in (self._tensor_id_to_slot.get(tid),) if s is not None)

    def intercepted(self, op) -> bool:
        """Whether an interceptor (by op uid or by op type) runs `op`."""
        return op.op_uid in self._op_uid_interceptors or op.op_type in self._op_interceptors
