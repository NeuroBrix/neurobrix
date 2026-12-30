"""A streamed piece run in slices of a token axis - the runtime of `Partition.chunks`.

Prism plans a stretch of a streamed component in slices of a token axis when its activations alone
are over the rung (`LayerPartitioner._chunk_regions`, triton/prism/chunked_region.py). The stretch is
one piece of the plan; this object stands where that piece's executor stood in
`LayerStreamingStrategy`, with the same surface (`_dag`, `protect_tensor_id`, `load_weights`, `run`,
`tensors_of_last_run`, `unload_weights`, `register_triton_interceptors`), so the strategy's loop
runs it as any other piece.

Inside, the stretch runs in PASSES (`plan_region`): each pass is an ordinary executor over the ops
it needs, run once per slice of the axis. A pass's inputs that carry the axis are sliced
(`take_slice`); the outputs that carry it are assembled whole (`put_slice`); a contraction over the
axis is summed over the slices and fed whole to the later passes. The weights are loaded ONCE per
run, on the piece's own executor, and every pass borrows them (`GraphExecutor._borrow`).

The Triton branch's twin of `pytorch/strategies/chunked_piece.py`, Torch-free (RED_LINES.md lines 16-19): the
slicing is the library's (`nbxtensor.tuning.axis_slices`) on the Tensor the Triton engine hands out, the Prism
it asks is `neurobrix.triton.prism`. A contraction's partials are summed
in the dtype the pass executor's DtypeEngine names (`accumulation_dtype`) and stored once in the
dtype the op's own output was given. None of these launches an autotuned kernel: the stitch holds
no key of the census (tests/unit/prism/test_the_stitch_launches_no_autotuned_kernel.py).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from nbxtensor import Tensor, device as _nbx_device
from nbxtensor.dtype import parse_dtype
from nbxtensor.tuning import axis_slices as _axis_slices
from neurobrix.triton.prism import chunked_region as _chunked_region, layer_partition as _layer_partition
from neurobrix.triton.prism.chunked_region import TokenAxis

from neurobrix.triton.strategies.value_parking import is_parked, to_device
from neurobrix.triton.strategies.tiled_norm import group_norm_apply, norm_statistics, norm_statistics_of_slices
from neurobrix.core.runtime.graph_executor import GraphExecutor, output_key
from neurobrix.core.runtime.symexpr import SHAPE, evaluate


def _unload_executor_weights(ex: Any, *, keep_compiled: bool) -> None:
    """Evict `ex`'s weights, preserving its compiled sequence when `keep_compiled` is requested on a real executor."""
    if keep_compiled and isinstance(ex, (GraphExecutor, ChunkedPiece)):
        ex.unload_weights(keep_compiled=True)
    else:
        ex.unload_weights()


class SlicedPiece:
    """What the pieces run in slices share: the piece's own executor (`_holder`) keeps the weights every slice borrows,
    and the values of the last run stay here until the unload."""

    _holder: Any
    _last_run: Dict[str, Any]

    @property
    def decoded_constants(self) -> Any:
        """The stretch's decoded graph constants (`host_held.decoded_constant`): its holder's, which its passes keep
        theirs in (`host_held._keeper`), one copy for the stretch."""
        return getattr(self._holder, "decoded_constants", None)

    @decoded_constants.setter
    def decoded_constants(self, value: Any) -> None:
        # given back with the plan's host tier (`host_held.drop_decoded_constants`): the holder's, not this wrapper's
        self._holder.decoded_constants = value

    def __getattr__(self, name: str) -> Any:
        # Read-only facts of the piece (`_component_name`, `mode`, `device` ...) are its holder's.
        if name.startswith("__") or name in ("_holder",):
            raise AttributeError(name)
        return getattr(self._holder, name)

    def load_weights(self, nbx_path: str, component: str, *args: Any, **kwargs: Any) -> None:
        self._nbx = (nbx_path, component)
        self._holder.load_weights(nbx_path, component, *args, **kwargs)
        self._loaded = True

    def tensors_of_last_run(self, tids: Sequence[str]) -> Dict[str, Any]:
        return {t: self._last_run[t] for t in tids if t in self._last_run}


class ChunkedPiece(SlicedPiece):
    """One piece of a streamed component, run in slices of `chunk["symbol"]`."""

    def __init__(self, dag: Dict[str, Any], holder: Any, chunk: Dict[str, Any],
                 make_executor: Callable[[Dict[str, Any], Any], Any],
                 axis: Optional["TokenAxis"] = None):
        """`dag`: the component's graph as Prism cut it. `holder`: the piece's own executor (its
        segment graph), which loads the stretch's weights. `chunk`: the plan's record.
        `make_executor(graph, lender)`: an executor for a pass graph borrowing from `lender`, built
        as the strategy builds a piece."""
        self._full = dag
        self._holder = holder
        self._chunk = dict(chunk)
        self._make = make_executor
        self._sym = str(chunk["symbol"])
        self._slice = int(chunk["slice"])
        # the axis' unit (a window's rows): a slice of c is c * unit of the symbol; a plan before units is 1
        self._unit = int(chunk.get("unit", 1))
        if self._slice < 1 or self._unit < 1:
            raise ValueError(f"chunked piece: slice {self._slice} of {self._sym} in units of {self._unit}")
        self._axis = axis if axis is not None else _chunked_region.TokenAxis(dag, self._sym, self._unit)
        if self._axis.unit != self._unit:
            raise ValueError(f"chunked piece: the axis is in units of {self._axis.unit}, the plan's of {self._unit}")
        index = {u: i for i, u in enumerate(self._axis.order)}
        missing = [u for u in (chunk["first_op"], chunk["last_op"]) if u not in index]
        if missing:
            raise RuntimeError(f"chunked piece: the plan's stretch bounds {missing} are not in the graph")
        self._first, self._last = index[chunk["first_op"]], index[chunk["last_op"]]
        self._protected: Set[str] = set()
        self._interceptors: Dict[str, Any] = {}
        self._passes: Optional[List[Any]] = None
        self._plan = None
        self._last_run: Dict[str, Any] = {}
        # contraction tid -> (accumulator dtype, store dtype) of the run in flight: the dtype the engine gives the
        # op's output unpinned, asked of the engine before the pass launches (`_settle_sums`); where the accumulator
        # is wider, the op is pinned at the accumulator's width on its pass (`GraphExecutor.pin_fp32_ops`)
        self._sums: Dict[str, Any] = {}
        # {a pass's contractions: what its widths were read at}: the same readings give the same answer
        self._settled_at: Dict[Any, Any] = {}
        self._loaded = False
        self._nbx = None
        # {norm op uid: (mean, rstd)} of the run in flight - the statistics of a group norm over the axis, taken once
        # over its whole input before the slices (`norm_statistics`) and read by its interceptor on every slice
        self._norm_stats: Dict[str, Any] = {}

    # -- the surface a piece shows its strategy ------------------------------------------------

    @property
    def _dag(self) -> Dict[str, Any]:
        return self._holder._dag

    @property
    def device(self) -> Any:
        """The device the piece runs on: its holder's."""
        return getattr(self._holder, "device", None)

    @property
    def _weights(self) -> Any:
        return getattr(self._holder, "_weights", None)

    def protect_tensor_id(self, tid: str) -> None:
        if tid not in self._protected:
            self._protected.add(tid)
            if self._plan is not None and tid not in self._plan.outputs:
                self._passes = None        # re-planned with it among the outputs, at the next run
        self._holder.protect_tensor_id(tid)

    def register_triton_interceptors(self, interceptors: Dict[str, Any]) -> None:
        inside = {(self._axis.ops.get(u) or {}).get("op_type") for u in self._axis.order[self._first:self._last + 1]}
        hit = sorted(t for t in interceptors if t in inside)
        if hit:
            raise RuntimeError(
                f"chunked piece: an interceptor for {hit} would run on slices of {self._sym} inside "
                f"the stretch {self._chunk['first_op']}..{self._chunk['last_op']}; an interceptor "
                f"keeps its own state across calls, and a slice is not the call it was written for")
        self._interceptors.update(interceptors)
        self._holder.register_triton_interceptors(interceptors)
        for ex in self._passes or ():
            ex.register_triton_interceptors(interceptors)

    def register_op_interceptors(self, interceptors: Dict[str, Any]) -> None:
        """The compiled engine's op-type interceptors (its KV cache): refused inside the sliced
        stretch for the reason `register_triton_interceptors` gives; the holder runs the rest."""
        inside = {(self._axis.ops.get(u) or {}).get("op_type") for u in self._axis.order[self._first:self._last + 1]}
        hit = sorted(t for t in interceptors if t in inside)
        if hit:
            raise RuntimeError(
                f"chunked piece: an interceptor for {hit} would run on slices of {self._sym} inside "
                f"the stretch {self._chunk['first_op']}..{self._chunk['last_op']}; an interceptor "
                f"keeps its own state across calls, and a slice is not the call it was written for")
        self._holder.register_op_interceptors(interceptors)

    def drop_triton_interceptors(self, op_types, *, owner: Any = None) -> int:
        """Drop per-op_type Triton interceptors from this piece, its holder, and its built passes."""
        from neurobrix.core.runtime.held_interceptors import owned_by
        for t in list(op_types):
            if t in self._interceptors and (owner is None or owned_by(self._interceptors[t], owner)):
                del self._interceptors[t]
        drop_fn = getattr(self._holder, "drop_triton_interceptors", None)
        if drop_fn is None:
            raise RuntimeError(
                f"ZERO FALLBACK: chunked piece holder {type(self._holder).__name__} "
                f"lacks drop_triton_interceptors")
        dropped = drop_fn(op_types, owner=owner)
        for ex in self._passes or ():
            dropped += ex.drop_triton_interceptors(op_types, owner=owner)
        return dropped

    def drop_op_interceptors(self, op_types, *, owner: Any = None) -> int:
        """Drop per-op_type compiled interceptors from this piece's holder."""
        drop_fn = getattr(self._holder, "drop_op_interceptors", None)
        if drop_fn is None:
            raise RuntimeError(
                f"ZERO FALLBACK: chunked piece holder {type(self._holder).__name__} "
                f"lacks drop_op_interceptors")
        return drop_fn(op_types, owner=owner)

    def register_op_uid_interceptors(self, interceptors: Dict[str, Any], groups=(),
                                     planned=()) -> None:
        """Op-level interceptors for ops of the stretch, which runs in PASSES over slices.

        An op the PLAN tiles is refused by name: Prism drops the operation split of a sliced
        stretch (its ops are budgeted per slice), so one reaching here is a plan the budget was
        not accepted under. The interceptors the tiling engine derives from the whole graph
        itself - an in-place reuse proven on the whole graph's liveness, a proxy chain - are
        not registered on the passes: their proof does not hold for a slice (a pass's
        whole-fed contraction is read again by the next slice; an in-place add would have
        overwritten it). The passes run those ops as the graph writes them."""
        inside = set(self._axis.order[self._first:self._last + 1])
        hit = sorted(u for u in planned if u in inside and u in interceptors)
        if hit:
            raise RuntimeError(
                f"chunked piece: the plan tiles {hit[:4]}{'...' if len(hit) > 4 else ''} "
                f"inside the stretch {self._chunk['first_op']}..{self._chunk['last_op']}, which "
                f"runs in slices of {self._sym}; Prism drops a sliced stretch's operation split, "
                f"so this plan is not the one the budget was accepted under")
        outside = {u: f for u, f in interceptors.items() if u not in inside}
        if outside:
            self._holder.register_op_uid_interceptors(
                outside, groups=[g for g in groups if g and g[0] not in inside],
                planned=[u for u in planned if u in outside])

    def drop_op_uid_interceptors(self, op_uids) -> int:
        """Drop per-op_uid interceptors from this piece's holder (mirroring `register_op_uid_interceptors`)."""
        inside = set(self._axis.order[self._first:self._last + 1])
        outside = [u for u in op_uids if u not in inside]
        if not outside:
            return 0
        drop_fn = getattr(self._holder, "drop_op_uid_interceptors", None)
        if drop_fn is None:
            raise RuntimeError(
                f"ZERO FALLBACK: chunked piece holder {type(self._holder).__name__} "
                f"holds op_uid interceptor(s) {outside[:4]} but lacks drop_op_uid_interceptors")
        return drop_fn(outside)

    def unload_weights(self, *, keep_compiled: bool = False) -> None:
        for ex in self._passes or ():
            _unload_executor_weights(ex, keep_compiled=keep_compiled)
        _unload_executor_weights(self._holder, keep_compiled=keep_compiled)
        self._loaded = False
        # What the last run kept is read BEFORE the unload (`tensors_of_last_run`, the executor's contract: the
        # unload drops the arena and the capture both). Kept past it, every sliced stretch held its assembled output on
        # the device for the rest of the run: HAT-S at 2048 px on 32 GB, four stretches' 2 304 MB outputs beside the
        # ninth piece (2026-10-22).
        self._last_run = {}

    def reload_from_source_graph(self) -> None:
        """Drop compiled pass executors and reload the holder under the component's new contract."""
        for ex in self._passes or ():
            ex.unload_weights()
        self._passes = None
        self._plan = None
        self._holder.reload_from_source_graph()

    def sliced_input_names(self) -> Set[str]:
        """The fed names this stretch reads only in slices (`chunked_region.sliced_reads`): with the values between
        pieces parked, the strategy leaves them on the host and each pass uploads its slice."""
        if not self._chunk.get("host_reads"):
            return set()                  # the plan keeps this stretch's inputs whole on the device
        if self._plan is None:
            self._build()
        tids = _chunked_region.sliced_reads(self._plan, self._axis.ops)
        return {n for n in (self._dag.get("segment_input_names") or []) if self._tid(n) in tids}

    def _host_made(self) -> Set[str]:
        """The outputs of this stretch assembled on the host, slice by slice (`chunked_region.stitched_outputs`), where
        the plan says so (`host_outputs`): the next piece takes them from there, and the card holds one slice of each.
        Never one the component itself gives back."""
        if not self._chunk.get("host_outputs"):
            return set()
        return (_chunked_region.stitched_outputs(self._plan, self._axis.ops, self._axis.graph_outputs)
                - set(self._protected))

    # -- the passes ----------------------------------------------------------------------------

    def _build(self) -> None:
        ax = self._axis
        carriers = _chunked_region.region_carriers(self._full, ax.order[self._first:self._last + 1])
        plan, why = _chunked_region.plan_region(ax, self._first, self._last, protected=frozenset(self._protected),
                                carriers=carriers)
        if plan is None:
            raise RuntimeError(
                f"chunked piece: the plan's stretch {self._chunk['first_op']}..{self._chunk['last_op']} "
                f"does not run in slices of {self._sym} on this graph: {why}")
        if int(self._chunk["passes"]) != len(plan.passes):
            raise RuntimeError(
                f"chunked piece: the plan priced {self._chunk['passes']} pass(es) for "
                f"{self._chunk['first_op']}..{self._chunk['last_op']}, this graph needs "
                f"{len(plan.passes)} - not the stretch the budget was accepted under")
        seg = _layer_partition.Segment(index=int(self._dag["segment_index"]), first_op=plan.first_op,
                      last_op=plan.last_op, op_count=plan.last - plan.first + 1)
        passes, self._settled_at = [], {}
        for cp in plan.passes:
            sub = _layer_partition.build_segment_graph(self._full, seg, pass_ops=cp.ops, outputs=cp.targets)
            ex = self._make(sub, self._holder)
            if self._interceptors:
                ex.register_triton_interceptors(self._interceptors)
            for tid in self._protected:
                if tid in cp.targets:
                    ex.protect_tensor_id(tid)
            norms = {u: self._norm_interceptor(u) for u in plan.norms if u in cp.ops}
            if norms:
                ex.register_op_uid_interceptors(norms)
            passes.append(ex)
        self._plan, self._passes = plan, passes

    def _norm_interceptor(self, uid: str) -> Callable[..., Any]:
        """`aten::native_group_norm` on a slice, normalised with the WHOLE input's statistics (`_norm_stats[uid]`).
        Returns what the op returns - (out, mean, rstd), the output in fp32 as the engine's fp32-class norm gives it."""
        def norm_slice(x, weight, bias, n, c, hw, group, eps, *rest, **kw):
            mean, rstd = self._norm_stats[uid]
            return group_norm_apply(x, weight, bias, int(group), mean, rstd)
        # on the Triton engine the DtypeEngine wraps the interceptor as it wraps the op it replaces (its operand casts
        # and its output contract): the slice does not manage its dtype itself
        norm_slice.self_manages_dtype = False
        return norm_slice

    def _settle_sums(self, cp: Any, ex: Any, names: Sequence[str], given: Callable[[str], Any],
                     value: Callable[[str], int], rows: int) -> None:
        """Before the pass `cp` launches: the dtype each contraction it sums is summed in and stored in (`_sums`), and
        its producer pinned at the accumulator's width where the engine would store the partial narrower
        (`GraphExecutor.pin_fp32_ops`) - a partial rounded once per slice would sum to what the whole op, rounding
        once, does not. Decided from the engine's own widths (`GraphExecutor.stored_dtypes`), so the unpinned op is
        never launched: its key is no launch of this piece and no key of the census. The widths follow the lengths of
        the request (a product of few rows is stored in 32 bits), so they are asked again when a request changes one
        they were read at. `names`: the pass's inputs, `given(name)` one of them, `rows`: the symbol's value on a
        slice."""
        sums = [t for t in cp.targets if t in self._plan.contractions] if cp.chunked else []
        if not sums:
            return
        seams = {self._tid(n): parse_dtype(given(n).dtype).name for n in names}
        before = self._settled_at.get(tuple(sums))
        if before is not None and before[:2] == (rows, seams) and all(value(s) == v for s, v in before[2].items()):
            return
        read: Dict[str, int] = {}

        def at(sid: Any, _node: Any) -> int:
            if str(sid) == self._sym:
                return rows
            read[str(sid)] = value(str(sid))
            return read[str(sid)]
        stored = ex.stored_dtypes(lambda tid: [int(evaluate(d, at, SHAPE)) for d in self._axis.dims(tid)], seams)
        self._sums.update({tid: (ex.accumulation_dtype(stored[tid]), stored[tid]) for tid in sums})
        wide = {tid for tid in sums if self._sums[tid][0] != self._sums[tid][1]}
        ex.pin_fp32_ops({u for u in cp.ops if wide.intersection(self._axis.ops[u].get("output_tensor_ids") or ())})
        self._settled_at[tuple(sums)] = (rows, seams, read)

    def _tid(self, name: str) -> str:
        """The graph tensor a fed name stands for: a seam tid as is, a component input under
        its `input::` id."""
        tensors = self._axis.tensors
        if name in tensors and not name.startswith("input::"):
            return name
        return "input::" + name

    def _symbols(self, feed: Dict[str, Any]) -> Callable[[str], int]:
        syms = ((self._full.get("symbolic_context") or {}).get("symbols") or {})
        cache: Dict[str, int] = {}

        def value(sid: str) -> int:
            if sid not in cache:
                src = _chunked_region.dim_source(syms.get(sid))
                if src is None:
                    raise RuntimeError(f"chunked piece: symbol {sid!r} binds from no input dimension")
                tid, dim = src
                name = tid[7:] if tid.startswith("input::") else tid
                x = feed.get(name)
                if x is None:
                    raise RuntimeError(
                        f"chunked piece: symbol {sid!r} binds from {tid}::dim_{dim}, which this "
                        f"piece is not fed")
                cache[sid] = int(x.shape[dim])
            return cache[sid]
        return value

    def _whole_norm_statistics(self, feed: Dict[str, Any], total: int, count: int,
                               inner: Dict[str, Any]) -> Dict[str, Any]:
        """uid -> (mean, rstd) of each group norm over the axis, over its WHOLE input, before any slice: the first of
        the two passes of an exact tiled norm; the second is each slice normalised with them. An input kept on the host
        (`sliced_input_names`) is read as the passes read it, a slice at a time on the pass's device and without the
        margin, so each row counts once: the plan priced its slices, never the whole."""
        plan, stats = self._plan, {}
        by_tid = {self._tid(n): n for n in feed}
        for uid, src in plan.norms.items():
            if src not in by_tid:
                raise RuntimeError(f"chunked piece: the norm {uid} reads {src}, which this stretch is not fed whole")
            op = self._axis.ops.get(uid) or {}
            scalars = [a.get("value") for a in ((op.get("attributes") or {}).get("args") or [])
                       if a.get("type") == "scalar"]
            group, eps = int(scalars[-2]), float(scalars[-1])
            x = feed[by_tid[src]]
            device = next((getattr(ex, "device", None) for cp, ex in zip(plan.passes, self._passes) if uid in cp.ops),
                          None)
            if is_parked(x, device):
                axis = plan.layouts[src].axis
                stats[uid] = norm_statistics_of_slices(
                    (to_device(_axis_slices.take_slice(x, axis, total, inner[src], start, length), device)
                     for start, length in _chunked_region.chunk_extents(total, count)), group, eps)
            else:
                stats[uid] = norm_statistics(x, group, eps)
        return stats

    def run(self, feed: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        if self._passes is None:
            self._build()
        if not self._loaded:
            raise RuntimeError("chunked piece: run before load_weights")
        plan = self._plan
        value = self._symbols(feed)
        rows = value(self._sym)
        total, rest = divmod(rows, self._unit)
        if rest:
            raise RuntimeError(f"chunked piece: {self._sym} = {rows} is not a whole number of its units of "
                               f"{self._unit} - the graph's own views of it in units would not hold either")
        count = -(-total // self._slice)
        inner = {t: (lay.inner.evaluate(self._axis.scaled(value)) if lay.inner is not None else None)
                 for t, lay in plan.layouts.items()}
        self._norm_stats = self._whole_norm_statistics(feed, total, count, inner)
        # what is sliced on the way in: the stretch's inputs and the carriers of its symbols
        sliced_in = set(plan.inputs) | {t for t in plan.layouts if t not in plan.outputs}
        done: Dict[str, Any] = {}          # tid -> whole value (contraction sums, assembled outputs)
        nbx_path, component = self._nbx

        def given(name: str) -> Any:
            for held, key in ((done, name), (done, self._tid(name)), (feed, name)):
                if key in held:
                    return held[key]
            raise RuntimeError(f"chunked piece: pass input {name!r} is neither fed nor made")
        for cp, ex in zip(plan.passes, self._passes):
            names = ex._dag.get("segment_input_names") or []
            # each slice READS its rows widened by the stretch's halo, clipped at the axis' true ends
            reads = (list(_chunked_region.slice_reads(total, count, plan.margin, plan.cyclic)) if cp.chunked
                     else [(0, total, 0, total)])
            self._settle_sums(cp, ex, names, given, value, reads[0][3] * self._unit)
            ex.load_weights(nbx_path, component)
            try:
                self._run_pass(cp, ex, names, given, reads, done, total, inner, sliced_in, args, kwargs)
            finally:
                _unload_executor_weights(ex, keep_compiled=True)
        self._last_run = {t: done[t] for t in plan.outputs if t in done}
        self._norm_stats = {}
        meta = self._dag.get("tensors") or {}
        result = {}
        for tid in self._dag.get("output_tensor_ids") or []:
            if tid not in done:
                raise RuntimeError(f"chunked piece: the stretch did not make its output {tid!r}")
            result[output_key(meta.get(tid), tid)] = done[tid]
        return result

    def _run_pass(self, cp: Any, ex: Any, names: Sequence[str], given: Callable[[str], Any],
                  reads: Sequence[Any], done: Dict[str, Any], total: int, inner: Dict[str, Any],
                  sliced_in: Set[str], args: Any, kwargs: Any) -> None:
        """One pass over its slices (`reads`: each one's first row and rows, then the first row and rows it reads), its
        targets written into `done`."""
        plan = self._plan
        m = plan.margin if cp.chunked else 0
        on_host = self._host_made()
        for start, length, in_start, in_len in reads:
            sub_feed = {}
            for n in names:
                tid = self._tid(n)
                v = given(n)
                lay = plan.layouts.get(tid)
                if cp.chunked and lay is not None and tid in sliced_in:
                    v = (_axis_slices.take_slice_cyclic if plan.cyclic else _axis_slices.take_slice)(
                        v, lay.axis, total, inner[tid], in_start, in_len)
                # an input kept on the host (`sliced_input_names`) comes to the pass's device a slice at a time
                sub_feed[n] = to_device(v, getattr(ex, "device", None))
            out = ex.run(sub_feed, *args, **kwargs) or {}
            meta = ex._dag.get("tensors") or {}
            for tid in cp.targets:
                key = output_key(meta.get(tid), tid)
                if key not in out:
                    raise RuntimeError(f"chunked piece: pass did not return {key!r}")
                part = out[key]
                lay = plan.layouts.get(tid)
                if tid in plan.contractions and cp.chunked:
                    # summed in the engine's accumulator, stored once in the op's own dtype
                    summed, _stored = self._sums[tid]
                    if parse_dtype(part.dtype).name != summed.name:
                        raise RuntimeError(f"chunked piece: the partial of {tid} came {parse_dtype(part.dtype).name}, not the "
                                           f"{summed.name} its slices are summed in")
                    done[tid] = _axis_slices.accumulate(done.get(tid), part, summed)
                elif tid in plan.contractions:
                    done[tid] = _axis_slices.own(part)
                elif cp.chunked and lay is not None:
                    if m:      # keep the slice's own rows: the margin's rows read padding, not the image
                        part = _axis_slices.take_slice(part, lay.axis, in_len, inner[tid], start - in_start, length)
                    if start == 0:
                        whole = _axis_slices.whole_shape(part.shape, lay.axis, total, length)
                        done[tid] = (Tensor.empty_host(whole, part.nbx_dtype,
                                                       pinned=bool(self._chunk.get("pinned", True)) and _nbx_device.available())
                                     if tid in on_host
                                     else part.new_empty(whole))
                    _axis_slices.put_slice(done[tid], part, lay.axis, total, inner[tid], start, length)
                else:
                    done[tid] = _axis_slices.own(part)
            sub_feed = v = out = part = None      # a slice leaves the card before the next one is fed
        for tid in cp.targets:
            if tid in plan.contractions and cp.chunked:
                done[tid] = _axis_slices.store(done[tid], self._sums[tid][1])
