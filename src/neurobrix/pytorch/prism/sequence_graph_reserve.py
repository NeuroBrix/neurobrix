"""What the captured decode step and prefill run of a component hold on its device, priced beside its weights (PyTorch
Prism only).

The compiled engine replays the decode steps and the prefill runs of the stateful text decoder as device sequence
graphs (pytorch/core/runtime/graph/sequence_graph.py, `SequenceGraph`, one per phase): a run is cut into segments of
capturable ops between the ops it runs eagerly; the second run of a key warms each segment up on a side stream, then
records it into a memory pool (`DeviceGraphBackend.new_pool`: one shared pool across kept decode step keys, one per
captured prefill key), and every later run of the key replays it. A captured prefill run holds what a captured decode
step holds, at the prefill's rows instead of one token: each kept key is priced by the rules below at its own rows.

What the graphs hold, read from the engine and priced from the graph:

* THE POOL. The capture draws the segments' tensors from the private pool, which keeps every block its allocations
  touched for the life of the graph: a tensor dead inside its segment frees its block for a later request of the
  capture, a tensor read past its segment (by an eager op, a later segment or the caller) stays held. The pool's
  bytes are torch's allocator replayed (pytorch/prism/caching_pool_replay.py) on the step's allocations at one decode
  token, in execution order (`step_events`): each captured op's outputs at the widths of the request figure
  (`runtime_widths`), a view allocating nothing, and the operand copies its precision wrapper makes while it runs
  (`ExecutedWidths.casts`): the copy of a permuted operand (a transposed weight) is made in its layout then copied
  contiguous (`DtypeEngine._make_fp32_wrapper` off its GEMM path: `a.float().contiguous()`), the two held together for
  a moment; one whose dimensions keep their row-major order (a stepped slice) is compacted by the cast itself. The
  conservative GEMM's upcast keeps its operand's layout, one copy and no contiguous one
  (`ExecutedWidths.casts_keep_layout`); on a CUDA device its half operands are read as they are, no copy at all. A
  view's layout follows its chain of views.
* THE WARM-UP STREAM. Each segment first runs on the side stream outside the capture: its blocks come from the
  stream's own cache, which the default stream never takes back; the warm-up's tensors read past the segment live
  until the capture replaces them. The same allocations, with each segment's held tensors freed at its end.
* THE INPUT COPIES. Each segment copies what it reads from outside the step's captured ops (a graph input, an eager
  op's output; never a weight or another segment's output) into a buffer of its own, made on the run's stream before
  its warm-up and kept with the captured step (`SequenceGraph._capture_segment`): one allocation per segment and
  input, none freed while the step lives.
* NOT IN ANY OF THEM: the weights, the KV cache and what the eager ops make (the attention and positions
  the cache's wrapper runs, `INTERCEPTED_OPS`; a fused MoE, which routes on the host; random and
  host-read ops; an in-place write into memory the segment did not make). An op a capture refuses at run time is not
  known here: it is priced as captured.
* THE DRIVER. What the device's driver holds for instantiated graphs and the capture stream, outside torch's
  allocator: a base and a cost per captured node, facts of the device measured once per card model at the first
  --compiled launch (`hardware_facts.sequence_graph_driver_measured`, kept as `memory.compiled_sequence_graph_driver_mb`
  and `memory.compiled_sequence_graph_driver_kb_per_node`), priced as base + cost x the step's captured nodes. A V100
  measured it linear in the nodes a step's graphs hold and blind to the graphs they are cut into. The nodes counted
  are the step's captured ops, one each (`step_events`): a view launches no kernel, but an op the precision wrapper
  runs launches its operand copies and its store, a composite op (`custom::rms_norm`) several kernels, and the graph
  does not state how many; one node per captured op over-prices a step of views (two 1B decoders: 143 and 153 MiB
  priced, 122 measured), where counting its ops that are no view and its operand copies under-prices it (105 and 104
  MiB). Unmeasured, it is not priced and the plan says so (`CapturedStepPrice.note`).

The keys the engine keeps are priced (`captured_reserve`): for decode (`sequence_graph.kept_step_rows`), at the
planned request's batch, its one-token step and (for `InputConfig.speculative`, `--speculative ngram`) verify steps
of each row count it may bring, sharing ONE pool and one warm-up stream with every capture order priced
(`decode_reserve`) and the largest reservation kept; and for a served request alone (`sequence_graph.ONE_SHOT`,
`sequence_graph.PREFILL_KEYS_KEPT`), prefill runs at the planned request's prompt rows (`prefill_reserve`). The
allocator's mode is the one the run sets: the operator's own settings
(`torch_allocator.OPERATOR_ENV`), else the vendor file's `memory.compiled_allocator_settings`. The step is priced on
each card model that captures it, from that model's vendor file, and the largest price is kept: the decoder is placed
after it is priced, on any of them.

Only where the decoder's runs are captured: the stateful decode component under the compiled engine, on a device type the
engine's own gate admits (`sequence_graph_refusal`: its diagnostic switch unset, torch exposing a sequence-graph backend
for the type); zero elsewhere. The engine's modules are imported where a decode component is priced, never at the
planner's import: they import torch.
"""
from __future__ import annotations

import itertools
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

from neurobrix.core.runtime.op_arguments import optional_argument
from neurobrix.pytorch.prism.caching_pool_replay import expandable_segments, reserved_bytes
from neurobrix.pytorch.prism.profiler import VIEW_OP_TYPES, WEIGHT_TENSOR_PREFIXES, ZERO_ALLOC_OP_TYPES

_MIB = 1024 * 1024
#: the ops whose outputs are views of their first input (https://docs.pytorch.org/docs/2.14/tensor_view.html): the
#: profiler's views (`VIEW_OP_TYPES`, `ZERO_ALLOC_OP_TYPES`) and those it does not name
VIEWS = VIEW_OP_TYPES | frozenset(ZERO_ALLOC_OP_TYPES) | frozenset({"aten::detach", "aten::view_as", "aten::expand_as"})
#: the views that drop the dimension they index, and those that give a dimension they add or widen stride 0
DROP_VIEWS = frozenset({"aten::select", "aten::unbind"})
BROADCAST_VIEWS = frozenset({"aten::expand", "aten::expand_as", "aten::broadcast_to"})
#: the vendor-file keys of the driver's graph memory, its base and its cost per captured node, measured once per card
#: model (`hardware_facts.MEASURED_ONCE`)
DRIVER_BASE_KEY = "compiled_sequence_graph_driver_mb"
DRIVER_NODE_KEY = "compiled_sequence_graph_driver_kb_per_node"


@dataclass(frozen=True)
class CapturedStepPrice:
    """What a captured run (a decode step, a prefill run, or the kept ones together) holds: its pool, its warm-up stream's blocks, its segments' input copies, the
    driver's graph memory (None: unmeasured, not priced), the sentence the plan states, and the card models whose
    driver share is unmeasured: there the price, and every fit that holds it, is no bound (`unbounded_fit`)."""
    pool_bytes: int = 0
    warm_up_bytes: int = 0
    driver_bytes: Optional[int] = None
    note: str = ""
    input_copy_bytes: int = 0
    unmeasured_on: Tuple[str, ...] = ()
    phases: Tuple[str, ...] = ()      # the runs priced (`sequence_graph.DECODE`, `PREFILL`; `captured_reserve`)

    @property
    def total_bytes(self) -> int:
        return self.pool_bytes + self.warm_up_bytes + self.input_copy_bytes + (self.driver_bytes or 0)


def captured_on(device_string: str, mode: str) -> bool:
    """Whether a decode step or prefill run placed on `device_string` ("cuda:0", "cpu", ...) under the Prism mode `mode` is captured:
    the compiled engine (the one that runs the compiled sequence) and the engine's gate for the device's type."""
    if mode != "compiled":
        return False
    from neurobrix.pytorch.core.runtime.graph.sequence_graph import sequence_graph_refusal
    return not sequence_graph_refusal(str(device_string).split(":")[0])


def eager_rule() -> Callable[[str, Dict[str, Any], set], bool]:
    """(op uid, op, the tensors its segment made so far) -> whether the captured step runs the op eagerly, by the
    engine's own tables (`sequence_graph`, `kv_cache_wrapper.INTERCEPTED_OPS`), over the graph as executed: a fused MoE
    (`expert_residency.FUSED_OP`) routes on the host, and its compiled op carries no argument specs a capture reads
    (`CompiledOp.arg_specs`)."""
    from neurobrix.core.runtime.expert_residency import FUSED_OP
    from neurobrix.pytorch.core.runtime.graph.sequence_graph import HOST_READ_OPS, RANDOM_OPS, writes_in_place
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import INTERCEPTED_OPS

    def eager(uid: str, op: Dict[str, Any], made: set) -> bool:
        kind = op.get("op_type")
        if kind == FUSED_OP or kind in INTERCEPTED_OPS or kind in RANDOM_OPS or kind in HOST_READ_OPS:
            return True
        ins = op.get("input_tensor_ids") or []
        return writes_in_place(str(kind)) and bool(ins) and ins[0] not in made
    return eager


#: where each view's layout arguments sit: (name, position in the op's schema, default; None where the schema has none)
VIEW_ARGS = {"aten::slice": (("dim", 1, 0), ("step", 4, 1)), "aten::narrow": (("dim", 1, None),),
             "aten::split": (("dim", 2, 0),), "aten::split_with_sizes": (("dim", 2, 0),), "aten::chunk": (("dim", 2, 0),),
             "aten::select": (("dim", 1, None),), "aten::unbind": (("dim", 1, 0),),
             "aten::transpose": (("dim0", 1, None), ("dim1", 2, None)), "aten::permute": (("dims", 1, None),),
             "aten::as_strided": (("stride", 2, None),)}


def _number(v):
    """An argument as the graph writes it (a bare value, `{"type": "scalar", "value": ...}`, `{"type": "list", ...}`)
    as an int or a list of ints; None where it is not one (a symbol, a tensor)."""
    if isinstance(v, dict):
        v = v.get("value") if v.get("type") in ("scalar", "list") else None
    if isinstance(v, list):
        items = [_number(x) for x in v]
        return items if all(isinstance(x, int) for x in items) else None
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _view_args(uid: str, kind: str, attrs: Dict[str, Any]) -> Dict[str, Any]:
    """The layout arguments of the view `kind`, read where the graph keeps the op's call: its positional `args`, then
    its `kwargs`, then the named attribute; an argument absent everywhere takes its schema default. One that is absent
    with no default, or is not a number, is refused by name: the view's layout is not settled by its attributes."""
    said: Dict[str, Any] = {}
    for name, pos, default in VIEW_ARGS.get(kind, ()):
        raw = optional_argument(attrs, name, pos)
        if raw is None:
            raw = default
        said[name] = _number(raw)
        if said[name] is None:
            raise RuntimeError(f"ZERO FALLBACK: the captured step's view {uid} ({kind}) has the {name} {raw!r}, not a "
                               f"number: its layout, and the copy an fp32 operand of it gets, is not priced")
    return said


def _dense(shape) -> List[int]:
    strides, acc = [], 1
    for n in reversed(shape):
        strides.insert(0, acc)
        acc *= n
    return strides


def _view_strides(uid: str, op: Dict[str, Any], src, src_strides: Optional[List[int]], out) -> Optional[List[int]]:
    """The strides of the view `op`'s output `out` (its shape at the request), from its input's (`src`, `src_strides`)
    and the op's own arguments (`_view_args`, which refuses a view whose arguments do not settle its layout); None where
    they cannot be followed: a reshape of a strided input, or an input whose strides are not known."""
    kind = op.get("op_type")
    a = _view_args(uid, kind, op.get("attributes") or {})      # refused by name whatever the input's layout
    if src_strides is None:
        return None
    if not (kind in VIEW_ARGS or kind in BROADCAST_VIEWS or kind == "aten::t"):
        if _layout_kind(src, src_strides) is None:
            return _dense(out)          # view, reshape, alias, squeeze, unsqueeze, detach of a dense input: dense
        kept = [st for n, st in zip(src, src_strides) if n != 1]
        if [n for n in out if n != 1] != [n for n in src if n != 1]:
            return None                 # a strided input regrouped: its strides are not followed
        it = iter(kept)                 # squeeze, unsqueeze, alias: the dimensions above 1 keep their strides
        return [next(it) if n != 1 else 0 for n in out]
    strides = list(src_strides)
    if kind == "aten::t":
        strides = strides[::-1]
    elif kind == "aten::transpose":
        i, j = a["dim0"] % len(src), a["dim1"] % len(src)
        strides[i], strides[j] = strides[j], strides[i]
    elif kind == "aten::permute":
        strides = [strides[d % len(src)] for d in a["dims"]]
    elif kind in BROADCAST_VIEWS:       # a dimension the view adds or widens has stride 0
        strides = [0 if k >= len(src) or (src[-1 - k] == 1 and o > 1) else strides[-1 - k]
                   for k, o in enumerate(reversed(out))][::-1]
    elif kind == "aten::as_strided":
        strides = list(a["stride"])
    elif kind in DROP_VIEWS:
        del strides[a["dim"] % len(src)]
    else:                               # a part of one dimension, every `step` element of it for a slice
        strides[a["dim"] % len(src)] *= a.get("step", 1)
    return strides


def _layout_kind(shape, strides: Optional[List[int]]) -> Optional[str]:
    """None where (`shape`, `strides`) is contiguous as torch's `is_contiguous` reads it (a dimension of 1 never breaks
    it). Otherwise what a cast of it gives (`.float()`, torch's `preserve_format`: a dense tensor whose dimensions keep
    the input's stride order): "compacted" where that order is row-major already (a stepped slice, a part of a row, an
    expand: the cast's copy is contiguous), "permuted" where it is not (a transpose: the cast keeps it, the fp32 wrapper
    then copies it contiguous). Strides not known (None) read "permuted", the larger price."""
    if strides is None:
        return "permuted"
    if math.prod(shape) <= 1:
        return None
    expect = 1
    for n, st in zip(reversed(shape), reversed(strides)):
        if n != 1 and st != expect:
            break
        expect *= n
    else:
        return None
    order = [st for n, st in zip(shape, strides) if n != 1 and st != 0]
    return "compacted" if all(a >= b for a, b in zip(order, order[1:])) else "permuted"


def _segments(profiler, eager, symbol_map) -> Tuple[Dict[str, Optional[int]], Dict[str, Optional[str]], Dict[str, str]]:
    """({op uid: its segment, None for an eager op}, {tensor: the step's buffer it lives in, None for none}, {a view
    that is not contiguous: its layout, `_layout_kind`}): a view lives in its input's buffer, a captured op's other
    outputs in their own and dense. A view's strides follow its chain of views (`_view_strides`): a later view that
    gives a dense layout back is read dense."""
    seg_of: Dict[str, Optional[int]] = {}
    root: Dict[str, Optional[str]] = {}
    strides: Dict[str, Optional[List[int]]] = {}
    layout: Dict[str, str] = {}
    seg, made = 0, set()
    for uid in profiler.execution_order:
        op = profiler.ops.get(uid, {})
        if eager(uid, op, made):
            seg_of[uid], seg, made = None, seg + 1, set()
            continue
        seg_of[uid] = seg
        ins, outs = op.get("input_tensor_ids") or [], op.get("output_tensor_ids") or []
        view = bool(ins) and op.get("op_type") in VIEWS
        for t in outs:
            root[t] = root.get(ins[0]) if view else t
            if view:
                src = profiler.tensor_shape(ins[0], symbol_map)
                out = profiler.tensor_shape(t, symbol_map)
                strides[t] = _view_strides(uid, op, src, strides.get(ins[0], _dense(src)), out)
                if kind := _layout_kind(out, strides[t]):
                    layout[t] = kind
        made.update(outs)
    return seg_of, root, layout


def _lives(profiler, seg_of, root) -> Tuple[Dict[str, int], set]:
    """({buffer: the index of the last op reading it or a view of it}, the buffers held past their segment: read by an
    eager op or another segment, or handed to the caller)."""
    order = profiler.execution_order
    made_in = {t: seg_of[uid] for uid in order for t in (profiler.ops.get(uid, {}).get("output_tensor_ids") or [])}
    last: Dict[str, int] = {}
    held = {root[t] for t in profiler.dag.get("output_tensor_ids") or [] if root.get(t)}
    for i, uid in enumerate(order):
        for t in profiler.ops.get(uid, {}).get("output_tensor_ids") or []:
            if root.get(t) == t:
                last.setdefault(t, i)
        for t in profiler.ops.get(uid, {}).get("input_tensor_ids") or []:
            r = root.get(t)
            if r:
                last[r] = i
                if seg_of[uid] is None or seg_of[uid] != made_in.get(r):
                    held.add(r)
    return last, held


def _op_events(uid, op, casts, strided, numel, widths, root) -> List[tuple]:
    """One captured op's allocations: its operand copies (a permuted one made in its layout, then contiguous unless the
    op's casts keep their layout, `ExecutedWidths.casts_keep_layout`; another strided one compacted by its cast,
    `_layout_kind`), the contiguous copy of each strided operand its fp32 wrapper keeps at
    its width (`ExecutedWidths.layout`; a contiguous one is read as it is), its outputs that are buffers of their own,
    then the copies freed as it returns. `strided`: {a tensor that is not contiguous: its layout}."""
    events: List[tuple] = []
    copies = []
    in_layout = uid in (getattr(widths, "casts_keep_layout", None) or ())
    for t in (getattr(widths, "layout", None) or {}).get(uid, ()):
        if t in strided:
            events.append(("alloc", ("layout", uid, t), numel(t) * int(widths[t])))
            copies.append(("layout", uid, t))
    for k, (t, width) in enumerate(casts.get(uid, ())):
        events.append(("alloc", ("copy", uid, k), numel(t) * int(width)))
        if strided.get(t) == "permuted" and not in_layout:
            events += [("alloc", ("dense", uid, k), numel(t) * int(width)), ("free", ("copy", uid, k))]
            copies.append(("dense", uid, k))
        else:
            copies.append(("copy", uid, k))
    for t in op.get("output_tensor_ids") or []:
        if root.get(t) == t:
            events.append(("alloc", t, numel(t) * int(widths[t])))
    return events + [("free", c) for c in copies]


def step_events(profiler, input_config, widths,
                rows: Optional[int] = 1) -> Tuple[List[tuple], List[tuple], List[tuple], int]:
    """(the private pool's allocation sequence, the warm-up stream's, the segments' input copies, the step's captured
    nodes) of a captured run at `rows` rows (module docstring: a decode step's one token by default; None: the
    request's own rows as the activation walk binds them, a prefill run's), each event ("alloc", key, bytes) or
    ("free", key), the nodes its captured ops, one each. The ops are classed by `eager_rule`."""
    symbol_map = profiler.build_symbol_map(input_config if rows is None else replace(input_config, seq_len=int(rows)))
    seg_of, root, strided = _segments(profiler, eager_rule(), symbol_map)
    last, held = _lives(profiler, seg_of, root)
    frees_at: Dict[int, List[str]] = {}
    for r, i in last.items():
        if r not in held:
            frees_at.setdefault(i, []).append(r)
    casts = getattr(widths, "casts", None) or {}
    numel = lambda t: math.prod(profiler.tensor_shape(t, symbol_map))      # noqa: E731
    pool: List[tuple] = []
    side: List[tuple] = []
    copies: List[tuple] = []
    open_seg, seg_held, seg_made = None, [], set()
    for i, uid in enumerate(profiler.execution_order):
        if seg_of[uid] is None:
            continue
        if seg_of[uid] != open_seg:          # the warm-up's held tensors, replaced by the capture's
            side += [("free", r) for r in seg_held]
            open_seg, seg_held, seg_made = seg_of[uid], [], set()
        op = profiler.ops.get(uid, {})
        for t in op.get("input_tensor_ids") or []:      # made by no captured op and no weight: copied once per segment
            if t not in root and t not in seg_made and not str(t).startswith(WEIGHT_TENSOR_PREFIXES):
                copies.append(("alloc", ("input", open_seg, t), numel(t) * int(widths[t])))
                seg_made.add(t)
        seg_made.update(op.get("output_tensor_ids") or [])
        step = _op_events(uid, op, casts, strided, numel, widths, root)
        step += [("free", r) for r in frees_at.get(i, ())]
        seg_held += [t for t in op.get("output_tensor_ids") or [] if root.get(t) == t and t in held]
        pool += step
        side += step
    return pool, side, copies, sum(seg is not None for seg in seg_of.values())


def kept_steps_events(profiler, input_config, widths) -> Dict[int, Tuple[List[tuple], List[tuple], List[tuple], int]]:
    """{rows: `step_events` of that step key} for every step key the engine keeps for the request
    (`sequence_graph.kept_step_rows` of `input_config.speculative`), each key's events under its own names."""
    from neurobrix.pytorch.core.runtime.graph.sequence_graph import kept_step_rows
    out = {}
    for rows in kept_step_rows(input_config.speculative):
        p, s, c, n = step_events(profiler, input_config, widths, rows)
        out[rows] = tuple([(e[0], (rows, e[1])) + tuple(e[2:]) for e in events] for events in (p, s, c)) + (n,)
    return out


def captured_in_order(per_key, order) -> Tuple[List[tuple], List[tuple], List[tuple], int]:
    """The kept steps' events (`kept_steps_events`) captured one key after the other in `order` through the one pool
    and the one warm-up stream they share (module docstring): the allocation sequences, the input copies and the
    captured nodes of all of them."""
    pool, side, copies = [], [], []
    for rows in order:
        p, s, c, _n = per_key[rows]
        pool, side, copies = pool + p, side + s, copies + c
    return pool, side, copies, sum(per_key[r][3] for r in order)


def allocator_settings(memory: Dict[str, Any]) -> Optional[str]:
    """The caching allocator's settings a run sets: the operator's own (`torch_allocator.OPERATOR_ENV`), else the
    vendor file's `memory.compiled_allocator_settings` (`memory`: its memory section)."""
    from neurobrix.pytorch.core.runtime.torch_allocator import OPERATOR_ENV, PROFILE_KEY
    operator = next((os.environ[k] for k in OPERATOR_ENV if os.environ.get(k)), None)
    return operator if operator is not None else memory.get(PROFILE_KEY)


def driver_bytes(memory: Dict[str, Any], nodes: int) -> Optional[int]:
    """The driver's graph memory of a step of `nodes` captured nodes: base + cost per node x nodes, from the vendor
    file's measured keys (`memory`: its memory section); None where either is unmeasured."""
    base_mb, node_kb = memory.get(DRIVER_BASE_KEY), memory.get(DRIVER_NODE_KEY)
    if base_mb is None or node_kb is None:
        return None
    return int(math.ceil(float(base_mb) * _MIB + float(node_kb) * 1024 * int(nodes)))


def _note(pool: int, side: int, copies: int, expandable: bool, memory: Dict[str, Any], nodes: int, driver,
          where: str, what: str) -> str:
    segments = "expandable" if expandable else "fixed"
    absent = [f"memory.{k}" for k in (DRIVER_BASE_KEY, DRIVER_NODE_KEY) if memory.get(k) is None]
    driver = (f"the driver's graph memory {driver / _MIB:.0f} MiB ({memory[DRIVER_BASE_KEY]} MiB + "
              f"{memory[DRIVER_NODE_KEY]} KiB x {nodes} captured nodes), measured on {where}" if driver is not None
              else f"the driver's graph memory is not priced: {' and '.join(absent)} {'is' if len(absent) == 1 else 'are'} "
                   f"unmeasured on {where} (measured once per card model at the first --compiled launch on a generated "
                   f"profile)")
    return (f"{what}: its graphs' pool {pool / _MIB:.0f} MiB, the warm-up stream's blocks "
            f"{side / _MIB:.0f} MiB and its segments' input copies {copies / _MIB:.0f} MiB ({segments} segments); "
            f"{driver}")


def decode_reserve(profiler, input_config, is_decode: bool, profile, mode: str, widths) -> CapturedStepPrice:
    """What the captured decode step of a component holds (module docstring), at one decode token: `_reserve`."""
    return _reserve(profiler, input_config, is_decode, profile, mode, widths, 1, "captured decode step")


def prefill_reserve(profiler, input_config, is_decode: bool, profile, mode: str, widths) -> CapturedStepPrice:
    """What a captured prefill run of a component holds (module docstring), at the planned request's prompt rows as
    the activation walk binds them (`ActivationProfiler.build_symbol_map`): `_reserve`."""
    return _reserve(profiler, input_config, is_decode, profile, mode, widths, None, "captured prefill run")


def captured_reserve(profiler, input_config, is_decode: bool, profile, mode: str, widths,
                     served: bool = False, phases: Optional[Tuple[str, ...]] = None) -> CapturedStepPrice:
    """What the keys the engine keeps hold together (module docstring): `sequence_graph.STEPS_KEPT` decode steps and,
    for a served request (`served`), `sequence_graph.PREFILL_KEYS_KEPT` prefill runs, each priced alone
    (`decode_reserve`, `prefill_reserve`). `phases`: the only ones the plan keeps (`solve_keeping_captures`; None: all)."""
    from neurobrix.pytorch.core.runtime.graph.sequence_graph import DECODE, PREFILL, PREFILL_KEYS_KEPT, STEPS_KEPT
    args = (profiler, input_config, is_decode, profile, mode, widths)
    asked = [(DECODE, STEPS_KEPT, decode_reserve)] + ([(PREFILL, PREFILL_KEYS_KEPT, prefill_reserve)] if served else [])
    kept = [(phase, count, price(*args)) for phase, count, price in asked if phases is None or phase in phases]
    return replace(kept_together([price for _, count, price in kept for _ in range(count)]),
                   phases=tuple(phase for phase, _, price in kept if price.note))


def solve_keeping_captures(solver, solve: Callable[[], Any]) -> Any:
    """The plan of `solve()` with the captured runs it can keep. A captured run spares launches and holds memory: a
    decoder that fits its card without one is held there without it, never streamed from the host to keep it. The
    prefill's capture is given up first, then the decode step's, and only while the decoder is not held whole. The plan
    states what it keeps on the decoder's allocation (`ComponentAllocation.captured_phases`), which the engine obeys.
    Where nothing holds the decoder whole, one streamed at each pass keeps no capture - its passes replay none - and
    any other is planned as first asked."""
    name, phases, first = None, None, None
    while True:
        solver._captured_phases, solver._captures_priced, refusal = phases, {}, None
        try:
            plan = solve()
        except RuntimeError as exc:
            plan, refusal = None, exc
        name, priced = next(iter(solver._captures_priced.items()), (name, ()))
        if name is not None and plan is not None:
            plan.components[name].captured_phases = priced
        if not priced or _place(plan, name) == "whole":
            break
        first, phases = first or plan, priced[:-1]
    if first is not None and _place(plan, name) == "elsewhere":
        return first
    if refusal is not None:
        raise refusal
    return plan


def _place(plan, name: str) -> str:
    """How `plan` holds the component `name`: "whole" on its cards, "streamed" from the host at each pass, or
    "elsewhere" (the host, an expert store, no plan)."""
    alloc = plan.components[name] if plan is not None else None
    if alloc is None or alloc.is_cpu or alloc.strategy == "expert_store":
        return "elsewhere"
    return "streamed" if alloc.strategy == "zero3" or name in (plan.layer_stream_plan or {}) else "whole"


def kept_together(prices: List[CapturedStepPrice]) -> CapturedStepPrice:
    """`prices` held at once: each figure summed (the driver's share None where one of them leaves it unmeasured), the
    sentences joined, the card models any of them lacks a driver share on."""
    priced = [p for p in prices if p.note]
    if len(priced) <= 1:
        return priced[0] if priced else CapturedStepPrice()
    drivers = [p.driver_bytes for p in priced]
    return CapturedStepPrice(sum(p.pool_bytes for p in priced), sum(p.warm_up_bytes for p in priced),
                             None if None in drivers else sum(drivers), "; ".join(p.note for p in priced),
                             sum(p.input_copy_bytes for p in priced),
                             tuple(dict.fromkeys(w for p in priced for w in p.unmeasured_on)))


def _reserve(profiler, input_config, is_decode: bool, profile, mode: str, widths, rows: Optional[int],
             what: str) -> CapturedStepPrice:
    """What a captured run of `rows` rows (`step_events`; `what`: how the plan names it) of a component holds, where the
    component is the stateful decode component (`is_decode`) and a device of `profile` captures it (`captured_on`):
    priced from the vendor file of each card model that does, the largest price kept; an empty price otherwise.
    `profiler`: over the graph as executed (`Solver._graph_as_executed`); `widths`: the request figure's
    (`runtime_widths`)."""
    from neurobrix.pytorch.prism.attention_scratch import vendor_memory
    devices = [d for d in getattr(profile, "devices", None) or () if captured_on(d.get_device_string(), mode)]
    if not is_decode or not devices:
        return CapturedStepPrice()
    models: Dict[str, Any] = {}
    for d in devices:
        models.setdefault(f"{getattr(getattr(d, 'brand', None), 'value', getattr(d, 'brand', '?'))}/{d.architecture}", d)
    if rows == 1:
        per_key = kept_steps_events(profiler, input_config, widths)
        kept = tuple(per_key)
        label = (what if kept == (1,) else
                 f"{len(kept)} captured decode steps (one token and verify steps of {', '.join(str(r) for r in kept[1:])} "
                 f"rows, one pool shared)")
        prices = {where: max((_priced_on(vendor_memory(d), captured_in_order(per_key, order), where, label)
                              for order in itertools.permutations(kept)), key=lambda p: p.total_bytes)
                  for where, d in models.items()}
    else:
        events = step_events(profiler, input_config, widths, rows)
        prices = {where: _priced_on(vendor_memory(d), events, where, what) for where, d in models.items()}
    where = max(prices, key=lambda w: prices[w].total_bytes)
    unmeasured = tuple(w for w, p in prices.items() if p.driver_bytes is None)
    if len(prices) == 1:
        return replace(prices[where], unmeasured_on=unmeasured)
    # a card model whose driver share is unmeasured is named so: its price lacks that share, and the largest is then
    # no bound over it
    each = ", ".join(f"{w} {p.total_bytes / _MIB:.0f} MiB{' (driver unmeasured)' if p.driver_bytes is None else ''}"
                     for w, p in prices.items())
    return replace(prices[where], note=f"{prices[where].note}; the largest of its card models' prices ({each})",
                   unmeasured_on=unmeasured)


def _priced_on(memory: Dict[str, Any], events, where: str, what: str) -> CapturedStepPrice:
    """The captured run's `events` (`captured_in_order` or `step_events`) priced from one card model's vendor file
    (`memory`: its memory section), `where` its name, `what` how the plan names the run."""
    pool_events, side_events, copy_events, nodes = events
    expandable = expandable_segments(allocator_settings(memory))
    pool, side = reserved_bytes(pool_events, expandable), reserved_bytes(side_events, expandable)
    copies = reserved_bytes(copy_events, expandable)
    driver = driver_bytes(memory, nodes)
    return CapturedStepPrice(pool, side, driver, _note(pool, side, copies, expandable, memory, nodes, driver, where, what),
                             copies)


def plan_fields(mem) -> Dict[str, Any]:
    """What `neurobrix plan --json` states of `mem`'s captured decode step and prefill run (`plan_record`): their bytes
    and their sentences, nothing where no run is captured."""
    note = getattr(mem, "sequence_graph_note", "")
    if not note:
        return {}
    fit = unbounded_fit(mem)
    return {"sequence_graph_bytes": int(mem.sequence_graph_bytes), "sequence_graph": note,
            **({"sequence_graph_fit": fit} if fit else {})}


def unbounded_fit(mem) -> str:
    """Why the fits that hold `mem`'s captured-step reserve (`held_mb`: the whole-component figure, the lifecycle
    peak) are no bound: the card models whose driver share is unmeasured, so the reserve they add lacks it. Empty
    where every share is measured. The fit is kept, never refused: the share is measured at the first --compiled
    launch, before the plan that launch solves, and a run that outgrows the card is re-planned at its observed demand."""
    where = tuple(getattr(mem, "sequence_graph_unmeasured_on", ()) or ())
    return (f"every fit holding its captured decode step and prefill run is short of the driver's graph memory on "
            f"{', '.join(where)}, unmeasured there: no bound") if where else ""


def held_mb(mem, device_string: str, mode: str) -> float:
    """`mem`'s captured-step reserve (`ComponentMemory.sequence_graph_bytes`) in MB where it is placed on
    `device_string`, 0 where no run is captured there."""
    held = int(getattr(mem, "sequence_graph_bytes", 0) or 0)
    return held / (1024 * 1024) if held and captured_on(device_string, mode) else 0.0
