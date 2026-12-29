"""Precision calibration - the DtypeEngine fp32-island detector.

On fp16 hardware the engine keeps a matrix multiply in fp32 by default: the
product accumulates in fp32 inside the library whatever the input dtype, but
the STORED fp16 output overflows at 65504 - a property of the model's
activations, not of the arithmetic. Which ops need that protection is a
MEASUREMENT, never a declaration: this module records, once per artifact,
the largest magnitude every op produced on the conservative reference path
over a whole request (every diffusion step, every decoded token), and the
engine derives its fp32 islands from that record for the compute dtype at
hand. No model name, no module name, no hand-written list takes part.

Three pieces:

  * ``RangeCensus`` - the observer a sequence installs on its op loop while
    a calibration is active: per-op max|out| accumulated ON DEVICE (one
    reduction per op, no host sync until ``finalize``).
  * ``CalibrationRecord`` - the per-component record: ``max_abs`` per op_uid,
    the stimulus it was measured on, the number of passes, and the graph
    signature (execution order + op types) so a rebuilt artifact never
    reads a stale record. Home: the engine store
    ``~/.neurobrix/.cache/<branch>/calibration/<model>/<component>.json``, the
    part of the branch that measured it (RED_LINES A.3: the other branch never
    reads it; `core/state/engine_stores`). Calibration records live solely in
    each branch's local store: no container field is ever read.
  * ``islands_from_calibration`` - the rule: a compute op is pinned fp32
    when its output, or any input it reads, exceeds the bound
    ``finfo(compute_dtype).max / 2**headroom_bits`` (policy in
    ``config/precision_calibration.yml``). Only FINITE magnitudes count:
    ±inf and NaN are representable in every float dtype (a -inf mask fill,
    log(0) in a position bucket) and are no overflow. View/metadata ops
    carry no kernel and are never pinned; they carry the value onward to
    the reader that is. On bf16 / fp32 compute the bound is astronomically
    high and no island exists - the record is hardware-universal by
    construction.

Lever record: validation_outputs/precision_census_2026_09_05/RECORD.md.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

from neurobrix.core.aten_names import canonical_aten, is_metadata_op
from neurobrix.core.dtype.weight_free import weight_free_op_uids
from neurobrix import branch_door

_log = logging.getLogger(__name__)

FORMAT = "nbx-precision-calibration/1"
from neurobrix.core.paths import branch_cache, work_cache
#: the cache each branch keeps its calibration directory in (`store_dir`): the engine home's work cache
STORE_ROOT = work_cache()


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

# Largest finite value of each compute dtype (IEEE 754 / bfloat16). Read
# here rather than through torch.finfo so the Triton branch, which applies
# the same islands, never imports torch (R33).
_FINITE_MAX = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028234663852886e38,
    "float64": 1.7976931348623157e308,
}


def island_bound(compute_dtype, headroom_bits: int) -> float:
    """Magnitude above which a value cannot be stored in ``compute_dtype``
    (a dtype name, or a torch dtype) with ``headroom_bits`` of margin
    (2 bits = a quarter of the range)."""
    name = str(compute_dtype).replace("torch.", "")
    if name not in _FINITE_MAX:
        raise RuntimeError(f"island_bound: no finite range known for compute dtype {compute_dtype!r}")
    return _FINITE_MAX[name] / float(2 ** int(headroom_bits))


_PINNABLE_ATTENTION_OPS: FrozenSet[str] = frozenset({
    "scaled_dot_product_attention",
    "_scaled_dot_product_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_attention_math",
    "multi_head_attention_forward",
})


def pinnable(op_type: str) -> bool:
    """Compute ops only: in-place ops (the fp32 wrapper would write a copy)
    and view / shape / creation ops (no kernel) are never pinned.

    Attention ops (SDPA / efficient / flash / MHA) are compute ops that align
    operand dtypes; even where `core.aten_names.METADATA_OPS` groups them as
    special-handler ops, they must remain pinnable so an over-range fp32 input
    is never downcast to fp16 (`+Inf -> NaN`) under narrowest alignment."""
    name = op_type[6:] if op_type.startswith("aten::") else op_type
    if name.endswith("_"):
        return False
    if name in _PINNABLE_ATTENTION_OPS:
        return True
    return not is_metadata_op(name)


def _exceeds(value: Optional[float], bound: float) -> bool:
    """A recorded FINITE magnitude above the bound. A non-finite entry (a
    record written before finite/non-finite were told apart) never pins."""
    return value is not None and math.isfinite(value) and value > bound


def has_floating_output(output_tensor_ids: Any, tensors: Dict[str, Any]) -> bool:
    """Return True unless every output tensor is known to have a non-floating dtype.

    Fail closed (True) when tensor metadata or dtype is absent so unobserved ops
    without metadata remain conservative fp32.
    """
    if not output_tensor_ids or not tensors:
        return True
    for tid in output_tensor_ids:
        meta = tensors.get(tid)
        if not isinstance(meta, dict):
            return True
        dtype = meta.get("dtype")
        if not dtype:
            return True
        norm = str(dtype).lower().replace("torch.", "")
        if "float" in norm or "complex" in norm:
            return True
    return False


# Ops with per-input-slot FP32 precision contracts (zero-indexed input_tensor_ids).
# custom::gated_delta_rule requires float32 decay `g` (slot 3) and recurrent
# `state` (slot 5) for numerical stability; q/k/v/beta (slots 0, 1, 2, 4) may
# remain in the compute dtype.
FP32_INPUT_SLOT_CONSUMERS: Dict[str, FrozenSet[int]] = {
    "custom::gated_delta_rule": frozenset({3, 5}),
    "gated_delta_rule": frozenset({3, 5}),
}


def fp32_contract_op_uids(dag: Optional[Dict[str, Any]]) -> FrozenSet[str]:
    """Return pinnable producer op_uids that MUST compute and store in fp32
    because they feed an op input slot with an unconditional fp32 contract
    (e.g. ``custom::gated_delta_rule`` decay ``g`` at slot 3 and recurrent
    ``state`` at slot 5).

    Walks backward from each protected input slot through non-pinnable
    metadata/view ops so the upstream compute producer is pinned regardless of
    observed magnitude or whether a calibration record exists.

    With them, the ops that read no weight, no image and no cached state (`weight_free.weight_free_op_uids`): the
    creator's tables stay in the dtype the graph states.
    """
    ops = (dag or {}).get("ops") or {}
    if not ops:
        return frozenset()
    producer_of: Dict[str, str] = {}
    for uid, op in ops.items():
        for tid in op.get("output_tensor_ids") or ():
            producer_of[tid] = uid

    pinned: set = set()
    worklist: list = []
    for uid, op in ops.items():
        op_type = op.get("op_type", "")
        bare = op_type[6:] if op_type.startswith("aten::") else op_type
        slots = FP32_INPUT_SLOT_CONSUMERS.get(op_type) or FP32_INPUT_SLOT_CONSUMERS.get(bare)
        if not slots:
            continue
        ins = op.get("input_tensor_ids") or ()
        for idx in slots:
            if idx < len(ins) and ins[idx]:
                prod = producer_of.get(ins[idx])
                if prod is not None:
                    worklist.append(prod)

    seen: set = set()
    while worklist:
        cur = worklist.pop()
        if cur in seen:
            continue
        seen.add(cur)
        op = ops.get(cur)
        if op is None:
            continue
        if pinnable(op.get("op_type", "")):
            pinned.add(cur)
        else:
            for tid in op.get("input_tensor_ids") or ():
                prod = producer_of.get(tid)
                if prod is not None and prod not in seen:
                    worklist.append(prod)
    return frozenset(pinned) | weight_free_op_uids(dag)


_MAX_OP_DEGREE = 4.0
_INTERNAL_DEGREE_CAP = 1024.0

_BOUNDED_OPS: FrozenSet[str] = frozenset({
    "tanh",
    "sigmoid",
    "erf",
    "sin",
    "cos",
    "hardtanh",
    "hardsigmoid",
    "softmax",
    "_softmax",
    "_safe_softmax",
})

_NORM_AND_ATTENTION_OPS: FrozenSet[str] = frozenset({
    "layer_norm",
    "native_layer_norm",
    "rms_norm",
    "group_norm",
    "native_group_norm",
    "batch_norm",
    "native_batch_norm",
    "cudnn_batch_norm",
    "instance_norm",
}) | _PINNABLE_ATTENTION_OPS

_FIXED_EXPONENT_OPS: Dict[str, float] = {
    "square": 2.0,
    "sqrt": 0.5,
    "rsqrt": -0.5,
    "reciprocal": -1.0,
}

_ADD_AND_PRODUCT_OPS: FrozenSet[str] = frozenset({
    "baddbmm",
    "addbmm",
    "addmm",
    "addmv",
})

_PURE_PRODUCT_OPS: FrozenSet[str] = frozenset({
    "bmm",
    "matmul",
    "mm",
    "mv",
})

_BIASED_PROJECTION_OPS: FrozenSet[str] = frozenset({
    "linear",
    "conv1d",
    "conv2d",
    "conv3d",
    "convolution",
    "_convolution",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
})


def _bare_op_name(op_type: str) -> str:
    for prefix in ("aten::", "custom::"):
        if op_type.startswith(prefix):
            op_type = op_type[len(prefix):]
            break
    return canonical_aten(op_type.split(".", 1)[0])


def _leaf_degree(tid: str, tensors: Dict[str, Any]) -> float:
    meta = tensors.get(tid)
    if isinstance(meta, dict):
        if meta.get("is_parameter"):
            return 0.0
        const = meta.get("constant")
        if const is not None and const is not False:
            return 0.0
        if meta.get("source") == "weight":
            return 0.0
    if tid.startswith("param::"):
        return 0.0
    return 1.0


def _pow_scalar_exponent(op: Dict[str, Any]) -> Optional[float]:
    attrs = op.get("attributes") or {}
    p = attrs.get("exponent")
    if isinstance(p, (int, float)) and not isinstance(p, bool):
        return float(p)
    args = attrs.get("args")
    if isinstance(args, (list, tuple)) and len(args) > 1:
        arg1 = args[1]
        if isinstance(arg1, dict) and arg1.get("type") == "scalar":
            val = arg1.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
        elif isinstance(arg1, (int, float)) and not isinstance(arg1, bool):
            return float(arg1)
    return None


def _mul_is_self_square(op: Dict[str, Any], ins: list) -> bool:
    if len(ins) != 1:
        return False
    args = (op.get("attributes") or {}).get("args")
    if not isinstance(args, (list, tuple)):
        return False
    tensor_args = [a for a in args if isinstance(a, dict) and a.get("type") == "tensor"]
    return len(tensor_args) >= 2


def _product_degree(factors: list) -> float:
    r = sum(factors)
    if any(x < 0.0 for x in factors) and any(x > 0.0 for x in factors):
        r = max(1.0, r)
    return r


def _combine_added(added: float, prod: float) -> float:
    terms = [x for x in (added, prod) if x != 0.0]
    return max(terms) if terms else 0.0


def op_degrees(dag: Dict[str, Any]) -> Dict[str, float]:
    """Signed scaling degree of every op in ``dag``, walked in execution order.

    An input amplitude variation by factor M scales a degree-d output by M**d.
    Signed propagation lets hand-written normalizations (e.g.
    ``x * rsqrt(mean(x**2))`` or ``x / sqrt(mean(x**2))``) cancel back to
    degree 1 instead of inflating downstream thresholds. Returned degrees are
    capped above at ``_MAX_OP_DEGREE`` (4.0)."""
    ops = (dag or {}).get("ops") or {}
    tensors = (dag or {}).get("tensors") or {}
    order = (dag or {}).get("execution_order") or list(ops)
    tensor_deg: Dict[str, float] = {}
    degrees: Dict[str, float] = {}

    def _deg_of(tid: str) -> float:
        if tid in tensor_deg:
            return tensor_deg[tid]
        return _leaf_degree(tid, tensors)

    for uid in order:
        op = ops.get(uid)
        if op is None:
            continue
        name = _bare_op_name(op.get("op_type", ""))
        ins = [_deg_of(tid) for tid in (op.get("input_tensor_ids") or ())]

        if name in _BOUNDED_OPS:
            r = 0.0
        elif name in _NORM_AND_ATTENTION_OPS:
            r = 1.0
        elif name in _FIXED_EXPONENT_OPS:
            base = ins[0] if ins else 1.0
            r = base * _FIXED_EXPONENT_OPS[name]
        elif name == "pow":
            base = ins[0] if ins else 1.0
            exp = _pow_scalar_exponent(op)
            r = base * exp if exp is not None else base
        elif name == "mul":
            factors = [ins[0], ins[0]] if _mul_is_self_square(op, ins) else ins
            r = _product_degree(factors)
        elif name == "div":
            a = ins[0] if ins else 1.0
            b = ins[1] if len(ins) > 1 else 0.0
            r = a - b
            if a > 0.0 and b > 0.0:
                r = max(1.0, r)
        elif name in _ADD_AND_PRODUCT_OPS:
            if len(ins) >= 2:
                r = _combine_added(ins[0], _product_degree(ins[1:3]))
            else:
                r = ins[0] if ins else 0.0
        elif name in _PURE_PRODUCT_OPS:
            r = _product_degree(ins[:2])
        elif name in _BIASED_PROJECTION_OPS or name.startswith("conv"):
            prod = _product_degree(ins[:2])
            r = _combine_added(ins[2], prod) if len(ins) > 2 else prod
        else:
            dyn = [x for x in ins if x != 0.0]
            r = max(dyn) if dyn else 0.0

        r_internal = max(-_INTERNAL_DEGREE_CAP, min(_INTERNAL_DEGREE_CAP, r))
        for tid in op.get("output_tensor_ids") or ():
            tensor_deg[tid] = r_internal
        degrees[uid] = min(r_internal, _MAX_OP_DEGREE)
    return degrees


def islands_from_calibration(dag: Dict[str, Any], max_abs: Dict[str, float],
                             bound: float) -> FrozenSet[str]:
    """op_uids to compute AND store in fp32 under the contract.

    Walks the graph in execution order. Each op's threshold scales with its
    graph degree so a headroom factor M = 65504 / bound on inputs maps to a
    threshold ``bound / M**(max(1, deg) - 1)`` (unchanged for deg <= 1, bf16,
    fp32, or headroom_bits == 0). A tensor is over range when its producer's
    recorded magnitude exceeds its threshold; a metadata op with an over-range
    input passes that state to its outputs even when it was not itself
    recorded. A compute op is pinned when its own output exceeds its threshold,
    when any input it reads is over range (casting that input to the compute
    dtype would overflow before the op even runs), or when a floating/unknown-
    dtype compute op has no observation in max_abs."""
    ops = dag.get("ops") or {}
    tensors = dag.get("tensors") or {}
    order = dag.get("execution_order") or list(ops)
    fp16_max = _FINITE_MAX["float16"]
    margin = (fp16_max / bound) if 0.0 < bound <= fp16_max else 1.0
    degrees = op_degrees(dag)
    over: set = set()
    pinned: set = set()
    for uid in order:
        op = ops.get(uid)
        if op is None:
            continue
        op_type = op.get("op_type", "")
        outs = op.get("output_tensor_ids") or []
        ins = op.get("input_tensor_ids") or []
        reads_over = any(t in over for t in ins)
        unobserved = uid not in max_abs and has_floating_output(outs, tensors)
        deg = degrees.get(uid, 1.0)
        bound_uid = bound / (margin ** (max(1.0, deg) - 1.0)) if margin != 1.0 else bound
        own = _exceeds(max_abs.get(uid), bound_uid)
        if own or (reads_over and not pinnable(op_type)):
            over.update(outs)
        if pinnable(op_type) and (own or reads_over or unobserved):
            pinned.add(uid)
    pinned.update(fp32_contract_op_uids(dag))
    return frozenset(pinned)


def graph_signature(dag: Dict[str, Any]) -> str:
    """Identity of the built graph the record was measured on: execution
    order and op types. Values, shapes and weights do not take part - a
    record follows the build, not the request."""
    ops = dag.get("ops") or {}
    h = hashlib.sha256()
    for uid in dag.get("execution_order") or list(ops):
        h.update(uid.encode())
        h.update(b"|")
        h.update(str((ops.get(uid) or {}).get("op_type", "")).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# The observer
# ---------------------------------------------------------------------------

class RangeCensus:
    """Per-op largest finite |out| accumulated on device while a sequence runs,
    and whether the op ever produced a non-finite value.

    ``observe`` costs a few device kernels per floating output and no host
    synchronisation; ``finalize`` reads the accumulators back once. Integer
    outputs, empty tensors and non-tensor results are not recorded."""

    def __init__(self) -> None:
        self._acc: Dict[str, Any] = {}       # largest finite magnitude
        self._nonfinite: Dict[str, Any] = {}  # any non-finite value seen
        self._acc_host: Dict[str, float] = {}         # outputs measured on the host (`observe_host`)
        self._nonfinite_host: Dict[str, bool] = {}
        self.passes = 0
        self.decode_steps = 0      # the passes that were one decode step of an autoregressive flow
        self.settled = False       # its measurement may end: a pass observed no op the census had not seen (`settle`)
        self.added = False         # the last pass observed an op the passes before it had not
        self._seen = 0             # ops observed when the last pass ended
        self.stimulus: Dict[str, Any] = {}   # the measuring request's fields (`measure_request`)
        self.dag: Optional[Dict[str, Any]] = None
        self.signature: Optional[str] = None

    def bind(self, dag: Dict[str, Any]) -> None:
        """Bind the census to the graph at the point the precision contract
        is resolved - and freeze the graph signature THERE: the executor
        rewrites its graph afterwards (attention rescale normalisation,
        expert fusion), and the record must carry the identity the next
        load compares against, not the identity of the rewritten graph."""
        self.dag = dag
        self.signature = graph_signature(dag)

    def observe_host(self, op_uid: str, magnitude: float, nonfinite: bool) -> None:
        """An output measured on the host by the branch that ran it (the Triton branch's census,
        `triton/range_census.observe`): its largest finite |x| and whether it held a non-finite value."""
        prev = self._acc_host.get(op_uid)
        self._acc_host[op_uid] = magnitude if prev is None else max(prev, magnitude)
        self._nonfinite_host[op_uid] = self._nonfinite_host.get(op_uid, False) or nonfinite

    def observe(self, op_uid: str, result: Any) -> None:
        """An output of the PyTorch branch, measured on its device by that branch
        (`neurobrix.pytorch.core.dtype.calibration`): a result that holds no torch
        tensor is not recorded here (the Triton branch reports through `observe_host`)."""
        if branch_door.chosen() == "triton":
            return
        measure = branch_door.module("core", "dtype.calibration", mode="compiled")
        m = measure.magnitude(result)
        if m is None:
            return
        mx, nf = m
        acc = self._acc.get(op_uid)
        if acc is None:
            self._acc[op_uid] = mx.clone()
            self._nonfinite[op_uid] = nf.clone()
        else:
            measure.accumulate(acc, self._nonfinite[op_uid], mx, nf)

    def pass_done(self, decode: bool = False) -> None:
        """One pass of the component ended. `decode`: the pass was one decode step of an autoregressive flow;
        the first decode step that observed no op the census had not seen before it settles the census
        (`settled`): every op the request runs has been seen, and a model run's measurement may end there
        (`settle`, which also settles a component outside the decode step). A calibration ignores it and
        measures the whole request."""
        self.passes += 1
        seen = len(self._acc.keys() | self._acc_host.keys())
        self.added = seen != self._seen
        if decode:
            self.decode_steps += 1
            self.settled = self.settled or not self.added
        self._seen = seen

    def discard(self) -> None:
        """Forget what was observed; the binding (graph and signature) stays."""
        self._acc, self._nonfinite, self._acc_host, self._nonfinite_host = {}, {}, {}, {}
        self.passes = self.decode_steps = self._seen = 0
        self.settled = self.added = False

    def finalize(self) -> Dict[str, float]:
        """Largest finite magnitude per op (one host read per op)."""
        out = {uid: float(acc.item()) for uid, acc in self._acc.items()}
        for uid, m in self._acc_host.items():
            out[uid] = max(out[uid], m) if uid in out else m
        return out

    def non_finite_ops(self) -> list:
        seen = {uid for uid, f in self._nonfinite.items() if bool(f.item())}
        seen |= {uid for uid, f in self._nonfinite_host.items() if f}
        return sorted(seen)


# Process-wide calibration session: {(container, component_name): RangeCensus}. None when
# no calibration runs - the sequences' op loops read it once per run. A census belongs to
# one container and one of its components: two models served in one process commonly share
# component names (transformer, text_encoder, vae), each keeps its own. The container is the
# extracted container's cache path, the one the engine reads the container's own record and
# names the store record by (`precision_contract.registry_model_name`); a census site that
# does not hold it reads the container whose work runs (`container_scope`). Two ways in:
# `neurobrix calibrate` measures every component that asks (`begin_calibration`, `_EVERY`);
# a model run measures only the components it enrolled because they have no usable record
# (`enroll`; written by `write_measured` when the census settles, `settle`, else at the end of
# the request, `take_enrolled`).
_ACTIVE: Optional[Dict[Tuple[Optional[str], str], RangeCensus]] = None
_EVERY = False
# The containers whose measuring request has run a decode step (`request_decodes`): a component they measure
# outside the decode step settles at its first pass that adds no op (`settle`). The mark belongs to the request:
# it stays when the last component measured so far settles, a later stage of the request enrols its own when its
# weights load, and it leaves with the request (`take_enrolled`).
_DECODING: set = set()
_CONTAINER: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("nbx_census_container", default=None)
# The stimulus of the request whose unit runs now (`container_scope`), for a census `enroll` installs inside it: an
# engine whose resolve site runs inside the request, not before it, enrolls there. Held per unit, never per container:
# two requests interleaved on one container each name their own, and nothing outlives the unit that set it.
_STIMULUS: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar("nbx_census_stimulus", default=None)
_UNMEASURED: contextvars.ContextVar[bool] = contextvars.ContextVar("nbx_unmeasured_request", default=False)


@contextlib.contextmanager
def container_scope(container: Optional[str], stimulus: Optional[Dict[str, Any]] = None):
    """The work inside belongs to `container` (an extracted container's cache path): a census site
    that names only its component reads that container's census. The runtime executor enters it
    around its setup and around each unit of a request; `stimulus` is that request's own (the dict
    its start fills, `stimulus_of_inputs`), named by a census `enroll` installs inside the unit."""
    token = _CONTAINER.set(container)
    s_token = _STIMULUS.set(stimulus)
    try:
        yield
    finally:
        _STIMULUS.reset(s_token)
        _CONTAINER.reset(token)


@contextlib.contextmanager
def unmeasured_request():
    """The request inside measures nothing (a serving daemon's warmup request): what its run
    observed is dropped at its end and the components stay enrolled for the next request."""
    token = _UNMEASURED.set(True)
    try:
        yield
    finally:
        _UNMEASURED.reset(token)


def request_measures() -> bool:
    """False inside `unmeasured_request`."""
    return not _UNMEASURED.get()


def _norm_container(container: Any) -> Optional[str]:
    return str(container) if container is not None else None


def _key(component_name: str, container: Optional[str]) -> Tuple[Optional[str], str]:
    c = container if container is not None else _CONTAINER.get()
    return (_norm_container(c), component_name)


def begin_calibration() -> Dict[Tuple[Optional[str], str], RangeCensus]:
    global _ACTIVE, _EVERY
    _ACTIVE, _EVERY = {}, True
    return _ACTIVE


def end_calibration() -> Optional[Dict[Tuple[Optional[str], str], RangeCensus]]:
    global _ACTIVE, _EVERY
    session, _ACTIVE, _EVERY = _ACTIVE, None, False
    return session


def calibrating() -> bool:
    """Whether `neurobrix calibrate`'s reference run is under way: every component on the conservative path."""
    return _EVERY


def active_census(component_name: Optional[str], container: Optional[str] = None) -> Optional[RangeCensus]:
    """The census of one component of `container` (default: the container whose work runs,
    `container_scope`) while a calibration is active, or while a model run measures that
    component (`enroll`), else None."""
    if _ACTIVE is None or not component_name:
        return None
    key = _key(component_name, container)
    census = _ACTIVE.get(key)
    if census is None and _EVERY:
        census = _ACTIVE[key] = RangeCensus()
    return census


def current_census(component_name: Optional[str], container: Optional[str] = None) -> Optional[RangeCensus]:
    """Return the currently registered `RangeCensus` for `(container, component_name)` without installing one,
    or None when none is registered."""
    if _ACTIVE is None or not component_name:
        return None
    return _ACTIVE.get(_key(component_name, container))


def census_exists(component_name: Optional[str], container: Optional[str] = None) -> bool:
    """Whether `active_census` would return a census for this component of `container` (default: the container whose
    work runs, `container_scope`), read without installing one: a calibration measures every component, an enrolled
    run only its own. A plan or a fusion gate asks it; the run's resolve site (`active_census`) installs the census."""
    if _ACTIVE is None or not component_name:
        return False
    return _EVERY or _key(component_name, container) in _ACTIVE


def enroll(container: Optional[str], component_name: str, dag: Dict[str, Any]) -> bool:
    """A model run measures `component_name`'s record of `container` on its own conservative run:
    the census a calibration installs, for this component only, bound to `dag`. False when nothing
    is newly enrolled: a calibration is running (it measures every component and writes them
    itself), or this component of this container is enrolled already."""
    global _ACTIVE
    if _EVERY:
        return False
    if _ACTIVE is None:
        _ACTIVE = {}
    key = _key(component_name, container)
    if key in _ACTIVE:
        return False
    census = _ACTIVE[key] = RangeCensus()
    census.bind(dag)
    census.stimulus = dict(_STIMULUS.get() or {})       # enrolled inside a request's unit: it names that request
    return True


def measuring() -> bool:
    """A model run measures at least one component (`enroll`) and no calibration is running."""
    return _ACTIVE is not None and not _EVERY


def decoding() -> bool:
    """A request that may measure has run a decode step and has not ended (`request_decodes`, `take_enrolled`)."""
    return bool(_DECODING)


def _release(keys) -> None:
    """The censuses at `keys` leave the session (their measurement ended); an empty session is no session. That the
    request decodes stays known until the request ends (`_DECODING`, `take_enrolled`)."""
    global _ACTIVE
    for key in keys:
        del _ACTIVE[key]
    if not _ACTIVE:
        _ACTIVE = None


def take_enrolled(container: Optional[str]) -> Dict[str, RangeCensus]:
    """The censuses a model run enrolled for `container`, by component, removed from the session
    (their measurement ends here); {} when there is none. Inside `unmeasured_request` nothing is
    taken: the censuses are emptied of what that request observed and stay enrolled. The request ends
    here: `container` no longer decodes, whether it still measured a component or not."""
    norm = _norm_container(container)
    _DECODING.discard(norm)
    if _EVERY or _ACTIVE is None:
        return {}
    mine = {key: census for key, census in _ACTIVE.items() if key[0] == norm}
    if not request_measures():
        for census in mine.values():
            census.discard()
        return {}
    _release(mine)
    return {component: census for (_, component), census in mine.items()}


def measure_request(container: Optional[str], stimulus: Dict[str, Any]) -> None:
    """The request now running on `container` is the one its enrolled censuses measure: the stimulus
    their records will name."""
    if _EVERY or _ACTIVE is None:
        return
    norm = _norm_container(container)
    for key, census in _ACTIVE.items():
        if key[0] == norm:
            census.stimulus = dict(stimulus)


def request_decodes(container: Optional[str] = None) -> None:
    """A decode step of the request now running on `container` (default: the container whose work
    runs, `container_scope`) has run, in a request that may measure: from here to its end a component it
    measures outside the decode step settles at its first pass that adds no op (`settle`), also one enrolled
    after this step (a speech stage loads after a text decoder that has its record already)."""
    if not _EVERY and request_measures():
        _DECODING.add(_key("", container)[0])


def settle(container: Optional[str], component_name: str, engine: str) -> bool:
    """A model run's census of `component_name` whose measurement may end on its last pass: a decode
    step that observed no op the census had not seen (`RangeCensus.settled`), or - once its request
    decodes (`request_decodes`) - any later pass of a component outside the decode step that observed
    none. Its record is written now and its measurement ends (the component leaves the session); the
    rest of the request runs as an unmeasured run does, so the number of passes measured no longer
    grows with the request's length. False when nothing settled, inside a request that measures
    nothing (`unmeasured_request`), and while a calibration runs (it measures whole requests)."""
    if _EVERY or _ACTIVE is None or not request_measures():
        return False
    key = _key(component_name, container)
    census = _ACTIVE.get(key)
    if census is None:
        return False
    if not census.settled:
        if key[0] not in _DECODING or census.passes < 2 or census.added:
            return False
        census.settled = True
    _release([key])
    write_measured(key[0], component_name, census, engine)
    return True


def end_of_run(census: Optional[RangeCensus], container: Optional[str], component_name: str, engine: str,
               decode_step: bool, pass_done: bool = False) -> bool:
    """One run of `component_name` on `container` ended with `census` bound to it (None: not observed). An
    op-by-op run counts its pass (`pass_done`, `RangeCensus.pass_done`); a decode step marks its request as decoding
    (`request_decodes`) whether this component is measured or not; and while a model run measures, an observed census
    whose measurement may end on this run is written (`settle`). True when it settled: the census left the session, the
    component's next run binds none."""
    if pass_done and census is not None:
        census.pass_done(decode=decode_step)
    if decode_step:
        request_decodes(container)
    if not measuring():
        return False
    return census is not None and settle(container, component_name, engine)


def measured_passes() -> Dict[str, int]:
    """{component: passes so far} of the censuses the request now running on the container whose work runs
    measures; {} when it measures nothing (no component enrolled, a
    calibration running, or `unmeasured_request`). The mark a flow takes before a measuring prefix
    (`measured_since`, `end_measurement`)."""
    if _EVERY or _ACTIVE is None or not request_measures():
        return {}
    owner = _key("", None)[0]
    return {component: census.passes for (c, component), census in _ACTIVE.items() if c == owner}


def measured_since(before: Dict[str, int], container: Optional[str] = None) -> Dict[str, RangeCensus]:
    """The censuses of `before` that ran a pass since it was taken and are still measured (unsettled)."""
    if _ACTIVE is None:
        return {}
    owner = _key("", container)[0]
    out = {}
    for component, passes in before.items():
        census = _ACTIVE.get((owner, component))
        if census is not None and census.passes > passes:
            out[component] = census
    return out


def end_measurement(before: Dict[str, int], engine: str) -> None:
    """The measurement of every census of `before` that ran since it was taken ends now, settled or not:
    its record is written (`write_measured`) and the component leaves the session, so the rest of the
    request runs it as an unmeasured run does. A census that did not run since keeps measuring."""
    owner = _key("", None)[0]
    ended = measured_since(before, owner)
    if not ended:
        return
    _release([(owner, component) for component in ended])
    for component, census in ended.items():
        write_measured(owner, component, census, engine)


def end_component_measurement(container: Optional[str], component_name: str, engine: str, *,
                              short: bool = False) -> Optional["CalibrationRecord"]:
    """Close measurement for one enrolled component (`component_name` of `container`), remove it from the
    active session, and write its record (`short=True` marks a short diffusion measurement). Returns the
    written CalibrationRecord, or None when nothing was enrolled or observed."""
    if _EVERY or _ACTIVE is None or not request_measures():
        return None
    key = _key(component_name, container)
    census = _ACTIVE.get(key)
    if census is None:
        return None
    _release([key])
    return write_measured(key[0], component_name, census, engine, short=short)


def discard_component_measurement(container: Optional[str], component_name: str) -> None:
    """Remove one enrolled component census from the active session without writing a record."""
    if _EVERY or _ACTIVE is None:
        return
    key = _key(component_name, container)
    if key in _ACTIVE:
        _release([key])


def merge_component_measurement(container: Optional[str], component_name: str, engine: str) -> Optional["CalibrationRecord"]:
    """Close a conservative retry census for `component_name` and merge it into the stored record by per-op
    max(`max_abs`), union(`non_finite`), and summed `passes`/`decode_steps`. Writes atomically and returns
    the updated record."""
    if _EVERY or _ACTIVE is None or not request_measures():
        return None
    key = _key(component_name, container)
    census = _ACTIVE.get(key)
    if census is None:
        return None
    _release([key])
    from neurobrix.core.runtime.precision_contract import registry_model_name
    model_name = registry_model_name(key[0])
    new_rec = record_of(model_name, component_name, census, stimulus=census.stimulus, engine=engine, short=True)
    if new_rec is None or new_rec.observed_nothing():
        return None
    side = branch_door.side_of(engine)
    path = store_path(model_name, component_name, side)
    old_rec = CalibrationRecord.load(path) if path.exists() else None
    if old_rec is not None and old_rec.graph_signature == new_rec.graph_signature:
        merged_max = dict(old_rec.max_abs)
        for uid, val in new_rec.max_abs.items():
            prev = merged_max.get(uid)
            merged_max[uid] = val if prev is None else max(prev, val)
        merged = CalibrationRecord(
            model_name=old_rec.model_name,
            component=old_rec.component,
            graph_signature=old_rec.graph_signature,
            max_abs=merged_max,
            stimulus=dict(old_rec.stimulus or new_rec.stimulus),
            passes=old_rec.passes + new_rec.passes,
            decode_steps=old_rec.decode_steps + new_rec.decode_steps,
            reference=old_rec.reference or new_rec.reference,
            engine_version=new_rec.engine_version or old_rec.engine_version,
            created_at=new_rec.created_at,
            non_finite=sorted(set(old_rec.non_finite) | set(new_rec.non_finite)),
            timing=dict(old_rec.timing),
            prefer=dict(old_rec.prefer),
            short=bool(old_rec.short),
        )
    else:
        merged = new_rec
    try:
        merged.save(path)
    except OSError as exc:
        _log.warning(f"[DtypeEngine] {component_name}: merged precision record could not be written to "
                     f"{path} ({type(exc).__name__}: {exc})")
        return None
    return merged


def write_measured(container: Optional[str], component_name: str, census: RangeCensus, engine: str, *,
                   short: bool = False) -> Optional["CalibrationRecord"]:
    """A model run's measured record of `component_name`, written to the `engine` branch's part of the engine store by the builder
    `neurobrix calibrate` uses (`record_of`), its request's fields as the stimulus; the next load reads it.
    A census that observed no op is a gap of the census: said by name, nothing written, the next run
    measures again. A store that cannot be written is said by name and the run goes on."""
    from neurobrix.core.runtime.precision_contract import registry_model_name
    model_name = registry_model_name(container)
    record = record_of(model_name, component_name, census, stimulus=census.stimulus, engine=engine, short=short)
    if record is None:
        return None
    if record.observed_nothing():
        _log.warning(f"[DtypeEngine] {model_name}/{component_name}: the census could not see this component's "
                     f"run ({record.passes} pass(es), no op observed) - no precision record written; the next run "
                     f"measures it again")
        return None
    path = store_path(model_name, component_name, branch_door.side_of(engine))
    try:
        record.save(path)
    except OSError as exc:
        _log.warning(f"[DtypeEngine] {component_name}: the precision record this run measured could not be "
                     f"written to {path} ({type(exc).__name__}: {exc}) - the next run measures again")
        return None
    _log.info(f"[DtypeEngine] {component_name}: precision record measured ({len(record.max_abs)} op(s), "
              f"{record.passes} pass(es), {census.decode_steps} decode step(s)"
              f"{', short' if short else ''}"
              f"{', settled' if census.settled else ''}) and written -> {path}; the next load reads it")
    return record


# The request fields that describe the stimulus in a record; file inputs by
# basename only, so a record never carries a local path.
STIMULUS_FIELDS = ("prompt", "audio", "input_image", "input_video", "reference_audio", "reference_text",
                   "reference_image", "steps", "cfg", "height", "width", "seed",
                   "max_tokens", "num_frames", "fps", "mode", "speaker", "no_voice", "temperature")
FILE_FIELDS = ("audio", "input_image", "input_video", "reference_audio", "reference_image")
# The engine input (`global.<name>`) each request field travels as, where the names differ.
_ENGINE_INPUT_FIELD = {"audio_path": "audio", "num_inference_steps": "steps", "guidance_scale": "cfg"}


def stimulus_of(fields: Dict[str, Any]) -> Dict[str, Any]:
    """The stimulus a record names: the request fields of `fields` that are set."""
    out = {}
    for k in STIMULUS_FIELDS:
        v = fields.get(k)
        if v is None:
            continue
        if k in FILE_FIELDS:
            v = [os.path.basename(str(one)) for one in v] if isinstance(v, (list, tuple)) else os.path.basename(str(v))
        out[k] = v
    return out


def stimulus_of_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The stimulus of a request as the engine receives it (`global.<name>` inputs): the same
    fields as `neurobrix calibrate` records, plain values and lists of texts only (an array input is not named)."""
    fields = {}
    for key, v in (inputs or {}).items():
        texts = isinstance(v, (list, tuple)) and all(isinstance(one, str) for one in v)
        if not key.startswith("global.") or not (texts or isinstance(v, (str, int, float, bool))):
            continue
        name = key[len("global."):]
        fields[_ENGINE_INPUT_FIELD.get(name, name)] = v
    return stimulus_of(fields)


def record_of(model_name: str, component: str, census: "RangeCensus", *, stimulus: Dict[str, Any],
              engine: str, short: bool = False) -> Optional["CalibrationRecord"]:
    """The record a census measured on the `engine` reference path, None when the census never
    bound to a graph. The one builder `neurobrix calibrate` and a measuring model run share."""
    if census.dag is None:
        return None
    from neurobrix.core.config.loader import get_precision_calibration_policy
    reference = str(get_precision_calibration_policy()["reference"]) + ("" if engine == "compiled" else f":{engine}")
    return CalibrationRecord.build(model_name, component, census.dag, census.finalize(),
                                   stimulus=stimulus, passes=census.passes, decode_steps=census.decode_steps,
                                   reference=reference,
                                   non_finite=census.non_finite_ops(), graph_signature=census.signature,
                                   short=short)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

@dataclass
class CalibrationRecord:
    model_name: str
    component: str
    graph_signature: str
    max_abs: Dict[str, float]
    stimulus: Dict[str, Any] = field(default_factory=dict)
    passes: int = 0
    decode_steps: int = 0       # the passes that were one decode step of an autoregressive flow (`RangeCensus.pass_done`)
    reference: str = "conservative"
    engine_version: str = ""
    created_at: str = ""
    non_finite: list = field(default_factory=list)   # ops that produced ±inf / NaN on the reference
    timing: Dict[str, Any] = field(default_factory=dict)   # per arch: {conservative_s, calibrated_s, identical}
    prefer: Dict[str, str] = field(default_factory=dict)   # per arch: "conservative" when the record only costs
    short: bool = False                                    # measured via short diffusion activation probe

    @classmethod
    def build(cls, model_name: str, component: str, dag: Dict[str, Any],
              max_abs: Dict[str, float], *, stimulus: Dict[str, Any], passes: int,
              reference: str, decode_steps: int = 0, non_finite: Optional[list] = None,
              graph_signature: Optional[str] = None, short: bool = False) -> "CalibrationRecord":
        try:
            from neurobrix import __version__ as engine_version
        except Exception:  # pragma: no cover - version module absent in a bare checkout
            engine_version = ""
        return cls(model_name=model_name, component=component,
                   graph_signature=graph_signature or globals()["graph_signature"](dag),
                   max_abs=dict(max_abs),
                   stimulus=dict(stimulus), passes=int(passes), decode_steps=int(decode_steps),
                   reference=reference, engine_version=str(engine_version),
                   created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   non_finite=sorted(non_finite or []), short=bool(short))

    def observed_nothing(self) -> bool:
        """The census saw no op of the component (it ran on a path the census does not see, or did
        not run): the record carries no information."""
        return self.passes < 1 or not self.max_abs

    def matches(self, dag: Dict[str, Any]) -> bool:
        return self.graph_signature == graph_signature(dag)

    def to_dict(self) -> Dict[str, Any]:
        return {"format": FORMAT, "model_name": self.model_name, "component": self.component,
                "graph_signature": self.graph_signature, "stimulus": self.stimulus,
                "passes": self.passes, "decode_steps": self.decode_steps, "reference": self.reference,
                "engine_version": self.engine_version, "created_at": self.created_at,
                "non_finite": list(self.non_finite), "timing": dict(self.timing),
                "prefer": dict(self.prefer), "short": bool(self.short), "max_abs": self.max_abs}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CalibrationRecord":
        if d.get("format") != FORMAT:
            raise ValueError(f"precision calibration: unknown record format {d.get('format')!r}")
        return cls(model_name=d["model_name"], component=d["component"],
                   graph_signature=d["graph_signature"],
                   max_abs={k: float(v) for k, v in (d.get("max_abs") or {}).items()},
                   stimulus=dict(d.get("stimulus") or {}), passes=int(d.get("passes") or 0),
                   decode_steps=int(d.get("decode_steps") or 0), reference=str(d.get("reference") or ""),
                   engine_version=str(d.get("engine_version") or ""),
                   created_at=str(d.get("created_at") or ""),
                   non_finite=list(d.get("non_finite") or []),
                   timing=dict(d.get("timing") or {}), prefer=dict(d.get("prefer") or {}),
                   short=bool(d.get("short", False)))

    def save(self, path: Path) -> None:
        """Written whole or not at all (`write_whole`)."""
        write_whole(Path(path), json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: Path) -> "CalibrationRecord":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def write_whole(path: Path, text: str) -> None:
    """`text` written to `path` whole or not at all: a temporary file of its own beside `path` (two processes measuring
    the same model never share one), moved over `path` in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def store_dir(model_name: str, branch: Optional[str] = None) -> Path:
    """`model_name`'s records measured by `branch` (None: the branch this process runs, `branch_door.side()`):
    `.cache/<branch>/calibration/<model>/`, in the branch's own part of the work cache. A branch never opens the other's
    (RED_LINES A.3); a record kept where an engine before this layout kept it (`calibration/<model>/...` at the home's
    root) is not read: the next run measures it again."""
    return branch_cache(branch, under=STORE_ROOT) / "calibration" / model_name


def store_path(model_name: str, component: str, branch: Optional[str] = None) -> Path:
    return store_dir(model_name, branch) / f"{component}.json"


def load_record(model_name: Optional[str], component: str) -> Optional[CalibrationRecord]:
    """The component's record from the engine store, the part of the branch this process runs (`store_dir`); None
    when there is none. A record that EXISTS but cannot be read raises - a silent None
    would put the component on the conservative path without a word."""
    if not model_name:
        return None
    p = store_path(model_name, component)
    if not p.exists():
        return None
    return CalibrationRecord.load(p)


_ARCH_KEY_CACHE: Dict[str, str] = {}


def hardware_arch_key() -> Optional[str]:
    """Canonical `<vendor>-<architecture>` key from the active Prism hardware profile, cached per process."""
    hw_id = branch_door.module("prism", "autodetect").ACTIVE_HARDWARE_ID
    if not hw_id:
        return None
    cached = _ARCH_KEY_CACHE.get(hw_id)
    if cached is not None:
        return cached
    profile = branch_door.module("prism", "loader").load_profile(hw_id)
    for dev in profile.devices:
        if dev.architecture:
            key = f"{dev.brand.value}-{dev.architecture}"
            _ARCH_KEY_CACHE[hw_id] = key
            return key
    return None
