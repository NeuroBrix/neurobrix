"""The PyTorch branch's half of the graph executor (`core/runtime/graph_executor.py`): every piece of the executor
that calls torch, for the compiled and sequential modes.

Contract. Each executor function here is a method of `GraphExecutor` written where its library is: its first
parameter `self` is the executor, and the common executor calls it through the branch door with its own mode
(`GraphExecutor._torch_side`), which refuses a Triton mode by name - a Triton run never reaches this module. The
module-level functions (`reset_cuda_peak`, `process_peak_reserved`, `held_line`, `host_array`, `is_torch_value`, `value_fingerprint`) are the run's
device-peak bookkeeping and the load line's figures, read by the PyTorch strategies and the run command. Every body
is the one the common executor held, unchanged: the same ops, in the same order, at the same dtypes.

The PyTorch run, in order: `run` (under `torch.inference_mode`) -> the executor's `_prepare_execution` /
`_execute_all_ops` (compiled: `compile_execution_sequence`; sequential: `execute_native_op` per op, `check_nan_inf`
after it, `execute_moe_fused` for a fused MoE op, `dump_tids` on request) -> `_gather_outputs`.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from neurobrix.core import device_utils as _device_utils
from neurobrix.core.runtime.host_held import decoded_constant
from neurobrix.core.runtime.op_execution import OpExecution
from neurobrix.pytorch.core.dtype import config as _dtype_config, engine as _dtype_engine
from neurobrix.pytorch.core.io import constants_file as _constants_file
from neurobrix.pytorch.core.runtime import card_handoff as _card_handoff
from neurobrix.pytorch.core.runtime.graph.tensor_resolver import TensorResolver

_log = logging.getLogger(__name__)

#: the most each card held (torch's reserved bytes) before a component's reset of the peak counter: the RUN's peak is
#: the max of these and the counter's last reading (`process_peak_reserved`)
RESERVED_PEAK_BEFORE_RESET: Dict[int, int] = {}


# =========================================================================
# The run's device peak and the load line
# =========================================================================

def reset_cuda_peak(device) -> None:
    """Restart CUDA's peak counter once a compiled component is loaded: its release then states the component's own
    worst op (a whole-component plan prints no segment line). The counter's reading so far is kept first: the run's
    [Peak] line read only the LAST component's peak (Flex.1-alpha native: 792 MB said, 12 466 MB held by its
    transformer, the lot gate's registers, 2026-10-27)."""
    got = _device_utils.device_reset_peak(str(device or "") or None)       # None: the allocator keeps no peak (MPS, the CPU)
    if got is not None:
        idx, peak = got
        RESERVED_PEAK_BEFORE_RESET[idx] = max(RESERVED_PEAK_BEFORE_RESET.get(idx, 0), peak)


def process_peak_reserved(idx: int) -> int:
    """The most card `idx` held (torch's reserved bytes) over the whole process, across the components' resets."""
    return max(RESERVED_PEAK_BEFORE_RESET.get(idx, 0), int(torch.cuda.max_memory_reserved(idx)))


def held_line(loaded, device) -> str:
    """What a compiled load holds, said beside its load line: the loaded tensors' bytes (each storage once), how
    many sit on the HOST rather than the device, and the device allocator's own figures (CUDA allocated /
    reserved, MPS allocated / driver). Apple silicon's unified overruns (2026-10-14): each loaded bf16 piece cost ~2x its
    stored bytes, and nothing the run printed could tell a host copy, allocator overhead or a wider dtype apart."""
    seen, nbytes, on_host, n = set(), 0, 0, 0
    for t in (loaded or {}).values():
        if not isinstance(t, torch.Tensor):
            if hasattr(t, "nbytes_total"):
                n += 1
                nbytes += int(t.nbytes_total())
            continue
        n += 1
        if t.device.type == "cpu":
            on_host += 1
        try:
            key = (t.device.type, t.untyped_storage().data_ptr())
        except Exception:
            key = (t.device.type, id(t))
        if key in seen:
            continue
        seen.add(key)
        nbytes += t.untyped_storage().nbytes() if hasattr(t, "untyped_storage") else t.numel() * t.element_size()
    f = _device_utils.device_allocator_figures(str(device or "") or None)
    alloc = ""
    if "allocated_mb" in f:
        held = (f"reserved {f['reserved_mb']:.0f} MB" if "reserved_mb" in f else f"driver {f['driver_mb']:.0f} MB")
        alloc = f"; device allocated {f['allocated_mb']:.0f} MB, {held}"
    return f"{n} tensors, {nbytes / 2**20:.0f} MB, {on_host} on the host{alloc}"


def host_array(t) -> np.ndarray:
    """A torch tensor as a host numpy array (NBX_SAVE_INPUTS): detached, on the host, bfloat16 widened to float32
    (numpy has no bfloat16)."""
    arr = t.detach().cpu()
    if arr.dtype == torch.bfloat16:
        arr = arr.float()
    return arr.numpy()


# =========================================================================
# Load: the compute dtype, computed buffers, constants, the compiled sequence
# =========================================================================

def placement_torch_dtype(self):
    """The dtype this component computes in and holds its data in: the plan's dtype on a card, fp32 on a host
    placement - one decision (`compute_dtype_for_placement`) read by the dtype engine, the weight loader, the
    resolver's leaf alignment, the input and constant conversions, and the compiled sequence alike, so a host-placed
    component never meets operands of two dtypes."""
    compute_dtype = _dtype_config.get_torch_dtype(self.dtype)
    return _dtype_engine.compute_dtype_for_placement(getattr(self, "device", ""), compute_dtype)


def stored_dtypes(self, shape_of, seams) -> Dict[str, torch.dtype]:
    """`GraphExecutor.stored_dtypes` on this branch: of the DtypeEngine this executor runs with."""
    if "_unpinned" not in self.__dict__:       # before the plan pins an op
        self._unpinned = (copy.deepcopy(self._dag), self._dtype_engine.precision_contract())
    return self._dtype_engine.stored_dtypes(*self._unpinned, self.mode, shape_of, seams)


def array_to_engine(self, t):
    """A computed-at-runtime buffer (an array) as this branch holds it: a torch tensor at the placement dtype on the
    executor's device; anything else as it is."""
    if isinstance(t, np.ndarray):
        return torch.from_numpy(t).to(dtype=self._placement_torch_dtype(), device=self.device)
    return t


def interpolate_pos_embed(self, built_embed, built_grid: tuple, runtime_grid: tuple, embed_dim: int, runtime_seq: int):
    """A learned positional embedding [1, built_seq, D] bilinearly resized to the runtime grid: [1, runtime_seq, D]
    at the placement dtype (the built array placed first)."""
    if not isinstance(built_embed, torch.Tensor):  # the built array, placed as before
        built_embed = torch.from_numpy(built_embed).to(dtype=self._placement_torch_dtype(), device=self.device)
    pos_2d = built_embed.squeeze(0).transpose(0, 1).reshape(1, embed_dim, built_grid[0], built_grid[1])
    pos_2d_scaled = F.interpolate(pos_2d.float(), size=runtime_grid, mode='bilinear', align_corners=False)
    # Reshape back to [1, seq, dim]
    scaled_embed = pos_2d_scaled.reshape(embed_dim, runtime_seq).transpose(0, 1).unsqueeze(0)
    return scaled_embed.to(dtype=self._placement_torch_dtype())


def load_constant(self, b64_data: str, weight_name: str):
    """Legacy base64 pickle constant_data is retired in v0.2 containers (ZERO FALLBACK)."""
    raise RuntimeError(
        "ZERO FALLBACK: legacy base64 pickle constant_data is retired in v0.2 containers; "
        "rebuild the container, whose constants are in constants.safetensors"
    )


def load_embedded_constant(self, b64_data: str, weight_name: str, tdata: dict):
    """Legacy base64 pickle constant_data is retired in v0.2 containers (ZERO FALLBACK)."""
    raise RuntimeError(
        "ZERO FALLBACK: legacy base64 pickle constant_data is retired in v0.2 containers; "
        "rebuild the container, whose constants are in constants.safetensors"
    )


def load_stored_constant(self, fetch, weight_name: str):
    """Load a constant stored keyed or inline (`core.runtime.stored_constants`): `fetch(read, itemsize)` gives its
    stored bytes, dtype and shape through this branch's reader (`pytorch/core/io/constants_file`, the constants file's
    one positioned read) and dtype table, made a host tensor of its own (never a view of the file's buffer) at the
    stored shape, then placed as an embedded one is."""
    def _decode():
        c = fetch(_constants_file.read_stored_constants, _constants_file.constant_itemsize)
        dtype = getattr(torch, c.dtype)
        if math.prod(c.shape) == 0:     # a zero-element constant (the reader refuses an empty span of any other)
            return torch.empty(c.shape, dtype=dtype)
        return torch.frombuffer(c.raw, dtype=dtype).reshape(c.shape).clone()
    _place_constant(self, weight_name, _decode)


def read_stored_constant(fetch):
    """Invoke `fetch(read, itemsize)` with this branch's safetensors constant reader and dtype table."""
    return fetch(_constants_file.read_stored_constants, _constants_file.constant_itemsize)


def _place_constant(self, weight_name: str, decode) -> None:
    """Place the host tensor `decode()` gives (decoded once and kept on a streamed piece, `host_held.decoded_constant`)
    on the executor's device, in the dtype the DtypeEngine binds a constant in."""
    def _host():
        host = decode()
        # narrowed on the host first: a device without fp64 refuses the float64 tensor itself
        return host.to(self._dtype_engine.storage_dtype(host.dtype))
    # a copy even on a host placement: the kept host form is never the weight itself
    tensor = decoded_constant(self, weight_name, _host).to(self.device, copy=True)
    if tensor.is_floating_point() and tensor.dtype != self._placement_torch_dtype():
        tensor = self._dtype_engine.convert_constant(tensor)
    self._weights[weight_name] = tensor


def compile_execution_sequence(self) -> None:
    """
    Pre-compile the DAG into a CompiledSequence.

    CompiledSequence eliminates ALL Python overhead in the execution loop by:
    1. Pre-resolving all tensor lookups to integer indices
    2. Pre-binding function references (no string dispatch)
    3. Using list-based arena with __slots__ instead of dict-based tensor_store
    4. Pre-generating resolver CLOSURES that eliminate isinstance() at runtime

    NOTE: CompiledSequence is 100% AUTONOMOUS - no dependency on NativeATenDispatcher.
    All op resolution is handled by CompiledOpResolver internally.
    """
    # MoE fusion already applied in _init_from_dag() (runs for ALL modes).
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    self._compiled_seq = CompiledSequence(
        dag=self._dag,
        device=torch.device(self.device),
        dtype=self._placement_torch_dtype(),
        amp_enabled=self._dtype_engine.amp_enabled,
        use_triton=(self.mode == "triton"),
        config_constants=self._resolve_config_constants(),
        activations_fp16_safe=self._dtype_engine.activations_fp16_safe,
        fp32_op_uids=self._dtype_engine.fp32_op_uids,
        narrow_op_uids=self._dtype_engine.narrow_op_uids,
        hardware=self._dtype_engine.hardware,
        vendor_profile=self.vendor_profile,
        attention_budget=self._attention_scores_budget_bytes,
    )
    self._compiled_seq.op_resolver.use_quantized_weights = (getattr(self, "quantize_weights", "none") != "none")
    self._compiled_seq.captured_phases = self.captured_phases      # the runs the plan keeps captured (`SequenceGraph`)

    # Register any op interceptors BEFORE compilation (Phase 2.2: KV cache support)
    for op_type, interceptor in self._op_interceptors.items():
        self._compiled_seq.register_op_interceptor(op_type, interceptor)
    # Register fine-grained per-op_uid interceptors (operation split)
    if hasattr(self, '_op_uid_interceptors'):
        for op_uid, interceptor in self._op_uid_interceptors.items():
            self._compiled_seq.register_op_uid_interceptor(op_uid, interceptor)

    self._compiled_seq._consumed_input_tids = self._consumed_input_tids
    known_rewire = getattr(self, "_compiled_detach_rewire", {})
    self._compiled_seq.keep_tensors(known_rewire.get(t, t) for t in self._persistent_tensor_ids)
    self._compiled_seq.compile()
    self._interceptors_dirty = False

    new_rewire = getattr(self._compiled_seq, "detach_rewire", None) or {}
    detach_rewire = {**{gone: new_rewire.get(kept, kept) for gone, kept in known_rewire.items()}, **new_rewire}
    if detach_rewire:
        self._compiled_detach_rewire = detach_rewire
        self._compiled_seq.detach_rewire = dict(detach_rewire)

    # Apply persistent tensor protections registered before compilation (lazy compile)
    for tid in self._persistent_tensor_ids:
        self._compiled_seq.protect_tensor(tid)

    # Storage-chain protection for graph outputs. The compile-time
    # protected_slots set only pins each output's SLOT, not the underlying
    # STORAGE: when an output tid aliases an eliminated/view sibling that
    # shares storage (UMT5 final_norm reassembled to custom.rms_norm whose
    # output keeps the `aten.mul::N` tid sharing slot with `aten.view::N`),
    # the view's storage chain is freed by liveness GC even though the
    # output slot is "protected" -> None at gather. protect_tensor builds
    # the view chain and pins every storage source. Data-driven from the
    # authoritative DAG outputs; no-op when the output already stands alone.
    if self._ctx is not None:
        for tid in (self._ctx.output_tensor_ids or []):
            self._compiled_seq.protect_tensor(tid)


# =========================================================================
# Run: the inference context, the entry, the seq-dependent tables
# =========================================================================

def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The compiled / sequential run of the executor's DAG on `inputs`, under `torch.inference_mode`."""
    with torch.inference_mode():
        self._ctx = self._prepare_execution(inputs)
        self._drop_handed_inputs()
        self._resolver = TensorResolver(self._ctx)
        self._execute_all_ops()
        outputs = self._gather_outputs()
        return outputs


def entry(self, input_name: str, value):
    """An input as the native engines take it at the component's entry: at the resolver's dtype
    (`tensor_resolver.get_input_dtype`), on the executor's device."""
    expected = TensorResolver(self._ctx).get_input_dtype(input_name)
    if expected is not None and self._dtype_engine is not None and expected.is_floating_point:
        expected = self._dtype_engine.storage_dtype(expected)
    if expected is not None and value.dtype != expected:
        value = value.to(expected)
    # Move input to executor's device (critical for FGP/multi-device)
    return _card_handoff.to_card(value, self.device)      # a tensor already there is returned as it is


def holds_fp64(self) -> bool:
    """Whether this executor's device holds float64 (`core.dtype.config.device_supports_fp64`)."""
    return self._dtype_engine.device_has_fp64


def _host_op(name: str, args, kwargs) -> np.ndarray:
    """One ATen operation on numpy arrays, run by torch on the processor."""
    def torched(v):
        if isinstance(v, (np.ndarray, np.generic)):
            return torch.from_numpy(np.array(v))
        return [torched(x) for x in v] if isinstance(v, (list, tuple)) else v
    kwargs = {k: getattr(torch, v) if k == "dtype" else torched(v) for k, v in kwargs.items()}
    return getattr(torch.ops.aten, name)(*(torched(a) for a in args), **kwargs).numpy()


def host_table_tools(self):
    """(the ATen operations on numpy arrays, an array on this executor's device) for `core.runtime.position_table`."""
    return _host_op, lambda table: torch.from_numpy(table).to(self.device)


def on_card(self, value):
    """`value` on the executor's device, card to card through the host (`card_handoff.to_card`)."""
    return _card_handoff.to_card(value, self.device)




def live_track(self, i: int, op_uid: str, op_data: Dict[str, Any]) -> None:
    """NBX_NATIVE_LIVE_DUMP_EVERY's line after op `i` of the sequential loop: the live and peak bytes torch's
    allocator holds over every CUDA card (the sum the Triton dump's `_cuda_live_bytes` reports) and the op's first
    output by its own fields, never its address. A diagnostic: a reading that fails is said in the same log, never
    raised into the run."""
    try:
        _live = 0.0
        _peak = 0.0
        for _di in range(torch.cuda.device_count()):
            _live += torch.cuda.memory_allocated(_di) / 1024 / 1024
            _peak += torch.cuda.max_memory_allocated(_di) / 1024 / 1024
        output_tids = op_data.get("output_tensor_ids", [])
        _out_ptr = "?"
        if output_tids:
            _o = self._ctx.op_outputs.get(output_tids[0])
            if _o is None:
                _o = self._ctx.op_outputs.get(op_uid)
            if _o is not None and hasattr(_o, 'shape'):      # torch's own fields, never the address
                _out_ptr = f"{tuple(_o.shape)} {_o.dtype} {_o.device} id={id(_o):#x}"
        _log.debug(f"[OP_TRACE path=native op_idx={i} "
                   f"op_uid={op_uid} live_mb={_live:.0f} "
                   f"out={_out_ptr}]")
        # Legacy format for backward compat.
        _log.debug(f"[NATIVE_LIVE_TRACK op_idx={i} {op_uid}] "
                   f"live={_live:.0f}MB peak={_peak:.0f}MB")
    except Exception as exc:                                       # noqa: BLE001
        _log.debug(f"[NATIVE_LIVE_TRACK op_idx={i} {op_uid}] not read ({type(exc).__name__}: {exc})")


def check_nan_inf(self, op_uid: str, op_type: str, exec_type: OpExecution) -> None:
    """
    Check for NaN / +Inf in compute-op outputs.

    NaN is NEVER legitimate; +Inf in a compute output is an overflow
    and never legitimate in these paths - both raise. -Inf is
    deliberately NOT raised here: it is a legitimate value across the
    zoo (additive attention masks, log-underflow of a true zero,
    -inf padding), and after arithmetic propagation the guard cannot
    tell a masking -inf from a corrupting one. Where -inf genuinely
    signals corruption - the iterative-flow loop state - it is caught
    unambiguously by the step-boundary isfinite state gate (engine
    audit #2 2026-07-05). Per-op -inf detection false-positives on
    legitimately masked attention / log-underflow, so per-op coverage
    stays NaN + positive-Inf only (the historical contract).

    METADATA-class ops stay exempt by design: true metadata ops
    (view/permute/...) alias storage already checked at its producing
    compute op, and allocator ops (aten::empty) legitimately expose
    uninitialised memory.
    """
    if exec_type == OpExecution.METADATA:
        return

    assert self._ctx is not None
    if op_uid not in self._ctx.op_outputs:
        return

    for idx, out in enumerate(self._ctx.op_outputs[op_uid]):
        if isinstance(out, torch.Tensor) and out.dtype in (torch.float32, torch.float16, torch.bfloat16):
            has_nan = bool(torch.isnan(out).any())
            has_pos_inf = bool((out == float('inf')).any())

            if has_nan or has_pos_inf:
                kinds = []
                if has_nan:
                    kinds.append("NaN")
                if has_pos_inf:
                    kinds.append("Pos-Inf")
                raise RuntimeError(
                    f"{' and '.join(kinds)} detected in output {idx} "
                    f"of op '{op_uid}' ({op_type})."
                )


# =========================================================================
# Sequential op dispatch
# =========================================================================

def execute_native_op(self, op_uid: str, op_data: Dict[str, Any], op_type: str) -> None:
    """
    Execute compute op via native PyTorch ATen kernels (bypass Triton).

    Uses DtypeEngine AMP rules for numerical stability (fp32 upcast for
    pow/rsqrt/softmax, overflow protection for fp16 add/sub, etc.).

    Delegates to: pytorch/core/runtime/graph/sequential_dispatcher.py
    """
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher

    if self._sequential_dispatcher is None:
        self._sequential_dispatcher = NativeATenDispatcher(device=self.device, compute_dtype=self._placement_torch_dtype(),
                                                           dtype_engine=self._dtype_engine,
                                                           attention_budget=self._attention_scores_budget_bytes)

    # FUSED MoE OP: Execute via custom handler (bypasses TensorResolver)
    # Must be checked BEFORE resolve_args - fused op's args list contains 192+
    # expert weight tensor IDs that the standard resolver can't handle.
    if op_type == "custom::moe_fused":
        result = execute_moe_fused(self, op_data)
        self._store_op_outputs(op_uid, op_data, result)
        # NO per-op defrag here (D7, 2026-07-20). An unconditional
        # device_empty_cache after every moe_fused op forced a full CUDA
        # sync (cudaFree semantics) 48×/prefill-pass on a 48-layer MoE -
        # the acute cause of the 10 h --sequential wall. It was a spurious
        # defensive flush: the compiled path runs the identical per-expert
        # loop with no defrag, and genuine allocator pressure is handled by
        # the DeviceAllocator OOM-reclaim-and-retry path (drains the
        # deferred-dead queues, retries once). Never re-add an unconditional
        # empty_cache in a compute hot loop.
        return

    # A copy, with the shapes and the build's output dtypes (read by the DtypeEngine as on the compiled path)
    attrs = {**op_data.get("attributes", {}), "input_shapes": op_data.get("input_shapes", []),
             "output_shapes": op_data.get("output_shapes", []),
             **({"output_dtypes": op_data["output_dtypes"]} if "output_dtypes" in op_data else {})}

    # Resolve inputs via TensorResolver
    assert self._resolver is not None
    resolved_inputs = self._resolver.resolve_args(op_uid, attrs, op_type, op_data)
    normalized_inputs = self._resolver.normalize_inputs(resolved_inputs)

    # [ALIAS-PRESERVING COPY] aten::copy mutates its destination VIEW's
    # shared storage (functionalised in-place slice/index assignment; the
    # dispatcher mirrors it as ``dst.copy_(src)``). normalize_inputs forces
    # non-contiguous tensors contiguous - a CLONE that detaches a strided
    # destination view (e.g. ``out[..., 0::2]`` of the rotate-half RoPE
    # buffer in SanaVideo's linear attention) from its base buffer, so the
    # write lands in a dead tensor and every consumer of the base reads
    # uninitialized empty_like memory. torch ``copy_`` handles
    # non-contiguous destinations natively; keep the ORIGINAL resolved
    # destination object.
    if op_type.startswith("aten::copy") and resolved_inputs \
            and isinstance(resolved_inputs[0], torch.Tensor):
        normalized_inputs[0] = resolved_inputs[0]

    # AMP: Cast inputs per DtypeEngine rules (fp32 for pow/rsqrt/softmax, etc.)
    normalized_inputs = self._dtype_engine.amp_cast_inputs(op_type, normalized_inputs,
                                                           op_uid=op_uid, op_record=op_data)
    result = _dispatched(self, op_uid, op_data, op_type, attrs, normalized_inputs)

    # AMP: Post-process result (overflow protection, inf clamping)
    result = self._dtype_engine.amp_cast_result(op_type, result, op_uid=op_uid, op_record=op_data)
    _dump_raw(self, op_uid, op_data, result)

    # Store outputs
    self._store_op_outputs(op_uid, op_data, result)


def _dispatched(self, op_uid: str, op_data: Dict[str, Any], op_type: str, attrs: dict, normalized_inputs):
    """The op's result: through its interceptor when one is registered, else the dtype engine's `_to_copy`, else
    the sequential dispatcher.

    Priority order matches CompiledSequence and TritonSequence: op_uid (fine-grained, operation split Prism)
    > op_type (broad, KV cache SDPA) > native op resolver. Without the op_uid branch, sequential mode silently
    bypasses Prism's `register_op_uid_interceptors` plumbing - Sana 4Kpx VAE conv::54 then arrives at cuDNN with
    its raw 36 GiB request and OOMs on a 32 GB V100, while compiled mode (which DOES consume the op_uid
    interceptors) tiles it into ~600 MB bands. R30 (Mode Universality) parity, P-SANA-4KPX-RUNTIME 2026-05-05."""
    if hasattr(self, '_op_uid_interceptors') and op_uid in self._op_uid_interceptors:
        resolved_kwargs = self._resolver.resolve_kwargs(op_uid, attrs, op_type, op_data)
        _fn = self._op_uid_interceptors[op_uid]
        for _k, _v in self._sdpa_layout_kwargs(op_type, attrs, _fn).items():
            resolved_kwargs.setdefault(_k, _v)
        return _fn(*normalized_inputs, **resolved_kwargs)
    if op_type in self._op_interceptors:
        resolved_kwargs = self._resolver.resolve_kwargs(op_uid, attrs, op_type, op_data)
        # The graph's recorded K/V layout travels with the call. This
        # path has no compile step to bind it onto the callable, so it is
        # added here; without it the KV interceptor had only the shape to
        # read, and at seq_len == head_dim the shape says nothing.
        # Measured on CUDA 2026-09-07: every attention of a 64-token
        # TinyLlama request refused on this arm.
        _fn = self._op_interceptors[op_type]
        for _k, _v in self._sdpa_layout_kwargs(op_type, attrs, _fn).items():
            resolved_kwargs.setdefault(_k, _v)
        return _fn(*normalized_inputs, **resolved_kwargs)
    if op_type == "aten::_to_copy":
        # DtypeEngine handles _to_copy with Prism override and complex protection (attrs carry output_dtypes)
        to_copy_fn = self._dtype_engine.compile_op(op_type, None, attrs)
        return to_copy_fn(normalized_inputs[0]) if normalized_inputs else None
    return self._sequential_dispatcher.dispatch(op_type, normalized_inputs, attrs)


def _dump_raw(self, op_uid: str, op_data: Dict[str, Any], result) -> None:
    """NBX_DUMP_RAW="<dir>:<csv of tid/op_uid substrings>" (sequential path, default-off): the matching outputs
    saved as .pt for value-level oracle diffs (rope tables etc.), each file once."""
    _raw_spec = os.environ.get("NBX_DUMP_RAW")
    if not _raw_spec:
        return
    _raw_dir, _, _raw_csv = _raw_spec.partition(":")
    _raw_filters = [f for f in _raw_csv.split(",") if f]
    _comp = getattr(self, "_component_name", "")
    for _oi, _ot in enumerate(op_data.get("output_tensor_ids", [])):
        _scoped = f"{_comp}/{_ot}"
        if not any(f in _scoped or f in f"{_comp}/{op_uid}" for f in _raw_filters):
            continue
        _t = result[_oi] if isinstance(result, (list, tuple)) else result
        if _t is None or not hasattr(_t, "data_ptr"):
            continue
        _fn = os.path.join(_raw_dir, f"{_comp}_" + _ot.replace(":", "_").replace("/", "_") + ".pt")
        if not os.path.exists(_fn):
            torch.save(_t.detach().cpu(), _fn)
            _log.debug(f"[NBX_DUMP_RAW] {_ot} {list(_t.shape)} -> {_fn}")


# =========================================================================
# Fused MoE (sequential)
# =========================================================================

def execute_moe_fused(self, op_data: Dict[str, Any]) -> Any:
    """
    Execute fused MoE op in native mode.

    Same logic as compiled_sequence.py's moe_fused_dispatch, but reads
    tensors from _ctx.tensor_store instead of arena slots.

    The fused op replaces ~893 individual ops per MoE layer with dynamic
    routing + expert FFN + scatter-add. Without this, native mode uses
    hardcoded build-time routing indices → garbage output.
    """
    assert self._ctx is not None
    attrs = op_data.get("attributes", {})

    gate_scores_tid = attrs["gate_scores_tid"]
    topk_indices_tid = attrs.get("topk_indices_tid")
    topk_weights_tid = attrs.get("topk_weights_tid")
    blended = topk_indices_tid is not None and topk_weights_tid is not None
    hidden_states_tid = attrs["hidden_states_tid"]
    from neurobrix.core.runtime.graph.moe_fusion import read_moe_activation
    top_k, num_experts, norm_topk_prob = attrs["top_k"], attrs["num_experts"], attrs["norm_topk_prob"]
    activation = read_moe_activation(attrs, op_data.get("op_uid", ""))
    choice_routing = attrs.get("choice_routing")
    cb_tid = choice_routing.get("choice_bias_tid") if isinstance(choice_routing, dict) else None

    # Read tensors from store (activations are already resolved by prior ops)
    store = self._ctx.tensor_store
    hidden_states = store.get(hidden_states_tid)
    gate_scores = None if blended else store.get(gate_scores_tid)
    pre_indices = store.get(topk_indices_tid) if blended else None
    pre_scores = store.get(topk_weights_tid) if blended else None

    if hidden_states is None:
        raise RuntimeError(
            f"MoE fused native: hidden_states is None (tid={hidden_states_tid})"
        )
    if blended and (pre_indices is None or pre_scores is None):
        raise RuntimeError(
            f"MoE fused native (multi-gate): blended routing is None "
            f"(idx={topk_indices_tid}, weights={topk_weights_tid})"
        )
    _bind_expert_weights(self, attrs, store, cb_tid)

    # Handle 3D tensors [batch, seq, dim] → flatten to 2D [batch*seq, dim]
    orig_shape = hidden_states.shape
    if hidden_states.dim() == 3:
        hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
    if gate_scores is not None and gate_scores.dim() == 3:
        gate_scores = gate_scores.reshape(-1, gate_scores.size(-1))
    if blended:
        if pre_indices.dim() > 2:
            pre_indices = pre_indices.reshape(-1, pre_indices.size(-1))
        if pre_scores.dim() > 2:
            pre_scores = pre_scores.reshape(-1, pre_scores.size(-1))

    # Resolve weight dtype from first expert
    w_dtype = store.get(attrs["expert_gate_weight_ids"][0]).dtype
    if hidden_states.dtype != w_dtype:
        hidden_states = hidden_states.to(w_dtype)

    if blended:
        scores, indices = _blended_routing(pre_indices, pre_scores, hidden_states.device)
    elif choice_routing is not None:
        from neurobrix.pytorch.core.runtime.graph.moe_choice_routing import route_choice_on_device
        scores, indices = route_choice_on_device(gate_scores, store.get(cb_tid) if cb_tid else None, hidden_states.device,
                                                 top_k, norm_topk_prob, choice_routing, _card_handoff.to_card)
    else:
        scores, indices = _topk_routing(gate_scores, hidden_states.device, top_k, norm_topk_prob)

    output = _run_experts(attrs, store, hidden_states, scores, indices, w_dtype, num_experts, activation)
    # Restore original shape if input was 3D
    if len(orig_shape) == 3:
        output = output.reshape(orig_shape)
    return output


def _bind_expert_weights(self, attrs: dict, store: dict, cb_tid) -> None:
    """Every expert weight (and the choice bias) the fused op reads, put in the store from the loaded weights: the
    original ops that referenced them were removed by the fusion. A stacked expert block is split into per-expert
    views (`moe_fusion.expert_weight_lists`)."""
    tensors_meta = self._ctx.tensors_metadata
    weights = self._ctx.weights
    gate_weight_ids, up_weight_ids = attrs["expert_gate_weight_ids"], attrs["expert_up_weight_ids"]
    down_weight_ids = attrs["expert_down_weight_ids"]
    _stacked = attrs.get("stacked_experts")
    if _stacked and tensors_meta.get(gate_weight_ids[0], {}).get("weight_name") in weights:
        _stacked = None                 # cut under each expert's name (`strategies/expert_store.pin_with_stacked_experts`)
    _resolve_ids = ([_stacked["input_linear_tid"], _stacked["output_linear_tid"]] if _stacked
                    else list(gate_weight_ids) + list(up_weight_ids) + list(down_weight_ids)) \
        + ([cb_tid] if cb_tid is not None else [])
    for wid in _resolve_ids:
        if wid not in store:
            wname = tensors_meta.get(wid, {}).get("weight_name")
            if wname and wname in weights:
                store[wid] = weights[wname]
    if _stacked:
        from neurobrix.core.runtime.graph.moe_fusion import expert_weight_lists
        _gv, _uv, _dv = expert_weight_lists(attrs, store.get)
        for e in range(attrs["num_experts"]):
            store[gate_weight_ids[e]] = _gv[e]
            store[up_weight_ids[e]] = _uv[e]
            store[down_weight_ids[e]] = _dv[e]


def _blended_routing(pre_indices, pre_scores, compute_dev):
    """Multi-gate routing: the graph's own (N gates blended by per-token modality masks), consumed verbatim - no
    topk, and no re-normalization (each gate already normalized in-graph); the scores in fp32 (the dtype engine's
    `routing_upcast_fp32`), both on the compute device."""
    indices = pre_indices
    scores = _dtype_engine.routing_upcast_fp32(pre_scores)
    if indices.device != compute_dev:
        indices = _card_handoff.to_card(indices, compute_dev)
    if scores.device != compute_dev:
        scores = _card_handoff.to_card(scores, compute_dev)
    return scores, indices


def _topk_routing(gate_scores, compute_dev, top_k: int, norm_topk_prob: bool):
    """Dynamic routing in fp32 (as the compiled path; the dtype engine's `routing_upcast_fp32`): the top-k gate
    scores and their experts, the scores renormalized to sum 1 when the model asks (`norm_topk_prob`)."""
    gate_scores = _dtype_engine.routing_upcast_fp32(gate_scores)
    if gate_scores.device != compute_dev:
        gate_scores = _card_handoff.to_card(gate_scores, compute_dev)
    scores, indices = gate_scores.topk(top_k, dim=-1)
    if norm_topk_prob:
        scores = scores / scores.sum(dim=-1, keepdim=True)
    return scores, indices


def _run_experts(attrs: dict, store: dict, hidden_states, scores, indices, w_dtype, num_experts: int, activation: str):
    """Each expert's SwiGLU FFN on the tokens routed to it, scatter-added into the output weighted by its score:
    the tokens sorted by expert, the experts walked in order, each operand on the hidden states' device."""
    gate_weight_ids, up_weight_ids = attrs["expert_gate_weight_ids"], attrs["expert_up_weight_ids"]
    down_weight_ids, top_k = attrs["expert_down_weight_ids"], attrs["top_k"]
    flat_indices = indices.flatten()
    sorted_expert_ids, perm = flat_indices.sort()
    token_ids = perm // top_k

    counts = torch.bincount(sorted_expert_ids, minlength=num_experts)
    boundaries = torch.cumsum(counts, dim=0)
    boundaries_cpu = boundaries.tolist()

    output = torch.zeros_like(hidden_states)
    start = 0
    _dev = hidden_states.device
    for expert_id in range(num_experts):
        end = boundaries_cpu[expert_id]
        if start == end:
            start = end
            continue
        expert_token_ids = token_ids[start:end]
        expert_input = hidden_states[expert_token_ids]
        # Load expert weights from tensor store, each on the hidden states' device (multi-device alignment)
        gate_w = _on(store.get(gate_weight_ids[expert_id]), _dev)
        up_w = _on(store.get(up_weight_ids[expert_id]), _dev)
        down_w = _on(store.get(down_weight_ids[expert_id]), _dev)
        expert_input = _on(expert_input, _dev)
        expert_token_ids = _on(expert_token_ids, _dev)

        from neurobrix.pytorch.core.runtime.graph.expert_store import apply_moe_activation
        # Gated FFN (silu / gelu / gelu_tanh)
        gate = apply_moe_activation(expert_input @ gate_w.t(), activation)
        up = expert_input @ up_w.t()
        expert_out = (gate * up) @ down_w.t()

        # Weighted scatter-add
        expert_scores = scores.flatten()[perm[start:end]].unsqueeze(-1).to(w_dtype)
        output.index_add_(0, expert_token_ids, expert_out * expert_scores)
        start = end
    return output


def _on(t, device):
    """`t` on `device`: as it is when already there, else card to card (`card_handoff.to_card`)."""
    return t if t.device == device else _card_handoff.to_card(t, device)


# =========================================================================
# NBX_DUMP_TIDS (sequential)
# =========================================================================

def dump_tids(self, op_uid: str, op_data: Dict[str, Any], output_tensor_ids, current_outputs, path: str) -> None:
    """NBX_DUMP_TIDS (sequential path): the torch-tensor mirror of `CompiledSequence._maybe_dump_tid_native`, so the
    two PyTorch engines can be op-diffed (same {engine, record} schema, matched by op_uid + shape). One JSON line per
    output into `path`, filtered by NBX_DUMP_TIDS_FILTER (tid / op_uid substrings) and NBX_DUMP_TIDS_PASS (the pass
    this component's run is - its first op opens one -; `all`: every pass). A record that fails is said, never
    raised into the run."""
    _filters_ds = [f for f in os.environ.get("NBX_DUMP_TIDS_FILTER", "").split(",") if f]
    _ot_ds = op_data.get("op_type", "unknown")
    _eo_ds = (self._dag or {}).get("execution_order") or ()
    if _eo_ds and op_uid == _eo_ds[0]:
        self._ds_dump_pass = getattr(self, "_ds_dump_pass", -1) + 1
    _pass_ds = max(0, getattr(self, "_ds_dump_pass", 0))
    _sel_ds = os.environ.get("NBX_DUMP_TIDS_PASS")
    for idx, tid in enumerate(output_tensor_ids):
        _t = current_outputs[idx]
        if not isinstance(_t, torch.Tensor):
            continue
        if _filters_ds and not any(f in tid or f in op_uid for f in _filters_ds):
            continue
        if _sel_ds not in (None, "all") and _pass_ds != int(_sel_ds):
            continue
        try:
            stats = _tid_stats(_t)
            with open(path, "a", encoding="utf-8") as _f:
                json.dump({"engine": "sequential", "record": {
                    "pass": _pass_ds, "tid": tid, "op_uid": op_uid, "op_type": _ot_ds,
                    "component": self._component_name,
                    "shape": list(_t.shape), "dtype": str(_t.dtype),
                    "is_complex": bool(_t.is_complex()), **stats}}, _f)
                _f.write("\n")
        except Exception as _e_ds:
            _log.debug(f"[NBX_DUMP_TIDS seq] failed on {tid}: {_e_ds}")


def _tid_stats(_t) -> Dict[str, Any]:
    """A dumped tensor's figures, in the record's order: its first ten values, the last position's first ten
    (axis 1 at rank >= 3, batch 0; axis 0 at rank 2; None below - the compiled and Triton dumpers' window,
    D-TSEQ-ORPHEUS-STEP110), its fp32 L2 norm, the per-batch norms (`_batch_norms`) and the H-asymmetry
    (`_hasym_of`)."""
    _flat = _t.detach().reshape(-1)
    _head = _flat[:10].float().cpu().tolist()
    _srcl = torch.view_as_real(_t) if _t.is_complex() else _t
    _last = None
    if _srcl.dim() >= 3:
        _last = _srcl[0, -1].detach().reshape(-1)[:10].float().cpu().tolist()
    elif _srcl.dim() == 2:
        _last = _srcl[-1].detach().reshape(-1)[:10].float().cpu().tolist()
    _fflat = _flat if _flat.is_floating_point() else _flat.float()
    _norm = float(torch.linalg.vector_norm(_fflat, dtype=torch.float32).item())
    _hasym = _hasym_of(_t)
    _bn = _batch_norms(_t)
    return {"head10": _head, "last_pos10": _last, "l2_norm": _norm, "batch_norms": _bn, "hasym": _hasym}


def _hasym_of(_t) -> Optional[float]:
    """The H-asymmetry diagnostic (the native scanline hunt, read-only): for a token tensor [B, N, F] or a
    multi-head one [B, heads, N, head_dim] with N == T*H*W (NBX_HASYM_THW="T,H,W"), the mid-T frame averaged over
    batch and features, its mean row-to-row over column-to-column difference; None when unset, not such a tensor,
    or not computable (a diagnostic never raises into the run)."""
    _thw = os.environ.get("NBX_HASYM_THW")
    if not _thw:
        return None
    try:
        _Th, _Hh, _Wh = (int(x) for x in _thw.split(","))
        _ntok = _Th * _Hh * _Wh
        _gg = None
        if _t.dim() == 3 and _t.shape[1] == _ntok:
            _gg = _t.detach().float().reshape(_t.shape[0], _Th, _Hh, _Wh, _t.shape[2]).mean(dim=(0, 4))[_Th // 2]
        elif _t.dim() == 4 and _t.shape[2] == _ntok:
            _gg = _t.detach().float().reshape(
                _t.shape[0], _t.shape[1], _Th, _Hh, _Wh, _t.shape[3]).mean(dim=(0, 1, 5))[_Th // 2]
        if _gg is None:
            return None
        _rdh = (_gg[1:, :] - _gg[:-1, :]).abs().mean().item()
        _cdh = (_gg[:, 1:] - _gg[:, :-1]).abs().mean().item()
        return round(_rdh / max(_cdh, 1e-8), 3)
    except Exception:                                              # noqa: BLE001
        return None


def _batch_norms(_t) -> Optional[list]:
    """The per-batch fp32 L2 norms of a batch of 2 or 3 (cond / uncond under CFG) - the mirror of the compiled
    `_maybe_dump_tid_native` and the Triton `nbx_tid_stats`, so cross-engine per-branch diffs align
    (P-TRITON-COGVIDEOX); None otherwise, or when not computable (a diagnostic never raises into the run)."""
    if not (_t.dim() >= 2 and _t.shape[0] in (2, 3)):
        return None
    try:
        return [float(torch.linalg.vector_norm(_t[bi].detach().reshape(-1), dtype=torch.float32).item())
                for bi in range(_t.shape[0])]
    except Exception:                                              # noqa: BLE001
        return None


def is_torch_value(x: Any) -> bool:
    """True for a torch.Tensor on the PyTorch branch."""
    return isinstance(x, torch.Tensor)


def value_fingerprint(t: Any) -> Optional[str]:
    """Sample 5 values from a torch.Tensor at fixed interior positions for sequential value diff; None if not a torch.Tensor."""
    try:
        if isinstance(t, torch.Tensor):
            n = t.numel()
            if n == 0:
                return "empty"
            if not t.is_floating_point():
                return f"int_dtype={t.dtype}"
            fl = t.flatten()
            # See NBX path: 5 interior positions (avoid n-1
            # boundary which had a fingerprint inconsistency).
            idxs = (0, n // 8, n // 4, n // 2, 3 * n // 4)
            samples = [float(fl[i].cpu()) for i in idxs]
            return f"[{','.join(f'{s:.4g}' for s in samples)}]"
    except Exception as _e:
        return f"ERR_torch:{_e}"
    return None
