"""The Triton branch's half of `GraphExecutor` (`neurobrix.triton.core.runtime.graph_executor_triton`):
every `nbxtensor` and `neurobrix.triton.*` call of the `--triton` and `--triton-sequential` modes, reached
through the branch door (`self._triton_side()`). Zero `torch` import (Red Line A1).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from nbxtensor import DType, Tensor, device as _nbx_device, inspection, memory as _nbx_memory, zeros
from nbxtensor.dtype import bf16_bits_to_f32, has_native_bf16, itemsize as _dtype_itemsize_mod, parse_dtype
from nbxtensor.io import archived_storage, constant_array, read_stored_constants
from nbxtensor.memory import StackedSlabPromotion, join_weights, needs_move, parse_device_idx, transfer_tensor
from nbxtensor.nn import functional as _nbx_F
from nbxtensor.quant import STORAGE_LEAVES, assemble_quantized
from nbxtensor.tuning import launch_keys

from neurobrix.core.module.temporal_stream_runner import ParkedTensor
from neurobrix.core.runtime import liveness as _liveness
from neurobrix.core.runtime.graph_executor import output_key
from neurobrix.core.runtime.host_held import decoded_constant
from neurobrix.triton.core.runtime.runtime_quant import load_triton_weights_entry, triton_tensor_nbytes

_log = logging.getLogger("neurobrix.core.runtime.graph_executor")


def save_host_arrays(t: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Convert an NBXTensor (or numpy-like array) to `(bf16_uint16_or_None, float_or_native_ndarray)` for
    `NBX_SAVE_INPUTS`. Returns `(None, None)` when `t` has no `.numpy()`."""
    if not hasattr(t, "numpy"):
        return None, None
    host = np.asarray(t.numpy())
    if host.dtype.kind == "V" and host.dtype.itemsize == 2:
        return np.ascontiguousarray(host).view(np.uint16), bf16_bits_to_f32(host)
    return None, host


def left_after_release(dev: str) -> str:
    idx = int(dev.split(":")[1]) if ":" in dev else 0
    return f"; the device still holds {_nbx_memory.bytes_in_use(idx) / 2**20:.0f} MB live"


def cuda_peak_since_load(window) -> str:
    if window is None:
        return ""
    start = _nbx_memory.window_start(window[1])
    held = _nbx_memory.close_window(*window)
    if held is None:
        return ""
    return (f", held at most {held / 2**20:.0f} MB from the driver since its load"
            + (f" ({start / 2**20:.0f} MB of it held before)" if start else ""))


def array_to_engine(self, t: Any, *, from_torch_host: bool = False) -> Any:
    if isinstance(t, np.ndarray):
        if from_torch_host:
            return Tensor.from_numpy(t, device=parse_device_idx(self.device))
        return Tensor.from_numpy_as(t, str(self.dtype), device=parse_device_idx(self.device))  # at the compute dtype; a float64 formula narrowed on the host
    return t


def interpolate_pos_embed(self, built_embed, built_grid: tuple, runtime_grid: tuple, embed_dim: int, runtime_seq: int):
    # The Triton branch interpolates with the house bilinear kernel
    # on an NBXTensor (R33): [1, D, gh, gw] fp32 → [1, D, gh', gw'].
    built_grid_h, built_grid_w = built_grid
    runtime_grid_h, runtime_grid_w = runtime_grid
    if isinstance(built_embed, np.ndarray):
        src_np = built_embed
    else:  # a loaded NBXTensor weight
        src_np = (built_embed.to(DType.float32)
                  if built_embed.nbx_dtype != DType.float32 else built_embed).numpy()
    src_np = np.ascontiguousarray(
        src_np.reshape(built_grid_h, built_grid_w, embed_dim).transpose(2, 0, 1)[None].astype(np.float32))
    scaled = _nbx_F.interpolate(
        Tensor.from_numpy(src_np), (runtime_grid_h, runtime_grid_w), mode="bilinear", align_corners=False)
    out = scaled.numpy().reshape(embed_dim, runtime_seq).T[None]
    return np.ascontiguousarray(out)


def held_as_quantized(key: str, weights: dict) -> Optional[str]:
    leaf = next((lf for lf in STORAGE_LEAVES if key.endswith("." + lf)), None)
    name = None if leaf is None else key[: -len(leaf) - 1] + ".weight"
    return name if name is not None and name in weights else None


def value_fingerprint(t: Any) -> Optional[str]:
    try:
        if isinstance(t, Tensor):
            n = t.numel()
            if n == 0:
                return "empty"
            if t.dtype not in (DType.float32, DType.float16, DType.bfloat16):
                return f"int_dtype={t.dtype}"
            # Five interior positions (the last element read inconsistently across deterministic runs), each
            # element read alone at its row-major position, as torch's flatten()[i] (P-SANA-4KPX-RUNTIME).
            samples = inspection.values_at(t, (0, n // 8, n // 4, n // 2, 3 * n // 4))
            return f"[{','.join(f'{s:.4g}' for s in samples)}]"
    except Exception as _e:
        return f"ERR_nbx:{_e}"
    return None


def accumulation_dtype(self, dtype):
    from neurobrix.triton.dtype import TritonDtypeEngine
    eng = getattr(getattr(self, "_triton_seq", None), "_dtype_engine", None)
    if eng is None:
        eng = TritonDtypeEngine(parse_dtype(self.dtype), has_native_bf16=has_native_bf16(),
                                graph_dtype=self._dag.get("torch_dtype"),
                                stores_fp64=self._triton_stores_fp64())
    return eng.accumulation_dtype(dtype)


def end_triton_run_tensors(self) -> None:
    """Release per-request arena slots held by `self._triton_seq.slot_store`, if any."""
    seq = getattr(self, "_triton_seq", None)
    if seq is not None and seq.slot_store is not None:
        _nbx_memory.end_store_request(seq.slot_store)       # the library decides what a request leaves


def release_triton_store(self) -> None:
    """Release all arena slots held by `self._triton_seq.slot_store`, if any."""
    seq = getattr(self, "_triton_seq", None)
    if seq is not None:
        _nbx_memory.release_store(seq.slot_store)


def drop_triton_sequence(self) -> None:
    from neurobrix.triton.replay import retire_sequence_plans
    _nbx_memory.release_store(self._triton_seq.slot_store)  # the Triton branch's device (R34: never a PyTorch run's)
    retire_sequence_plans(self._triton_seq)
    self._triton_seq = None


def _call_named(op_uid, fn, args, kwargs):
    """An op the triton-sequential loop runs OUTSIDE the dispatcher - an op_uid or op_type
    interceptor (Prism's tiled convs, the KV cache's attention) - is named for every key it forms
    while keys are recorded, as `TritonSequentialDispatcher.dispatch` names its own, and no longer
    once it returns. Those keys reached the census with no op (the 2026-09-28 walks: TinyLlama's
    triton-sequential attention keys, `.ops` unpaired)."""
    from neurobrix.kernels import census as _key_census
    if not _key_census.recording():
        return fn(*args, **kwargs)
    _key_census.set_op(op_uid)
    try:
        return fn(*args, **kwargs)
    finally:
        _key_census.set_op(None)


def _krsc_loader_keys(self, loader_keys) -> Optional[set]:
    """The loader keys whose weights are stored KRSC (`launch_keys.krsc_conv_weights` under
    the profile's `conv.weight_layout`), joined to the loader's space by the binding this load
    computed (`_pending_weight_binding`). A key bound to any graph name that is not such a
    convolution weight keeps its file order. No binding (a load of everything, or a container
    without an index): every weight keeps its file order, exact and unrelaid."""
    _lk = launch_keys()
    binding = getattr(self, "_pending_weight_binding", None)
    if not isinstance(self._dag, dict) or not binding or loader_keys is None:
        return None
    names = {t.split("::", 1)[1] for t in _lk.krsc_conv_weights(self._dag, _lk.conv_weight_layout())}
    if not names:
        return None
    by_key: dict = {}
    for name, wk in binding.items():
        by_key.setdefault(wk, set()).add(name)
    return {wk for wk, bound in by_key.items() if wk in loader_keys and bound <= names}


def _load_weights_triton(self, nbx_path, component, shard_map, only=None):
    """Load weights as NBXTensor (triton mode). Zero torch."""
    from neurobrix.core.runtime.expert_files import resolved_cache_path
    nbx_path = resolved_cache_path(nbx_path, getattr(self, "_cache_path", None))
    from neurobrix.triton.weight_loader import held_component_weights, load_component_weights

    if ':' in str(self.device):
        device_idx = int(self.device.split(':')[1])
    else:
        # CPU-staged lazy component (plan device carries no GPU index):
        # NBX kernels are GPU-only, so pick the device with the most
        # free VRAM at load time - the loop GPU just unloaded. A fixed
        # default of 0 sent the CogVideoX-5b f49 VAE decode (~19 GB
        # working set) to a 16 GB card while two 32 GB cards sat idle.
        # Persist the choice so constants and downstream loads follow.
        device_idx = _nbx_device.most_free()
        self.device = f"cuda:{device_idx}"
        _log.debug(f"   [Triton] CPU-staged '{component}' -> cuda:{device_idx} "
                   f"(most free VRAM)")
    compute_dtype = parse_dtype(self.dtype)

    _nbx_device.select(device_idx)
    _nbx_device.select_for_launch(device_idx)

    # Bind-time fp16→fp32 weight upcast is always OFF. The in-kernel
    # PROMOTE_B path in matmul_kernel / addmm_kernel (landed Apr 2026)
    # handles fp32 activation × fp16 weight on pre-Ampere without any
    # full-weight fp32 copy - the kernel casts each b tile inline,
    # fused with the load. Keeping weights fp16 in memory halves the
    # VRAM footprint (measured: TinyLlama peak 4.74 → 2.54 GB on V100)
    # and is also faster end-to-end (TinyLlama 9.94 s → 5.04 s),
    # because the bind-time upcast cost itself was never cheap.
    # Load only what this graph reads. See consumed_weight_names: a
    # parameter no op consumes cannot be reached by execution, and on an
    # MoE build the experts no op reads are a third of the component.
    _only = self.consumed_weight_names()
    # THE TWO KEY SPACES. `consumed_weight_names` speaks the GRAPH's names
    # (`encoder.token_embed.weight`); the loader filters the INDEX's keys
    # (`token_embed.weight`) and reconciles the two only after loading, by
    # unique suffix. Filtered by exact membership before that reconcile,
    # the one weight whose two names differ by a prefix was never loaded
    # and its first consumer met None - Wan2.2's text encoder at
    # aten.embedding::0, 2026-09-13, on a container whose compiled run
    # rendered. So the set is expanded into the loader's space here with
    # the reconcile's own rule before the loader sees it.
    _only = only if only is not None else \
        self._consumed_in_loader_space(_only, nbx_path, component)
    # A streamed piece takes the non-block weights its base holds by reference (`_borrow`):
    # one copy on the device, the base's, whose arenas outlive every piece's run.
    _only, _taken = self._borrow(_only) if only is None else (_only, {})
    _only, _mapped = self._split_expert_files(_only, only, nbx_path, component, compute_dtype)
    _t_load = time.perf_counter()
    if only is None:
        # what the component holds from its load to its release, said by the release line (`_cuda_peak_since_load`)
        self._held_window = (device_idx, _nbx_memory.open_window(device_idx))
    _krsc = self._krsc_loader_keys(_only) if only is None else None
    _qw = str(self.quantize_weights or "none").strip().lower()
    _mid = self._registry_model_name()
    loaded = load_triton_weights_entry(
        _qw, self.host_held, getattr(self, "_dag", None), _mid, self._consumed_in_loader_space,
        nbx_path, component, device_idx, compute_dtype, shard_map, only, _only, _krsc,
        held_component_weights, load_component_weights, join_weights,
        drop_original_weights=bool(getattr(self, "drop_original_weights", False)))
    if only is None and self.host_held is None:
        # the loader measures itself (S2): the bytes it landed and the time, written into a generated profile
        _nbx_device.synchronize()
        _host = bool(shard_map) and all(str(v).startswith("cpu") for v in shard_map.values())
        self._note_loader_rate("triton", nbx_path, component, "host" if _host else "device",
                               sum(triton_tensor_nbytes(t) for k, t in loaded.items() if k != "_arenas"),
                               time.perf_counter() - _t_load)
    if _mapped:
        loaded.update(self._expert_file_views(nbx_path, component, _mapped, compute_dtype))
    if only is not None:
        # A rewrite added readers: the new weights join the dict. Their
        # arenas JOIN too - `update` used to replace `_arenas` (the
        # first load's device blocks, which every earlier weight points
        # INTO) with the second load's, dropping the first arenas' last
        # reference: freed under the live weights, and the next kernel
        # met a freed address (Ming-Lite-Omni triton, 2026-09-16: the
        # malloc trace names this line as the freer, through
        # set_moe_config → _load_what_the_rewrite_added).
        self._weights.update(join_weights(self._weights, loaded))
    else:
        self._weights = loaded
        self._weights.update(_taken)          # borrowed, not loaded: the lender's copy
    if _taken:
        _log.debug(f"   [Triton] '{component}': {len(_taken)} weights borrowed from the "
                   f"base, not loaded")
    if _only is not None:
        _log.debug(f"   [Triton] '{component}': loading {len(_only)} weights "
                   f"the graph or the flow reads")

    # Weight-storage encoding: fold qweight/scales/qmins triplets
    # into QuantizedTensor handles under the graph keys (compute
    # wrappers route on the type; ZERO FALLBACK on a broken
    # triplet). No-op for dense builds.
    if any(k.endswith(".qweight") for k in self._weights):
        n_q = assemble_quantized(self._weights)
        _log.debug(f"   [Triton] '{component}': {n_q} encoded weights "
                   f"assembled (int4-g128-asym)")


    # Load → forward boundary: return the load phase's temporaries
    # (per-tensor staging, dtype casts, the int4 assembly) from the
    # allocator pool to the driver, so the first forward starts with
    # the full headroom and third-party allocations that cannot reach
    # the pool (the Triton autotuner's benchmark buffer is a torch
    # allocation) see the real free memory. The pool then caches only
    # the forward's own churn - the churn the pool exists for. No-op
    # under NBX_ALLOC_POOL=0. (2026-09-02, xlong int4 row: the pool
    # parked the load temporaries and the first attention chunk's
    # autotune bench found 121 MiB free on a 32 GB card.)
    _nbx_memory.release_cached()

    # NBX_UNLOAD_DIAG=1: the device's memory right after the weight load committed the component's arena.
    if os.environ.get("NBX_UNLOAD_DIAG") == "1":
        try:
            _free, _total = _nbx_device.mem_info(device_idx)
            _log.debug(f"[VRAM_PROBE after_load_weights_triton[{component}]] used={(_total - _free) / 1e9:.2f}GB "
                       f"free={_free / 1e9:.2f}GB cuda:{device_idx}")
        except Exception as _e:
            _log.debug(f"[VRAM_PROBE after_load_weights_triton[{component}]] failed: {_e}")


def _bind_fp32_constants(self, narrow=None, islands=None, names=None) -> None:
    """A constant whose every consumer computes in fp32 (an AMP_FP32 op the
    engine wraps fp32-internal, or a contract island; none narrowed) is bound
    in fp32 ONCE here, after the keys are reconciled - the fp32 wrap then
    finds nothing to cast at every call (layer_norm's weight and bias on
    whisper-large-v3-turbo: 900 casts a transcription, 2026-09-08), the
    kernel sees the fp32 pointers every certified row ran it with, and the
    bytes are the per-call cast's (the same conversion, once). Triton engine
    only: the compiled engine's DtypeEngine keeps its own contract."""
    if self.mode not in ("triton", "triton_sequential") or not self._weights or not self._dag:
        return
    if self._fp32_constants_bound:
        return
    from neurobrix.triton.dtype import fp32_constant_names
    first = names is None
    if first:
        names = fp32_constant_names(
            self._dag,
            narrow if narrow is not None else getattr(self, "_narrow_op_uids", ()),
            islands if islands is not None else getattr(self, "_fp32_op_uids", ()))
    bound = set()
    # The dict may still carry the loader's keys (the reconcile renames them
    # later, at the one place that always did): a graph name is resolved to
    # its key by exact match, else by the unique key ending with it - the
    # values are replaced under the keys as they are, nothing is renamed.
    keys = list(self._weights.keys())
    by_suffix: dict = {}
    for k in keys:
        parts = k.split(".")
        for i in range(len(parts)):
            by_suffix.setdefault(".".join(parts[i:]), []).append(k)
    n = 0
    for name in names:
        key = name if name in self._weights else None
        if key is None:
            cands = by_suffix.get(name) or []
            key = cands[0] if len(cands) == 1 else None
        if key is None:
            continue
        w = self._weights.get(key)
        if isinstance(w, Tensor) and w.nbx_dtype in (DType.float16, DType.bfloat16) \
                and getattr(w, "_device", "cuda") == "cuda":
            self._weights[key] = w.to(DType.float32)
            n += 1
            bound.add(name)
    if first:
        self._fp32_bound_names = frozenset(bound)   # a reload binds exactly these again (`_run_triton_compiled`)
    self._fp32_constants_bound = True
    if n:
        _log.debug(f"   [Triton] {n} constant(s) bound in fp32 once: their consumers compute in fp32")


def _triton_stores_fp64(self) -> bool:
    """Whether the Triton branch holds float64 / complex128 on this executor's hardware
    (`triton.dtype.triton_stores_fp64`, the vendor profile's)."""
    from neurobrix.triton.dtype import triton_stores_fp64
    return triton_stores_fp64(self.vendor, self.arch)


def _load_constant_triton(self, b64_data: str, weight_name: str,
                           tdata: dict):
    """Load a base64 constant (the archive `torch.save` writes) through the library's torch-free reader: decoded on
    the host (`host_held.decoded_constant`), placed here."""
    _place_constant_triton(
        self, weight_name, decoded_constant(self, weight_name,
                                            lambda: self._decode_constant_triton(b64_data, weight_name, tdata)))


def _load_stored_constant_triton(self, fetch, weight_name: str) -> None:
    """Load a constant stored keyed or inline (`core.runtime.stored_constants`): `fetch(read, itemsize)` gives its
    stored bytes, dtype and shape through the library's reader (the constants file's one positioned read) and dtype
    table, decoded on the host only when not already kept (`host_held.decoded_constant`), placed as an embedded one
    is. The stored shape is the tensor's own: no reconciliation with the declared one."""
    def _decode():
        c = fetch(read_stored_constants, _dtype_itemsize_mod.itemsize)
        return constant_array(c.raw, c.dtype, c.shape, parse_dtype(self.dtype).name, self._triton_stores_fp64())
    _place_constant_triton(self, weight_name, decoded_constant(self, weight_name, _decode))


def read_stored_constant(fetch):
    """Invoke `fetch(read, itemsize)` with the library's safetensors constant reader and dtype table."""
    return fetch(read_stored_constants, _dtype_itemsize_mod.itemsize)


def _place_constant_triton(self, weight_name: str, decoded) -> None:
    """Place a decoded constant `(array, the dtype its bits are)` on the executor's device in the dtype the Triton
    dtype engine binds a constant in; None (an archive with no storage) places nothing."""
    if decoded is not None:
        from neurobrix.triton.dtype import TritonDtypeEngine
        tensor = Tensor.from_numpy(decoded[0], dtype=decoded[1],
                                   device=parse_device_idx(self.device))
        engine = TritonDtypeEngine(
            compute_dtype=parse_dtype(self.dtype),
            graph_dtype=(self._dag or {}).get("torch_dtype"),
            stores_fp64=self._triton_stores_fp64(),
        )
        self._weights[weight_name] = engine.convert_constant(tensor)


def _decode_constant_triton(self, b64_data: str, weight_name: str, tdata: dict):
    """The host form of a base64 constant: `(array, bits_are)` for `NBXTensor.from_numpy`, None when the archive
    holds no storage."""
    import base64

    shape = tuple(tdata.get("shape", []))
    dtype_str = tdata.get("dtype", "float32").replace("torch.", "")
    tensor_bytes = archived_storage(base64.b64decode(b64_data))
    if tensor_bytes is None:
        return None

    # Shape vs bytes reconciliation. Some graphs declare the FULL shape
    # of a seq-dependent buffer (e.g. DeepSeek RoPE cos/sin_cached:
    # declared (max_position, head_dim) but bytes stored at (build_seq_len,
    # head_dim)). The native path gets the build shape for free via
    # torch.load's pickled metadata; we have to derive it from bytes.
    # Find the dim to shrink so that the shape matches byte count.
    dtype_bytes = _dtype_itemsize_mod.itemsize(dtype_str)     # the library table nbxtensor/dtype/dtypes.yml; an unknown dtype is refused
    declared_elems = 1
    for d in shape:
        declared_elems *= d
    actual_elems = len(tensor_bytes) // dtype_bytes
    if shape and declared_elems != actual_elems and actual_elems > 0:
        # Look up build_seq_len from symbolic_context; if any dim, replaced
        # by build_seq_len, makes the element count match, use that.
        dag = self._dag
        if dag is None:
            raise RuntimeError(
                f"Constant '{weight_name}': declared shape {shape} "
                f"({declared_elems} elems) but bytes hold {actual_elems} "
                f"elems and no symbolic_context to reconcile.")
        sym_ctx = dag.get("symbolic_context", {})
        build_seq_len = None
        for sid, sinfo in sym_ctx.get("symbols", {}).items():
            if sinfo.get("name") == "seq_len":
                build_seq_len = sinfo.get("trace_value")
                break
        fixed = None
        # Strategy A: a single dim swapped with build_seq_len reconciles
        # (DeepSeek per-block RoPE cache pattern).
        if build_seq_len:
            for axis in range(len(shape)):
                other = declared_elems // shape[axis] if shape[axis] else 0
                if other and other * build_seq_len == actual_elems:
                    fixed = list(shape)
                    fixed[axis] = build_seq_len
                    break
        # Strategy B: 1-D constant whose ZIP storage holds a different element
        # count than the declared shape. torch.load (native path) reconstructs
        # the tensor from its pickled SHAPE - a view into the storage - NOT the
        # storage's raw size. So the declared 1-D shape is authoritative when the
        # storage is at least that large: the tensor is a view into a shared /
        # padded buffer (e.g. the Kokoro iSTFT window - a [20] view into a
        # 21-float storage; the native torch.load path yields [20], so triton
        # must too). Slice the storage to the declared element count (offset 0,
        # matching torch.load). Only when the storage is genuinely SHORTER than
        # declared do we fall back to trusting its length.
        if fixed is None and len(shape) == 1:
            if actual_elems >= declared_elems:
                fixed = list(shape)
                tensor_bytes = tensor_bytes[:declared_elems * dtype_bytes]
            else:
                fixed = [actual_elems]
        if fixed is None:
            raise RuntimeError(
                f"Constant '{weight_name}' declared shape {shape} "
                f"({declared_elems} elems) but bytes hold {actual_elems} "
                f"elems; no single dim swap with trace_seq_len="
                f"{build_seq_len} reconciles.")
        shape = tuple(fixed)

    # bf16 decoded to the compute dtype, fp64/complex128 held as the branch holds them (fp32/complex64 where its
    # kernels are fp32-max: the graph's explicit fp64 _to_copy is then an identity); bf16 bits kept as bf16 are
    # DECLARED to from_numpy (they travel as uint16), never retagged afterwards.
    return constant_array(tensor_bytes, dtype_str, shape, parse_dtype(self.dtype).name,
                          self._triton_stores_fp64())


def _run_triton(self, inputs: Dict[str, Any],
                skip_kills: Optional[bool] = None) -> Dict[str, Any]:
    """Execute via triton path with NBXTensor inputs. Zero torch.

    Supports both compiled (--triton) and sequential (--triton-sequential).
    Compiled: TritonSequence (arena + closures, fast).
    Sequential: TritonSequentialDispatcher (dict lookup per op, debuggable).

    Args:
        inputs: Named input tensors.
        skip_kills: Forwarded to the underlying compiled-sequence
            hot loop. None → False (default safe - kill_slots fire).
            See `run()` for why this is an explicit flag.
    """

    device_idx = self._triton_device_index()

    _nbx_device.select(device_idx)
    _nbx_device.select_for_launch(device_idx)

    # Build input map: name → NBXTensor (keyed by tensor ID).
    # InputSynthesizer.synthesize_missing_inputs writes dotted inputs
    # (e.g. "added_cond_kwargs.resolution") as nested dicts via
    # `_set_nested` (resolution/input_synthesizer.py:130-137). Native
    # reads them back via tensor_resolver.py:82-101 with a two-strategy
    # cascade (flat lookup, then dotted-path navigation). The triton
    # path was missing the dotted-path branch: the flat `.get()` alone
    # returned None → input slot unset → downstream op received
    # undefined input → NOP propagation cascaded through the micro-
    # conditioning chain and crashed (PixArt-Alpha `aten.cat::2` None,
    # PixArt-Sigma later `aten.clone::28` error 700 in a subsequent
    # op). Universal for any model with synthesis rules (PixArt,
    # Sana, Flex, SANA-Video, future diffusion).
    input_map = {}
    parked: Dict[str, Any] = {}
    tensors_meta = self._dag.get("tensors", {})
    for tid in self._graph_input_tids(tensors_meta):
        input_name = tid[7:]
        value = inputs.get(input_name)
        if value is None and "." in input_name:
            cur = inputs
            for part in input_name.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    cur = None
                    break
            value = cur
        if value is None:
            continue
        if isinstance(value, ParkedTensor):
            parked[tid] = value         # bound at its first reader by the engine
        elif isinstance(value, Tensor):
            input_map[tid] = value
        elif hasattr(value, 'data_ptr'):
            # Cross-device safety. InputSynthesizer falls back to
            # `plan.primary_device_index` (default 0) when it can't
            # read the device off an existing tensor - on a multi-GPU
            # profile where the executor runs on cuda:N ≠ 0, the
            # synthesised tensor lands on cuda:0. Triton rejects
            # cross-device pointers with the exact same error message
            # as genuine CPU pointers ("Pointer argument ... cannot
            # be accessed from Triton (cpu tensor?)"). Native's
            # `_execute_compiled_graph` entry does `.to(self.device)`
            # for every torch input - triton must do the same here.
            src_idx = getattr(value.device, 'index', None)
            if (isinstance(src_idx, int) and src_idx != device_idx) \
                    or str(value.device) == "cpu":
                value = value.to(f"cuda:{device_idx}")
            # through DLPack (nbxtensor.interop): the card, the strides and the producer's lifetime read there.
            # A non-contiguous input (run.py's --input-image `.permute(2,0,1)` view fed to an I2V vae_encoder)
            # was once wrapped as if contiguous - interleaved RGB, a blue-cast video: the library copies it.
            from neurobrix.triton.kernels.torch_interop import torch_to_nbx
            input_map[tid] = torch_to_nbx(value)

    # Rank-align inputs to the graph input contract - R30 mirror of the
    # compiled bind path (graph-driven input rank alignment, commits
    # 0795ad3 + 3059f9d). A custom component class may take an input with
    # an extra STRUCTURAL unit dim vs the standard flow tensor
    # (Allegro-TI2V caption_projection: encoder_hidden_states is
    # [B, 1, S, D]; the flow provides the standard 3D [B, S, D]) - without
    # the mirror, triton symbol binding reads dims past the runtime rank
    # (`tensor.shape[dim]` IndexError at bind_symbols). Data-driven from
    # graph.json, zero model knowledge; candidacy is validated by
    # simulation (every concretely-unit spec dim must face a runtime 1,
    # batch dim 0 excepted) + batch coherence (CFG batching doubles dim0
    # on EVERY input). Ambiguity leaves the tensor untouched. Inert for
    # every input whose rank already matches its graph contract.
    # NBXTensor.unsqueeze is a metadata view (R33-pure). Applies to BOTH
    # triton and triton_sequential (shared boundary below).
    _symbols = (self._dag.get("symbolic_context", {}) or {}).get("symbols", {})
    _dim0s = [int(v.shape[0]) for v in input_map.values()
              if hasattr(v, 'shape') and len(v.shape) >= 1]
    _batch_hint = max(set(_dim0s), key=_dim0s.count) if _dim0s else None
    for tid, val in list(input_map.items()):
        _spec = tensors_meta.get(tid)
        _sshape = _spec.get("shape") if isinstance(_spec, dict) else None
        if not (isinstance(_sshape, list) and hasattr(val, 'shape')
                and len(_sshape) == len(val.shape) + 1):
            continue
        _sym_dims = set()
        for _si in _symbols.values():
            _src = _si.get("source", "")
            if isinstance(_src, str) and _src.startswith(f"{tid}::dim_"):
                try:
                    _sym_dims.add(int(_src.rsplit("dim_", 1)[1]))
                except ValueError:
                    pass
        _cands = []
        for _pos, _d in enumerate(_sshape):
            if _d != 1:
                continue
            _sim = list(val.shape[:_pos]) + [1] + list(val.shape[_pos:])
            if _batch_hint is not None and _sim[0] != _batch_hint:
                continue
            _ok = True
            for _i, _sd in enumerate(_sshape):
                if _i == _pos or _i in _sym_dims or _i == 0:
                    continue
                if _sd == 1 and _sim[_i] != 1:
                    _ok = False
                    break
            if _ok:
                _cands.append(_pos)
        if len(_cands) == 1:
            input_map[tid] = val.unsqueeze(_cands[0])
    value = val = None              # the loops' last input, held by this frame otherwise
    self._drop_handed_inputs()
    self._parked_inputs = parked

    if self.mode == "triton_sequential":
        raw_outputs = self._run_triton_sequential(
            input_map, device_idx, skip_kills=skip_kills)
    else:
        raw_outputs = self._run_triton_compiled(
            input_map, device_idx, skip_kills=skip_kills)

    # Map tensor IDs to semantic output names
    outputs = {}
    for tid, tensor in raw_outputs.items():
        info = tensors_meta.get(tid, {})
        # `.get(key, default)` returns the default only when the KEY IS
        # ABSENT. A tensor carrying `"output_name": null` - which an
        # export may legitimately write for an intermediate - returned
        # None, and every such tensor then collapsed onto the single key
        # None: four outputs in, one out, silently, with the last writer
        # winning.
        #
        # Measured 2026-09-09 building segment graphs: a segment declared
        # four seam outputs and its run returned
        # `{None: NBXTensor(shape=(1, 21, 2048))}`.
        #
        # A null name is an ABSENT name. `or` says that; `get`'s default
        # does not. One rule for every engine: `output_key`.
        outputs[output_key(info, tid)] = tensor

    return outputs


def _run_triton_compiled(self, input_map: dict, device_idx: int,
                         skip_kills: Optional[bool] = None):
    """Execute via TritonSequence (arena + closures).

    `skip_kills` is an explicit flag threaded from the caller's
    flow handler. Default False (safe). The prior shape-based
    heuristic (`any(t.shape[1] == 1 for t in inputs)`) was removed
    because it cannot distinguish an LLM decode step
    (`input_ids` shape `(B, 1)`, 2D, seq_len=1) from a diffusion
    model's micro-conditioning input (`aspect_ratio` shape
    `(B, 1)`, 2D, a per-item scalar), so it fired `skip_kills=True`
    on PixArt batched-CFG runs and left every intermediate alive
    in the arena for the full 2495-op transformer forward pass →
    ~31 GB peak on V100 32 GB and OOM. Autoregressive flow handlers
    that genuinely benefit from skip_kills pass it explicitly
    (see `triton/flow/autoregressive.py`), diffusion flows leave
    it at the default.
    """
    self._ensure_triton_compiled(device_idx)
    # A component released and loaded again keeps its compiled sequence (`cleanup`), so the compile above does not
    # run again: the constants the first load bound in fp32 are bound here again, exactly that set - the reload's
    # weights arrive at the loader's width, and a release-and-reload must give the dtypes the first load had (one
    # plan, one DtypeEngine decision). Without it every request after the first ran those constants at fp16
    # (TinyLlama's block.0.input_norm.weight on a second `run --turns` turn, whose replay plan had frozen the fp32
    # copy); re-derived from the contract instead, the set differed from the first load's (DeepSeek-Coder-V2-Lite's
    # block.0.input_norm.weight fp32 where the first load ran it fp16: a certified-only miss on turn 2, 2026-11-08).
    if not self._fp32_constants_bound:
        _first_bound = getattr(self, "_fp32_bound_names", None)
        if _first_bound is not None:
            self._bind_fp32_constants(names=_first_bound)
    # Re-bind weights EVERY run - exact mirror of
    # _execute_compiled_graph, which rebuilds its weight_map and calls
    # bind_weights per execution (R30). The triton bind previously
    # lived only inside _ensure_triton_compiled's one-time compile
    # path: on a second serving request (persistent cleanup clears
    # every arena slot; streaming placements reload self._weights)
    # the weight slots stayed None, every weighted op NOP-propagated
    # None, and the first non-propagating consumer crashed
    # (aten.cat::0 'NoneType' has no attribute 'ndim' in the
    # rotary_embed chain - the second warm agent turn).
    # Thread pre_op_callback from the executor into TritonSequence.
    # Explicit per-call wins over the persistent hook (installed by
    # strategies like zero3). This mirrors the behaviour of
    # _execute_compiled_graph in native mode.
    cb = self._pre_op_callback or self._persistent_pre_op_callback
    # Replay v1 capability gate: stage-driven executors are outside
    # the standard flow contract (their call sites mark the flag).
    self._triton_seq._replay_ineligible = getattr(
        self, '_replay_ineligible', False)

    # Per-step setup, replay-aware. `bind_weights` (which ends with
    # compute_op_devices) exists to serve OP-BY-OP execution; a step
    # that will replay a frozen plan executes baked pointers instead,
    # and the host profile put this redundant re-bind at the heart of
    # the ~65 ms/token of host time (25 ms compute_op_devices +
    # 18.8 ms bind + ~45 ms of dict/str/arena churn under cProfile).
    # would_replay() is the SAME eligibility logic maybe_run uses,
    # side-effect-free; when it says yes, the weights are PARKED on
    # the sequence and run() binds them late if replay then declines
    # - the skip is never observable on the op-by-op path. Inputs,
    # symbols and seq-dependent constants still bind every step: the
    # replay reads fresh input values from those slots.
    from neurobrix.triton import replay as _replay_mod
    if (os.environ.get("NBX_LAZY_BIND", "1") != "0"
            and _replay_mod.would_replay(self._triton_seq, cb)):
        self._triton_seq._deferred_weight_bind = self._weights
    else:
        self._triton_seq.bind_weights(self._weights)
    self._triton_seq.bind_inputs(input_map)
    parked, self._parked_inputs = self._parked_inputs, {}
    if parked:
        self._triton_seq.defer_inputs({tid: v.upload for tid, v in parked.items()})
    self._triton_seq.bind_symbols({**input_map, **parked})     # a parked input's shape binds as any other's
    self._triton_seq.update_seq_dependent_constants()
    self._drop_handed_inputs(input_map)
    parked = None

    effective_skip_kills = bool(skip_kills) if skip_kills is not None else False
    self._triton_seq.run(skip_kills=effective_skip_kills, pre_op_callback=cb)
    return self._triton_seq.gather_outputs()


def _run_triton_sequential(self, input_map: dict, device_idx: int,
                           skip_kills: Optional[bool] = None):
    """Execute via TritonSequentialDispatcher (op-by-op, debuggable).

    `skip_kills` is accepted for signature parity with
    `_run_triton_compiled`; the sequential dispatcher does not use
    arena slots and therefore has no kill_slots concept - the flag
    is effectively ignored here.
    """
    if __import__("os").environ.get("NBX_DUMP_TIDS"):
        # NBX_DUMP_TIDS_PASS: per-run pass counter (mirror of the two
        # compiled-sequence dumps; pass 0 = first run, decode step k = pass k).
        self._seq_dump_pass = getattr(self, "_seq_dump_pass", -1) + 1
    del skip_kills  # unused, kept for signature parity
    from neurobrix.triton.sequential import TritonSequentialDispatcher
    # Precision contract of THIS component for the triton-sequential
    # engine: the same resolver as the compiled and triton paths, flag
    # only - no per-op island in that dispatcher yet, so the contract is
    # taken only when the record needs none (D-PRECISION-CONTRACT-TRITON-PARITY).
    _seq_safe, _seq_pins, _seq_narrow = self.precision_contract(
        "float16" if str(self.dtype) in ("float16", "torch.float16") else "float32")
    dispatcher = TritonSequentialDispatcher(
        device_idx=device_idx, compute_dtype=parse_dtype(self.dtype),
        activations_fp16_safe=bool(_seq_safe),
        precision_contract=(bool(_seq_safe), _seq_pins, _seq_narrow),
        graph_dtype=self._dag.get("torch_dtype"), stores_fp64=self._triton_stores_fp64())
    with dispatcher:                    # the wrappers' per-component context, for this run only
        return self._run_triton_sequential_ops(dispatcher, input_map, device_idx)


def _run_triton_sequential_ops(self, dispatcher, input_map: dict, device_idx: int):
    """The op-by-op loop of `_run_triton_sequential`, inside the dispatcher's run."""
    from neurobrix.core.runtime.symbols import SymbolResolver

    tensors = self._dag.get("tensors", {})
    ops_meta = self._dag.get("ops", {})
    exec_order = self._dag.get("execution_order", [])

    # Apply symbolic promotion (shared with triton-compiled mode) so
    # that ops like ones([23,23]) become ones([s1,s1]) →
    # ones([actual_seq_len, actual_seq_len]). MUST run before the
    # resolver is built and bound: the pass may insert runtime
    # symbols (nbx_rope_len) into symbolic_context, and they must
    # bind on the FIRST forward - prefill is exactly the forward
    # where an unbound rope-length symbol reads the table OOB.
    if not hasattr(self, '_seq_promotion_done'):
        from neurobrix.core.runtime.graph.promotion import promote_seq_len_scalars
        promote_seq_len_scalars(self._dag, tensors, ops_meta,
                                config_constants=self._resolve_config_constants())
        self._seq_promotion_done = True

    # Symbol resolver for symbolic shapes
    sym_ctx = self._dag.get("symbolic_context", {})
    sym_resolver = SymbolResolver(sym_ctx) if sym_ctx else None
    parked, self._parked_inputs = self._parked_inputs, {}
    if sym_resolver:
        sym_resolver.bind_from_inputs({**input_map, **parked},     # a parked input's shape binds as any other's
                                      self._dag.get("input_tensor_ids", []),
                                      tensors)
    parked_at = self._parked_first_readers(parked, exec_order, ops_meta) if parked else {}
    # The dispatcher resolves keyword attributes itself: a symbolic one evaluates through
    # this resolver (a scalar slot), never dropped as an unknown attribute.
    dispatcher.symbol_resolver = sym_resolver

    # Tensor store: maps tensor_id → NBXTensor
    store: Dict[str, Any] = {}

    # Weights already loaded as NBXTensor by load_weights() via lifecycle
    for tid, tdata in tensors.items():
        if tid.startswith("param::") or tid.startswith("buffer::"):
            wname = tdata.get("weight_name", "")
            _w = self._weights.get(wname) if wname else None
            if _w is None and wname:
                # Trailing-suffix fallback (R30 mirror of TritonSequence
                # bind_weights and the sequential resolver): a build can
                # store a weight under a SHORTER name than the graph param
                # when an `encoder.`/`model.` prefix is applied inconsistently
                # (Wan UMT5: graph `encoder.token_embed.weight` vs
                # `token_embed.weight` in the .nbx). Without this the embed
                # bound to nothing and the whole encoder propagated empty.
                # Strip leading prefix segments, longest-suffix first.
                _parts = wname.split('.')
                for _i in range(1, len(_parts)):
                    _w = self._weights.get('.'.join(_parts[_i:]))
                    if _w is not None:
                        break
            if _w is not None:
                store[tid] = _w
    # A container weight an op reads and the store does not hold is refused here, by
    # name, before the first op - the sequences' own door (R30), never a None handed to a
    # kernel (Allegro, 2026-10-04).
    from neurobrix.nbx.weight_presence import (
        loader_weight_consumers, refuse_unbound_weights)
    _key = (id(self._dag), len(self._dag.get("execution_order") or ()))
    _cached = getattr(self, "_tseq_loader_consumers", None)
    if _cached is None or _cached[0] != _key:     # once per graph, not per forward
        _cached = self._tseq_loader_consumers = (_key, loader_weight_consumers(self._dag))
    _consumers = _cached[1]
    refuse_unbound_weights(self._dag.get("component_name") or "?",
                           [(t, u) for t, u in _consumers.items() if t not in store], tensors)

    # Load inputs into store (POINT 1: cast through TritonDtypeEngine
    # to mirror DtypeEngine path at component entry - graph metadata
    # + Prism compute_dtype determine target dtype).
    cast_input_map = dispatcher.bind_inputs(input_map, tensors)
    for tid, tensor in cast_input_map.items():
        store[tid] = tensor
    tensor = None
    self._drop_handed_inputs(input_map, cast_input_map)

    # The store as the sequence surface a weight-pipelining strategy drives (zero3): one
    # view per graph, handed this pass's store, so its ratchet rebinds the weights the
    # dispatcher reads below instead of every host weight crossing at every use.
    _view = getattr(self, "_triton_seq_view", None)
    if _view is None or _view[0] != _key:
        from neurobrix.triton.sequential import SequentialWeightView
        _view = self._triton_seq_view = (_key, SequentialWeightView(exec_order, ops_meta))
    _view[1].bind_store(store)

    # Liveness analysis: mirror TritonSequence._compute_liveness
    # (triton/sequence.py:1394-1421) so the sequential dispatcher
    # reclaims intermediate VRAM after an op's last consumer.
    # Without this, `store` grows monotonically across the whole
    # component forward pass - fine for small LLMs (TinyLlama 4-D
    # intermediates, ≤ 5 GB), fatal for diffusion VAEs (Sana
    # DC-AE 32× upsamples to (1, C, 1024, 1024) tensors that
    # cumulate into > 32 GB if never freed). `dead_at_op[op_idx]`
    # lists the tids whose last use is this op; after dispatch we
    # `store.pop` them, which drops their Python refcount. Unlike
    # the compiled path, the sequential dispatcher has no in-flight
    # kernel overlap - every op call is synchronous from Python's
    # point of view - so `NBXTensor.__del__` → `free_device` at
    # refcount-0 is safe without an explicit sync_device().
    protected: set = set()
    for tid in tensors:
        if tid.startswith("param::") or tid.startswith("buffer::") \
                or (tid.startswith("input::") and tid not in self._consumed_input_tids):
            protected.add(tid)
    for tid in self._dag.get("output_tensor_ids", []):
        protected.add(tid)
    # Persistent tids (enable_hidden_states_capture - e.g. the pre-lm_head
    # hidden for image-AR LLMs whose graph output is text-vocab logits)
    # must survive liveness eviction in this mode too. R30 mirror of
    # _ensure_triton_compiled, which threads them into the dag's declared
    # outputs before the arena compile.
    for tid in self._persistent_tensor_ids:
        protected.add(tid)

    # The graph's liveness (core/runtime/liveness.py - the rule Prism prices and the arena
    # engines free by), dead outputs freed at their producer (the CogVideoX VAE all-at-once
    # decode accumulates ~27 GB of never-consumed conv-cache clones otherwise).
    dead_at_op = _liveness.dead_at_op(_liveness.last_uses(exec_order, ops_meta), protected)

    # Execute ops sequentially. Thread pre_op_callback here for
    # the same reason as _run_triton_compiled - zero3 (and any other
    # strategy that installs a persistent hook) needs to see every op
    # before dispatch so it can promote the block weights the op
    # needs to GPU. Without this the sequential path never fires the
    # hook and zero3-weighted ops run against CPU pointers.
    cb = self._pre_op_callback or self._persistent_pre_op_callback

    # Symmetric instrumentation parity with `_execute_native_graph`'s
    # NBX_NATIVE_LIVE_DUMP_EVERY. NBX_TRITONSEQ_LIVE_DUMP_EVERY=N logs
    # the NBX live_tracked counter every N ops as
    # `[OP_TRACE path=tritonseq op_idx=N op_uid=U live_mb=X out_ptr=P]`
    # so a sequential vs triton_sequential bisection has comparable
    # per-op builds. P-SANA-4KPX-RUNTIME 2026-05-07.
    _tsq_per = int(os.environ.get("NBX_TRITONSEQ_LIVE_DUMP_EVERY",
                                        "0") or "0")


    # Multi-device (pipeline_parallel) activation tracker - mirror of the
    # compiled hot loop's `current_activation_device` (sequence.py
    # _run_multi_device). Pipeline-parallel shards a component's weights
    # across GPUs; at a stage boundary the activation must move to the next
    # stage's weight device before the op runs. Starts on the component's
    # primary device. See the per-op transfer block below.
    _seq_current_dev = device_idx

    _type_interceptors = getattr(self, "_pending_triton_interceptors", None) or {}
    for op_idx, op_uid in enumerate(exec_order):
        op_data = ops_meta.get(op_uid)
        if op_data is None:
            continue
        for _ptid in parked_at.get(op_uid, ()):     # a parked input comes back right before its first reader
            store.update(dispatcher.bind_inputs({_ptid: parked.pop(_ptid).upload()}, tensors))

        if cb is not None:
            try:
                cb(op_idx, op_data)
            except Exception:
                # Callback must never break dispatch - match the
                # TritonSequence.run() contract where cb failures are
                # isolated from the compute loop.
                pass

        op_type = op_data.get("op_type", "")
        attrs = op_data.get("attributes", {})
        output_tids = op_data.get("output_tensor_ids", [])

        # MoE fused op - reads weights from store by tensor_id
        if op_type == "custom::moe_fused":
            result = self._execute_moe_fused_triton_sequential(attrs, store)
            if isinstance(result, tuple):
                for i, tid in enumerate(output_tids):
                    store[tid] = result[i] if i < len(result) else None
            elif output_tids:
                store[output_tids[0]] = result
            for dead_tid in dead_at_op.get(op_idx, ()):
                store.pop(dead_tid, None)
            continue

        # Resolve args from store
        raw_args = attrs.get("args", [])
        resolved_args = []
        for arg in raw_args:
            resolved_args.append(
                self._resolve_sequential_arg(arg, store, sym_resolver, dispatcher))

        # --- Pipeline-parallel cross-device stage handling (R30 mirror of
        # TritonSequence._run_multi_device + _set_op_devices). ---
        # An op's target device is where its weight/param input lives
        # (pipeline_parallel shards a component's weights per stage; params
        # are positional tensor args). With no weight, the activation stays
        # on the running device (_seq_current_dev). Every positional tensor
        # arg not already on target is moved there via a real D2D memcpy
        # (NBXTensor.to(device) is a no-op). Inert on single-GPU components
        # (target == device_idx → needs_move always False → scan only), so
        # the previously-green triton_sequential models are untouched.
        _target_dev = None
        for _a_meta in raw_args:
            if isinstance(_a_meta, dict) and _a_meta.get("type") in (
                    "tensor", "tensor_ref"):
                _atid = _a_meta.get("tensor_id", "") or ""
                if _atid.startswith("param::") or _atid.startswith("buffer::"):
                    _wt = store.get(_atid)
                    if _wt is not None and isinstance(_wt, Tensor):
                        _target_dev = _wt.device.index
                        break
        if _target_dev is None:
            _target_dev = _seq_current_dev
        for _i_a, _a in enumerate(resolved_args):
            if isinstance(_a, Tensor):
                if needs_move(_a, _target_dev):
                    resolved_args[_i_a] = transfer_tensor(_a, _target_dev)
            elif isinstance(_a, (list, tuple)):
                _new = [
                    transfer_tensor(_x, _target_dev)
                    if isinstance(_x, Tensor) and needs_move(_x, _target_dev)
                    else _x for _x in _a]
                resolved_args[_i_a] = type(_a)(_new)
        if _target_dev != _seq_current_dev:
            _nbx_device.select_for_launch(_target_dev)
            _seq_current_dev = _target_dev

        # Op_uid interceptor priority (matches CompiledSequence and
        # TritonSequence: op_uid > op_type > native dispatch). Without
        # this branch, triton_sequential silently bypasses Prism's
        # `register_op_uid_interceptors` plumbing - Sana 4Kpx VAE
        # conv::54 would arrive at the conv2d_wrapper with the raw
        # 36 GiB request shape (only the wrapper-internal 4 GiB
        # band-streaming would protect), retaining ~29 GB live and
        # OOMing on a 32 GB V100. Interceptors set
        # `self_manages_dtype = True` (see fused_upsample_conv.py)
        # so no dtype-engine AMP wrap needed here. R30 (Mode
        # Universality) parity, P-SANA-4KPX-RUNTIME 2026-05-05
        # bisection.
        try:
            if hasattr(self, '_op_uid_interceptors') and op_uid in self._op_uid_interceptors:
                resolved_kwargs = dispatcher.resolve_kwargs(attrs)
                _fn = self._op_uid_interceptors[op_uid]
                for _k, _v in self._sdpa_layout_kwargs(op_type, attrs, _fn).items():
                    resolved_kwargs.setdefault(_k, _v)
                result = _call_named(op_uid, _fn, resolved_args, resolved_kwargs)
            elif op_type in _type_interceptors:
                # The op_type interceptors the compiled Triton sequence
                # installs at compile (register_triton_interceptors): the
                # KV cache's attention and arange hooks. Without this
                # branch triton-sequential decoded with NO cache - every
                # token re-ran the whole context, where the PyTorch
                # sequential oracle decodes with it (R30; the MoE LMs'
                # tseq cells timed out on it, 2026-09-27).
                resolved_kwargs = dispatcher.resolve_kwargs(attrs)
                _fn = _type_interceptors[op_type]
                for _k, _v in self._sdpa_layout_kwargs(op_type, attrs, _fn).items():
                    resolved_kwargs.setdefault(_k, _v)
                result = _call_named(op_uid, _fn, resolved_args, resolved_kwargs)
            else:
                # Dispatch
                result = dispatcher.dispatch(op_type, resolved_args, attrs, op_uid=op_uid,
                                             op_record=op_data)
        except Exception as _e_seq:
            # Op-localized error (R30 mirror of the compiled "Failed at op"):
            # name the op_uid + which positional args were None so a
            # triton-sequential failure points straight at the producer.
            _none_pos = [i for i, a in enumerate(resolved_args) if a is None]
            # Descend into list-typed args (aten::cat & co): a None INSIDE
            # the tensor list is invisible to the positional scan above and
            # produced misleading "None args at positions [] of N" reports.
            # Name each None element with its graph tensor_id so the
            # failure points straight at the unbound/killed producer slot.
            _none_inner = []
            for _ai, _a in enumerate(resolved_args):
                if isinstance(_a, (list, tuple)):
                    _meta = raw_args[_ai] if _ai < len(raw_args) else None
                    _mlist = (_meta.get("elements") or _meta.get("tensors")
                              or _meta.get("value") or []) \
                        if isinstance(_meta, dict) else \
                        (_meta if isinstance(_meta, (list, tuple)) else [])
                    for _ei, _el in enumerate(_a):
                        if _el is None:
                            _etid = "?"
                            if _ei < len(_mlist) and isinstance(_mlist[_ei], dict):
                                _etid = _mlist[_ei].get("tensor_id", "?")
                            _none_inner.append(f"arg{_ai}[{_ei}]={_etid}")
            if os.environ.get("NBX_DEVICE_TRACE"):
                for _ai, _a in enumerate(resolved_args):
                    _log.debug(f"[DEVTRACE] FAILARG {op_uid} arg{_ai}: "
                               f"pytype={type(_a).__name__} "
                               f"device={getattr(_a,'_device',getattr(_a,'device','?'))} "
                               f"device_idx={getattr(getattr(_a, 'device', None), 'index', '?')} "
                               f"dtype={getattr(_a,'dtype','?')} "
                               f"shape={getattr(_a,'shape','?')}")
            from neurobrix.triton.symbols import impossible_extent_context
            raise RuntimeError(
                f"[triton-sequential] Failed at {op_uid} ({op_type}): "
                f"{type(_e_seq).__name__}: {_e_seq} | None args at positions "
                f"{_none_pos} of {len(resolved_args)}"
                + (f" | None list elements: {_none_inner}" if _none_inner
                   else "")
                + impossible_extent_context(_e_seq, resolved_args, sym_resolver)) from _e_seq

        # Store outputs
        if isinstance(result, tuple):
            for i, tid in enumerate(output_tids):
                store[tid] = result[i] if i < len(result) else None
        else:
            if output_tids:
                store[output_tids[0]] = result

        # === NBX_DUMP_TIDS (triton-sequential path, default-off) ===
        # Symmetric mirror of TritonSequence._maybe_dump_tid (compiled
        # hot loop) - same record schema via the shared nbx_tid_stats so
        # engine-vs-engine diffs align. Without this hook the
        # triton-sequential path was blind to the per-op dump diagnostic
        # (NBX_DUMP_TIDS produced no file at all in this mode).
        _td_path = os.environ.get("NBX_DUMP_TIDS")
        if _td_path and output_tids:
            if not hasattr(self, "_seq_dump_seen"):
                self._seq_dump_seen = set()
            _td_filters = [f for f in os.environ.get(
                "NBX_DUMP_TIDS_FILTER", "").split(",") if f]
            _td_pass_sel = os.environ.get("NBX_DUMP_TIDS_PASS")
            _td_pass = getattr(self, "_seq_dump_pass", 0)
            for _ot in output_tids:
                if _td_filters and not any(
                        f in _ot or f in op_uid for f in _td_filters):
                    continue
                if _td_pass_sel not in (None, "all") and _td_pass != int(_td_pass_sel):
                    continue
                _td_key = (_td_pass, op_uid, _ot) if _td_pass_sel is not None else _ot
                if _td_key in self._seq_dump_seen:
                    continue
                self._seq_dump_seen.add(_td_key)
                _t = store.get(_ot)
                if _t is None or not hasattr(_t, "data_ptr"):
                    continue
                try:
                    from neurobrix.triton.sequence import TritonSequence as _TS
                    _rec = {
                        "component": self._component_name,
                        "pass": _td_pass,
                        "tid": _ot,
                        "op_uid": op_uid,
                        "op_type": op_type,
                        **_TS.nbx_tid_stats(_t),
                    }
                    with open(_td_path, "a", encoding="utf-8") as _f_td:
                        json.dump({"engine": "triton_seq",
                                       "record": _rec}, _f_td)
                        _f_td.write("\n")
                except Exception as _e_td:
                    _log.debug(f"[NBX_DUMP_TIDS triton-seq] failed on {_ot}: "
                               f"{_e_td}")

        # === NBX_DUMP_RAW (raw tensor capture, default-off) ===
        # The Triton engine's brick (R33: NBXTensor -> numpy, no torch);
        # `<component>_<tid>.npy` pairs with the ATen sequential `.pt`.
        _raw_spec = os.environ.get("NBX_DUMP_RAW")
        if _raw_spec and output_tids:
            from neurobrix.triton.sequence import TritonSequence as _TS_raw
            _TS_raw.nbx_dump_raw(_raw_spec, str(self._component_name), op_uid,
                                 output_tids, store.get)

        # === NBX_DEVICE_TRACE (device-drift diagnosis, default-off) ===
        # Logs the first op whose output tensor lands on a device_idx !=
        # the component device, AND whenever the CURRENT cuda device has
        # drifted after an op (the host-roundtrip source). The earliest
        # CURDRIFT/DRIFT line names the culprit op for the triton-seq
        # cross-device "(cpu tensor?)" failure (deepseek-moe MoE routing).
        if os.environ.get("NBX_DEVICE_TRACE") and output_tids:
            try:
                _cur = _nbx_device.current()
                if _cur != device_idx:
                    _log.debug(f"[DEVTRACE] CURDRIFT after {op_uid} {op_type}: "
                               f"cur={_cur} != component {device_idx}")
                for _ot in output_tids:
                    _t = store.get(_ot)
                    _di = getattr(getattr(_t, "device", None), "index", None) if _t is not None else None
                    _dev = getattr(_t, "_device", None) if _t is not None else None
                    if _di is not None and _di != device_idx:
                        _log.debug(f"[DEVTRACE] DRIFT {op_uid} {op_type}: out {_ot} "
                                   f"device_idx={_di} device={_dev} != component {device_idx}")
            except Exception as _e_dt:
                # Diagnostics must never affect execution. This block only runs
                # when NBX_DEVICE_TRACE is explicitly set, so surface the
                # diagnostic's own failure (so it isn't silently useless when
                # enabled) and continue the op loop unchanged.
                _log.debug(f"[DEVTRACE] diagnostic failed at {op_uid} "
                           f"({op_type}): {type(_e_dt).__name__}: {_e_dt}")

        # === NBX_OP_FINGERPRINT (sequential path) ===
        # Symmetric mirror of TritonSequence's fingerprint emit
        # (triton/sequence.py:2554-2600). Without this hook the
        # sequential dispatcher cannot be op-diffed against the
        # compiled hot-loop - an R30 diagnostic asymmetry. Same
        # record schema {i, op_uid, op_type, tid, shape, dtype,
        # nbytes, hashed, sha} so the two JSONL files align by
        # op_uid. Gated, default-off, AFTER store / BEFORE evict so
        # the output tensor is still live. CAP / MAX semantics match
        # the compiled path.
        _fp_path_sq = os.environ.get("NBX_OP_FINGERPRINT", "")
        if _fp_path_sq and output_tids:
            try:
                from neurobrix.core.runtime.fingerprint import hashed_span as _span_sq
                _fp_max_sq = int(
                    os.environ.get("NBX_OP_FINGERPRINT_MAX", "0"))
                if not hasattr(self, "_fp_idx_sq"):
                    self._fp_idx_sq = 0
                _recs_sq = []
                for _ot in output_tids:
                    if _fp_max_sq and self._fp_idx_sq >= _fp_max_sq:
                        break
                    self._fp_idx_sq += 1
                    _t = store.get(_ot)
                    if _t is None or not hasattr(_t, "data_ptr"):
                        _recs_sq.append({"i": self._fp_idx_sq,
                                         "op_uid": op_uid,
                                         "op_type": op_type, "tid": _ot,
                                         "sha": "none"})
                        continue
                    _nb = triton_tensor_nbytes(_t)
                    _hb = _span_sq(_nb)          # the whole tensor unless a cap is asked by name
                    _recs_sq.append({
                        "i": self._fp_idx_sq, "op_uid": op_uid,
                        "op_type": op_type, "tid": _ot,
                        "shape": list(_t.shape), "dtype": str(_t.dtype),
                        "nbytes": _nb, "hashed": _hb,
                        "sha": inspection.digest(_t, "sha256", _hb)})
                with open(_fp_path_sq, "a", encoding="utf-8") as _f_sq:
                    for _r in _recs_sq:
                        json.dump(_r, _f_sq)
                        _f_sq.write("\n")
            except Exception as _e_fp_sq:
                _log.debug(f"[NBX_OP_FINGERPRINT seq] failed at {op_uid}: "
                           f"{_e_fp_sq}")

        # Evict tids whose last-use was this op. See the liveness
        # comment before the loop for the motivation.
        for dead_tid in dead_at_op.get(op_idx, ()):
            store.pop(dead_tid, None)

        # Tensor-value fingerprint build AFTER op runs, BEFORE
        # kill_slots evicts. Mirrors [VALUE_TRACE path=native] in
        # _execute_all_ops for sequential vs triton_sequential
        # value diff. Gated by NBX_VALUE_DUMP_EVERY=N.
        _vdt_per = int(os.environ.get("NBX_VALUE_DUMP_EVERY",
                                             "0") or "0")
        if _vdt_per > 0 and op_idx % _vdt_per == 0:
            try:
                _vdt_t = None
                if output_tids and output_tids[0] in store:
                    _vdt_t = store[output_tids[0]]
                _fp_t = self._value_fingerprint(_vdt_t)
                _log.debug(f"[VALUE_TRACE path=tritonseq op_idx={op_idx} "
                           f"op_uid={op_uid} samp={_fp_t}]")
            except Exception as _e_vdt:
                _log.debug(f"[VALUE_TRACE path=tritonseq op_idx={op_idx} "
                           f"op_uid={op_uid} ERR={_e_vdt}]")

        # Per-op symmetric build (post-cleanup, before next op runs).
        if _tsq_per > 0 and op_idx % _tsq_per == 0:
            try:
                # Sum NBX live across all devices for parity with
                # native path.
                _live = _nbx_memory.bytes_in_use() / 1024 / 1024
                _out_ptr = "?"
                if output_tids and output_tids[0] in store:
                    _t = store[output_tids[0]]
                    _out_ptr = str(getattr(_t, '_data_ptr',
                                           getattr(_t, 'data_ptr',
                                                   lambda: '?')()))
                _log.debug(f"[OP_TRACE path=tritonseq op_idx={op_idx} "
                           f"op_uid={op_uid} live_mb={_live:.0f} "
                           f"out={_out_ptr}]")
            except Exception:
                pass

    return _gather_tritonseq_outputs(self, store, _view)


def _gather_tritonseq_outputs(self, store: dict, _view):
    """Collect declared outputs, snapshot persistent tids, and unbind the sequential weight view."""
    # Gather outputs
    output_tids = self._dag.get("output_tensor_ids", [])
    outputs = {tid: store[tid] for tid in output_tids if tid in store and store[tid] is not None}
    # Capture declared outputs + persistent tids for get_hidden_states
    # (R30 mirror of the compiled-triton arena read in
    # _get_hidden_states_triton). Rebuilt from scratch every run so
    # decode steps observe the CURRENT step's tensors, never a stale
    # prefill capture.
    self._tritonseq_captured = dict(outputs)
    for tid in self._persistent_tensor_ids:
        if tid in store and store[tid] is not None:
            self._tritonseq_captured[tid] = store[tid]
    # The weight view held this pass's store (zero3 drives the pass through it): unbound here, or the whole
    # store - the pass's outputs included - outlived the pass until the next one rebound it (a temporal stream's
    # states, 3.6 GB, alive through the next chunk beside their copies; Wan2.1-T2V on 16 GB, 2026-10-17).
    _view[1].bind_store({})
    return outputs


def _resolve_sequential_arg(self, arg, store, sym_resolver, dispatcher, slot=None):
    """Resolve a single arg for sequential mode. `slot` is the slot an expression is
    evaluated for (core/runtime/symexpr.py): a top-level argument is SCALAR, a list
    element is a SHAPE - the mirror of both compiled sequences."""
    from neurobrix.core.runtime import symexpr as _symexpr
    slot = _symexpr.SCALAR if slot is None else slot
    if isinstance(arg, dict):
        atype = arg.get("type")
        if atype in ("tensor", "tensor_ref"):
            tid = arg.get("tensor_id")
            t = store.get(tid)
            if t is None and isinstance(tid, str) and tid.startswith("param::constant"):
                # Orphan scalar constant with no data in the container (e.g. a
                # HAT in-forward `mask[slice]=cnt` count, lifted via aten::lift_fresh
                # then consumed by aten::fill). The compiled path materialises it as
                # a 0-dim default (bind_weights `[]`, commit c0a1445); mirror that in
                # triton-sequential with an R33-pure 0-dim zero library tensor (it is
                # immediately `.item()`-ed by _meta_fill, so device is irrelevant).
                t = zeros([], dtype=DType.float32, device=0)   # the library's function, the device by its ordinal
            return t
        if atype == "tensor_tuple":
            # Every element or a refusal. A missing element was handed to the kernel as
            # None and a `cat` joined what remained - Flex.1-alpha's streamed joint
            # attention concatenated its text queries with nothing (df2588e7).
            items = [store.get(tid) for tid in arg.get("tensor_ids", [])]
            missing = [tid for tid, t in zip(arg.get("tensor_ids", []), items) if t is None]
            if missing:
                raise RuntimeError(
                    f"ZERO FALLBACK: a tensor list argument names {missing} and no tensor "
                    f"is held under that id (a seam not aliased, or a producer that never "
                    f"ran) - refused rather than passing a shorter list")
            return items
        if atype == "symbol":
            # Delegate to the resolver's own symbol semantics (bindings +
            # offset; an unbound symbol refuses by name) - the one evaluator
            # of core/runtime/symexpr.py. A bound value of 0 is bound.
            if sym_resolver:
                return sym_resolver.resolve(arg)       # unbound: refuses by name inside
            raise RuntimeError(
                f"ZERO FALLBACK: symbolic argument {arg.get('id')} met with no symbol "
                f"resolver; its build-time value {arg.get('trace_value', arg.get('trace'))} "
                "is a witnessed extent, not a value")
        if _symexpr.is_expression(arg):
            if sym_resolver:                           # an unbound factor refuses inside
                if slot == _symexpr.SCALAR:
                    return sym_resolver.resolve_scalar(arg)
                return sym_resolver.resolve(arg)
            raise RuntimeError(
                f"ZERO FALLBACK: symbolic expression of type {atype!r} met with no symbol "
                "resolver; its build-time value is a witnessed extent, not a value")
        if atype == "list":
            items = arg.get("value", [])
            return [self._resolve_sequential_arg(item, store, sym_resolver, dispatcher,
                                                 _symexpr.SHAPE)
                    for item in items]
        return dispatcher.resolve_attr(arg)
    if isinstance(arg, (list, tuple)):
        return [self._resolve_sequential_arg(item, store, sym_resolver, dispatcher,
                                             _symexpr.SHAPE)
                for item in arg]
    return arg


def _execute_moe_fused_triton_sequential(self, attrs: dict, store: dict):
    """Execute MoE fused op in triton sequential mode - delegates to triton/moe.py (the library's `fused_moe`)."""
    from neurobrix.triton.moe import execute_moe_fused

    from neurobrix.core.runtime.graph.moe_fusion import expert_weight_lists

    # Multi-gate blend: routing was computed in-graph by N gates and a
    # per-token modality mask blend (see moe_fusion._detect_gate_blends).
    # Mirror of the compiled/triton-compiled engines (R30).
    idx_tid, w_tid = attrs.get("topk_indices_tid"), attrs.get("topk_weights_tid")
    blended = idx_tid is not None and w_tid is not None
    choice_routing = attrs.get("choice_routing")
    cb_tid = choice_routing.get("choice_bias_tid") if isinstance(choice_routing, dict) else None

    if attrs.get("stacked_experts"):
        hidden = store.get(attrs["hidden_states_tid"])
        if hidden is None:
            raise RuntimeError("MoE fused (triton-sequential): hidden_states is None "
                               f"({attrs['hidden_states_tid']})")
        promo = StackedSlabPromotion(store.get, hidden.device.index)
        gate_ws, up_ws, down_ws = expert_weight_lists(attrs, promo)
        per_call = promo.per_call
    else:
        gate_ws, up_ws, down_ws = expert_weight_lists(attrs, store.get)
        per_call = False

    cache_key = f"triton_seq_{idx_tid if blended else attrs['gate_scores_tid']}"
    _layer = None if attrs.get("stacked_experts") else attrs["expert_gate_weight_ids"][0]
    _held = (self._expert_cards or {}).get(_layer) if _layer is not None else None
    if _held is not None:
        # A block whose experts another card holds whole (S3, `expert_store._hold_experts_on_cards`): the op runs
        # on that card against them (no store), its inputs crossing there and its result coming back.
        from neurobrix.core.device_utils import _parse_device
        card = _parse_device(_held[0])[1]
        hidden = store.get(attrs["hidden_states_tid"])
        home = hidden.device.index

        def _to_card(t):
            return t if t is None or t.device.index == card else transfer_tensor(t, card)
        out = execute_moe_fused(
            gate_scores=None if blended else _to_card(store.get(attrs["gate_scores_tid"])),
            hidden_states=_to_card(hidden),
            gate_weights=_held[1][0], up_weights=_held[1][1], down_weights=_held[1][2],
            top_k=attrs["top_k"], num_experts=attrs["num_experts"],
            norm_topk_prob=attrs.get("norm_topk_prob", True), cache_key=cache_key,
            topk_indices=_to_card(store.get(idx_tid)) if blended else None,
            topk_weights=_to_card(store.get(w_tid)) if blended else None,
            weights_per_call=False, expert_store=None, expert_layer=_layer,
            choice_routing=choice_routing, choice_bias=_to_card(store.get(cb_tid)) if cb_tid else None)
        _nbx_device.select(home)
        return out if out.device.index == home else transfer_tensor(out, home)
    return execute_moe_fused(
        gate_scores=None if blended else store.get(attrs["gate_scores_tid"]),
        hidden_states=store.get(attrs["hidden_states_tid"]),
        gate_weights=gate_ws,
        up_weights=up_ws,
        down_weights=down_ws,
        top_k=attrs["top_k"],
        num_experts=attrs["num_experts"],
        norm_topk_prob=attrs.get("norm_topk_prob", True),
        cache_key=cache_key,
        topk_indices=store.get(idx_tid) if blended else None,
        topk_weights=store.get(w_tid) if blended else None,
        weights_per_call=per_call,
        # Strategy `expert_store` (pytorch/strategies/expert_store.py): the routed experts are
        # served from the component's store, named by the layer's first gate weight id.
        expert_store=None if attrs.get("stacked_experts") else getattr(self, "_expert_store", None),
        expert_layer=None if attrs.get("stacked_experts") else attrs["expert_gate_weight_ids"][0],
        choice_routing=choice_routing, choice_bias=store.get(cb_tid) if cb_tid else None,
    )


def _ensure_triton_compiled(self, device_idx: int):
    """Compile triton sequence and bind weights (once).

    Weights are already in self._weights as NBXTensor (loaded by
    load_weights → _load_weights_triton). We just bind them.
    """
    if hasattr(self, '_triton_seq') and self._triton_seq is not None:
        return
    from neurobrix.triton.sequence import TritonSequence

    _nbx_device.select(device_idx)
    _nbx_device.select_for_launch(device_idx)

    # Persistent tids (e.g., hidden_states for image-AR LLMs where the
    # graph output is text logits) must be added to the dag's declared
    # outputs BEFORE compile(). TritonSequence's liveness analysis uses
    # `dag.output_tensor_ids` to protect slots from being freed; without
    # this, the hidden_tid's slot is reclaimed after its last use and
    # `gather_outputs([hidden_tid])` returns nothing. Native's
    # CompiledSequence uses a separate _persistent_tensor_ids set +
    # protect_tensor() hook; triton gets there via the dag outputs path.
    dag_for_triton = self._dag
    if self._persistent_tensor_ids:
        dag_for_triton = dict(self._dag)
        existing = list(self._dag.get("output_tensor_ids", []))
        extras = [t for t in self._persistent_tensor_ids if t not in existing]
        if extras:
            dag_for_triton["output_tensor_ids"] = existing + extras

    self._triton_seq = TritonSequence(
        dag_for_triton, device_idx=device_idx,
        compute_dtype=parse_dtype(self.dtype),
        config_constants=self._resolve_config_constants(),
        stores_fp64=self._triton_stores_fp64(),
        drain_cliff_bytes=self._deferred_drain_cliff_bytes)

    # Precision contract of THIS component for the triton engine: the
    # same resolver as the compiled path, flag AND per-op islands - the
    # Triton dtype engine pins the record's fp32 islands and narrows the
    # narrowable ops exactly as the compiled one (R30;
    # D-PRECISION-CONTRACT-TRITON-PARITY closed 2026-09-06).
    _safe, _pins, _narrow = self.precision_contract(
        "float16" if str(self.dtype) in ("float16", "torch.float16") else "float32", at_compile=True)
    self._triton_seq.set_precision_contract(bool(_safe), _pins, _narrow)

    self._triton_seq._consumed_input_tids = self._consumed_input_tids
    self._triton_seq.use_quantized_weights = (str(getattr(self, "quantize_weights", "none") or "none").lower() != "none")
    self._triton_seq.compile()

    # Weights already loaded as NBXTensor by load_weights(). The constants
    # every consumer computes in fp32 are bound in fp32 here, under the
    # dict's keys as they are - reconciling the keys here, earlier than the
    # one place that always did it, renamed the dict under code that still
    # reads it by the loader's keys (Real-ESRGAN's output turned to noise,
    # three rows crashed at their first decode op, 2026-09-08 00:45).
    self._bind_fp32_constants(narrow=_narrow, islands=_pins)
    self._triton_seq.bind_weights(self._weights)

    # Apply pending interceptors (registered before compilation)
    if hasattr(self, '_pending_triton_interceptors'):
        for op_type, func in self._pending_triton_interceptors.items():
            self._triton_seq.register_op_interceptor(op_type, func)
    self._bind_triton_uid_interceptors()

# Public entrypoints for core.runtime.graph_executor._triton_side()
krsc_loader_keys = _krsc_loader_keys
load_weights_triton = _load_weights_triton
bind_fp32_constants = _bind_fp32_constants
triton_stores_fp64 = _triton_stores_fp64
load_stored_constant = _load_stored_constant_triton
load_embedded_constant = _load_constant_triton
decode_constant_triton = _decode_constant_triton
run_triton = _run_triton
run_triton_compiled = _run_triton_compiled
run_triton_sequential = _run_triton_sequential
run_triton_sequential_ops = _run_triton_sequential_ops
resolve_sequential_arg = _resolve_sequential_arg
execute_moe_fused_triton_sequential = _execute_moe_fused_triton_sequential
ensure_triton_compiled = _ensure_triton_compiled
