"""
Compiled Ops - Autonomous Op Resolution for Compiled + Triton Modes

Two independent paths, ZERO crossover:

NATIVE/COMPILED MODE:
  - Ops resolved via torch.ops.aten / torch / F
  - DtypeEngine handles AMP casting

TRITON MODE:
  - COMPUTE ops → Triton kernels via dispatch.py (GPU)
  - METADATA ops → pure Python CPU handlers (shape/stride math only)
  - _get_pytorch_op is NEVER called. ZERO fallback to PyTorch.
  - Missing Triton kernel = CRASH with explicit error message.

ZERO DEPENDENCY: This module does NOT import from sequential_dispatcher.py
"""

import math
import torch
import torch.nn.functional as F

from neurobrix.pytorch.core.runtime.graph.device_attention import scaled_dot_product_attention as _device_sdpa
from typing import Any, Callable, Dict, Optional, Tuple
from neurobrix.pytorch.rng_pin import pinned_seed, pinned_normal, pinned_uniform
from neurobrix.pytorch.core.runtime.graph.attribute_bound_ops import bound_op
from neurobrix.core.optim.passes.dead_causal_mask import CAUSAL_FROM_MASK


# Row-stride alignment the memory-efficient attention kernel wants on its bias
# (PyTorch pads the LAST dim of the bias to this multiple and slices it back;
# on a broadcast [B,H,Sq,Sk] view that pad materialises B*H*Sq*Sk elements).
_ATTN_BIAS_ALIGN = 16


def _cast_attn_mask(mask, query):
    """Prepare the attention bias for the SDPA variants: the query's dtype,
    an aligned row stride, and NO full-size materialisation.

    A built mask reaches the attention as an EXPANDED view - a [B, 1, 1, Sk]
    (or [B, H, 1, Sk]) tensor broadcast to [B, H, Sq, Sk] with zero strides.
    Casting that view materialises B*H*Sq*Sk elements (79 MB per PixArt
    cross-attention, twice per block per step), and PyTorch then pads the
    result again for alignment. Instead: collapse the zero-stride dims to the
    base, cast the base, write it into a buffer whose last dim is a multiple
    of the kernel's alignment, keep the logical [.., Sk] slice (its row stride
    is now aligned, so PyTorch pads nothing), and re-expand as a view. Values
    and shape are unchanged; the kernel reads the same numbers (2026-09-05:
    0.29 s of copies per 20-step PixArt request).
    """
    if mask is None or not isinstance(mask, torch.Tensor):
        return mask
    if mask.dtype == torch.bool or mask.dim() == 0:
        return mask if mask.dtype == query.dtype or mask.dtype == torch.bool else mask.to(query.dtype)
    full_shape = tuple(mask.shape)
    # collapse broadcast (zero-stride) dims to size 1 - a view, no copy
    idx = tuple(slice(0, 1) if st == 0 and sz > 1 else slice(None)
                for sz, st in zip(mask.shape, mask.stride()))
    base = mask[idx] if any(st == 0 and sz > 1 for sz, st in zip(mask.shape, mask.stride())) else mask
    sk = base.shape[-1]
    aligned = ((sk + _ATTN_BIAS_ALIGN - 1) // _ATTN_BIAS_ALIGN) * _ATTN_BIAS_ALIGN
    if base.dtype == query.dtype and base.stride(-1) == 1 and (aligned == sk or base.stride(-2) % _ATTN_BIAS_ALIGN == 0):
        prepared = base
    else:
        buf = torch.empty(base.shape[:-1] + (aligned,), dtype=query.dtype, device=base.device)
        buf[..., :sk].copy_(base)
        if aligned != sk:
            buf[..., sk:].zero_()
        prepared = buf[..., :sk]
    return prepared.expand(full_shape) if tuple(prepared.shape) != full_shape else prepared


from neurobrix.pytorch.core.runtime.graph.attention_mask import (
    causal_at_end as _causal_at_end, require_causal_frozen_mask as _require_causal_frozen_mask)


def _mask_axis_short(mask_extent: int, seq: int) -> bool:
    """Is an attention-mask axis SHORTER than the sequence it must cover?

    An axis of extent 1 is not short: it broadcasts over the whole sequence,
    which is how every key-padding mask reaches attention - [B, 1, 1, Sk],
    the shape `_cast_attn_mask` above is written around. Reading it as short
    took the "build-time constant causal mask" branch and replaced a padding
    mask by `is_causal=True`: mochi-1-preview's joint video/text attention
    (mask [2, 1, 1, 4306]) ran causally over the raster-ordered video tokens
    in all 48 blocks - query 0 returned V row 0 exactly - and the compiled
    engine rendered a mosaic (measured 2026-10-04 against the vendor's own
    block-0 inputs: ours to_out head -26.3584, causal reproduction -26.3618,
    masked vendor-equivalent 0.0720).
    """
    return 1 < mask_extent < seq


# Read-only placeholders for the side outputs of the ATen attention variants
# (no consumer in an inference graph). Cached: a fresh torch.tensor(0, device=)
# per call is a pageable host-to-device copy followed by a stream sync.
_PLACEHOLDER_PHILOX: Dict[Any, tuple] = {}
_PLACEHOLDER_ZEROS: Dict[tuple, torch.Tensor] = {}


def _placeholder_philox(device) -> tuple:
    key = str(device)
    pair = _PLACEHOLDER_PHILOX.get(key)
    if pair is None:
        pair = (torch.zeros((), device=device, dtype=torch.int64),
                torch.zeros((), device=device, dtype=torch.int64))
        _PLACEHOLDER_PHILOX[key] = pair
    return pair


def _placeholder_zeros(shape, device, dtype) -> torch.Tensor:
    key = (tuple(shape), str(device), dtype)
    t = _PLACEHOLDER_ZEROS.get(key)
    if t is None:
        if len(_PLACEHOLDER_ZEROS) > 64:   # bounded: shapes change with the request
            _PLACEHOLDER_ZEROS.clear()
        t = torch.zeros(shape, device=device, dtype=dtype)
        _PLACEHOLDER_ZEROS[key] = t
    return t


def _k_is_pre_transposed(q, k, attrs, op_name: str) -> bool:
    """Is this op's K in (batch, heads, head_dim, seq) rather than (b,h,s,d)?

    The graph is the authority: `GraphExecutor._mark_sdpa_k_layout` walks
    the producer chain of K at load and records the answer on the op. It is
    consulted here rather than re-derived, because the run-time derivation
    - K's second-to-last axis equals Q's last - cannot tell the two layouts
    apart when the sequence length equals the head dimension, and there it
    used to decline to transpose and hand attention a K with its axes
    crossed (measured 2026-09-07: TinyLlama, head_dim 64, a 64-token prompt,
    argmax 29892 at logit 6.41 where the float64 oracle says 3864 at 22.36).

    When the op carries no recorded layout - a graph built before the pass,
    or one assembled by hand - the shape test still runs, but the ambiguous
    square case refuses instead of guessing.
    """
    if k is None or q is None or getattr(k, "ndim", 0) != 4 or getattr(q, "ndim", 0) != 4:
        return False
    recorded = (attrs or {}).get("nbx_k_pre_transposed")
    if recorded is not None:
        return bool(recorded)
    if k.shape[-1] == q.shape[-1] and k.shape[-2] == q.shape[-2] == q.shape[-1]:
        raise RuntimeError(
            f"{op_name}: K is square ({tuple(k.shape)}) with seq_len == "
            f"head_dim, so its layout cannot be read from its shape, and the "
            f"graph carries no recorded layout for this op. Refusing to guess.")
    return k.shape[-1] != q.shape[-1] and k.shape[-2] == q.shape[-1]


def _safe_is_causal(val: Any) -> bool:
    """Convert is_causal to Python bool. Handles tensor, int, bool, and float args.

    CRITICAL: Flex FlowMatch passes is_causal as a tensor. DtypeEngine may
    downcast it to fp16. Must extract bool value or default to False.
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, torch.Tensor):
        return bool(val.item()) if val.numel() == 1 else False
    if isinstance(val, (int, float)):
        return bool(val)
    return False


def _safe_dropout(val: Any) -> float:
    """Convert dropout_p to Python float. Handles tensor and numeric args."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, torch.Tensor):
        return float(val.item()) if val.numel() == 1 else 0.0
    return 0.0


def _tensor_to_int(val: Any) -> Any:
    """Convert 0-d tensor to Python int if needed."""
    if isinstance(val, torch.Tensor) and val.ndim == 0:
        return int(val.item())
    return val


def _tensor_to_int_or_none(val: Any) -> Any:
    """Convert 0-d tensor to Python int, or return None if None."""
    if val is None:
        return None
    return _tensor_to_int(val)


# ============================================================================
# OP RESOLVER - Main Entry Point
# ============================================================================

class CompiledOpResolver:
    """
    Autonomous op resolution for compiled mode.

    This is the ONLY source of truth for compiled mode operations.
    No dependency on NativeATenDispatcher.
    """

    def __init__(self, device: torch.device, dtype: torch.dtype, graph_dtype: Optional[torch.dtype] = None,
                 amp_enabled: bool = True, use_triton: bool = False,
                 activations_fp16_safe: bool = False, fp32_op_uids=None,
                 narrow_op_uids=None, hardware=None, attention_budget=None, use_quantized_weights: bool = False,
                 vendor_profile: Optional[str] = None):
        self.device = device
        # The chip's vendor profile (`ComponentAllocation.vendor_profile`): the file listing the fused ops this device
        # runs compiled (`inductor_fusions`), never `hardware`'s architecture (an M4 Pro's names the family).
        self.vendor_profile = vendor_profile
        # Prism's attention scores budget (pytorch/prism/attention_scratch.py): the figure a device writing full scores
        # cuts its attention at; None where the plan states none.
        self.attention_budget = attention_budget
        self.dtype = dtype
        self.use_triton = False  # triton mode now uses triton/ package directly
        self._op_cache: Dict[str, Callable] = {}
        self.use_quantized_weights = bool(use_quantized_weights)

        # DtypeEngine: single entry point for all dtype decisions
        from neurobrix.pytorch.core.dtype.engine import DtypeEngine
        self.dtype_engine = DtypeEngine(dtype, graph_dtype=graph_dtype, amp_enabled=amp_enabled,
                                        activations_fp16_safe=activations_fp16_safe,
                                        fp32_op_uids=fp32_op_uids,
                                        narrow_op_uids=narrow_op_uids,
                                        hardware=hardware, device=device)

    def _fusion_chip(self) -> Optional[Tuple[str, str]]:
        """(vendor, the chip's vendor profile) whose listing of fused ops this device compiles (`inductor_fusions`);
        None on no hardware profile."""
        hardware = self.dtype_engine.hardware
        return None if hardware is None else (hardware[0], self.vendor_profile)

    # ========================================================================
    # PUBLIC API
    # ========================================================================

    def get_op_func(self, op_name: str, attrs: Dict[str, Any],
                    op_uid: Optional[str] = None) -> Callable:
        """
        Get the function for an operation with all logic pre-baked.

        Args:
            op_name: The bare operation name (without aten:: prefix)
            attrs: The operation attributes from graph.json

        Returns:
            A callable that executes the operation (AMP-wrapped if applicable)
        """
        # lift_fresh is special - not dtype-related
        if op_name == "lift_fresh":
            return self._make_lift_fresh(attrs)

        # _to_copy and all other ops go through DtypeEngine.compile_op()
        if op_name == "_to_copy":
            return self.dtype_engine.compile_op(f"aten::{op_name}", None, attrs)

        # Resolve the raw function via special handlers or standard lookup
        func = self._resolve_op_func(op_name, attrs, op_uid=op_uid)

        # DtypeEngine wraps with AMP casting at compile time
        # Custom ops already have their prefix; only add aten:: for standard ops
        dtype_op_type = op_name if "::" in op_name else f"aten::{op_name}"
        return self.dtype_engine.compile_op(dtype_op_type, func, attrs, op_uid=op_uid)

    def _resolve_op_func(self, op_name: str, attrs: Dict[str, Any],
                         op_uid: Optional[str] = None) -> Callable:
        """Resolve raw op function (before DtypeEngine wrapping).

        Native/compiled mode only. Triton mode uses triton/ package.
        """
        # ── NATIVE MODE: special handlers for complex ATen signatures ──
        # [PINNED NOISE] R30 mirror of the sequential dispatcher's block and
        # the triton rand wrappers: under NBX_FORCE_RAND_SEED all engines
        # draw from ONE shared numpy RandomState (this branch's pytorch/rng_pin.py,
        # the Triton branch's twin), so a
        # stochastic vocoder (s3gen CFM + NSF/SineGen source) is reproducible
        # per engine and draw-coupled across engines. The compiled path was
        # the uncovered side (MiniCPM-o HiFT pin rows, 2026-08-02). Default
        # off → native torch RNG unchanged.
        if op_name in ("randn_like", "rand_like", "randn", "rand"):
            return self._make_pinned_rand(op_name)
        if op_name == "slice":
            return self._make_slice()
        if op_name == "narrow":
            return self._make_narrow()
        if op_name == "select":
            return self._make_select()
        if op_name in ("squeeze", "unsqueeze"):
            return self._make_squeeze_unsqueeze(op_name)
        if op_name == "transpose":
            return self._make_transpose()
        if op_name in ("split", "chunk"):
            return self._make_split_chunk(op_name)
        if op_name == "expand":
            return self._make_expand()
        if op_name == "cat":
            return self._make_cat()
        if op_name in ("view", "_unsafe_view"):
            return self._make_view_reshape()
        if op_name == "_pack_padded_sequence":
            return self._make_pack_padded_sequence()
        if op_name == "set":
            return self._make_set()
        if op_name == "_local_scalar_dense":
            return self._make_local_scalar_dense()
        if op_name == "copy":
            return lambda x, src, *a, **k: x.copy_(src)
        if op_name == "_cudnn_rnn":
            return self._make_cudnn_rnn()
        if op_name == "rsqrt":
            return self._make_rsqrt()
        if op_name == "embedding":
            return self._make_embedding()
        if op_name in ("gather", "index_select"):
            return self._make_gather_index_select(op_name)
        if op_name in ("index_add", "scatter", "scatter_add"):
            return self._make_scatter_ops(op_name)
        if op_name == "custom::rms_norm" or op_name == "rms_norm":
            return self._make_rms_norm(attrs)
        from neurobrix.pytorch.kernels.ops.fusion_store_torch import FUSED_OP_NAMES, inductor_fusions, resolve_fused_op
        if op_name in FUSED_OP_NAMES:
            return resolve_fused_op(op_name, attrs, inductor_fusions(self._fusion_chip()))
        if op_name == "custom::gated_delta_rule" or op_name == "gated_delta_rule":
            return self._make_gated_delta_rule(attrs)
        if "scaled_dot_product" in op_name and "attention" in op_name:
            return self._make_attention(op_name, attrs, op_uid=op_uid)
        if op_name in ("upsample_nearest2d", "upsample_bilinear2d", "upsample_bicubic2d",
                       "upsample_nearest1d", "upsample_linear1d",
                       "_upsample_nearest_exact2d", "_upsample_nearest_exact1d"):
            return self._make_upsample(op_name)
        if op_name == "roll":
            return self._make_roll()
        if op_name == "as_strided":
            return self._make_as_strided()
        if op_name == "unfold_backward":
            return self._make_unfold_backward()
        if op_name == "native_group_norm":
            return self._make_native_group_norm()
        return bound_op(op_name, attrs) or self._get_standard_op(op_name)

    # ========================================================================
    # SPECIAL OP FACTORIES
    # ========================================================================

    def _make_roll(self) -> Callable:
        """`torch.roll` into ONE output: every rolled dim's blocks copied from the input straight into their places
        (per dim the tail [n-s, n) lands at [0, s), the head at [s, n)). `torch.roll` over several dims rolls one dim
        after the other and holds an intermediate beside its input and output - HAT-S at 2048 px on 16 GB, the
        shifted-window roll held three 2 304 MB maps where its price holds two (2026-10-22). The Triton engine's
        `roll_wrapper` does the same, by its own code (R30)."""
        from itertools import product

        def roll_one_output(x, shifts, dims=()):
            shifts = [shifts] if isinstance(shifts, int) else list(shifts)
            dims = [dims] if isinstance(dims, int) else list(dims or ())
            if not dims:
                return torch.roll(x, shifts)          # the flattened roll: one dim, no intermediate
            moves = []
            for shift, dim in zip(shifts, dims):
                dim = dim % x.dim()
                n = int(x.shape[dim])
                k = int(shift) % n
                if k:
                    moves.append([(dim, n - k, 0, k), (dim, 0, k, n - k)])
            if not moves:
                return x.clone()
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
            for blocks in product(*moves):
                src, dst = x, out
                for dim, frm, to, length in blocks:
                    src = src.narrow(dim, frm, length)
                    dst = dst.narrow(dim, to, length)
                dst.copy_(src)
            return out
        return roll_one_output

    def _make_lift_fresh(self, attrs: Dict[str, Any]) -> Callable:
        """
        Create lift_fresh function with all logic pre-compiled.

        lift_fresh is used by FakeTensorMode to mark tensors as "fresh".
        Graph capture sometimes incorrectly links to wrong tensor, causing
        shape mismatches. This handles all those cases.

        CRITICAL: Sana/Gemma2 text encoders have KV-cache patterns where:
        - input_shapes: [[1, 506, 1024]] (real tensor)
        - output_shapes: [[0]] (FakeTensor capture error)

        For these cases, we MUST passthrough the input - the [0] output shape
        is a builder bug, not the actual expected output.
        """
        output_shapes = attrs.get("output_shapes", [])
        input_shapes = attrs.get("input_shapes", [])
        expected_output_shape = output_shapes[0] if output_shapes else None
        expected_input_shape = input_shapes[0] if input_shapes else None

        # Case 1: Graph expected scalar (shape=[])
        if expected_output_shape == []:
            def lift_fresh_scalar(inp):
                if inp is None:
                    return None
                if not isinstance(inp, torch.Tensor) or inp.ndim == 0:
                    return inp
                # Multi-dim tensor but expected scalar - compute scale
                # This handles embedding *= sqrt(hidden_size) where builder captured
                # the scalar but runtime produces the weight tensor instead.
                # UNIVERSAL: derive hidden_size from tensor shape, not a lookup table.
                if len(inp.shape) >= 2:
                    hidden_size = inp.shape[-1]
                    scale = math.sqrt(hidden_size)
                    return torch.tensor(scale, dtype=inp.dtype, device=inp.device)
                return torch.tensor(1.0, dtype=inp.dtype, device=inp.device)
            return lift_fresh_scalar

        # Case 2: Graph expected empty tensor (shape=[0])
        # Return empty tensor so downstream cat() will filter it out.
        # This matches sequential_dispatcher.py behavior (lines 187-192).
        if expected_output_shape == [0]:
            def lift_fresh_empty(inp):
                if inp is None:
                    return None
                if not isinstance(inp, torch.Tensor):
                    return inp
                return torch.empty(0, dtype=inp.dtype, device=inp.device)
            return lift_fresh_empty

        # Case 3: Normal pass-through
        def lift_fresh_passthrough(inp):
            if inp is None:
                return None
            return inp
        return lift_fresh_passthrough

    def _make_rsqrt(self) -> Callable:
        """Create stable rsqrt function that prevents division by zero."""
        def rsqrt_stable(inp):
            if isinstance(inp, torch.Tensor):
                clamped = torch.clamp(inp, min=1e-10)
                return torch.rsqrt(clamped)
            return torch.rsqrt(inp)
        return rsqrt_stable

    def _make_pinned_rand(self, op_name: str) -> Callable:
        """The graph's random draws. [PINNED NOISE] first (see the
        _resolve_op_func registration comment); else the run's generator
        (`graph/run_generator`: the one that draws the initial and scheduler
        noise, as the vendor pipeline's single generator); else, on a run
        with none (seedless), torch's global stream."""
        is_uniform = op_name in ("rand", "rand_like")
        is_like = op_name.endswith("_like")
        aten_fn = getattr(torch.ops.aten, op_name)

        def pinned_rand(*args, **kwargs):
            from neurobrix.pytorch.core.runtime.graph import run_generator
            if is_like and args and isinstance(args[0], torch.Tensor):
                ref = args[0]
                shp = list(ref.shape)
                dev = kwargs.get("device") or ref.device
                dt = kwargs.get("dtype") or ref.dtype
            else:
                shp = list(args[0]) if args else []
                dev = kwargs.get("device") or self.device
                dt = kwargs.get("dtype") or torch.float32
            if pinned_seed() is None:
                drawn = run_generator.draw(op_name, shp, dt, dev)
                return drawn if drawn is not None else aten_fn(*args, **kwargs)
            arr = pinned_uniform(shp) if is_uniform else pinned_normal(shp)
            return torch.from_numpy(arr).to(device=dev, dtype=dt)
        return pinned_rand

    def _make_slice(self) -> Callable:
        """Create slice wrapper - clamps end to dim size, uses narrow."""
        def slice_wrapper(input_tensor, dim, start=None, end=None, step=1):
            dim = _tensor_to_int(dim)
            start = _tensor_to_int_or_none(start) or 0
            dim_size = input_tensor.size(dim) if hasattr(input_tensor, 'size') else input_tensor.shape[dim]
            end = _tensor_to_int_or_none(end)
            if end is None or end > dim_size:
                end = dim_size
            if start < 0:
                start = max(0, dim_size + start)
            if end < 0:
                end = max(0, dim_size + end)
            # ATen slice semantics clamp START to the dim size as well: an
            # out-of-range start yields an EMPTY slice, never an error
            # (x[:, 88:] on a 3-sized dim is legal and empty - a built dead
            # branch, e.g. a patch-embed image path built past the clip
            # length, must replay as the same empty chain the sequential
            # oracle produces; narrow() alone rejects start > size).
            start = min(start, dim_size)
            length = max(0, end - start)
            result = input_tensor.narrow(dim, start, length)
            if step is not None:
                step = _tensor_to_int(step)
                if step != 1:
                    # TRUE strided slice: narrow(start, end) then ::step is
                    # exactly x[start:end:step]. The previous code only
                    # narrowed to ceil(length/step) CONTIGUOUS elements -
                    # cos[..., 0::2] silently became cos[..., 0:56] and the
                    # rotate-half RoPE consumed wrong table halves
                    # (SANA-Video compiled: sin slice off by a full half,
                    # mul l2 695 vs oracle 460 while the cat'd tables matched
                    # exactly). No earlier model used step>1 slices in
                    # compiled, so the truncation never fired.
                    pdim = dim if dim >= 0 else dim + result.dim()
                    idx = (slice(None),) * pdim + (slice(None, None, step),)
                    result = result[idx]
            return result
        return slice_wrapper

    def _make_narrow(self) -> Callable:
        """Create narrow wrapper - pure tensor method, no aten dispatch."""
        def narrow_wrapper(input_tensor, dim, start, length):
            dim = _tensor_to_int(dim)
            start = _tensor_to_int(start)
            length = _tensor_to_int(length)
            return input_tensor.narrow(dim, start, length)
        return narrow_wrapper

    def _make_select(self) -> Callable:
        """Create select wrapper - pure tensor method, no aten dispatch."""
        def select_wrapper(input_tensor, dim, index):
            dim = _tensor_to_int(dim)
            index = _tensor_to_int(index)
            return input_tensor.select(dim, index)
        return select_wrapper

    def _make_squeeze_unsqueeze(self, op_name: str) -> Callable:
        """Create squeeze/unsqueeze wrapper that converts dim to Python int."""
        if op_name == "squeeze":
            raw_op = torch.squeeze
        else:
            raw_op = torch.unsqueeze

        def dim_wrapper(input_tensor, dim=None):
            if dim is not None:
                dim = _tensor_to_int(dim)
                return raw_op(input_tensor, dim=dim)
            if op_name == "squeeze":
                return raw_op(input_tensor, dim=None)  # type: ignore[call-arg]
            else:
                # unsqueeze requires dim parameter
                raise ValueError("unsqueeze requires dim parameter")
        return dim_wrapper

    def _make_transpose(self) -> Callable:
        """Create transpose wrapper that converts dims to Python ints."""
        raw_op = torch.transpose

        def transpose_wrapper(input_tensor, dim0, dim1):
            dim0 = _tensor_to_int(dim0)
            dim1 = _tensor_to_int(dim1)
            return raw_op(input_tensor, dim0, dim1)
        return transpose_wrapper

    def _make_split_chunk(self, op_name: str) -> Callable:
        """Create split/chunk wrapper that converts args to Python ints."""
        raw_op = torch.split if op_name == "split" else torch.chunk

        def split_wrapper(input_tensor, split_size_or_sections, dim=0):
            if isinstance(split_size_or_sections, torch.Tensor):
                split_size_or_sections = int(split_size_or_sections.item())
            dim = _tensor_to_int(dim)
            return raw_op(input_tensor, split_size_or_sections, dim)
        return split_wrapper

    def _make_embedding(self) -> Callable:
        """Create embedding wrapper that ensures int64 indices.

        ATen signature: torch.embedding(weight, indices, ...)
        """
        raw_op = torch.embedding

        def embedding_wrapper(weight, indices, *args, **kwargs):
            # Ensure indices are int64 (not float)
            if isinstance(indices, torch.Tensor) and indices.is_floating_point():
                indices = indices.long()
            return raw_op(weight, indices, *args, **kwargs)
        return embedding_wrapper

    def _make_gather_index_select(self, op_name: str) -> Callable:
        """Create gather/index_select wrapper with int conversion."""
        if op_name == "gather":
            raw_op = torch.gather
        else:
            raw_op = torch.index_select

        def index_wrapper(input_tensor, dim, index, *args, **kwargs):
            dim = _tensor_to_int(dim)
            if isinstance(index, torch.Tensor) and index.is_floating_point():
                index = index.long()
            return raw_op(input_tensor, dim, index, *args, **kwargs)
        return index_wrapper

    def _make_scatter_ops(self, op_name: str) -> Callable:
        """Create scatter/scatter_add/index_add wrapper with int conversion."""
        if op_name == "scatter":
            raw_op = torch.scatter
        elif op_name == "scatter_add":
            raw_op = torch.scatter_add
        else:  # index_add
            raw_op = torch.index_add

        def scatter_wrapper(input_tensor, dim, index, src, *args, **kwargs):
            dim = _tensor_to_int(dim)
            if isinstance(index, torch.Tensor) and index.is_floating_point():
                index = index.long()
            # ATen requires self.dtype == src.dtype; AMP can upcast one
            # branch only (mirror of the sequential dispatcher's guard -
            # follow `self`, the DtypeEngine owns the compute dtype).
            if (isinstance(src, torch.Tensor)
                    and isinstance(input_tensor, torch.Tensor)
                    and src.is_floating_point()
                    and input_tensor.is_floating_point()
                    and src.dtype != input_tensor.dtype):
                src = src.to(input_tensor.dtype)
            return raw_op(input_tensor, dim, index, src, *args, **kwargs)
        return scatter_wrapper

    def _make_rms_norm(self, attrs: Dict[str, Any]) -> Callable:
        """
        Create RMS normalization function.

        Pattern-reassembled from: pow(x,2) → mean → add(eps) → rsqrt → mul(x) → [cast] → mul(weight)

        Calling convention: CompiledSequence calls op.func(*args, **kwargs)
        where args = (x_tensor, weight_tensor) and kwargs may include epsilon.
        Epsilon is captured in closure at compile time.
        """
        from neurobrix.pytorch.core.dtype.engine import rms_norm_fp32
        epsilon = attrs.get("epsilon", attrs.get("kwargs", {}).get("epsilon", 1e-6))

        def _rms_norm_fn(x, weight, **kwargs):
            # fp32-variance RMSNorm; the dtype-upcast policy lives in the engine.
            return rms_norm_fp32(x, weight, epsilon)

        return _rms_norm_fn

    def _make_gated_delta_rule(self, attrs: Dict[str, Any]) -> Callable:
        """Create dynamic PyTorch ``custom::gated_delta_rule`` callable."""
        from neurobrix.pytorch.core.runtime.graph.gated_delta_rule_torch import (
            execute_gated_delta_rule_torch,
        )

        kw_attr = attrs.get("kwargs", {}) or {}
        qk_l2norm = bool(attrs.get("qk_l2norm", kw_attr.get("qk_l2norm", True)))
        eps = float(attrs.get("eps", kw_attr.get("eps", 1e-6)))
        scale = attrs.get("scale", kw_attr.get("scale", None))
        if scale is not None:
            scale = float(scale)

        def _gdr_fn(q, k, v, g, beta, state=None, **kwargs):
            return execute_gated_delta_rule_torch(
                q, k, v, g, beta, state,
                qk_l2norm=bool(kwargs.get("qk_l2norm", qk_l2norm)),
                eps=float(kwargs.get("eps", eps)),
                scale=kwargs.get("scale", scale),
                return_state=bool(kwargs.get("return_state", False)),
            )

        _gdr_fn.self_manages_dtype = True  # type: ignore[attr-defined]
        return _gdr_fn

    def _make_attention(self, op_name: str, attrs: Dict[str, Any],
                        op_uid: Optional[str] = None) -> Callable:
        """
        Create scaled_dot_product_attention function with variant handling.

        Handles ATen SDPA variants with different return signatures:
        - _scaled_dot_product_flash_attention_for_cpu → (output, lse)
        - _scaled_dot_product_efficient_attention     → (output, lse, seed, offset)
        - _scaled_dot_product_flash_attention         → (output, lse, seed, offset)
        - scaled_dot_product_attention                → output

        NeuroBrix executes the op as built. DtypeEngine handles dtype.
        """
        raw_name = op_name.replace("aten::", "")
        base_name = raw_name.split(".")[0]

        # The captured `is_causal` lives in the op attributes. Some transformers
        # versions call SDPA with is_causal=True + attn_mask=None (chatterbox t3),
        # while others ship an explicit causal mask (is_causal=None, mask tensor).
        # The runtime kwargs at call time may not carry the flag, so default to the
        # built attribute - otherwise a causal attention silently runs bidirectional
        # (future-token leakage). Mask-based models build is_causal=None and keep the
        # explicit-mask path below; non-causal encoders build is_causal=None too.
        _attr_is_causal = _safe_is_causal(attrs.get("is_causal", False))
        _causal_from_mask = bool(attrs.get(CAUSAL_FROM_MASK))

        if base_name == "_scaled_dot_product_flash_attention_for_cpu":
            def flash_cpu_attention(q, k, v, dropout_p=0.0, is_causal=False, **kwargs):
                q, k, v = self.dtype_engine.align_attention_operands(q, k, v)
                if _k_is_pre_transposed(q, k, attrs, op_name):
                    k = k.transpose(-2, -1)
                scale = kwargs.get("scale", None)
                attn_mask = _cast_attn_mask(kwargs.get("attn_mask", None), q)
                output = _device_sdpa(
                    q, k, v, hardware=self.dtype_engine.hardware, budget=self.attention_budget,
                    attn_mask=attn_mask,
                    dropout_p=_safe_dropout(dropout_p),
                    is_causal=_safe_is_causal(is_causal),
                    scale=scale,
                )
                lse = torch.zeros((q.shape[0], q.shape[1], q.shape[2]),
                                  device=q.device, dtype=q.dtype)
                return output, lse
            return flash_cpu_attention

        if base_name in ("_scaled_dot_product_efficient_attention",
                         "_scaled_dot_product_flash_attention"):
            def efficient_attention(q, k, v, attn_bias=None, compute_lse=False,
                                   dropout_p=0.0, is_causal=False, scale=None, *args):
                q, k, v = self.dtype_engine.align_attention_operands(q, k, v)
                if _k_is_pre_transposed(q, k, attrs, op_name):
                    k = k.transpose(-2, -1)
                # The memory-efficient kernel takes strided [B, H, S, D]
                # views as long as the head dim is contiguous - the layout
                # every `view → transpose` produces. Forcing .contiguous()
                # here copied q, k and v before each attention (2,240 copies
                # per 20-step PixArt request, 2026-09-05); only a last-dim
                # stride != 1 needs the copy.
                q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
                attn_bias = _cast_attn_mask(attn_bias, q)
                output = _device_sdpa(
                    q, k, v, hardware=self.dtype_engine.hardware, budget=self.attention_budget,
                    attn_mask=attn_bias,
                    dropout_p=_safe_dropout(dropout_p),
                    is_causal=_safe_is_causal(is_causal),
                    scale=scale,
                )
                # The ATen signature's side outputs (logsumexp, philox seed and
                # offset) have no consumer in an inference graph; they are
                # placeholders. Building them per call cost two pageable
                # host-to-device copies + two stream syncs per attention
                # (2,240 syncs on a 20-step PixArt request, measured
                # 2026-09-05: the host stalled at every attention and could
                # never run ahead of the GPU) and one fill kernel. They are
                # cached per device / shape and shared read-only.
                lse = _placeholder_zeros((q.shape[0], q.shape[1], q.shape[2]),
                                         q.device, q.dtype)
                philox_seed, philox_offset = _placeholder_philox(q.device)
                return output, lse, philox_seed, philox_offset
            return efficient_attention

        # Standard SDPA - handles pattern-reassembled ops + native SDPA
        def standard_attention(q, k, v, *args, **kwargs):
            q, k, v = self.dtype_engine.align_attention_operands(q, k, v)
            # K may be transposed [B,H,D,S] from pattern reassembly - fix to
            # [B,H,S,D]. The graph says which it is (GraphExecutor.
            # _mark_sdpa_k_layout walks the producer chain at load): a shape
            # test cannot, because at seq_len == head_dim the two layouts are
            # the same shape, and there the old test silently declined to
            # transpose and attention answered a different question.
            if _k_is_pre_transposed(q, k, attrs, op_name):
                k = k.transpose(-2, -1)

            is_causal = _safe_is_causal(kwargs.pop('is_causal', _attr_is_causal))
            kwargs.pop('dropout_p', None)
            scale = kwargs.pop('scale', None)

            attn_mask = None
            if args and isinstance(args[0], torch.Tensor):
                attn_mask = args[0]
                seq_q, seq_k = q.shape[2], k.shape[2]
                if attn_mask.shape[-2] > seq_q or attn_mask.shape[-1] > seq_k:
                    # Mask larger than Q/K: trim to match
                    attn_mask = attn_mask[..., :seq_q, :seq_k].contiguous()
                elif (_mask_axis_short(attn_mask.shape[-2], seq_q)
                        or _mask_axis_short(attn_mask.shape[-1], seq_k)):
                    # A mask whose extent froze at the build length (a container builder
                    # symbolic-coverage defect). Its CONTENT decides: an exact
                    # causal mask is the build's spelling of `is_causal`, which
                    # extends to any length; anything else is refused by name.
                    _require_causal_frozen_mask(attn_mask, seq_q, seq_k,
                                                op_uid or op_name)
                    is_causal = True
                    attn_mask = None

            if attn_mask is not None:
                attn_mask = _cast_attn_mask(attn_mask, q)
                # SDPA rejects an explicit mask together with is_causal=True; the
                # mask already encodes causality, so the flag is redundant here.
                is_causal = False
            elif is_causal and _causal_from_mask:
                # The flag stands for a causal mask the graph spelled out (core/optim/passes/
                # dead_causal_mask.py): queries shorter than the keys read them bottom-right.
                attn_mask, is_causal = _causal_at_end(q.shape[2], k.shape[2], q.device)

            return _device_sdpa(
                q, k, v, attn_mask=attn_mask, hardware=self.dtype_engine.hardware, budget=self.attention_budget,
                is_causal=is_causal, scale=scale,
            )
        return standard_attention

    def _make_upsample(self, op_name: str) -> Callable:
        """
        Create upsample function with multi-resolution fix.

        Graph contains hardcoded output_size from build time. When scale factors
        are available, we recompute output_size from actual input dimensions.
        """
        raw_op = F.interpolate
        is_1d = op_name.endswith("1d")
        # "_upsample_nearest_exact{1,2}d" → F.interpolate mode "nearest-exact"
        # (half-pixel source sampling). For integer ×2 (every Wan VAE upsample)
        # nearest and nearest-exact are bit-identical; they only diverge for
        # non-integer scales - but routing to the faithful mode keeps parity.
        if "nearest_exact" in op_name:
            mode = "nearest-exact"
        elif "nearest" in op_name:
            mode = "nearest"
        elif "linear" in op_name:  # upsample_linear1d or upsample_bilinear2d
            mode = "linear" if is_1d else "bilinear"
        else:  # upsample_bicubic2d
            mode = "bicubic"
        # Both nearest modes reject align_corners; linear/bicubic require it.
        _is_nearest = mode.startswith("nearest")

        if is_1d:
            # The build bakes a fixed output_size that won't track a dynamic input
            # length (Kokoro F0/N prosody + decoder resample on the variable
            # acoustic frame axis). Recompute the length from the LIVE input ×
            # scale, mirroring the 2D fix below. The scale's arg position differs:
            #   nearest1d(input, output_size, scales)             → scales = arg[2]
            #   linear1d (input, output_size, align_corners, scales) → scales = arg[3]
            nearest = _is_nearest

            def upsample_wrapper_1d(input_tensor, output_size=None, a2=None, a3=None, *args, **kwargs):
                if nearest:
                    scales, align = a2, None
                else:
                    scales, align = a3, a2  # a2 is align_corners (a bool)
                # bool is an int subclass - exclude it so align_corners can't be
                # mistaken for a scale (that produced int(W*False)=0).
                if isinstance(scales, (int, float)) and not isinstance(scales, bool):
                    size = int(round(input_tensor.shape[-1] * scales))
                elif isinstance(output_size, (list, tuple)):
                    size = output_size[0]
                else:
                    size = output_size
                ac = None if nearest else bool(align) if align is not None else False
                if size is not None and size > 0:
                    return raw_op(input_tensor, size=size, mode=mode, align_corners=ac)
                return raw_op(input_tensor, scale_factor=scales, mode=mode, align_corners=ac)
            return upsample_wrapper_1d

        def upsample_wrapper(input_tensor, output_size=None, scales_h=None, scales_w=None, *args, **kwargs):
            # Multi-resolution fix: if scales are provided, recompute output_size
            if scales_h is not None and scales_w is not None:
                if isinstance(scales_h, (int, float)) and isinstance(scales_w, (int, float)):
                    h_in = input_tensor.shape[2]
                    w_in = input_tensor.shape[3]
                    output_size = (int(h_in * scales_h), int(w_in * scales_w))

            if output_size is not None:
                return raw_op(input_tensor, size=output_size, mode=mode,
                             align_corners=None if _is_nearest else False)
            else:
                # Fallback: use scale_factor
                return raw_op(input_tensor, scale_factor=(scales_h, scales_w), mode=mode,
                             align_corners=None if _is_nearest else False)
        return upsample_wrapper

    def _make_unfold_backward(self) -> Callable:
        """aten::unfold_backward(grad, input_sizes, dim, size, step) is the iSTFT
        overlap-add reconstruction (inverse of the as_strided framing): it scatters
        the `grad` windows back into a signal of `input_sizes`. The build bakes
        input_sizes at the build frame count; recompute the reconstructed length
        from the LIVE window count so it tracks variable audio:
            input_sizes[dim] = (n_windows - 1) * step + size.
        Mirror of the as_strided framing recompute.
        """
        def unfold_backward_wrapper(grad, input_sizes, dim, size, step, *args, **kwargs):
            input_sizes = list(input_sizes)
            if (isinstance(dim, int) and isinstance(size, int) and isinstance(step, int)
                    and hasattr(grad, "shape") and 0 <= dim < len(input_sizes)
                    and dim < grad.dim()):
                n_windows = grad.shape[dim]
                input_sizes[dim] = (n_windows - 1) * step + size
            return torch.ops.aten.unfold_backward(grad, input_sizes, dim, size, step)
        return unfold_backward_wrapper

    def _make_native_group_norm(self) -> Callable:
        """native_group_norm with derived scalars recomputed from the input.

        The functional signature carries N, C, HxW as SCALAR args - the graph
        bakes their build values, but they are fully derived from the input
        tensor (HxW especially: for a video VAE it is the flattened T*H*W
        product, frozen at the frugal build size, e.g. 550 = 5*10*11 against
        a runtime 3*60*90). Mirror of the sequential dispatcher's fix (R30).
        """
        def native_group_norm(x, weight, bias, n, c, hxw, groups, eps,
                              *args, **kwargs):
            if isinstance(x, torch.Tensor):
                n = int(x.shape[0])
                c = int(x.shape[1])
                hxw = x.numel() // max(n * c, 1)
            return torch.ops.aten.native_group_norm(
                x, weight, bias, n, c, hxw, groups, eps, *args, **kwargs)
        return native_group_norm

    def _make_as_strided(self) -> Callable:
        """as_strided used as an overlap-add framing view (iSTFT in the istftnet
        vocoder) bakes the build frame count into size[-2] and the full signal
        length into stride[0]. At a different runtime audio length the baked view
        over-reads storage. Recompute the window count and signal stride from the
        LIVE input so the framing tracks the variable frame axis. Non-framing
        as_strided (stride[-1] != 1 or non-3D) passes through unchanged.
        """
        def as_strided_wrapper(input_tensor, size=None, stride=None,
                               storage_offset=0, *args, **kwargs):
            if (isinstance(size, (list, tuple)) and isinstance(stride, (list, tuple))
                    and len(size) == 3 and len(stride) == 3 and stride[-1] == 1):
                B, _, W = size
                L0, H, _ = stride
                if B and H and B > 0 and H > 0:
                    live_L = input_tensor.numel() // B
                    if L0 != live_L:               # build length ≠ runtime length
                        N = (live_L - W) // H + 1
                        size = [B, N, W]
                        stride = [live_L, H, 1]
            return torch.as_strided(input_tensor, list(size), list(stride),
                                    storage_offset or 0)
        return as_strided_wrapper

    def _make_expand(self) -> Callable:
        """
        Create expand function with multi-resolution fix.

        Graph contains hardcoded expand sizes from build time. When the tensor
        has non-singleton dimensions that don't match, use actual dimensions.
        """
        def expand_wrapper(input_tensor, size, *args, **kwargs):
            if isinstance(size, (list, tuple)) and len(size) == len(input_tensor.shape):
                new_size = list(size)
                for i, (actual, target) in enumerate(zip(input_tensor.shape, size)):
                    # expand can only broadcast from size 1
                    # If actual != 1 and actual != target, use actual
                    if actual != 1 and actual != target and target != -1:
                        new_size[i] = actual
                return input_tensor.expand(*new_size)
            return input_tensor.expand(*size)
        return expand_wrapper


    def _make_cat(self) -> Callable:
        """
        Create cat function with Gemma2 scalar tensor handling.

        Gemma2 creates scalar -inf tensors for attention masking, then tries
        to cat them. 0-dimensional tensors cannot be concatenated.
        """
        def cat_wrapper(tensors, dim=0, *args, **kwargs):
            if isinstance(tensors, (list, tuple)):
                # Filter out 0-dimensional and empty tensors
                valid_tensors = []
                for t in tensors:
                    if isinstance(t, torch.Tensor):
                        if t.ndim == 0 or t.numel() == 0:
                            continue
                    valid_tensors.append(t)

                if len(valid_tensors) == 0:
                    # All filtered - return empty tensor on SAME DEVICE (never CPU)
                    for t in tensors:
                        if isinstance(t, torch.Tensor):
                            return torch.tensor([], device=t.device, dtype=t.dtype)
                    return torch.tensor([])
                elif len(valid_tensors) == 1:
                    return valid_tensors[0]
                else:
                    return torch.cat(valid_tensors, dim=dim)
            return torch.cat(tensors, dim=dim)
        return cat_wrapper

    def _make_view_reshape(self) -> Callable:
        """
        Create view function that falls back to reshape for non-contiguous tensors.

        CRITICAL FIX for KV cache: After SDPA, transpose returns non-contiguous
        tensors. The built graph uses aten::view, but view fails on non-contiguous
        tensors. Using reshape instead handles both cases correctly.

        MoE FIX: When symbolic seq_len changes between build and runtime, view/reshape
        may fail because numel differs from the product of the target shape dims.
        The fallback tries each position as -1 (not just the last) to infer the
        changing dimension. This handles MoE routing views where the dynamic dim
        can be in any position.
        """
        def view_or_reshape(tensor, shape, *args, **kwargs):
            # Try view first (faster, no copy)
            try:
                return tensor.view(shape)
            except RuntimeError:
                try:
                    # Fallback to reshape (handles non-contiguous)
                    return tensor.reshape(shape)
                except RuntimeError:
                    # Numel mismatch: tensor has build-time dims, shape has runtime dims.
                    # Try each position as -1 to find the symbolic (changed) dimension.
                    # When multiple positions work, prefer the one whose inferred dim
                    # matches the input tensor's actual dimension at that axis.
                    # This prevents symbolic dimension collisions (e.g., head_dim/2 == build seq_len)
                    # from corrupting batch or other structural dimensions.
                    if len(shape) >= 2:
                        candidates = []
                        for i in range(len(shape)):
                            trial = list(shape)
                            trial[i] = -1
                            try:
                                result = tensor.reshape(trial)
                                candidates.append((i, result))
                            except RuntimeError:
                                continue
                        if candidates:
                            if len(candidates) == 1:
                                return candidates[0][1]
                            # Prefer position where inferred dim matches input tensor's actual dim
                            for idx, result in candidates:
                                if idx < tensor.ndim and result.shape[idx] == tensor.shape[idx]:
                                    return result
                            return candidates[0][1]
                    raise
        return view_or_reshape

    def _make_pack_padded_sequence(self) -> Callable:
        """pack_padded_sequence - memory layout change, no arithmetic."""
        def pack_padded(inp, lengths, batch_first=False):
            return torch.nn.utils.rnn.pack_padded_sequence(
                inp, lengths.cpu(), batch_first=batch_first)
        return pack_padded

    def _make_set(self) -> Callable:
        """aten::set - storage manipulation used by pack/unpack padded sequence.

        The built graph captures set(tensor, storage, ...) but the storage
        was serialized as a string. In compiled mode, the tensor data is already
        correct from the preceding op - return self unchanged.
        """
        def set_wrapper(self_tensor, *args):
            return self_tensor
        return set_wrapper

    def _make_local_scalar_dense(self) -> Callable:
        """aten::_local_scalar_dense - converts tensor to Python scalar (tensor.item())."""
        def local_scalar_dense(inp):
            return inp.item()
        return local_scalar_dense

    def _make_cudnn_rnn(self) -> Callable:
        """cuDNN RNN - CUDA compute op (LSTM/GRU via cuDNN backend).

        In triton mode: crash. cuDNN is not Triton.
        In native mode: dtype alignment + aten dispatch.
        """
        if self.use_triton:
            def cudnn_rnn_crash(*args, **kwargs):
                raise RuntimeError(
                    "[--triton mode] _cudnn_rnn (LSTM/GRU) requires cuDNN. "
                    "No Triton RNN kernel exists. Use native mode for RNN models."
                )
            return cudnn_rnn_crash

        aten_op = torch.ops.aten._cudnn_rnn
        def cudnn_rnn_wrapper(*args, **kwargs):
            inp = args[0]
            weight_list = args[1]
            param_dtype = None
            if isinstance(weight_list, (list, tuple)) and weight_list:
                for w in weight_list:
                    if isinstance(w, torch.Tensor):
                        param_dtype = w.dtype
                        break
            if param_dtype is not None and inp.dtype != param_dtype:
                args = list(args)
                args[0] = inp.to(param_dtype)
                for idx in (4, 5):
                    if idx < len(args) and isinstance(args[idx], torch.Tensor):
                        args[idx] = args[idx].to(param_dtype)
                args = tuple(args)
            return aten_op(*args, **kwargs)
        return cudnn_rnn_wrapper

    def _get_standard_op(self, op_name: str) -> Callable:
        """Get op function.

        TRITON MODE: ONE path - dispatch.py has ALL ops (compute + metadata).
                     Not found = CRASH. Zero fallback.

        NATIVE MODE: torch.ops.aten / torch / F namespace.
        """
        if op_name in self._op_cache:
            return self._op_cache[op_name]
        return self._get_pytorch_op(op_name)

    def _get_pytorch_op(self, op_name: str) -> Callable:
        """Resolve op via PyTorch (native/compiled mode only)."""
        if op_name in self._op_cache:
            return self._op_cache[op_name]

        if self.use_quantized_weights and op_name in ("mm", "addmm", "matmul", "linear"):
            from neurobrix.pytorch.core.dtype.runtime_quant import resolve_quantized_linear_op
            return resolve_quantized_linear_op(op_name)
        # Priority 1: torch.ops.aten
        if hasattr(torch.ops.aten, op_name):
            op = getattr(torch.ops.aten, op_name)
            self._op_cache[op_name] = op
            return op

        # Priority 2: torch namespace
        if hasattr(torch, op_name):
            op = getattr(torch, op_name)
            self._op_cache[op_name] = op
            return op

        # Priority 3: torch.nn.functional
        if hasattr(F, op_name):
            op = getattr(F, op_name)
            self._op_cache[op_name] = op
            return op

        raise AttributeError(
            f"[CompiledOpResolver] Op '{op_name}' not found in "
            f"torch.ops.aten, torch, or torch.nn.functional"
        )


# ============================================================================
# SINGLETON INSTANCE - For convenience
# ============================================================================

_resolver_instance: Optional[CompiledOpResolver] = None


