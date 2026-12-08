"""No weight copy after load (the copy lever, 2026-09-07). The matmul wrapper walks a
pre-transposed weight by its strides instead of materialising it once per prefill; the GEMV
wrapper takes a row-contiguous matrix and a strided vector as they are, and copies a matrix
whose rows are strided exactly once, saying why; RoPE's per-layer cast of the step's tables stays, justified in its line. Every path stays byte-identical to the copying one — the same tile math on the same
numbers — which is what these tests measure, with the launcher counted."""
from __future__ import annotations

import ctypes
import os as _os

import numpy as np
import pytest

from nbxtensor.tensor import NBXTensor
from nbxtensor.dtype.nbx_dtype import NBXDtype
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import attention_wrappers as _nbx_attention_wrappers  # the family the moved names live in (M2 split)
from nbxtensor.ops import elementwise_wrappers as _nbx_elementwise_wrappers  # the family the moved names live in (M2 split)
from nbxtensor.ops import index_wrappers as _nbx_index_wrappers  # the family the moved names live in (M2 split)
from nbxtensor.ops import linalg_wrappers as _nbx_linalg_wrappers  # the family the moved names live in (M2 split)
from nbxtensor.ops import norm_wrappers as _nbx_norm_wrappers  # the family the moved names live in (M2 split)
from nbxtensor.backend import launcher as L

_NP = {NBXDtype.float16: (np.float16, 2), NBXDtype.float32: (np.float32, 4)}


def _has_gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="a CUDA device is needed")


@pytest.fixture(autouse=True)
def volta_profile(monkeypatch):
    """The engine sets this from the hardware profile at start (V100: no native bf16, so an
    fp32 activation × fp16 weight promotes the B tile in-kernel); the unit test states it."""
    from tests.unit._compute_kept import set_for_test
    set_for_test(monkeypatch, native_bf16=False)


def _d2h(t):
    dt, sz = _NP[t._dtype]
    buf = (ctypes.c_char * (t.numel() * sz))()
    DeviceAllocator.memcpy(ctypes.addressof(buf), t.data_ptr(), t.numel() * sz, kind=2)
    return np.frombuffer(bytes(buf), dtype=dt).copy()


class _Count:
    """Copy-kernel launches through the NeuroBrix launcher during a block."""
    def __init__(self):
        self.copies = 0

    def __enter__(self):
        self._orig = L.launch
        me = self

        def counting(kernel, grid, *a, **k):
            if "copy" in getattr(kernel, "__name__", ""):
                me.copies += 1
            return me._orig(kernel, grid, *a, **k)
        L.launch = counting
        return self

    def __exit__(self, *exc):
        L.launch = self._orig


def _weight(N, K, seed=0):
    rng = np.random.default_rng(seed)
    return NBXTensor.from_numpy((rng.standard_normal((N, K)) * 0.05).astype(np.float16))


def _act(M, K, seed=1):
    rng = np.random.default_rng(seed)
    return NBXTensor.from_numpy((rng.standard_normal((M, K)) * 0.05).astype(np.float32))


@pytest.mark.parametrize("M", [16, 64])
def test_prefill_mm_walks_the_pretransposed_weight_without_a_copy(M):
    Wt, a = _weight(96, 128), _act(M, 128)
    b = Wt.t()                                    # the (K, N) stride view the graph hands the wrapper
    assert not b.is_contiguous() and b.stride(0) == 1
    _nbx_linalg_wrappers.mm(a, b)  # warm: a first call on a cold replay cache sweeps, and the sweep's copies are the autotune's, not the op's
    with _Count() as c:
        out = _nbx_linalg_wrappers.mm(a, b)
    assert c.copies == 0, "the weight is read in place"
    ref = _nbx_linalg_wrappers.mm(a, b.contiguous())                 # the copying path, the same tile math
    assert np.array_equal(_d2h(out), _d2h(ref))


def test_prefill_mm_still_materialises_a_broadcast_weight():
    a = _act(16, 8)
    row = NBXTensor.from_numpy((np.arange(8, dtype=np.float32) * 0.01).astype(np.float16))
    b = row.view(8, 1).expand(8, 6)               # stride 0 along N: the kernel cannot walk it
    with _Count() as c:
        out = _nbx_linalg_wrappers.mm(a, b)
    assert c.copies >= 1
    assert np.array_equal(_d2h(out), _d2h(_nbx_linalg_wrappers.mm(a, b.contiguous())))


def test_gemv_takes_a_row_contiguous_matrix_and_a_strided_vector_as_they_are():
    mat = _weight(64, 256)
    rng = np.random.default_rng(3)
    two = NBXTensor.from_numpy((rng.standard_normal((256, 2)) * 0.05).astype(np.float32))
    vec = two[:, 0]                               # a strided vector (stride 2)
    assert vec.stride(0) == 2
    with _Count() as c:
        out = _nbx_linalg_wrappers.mv_wrapper(mat, vec)
    assert c.copies == 0
    assert np.array_equal(_d2h(out), _d2h(_nbx_linalg_wrappers.mv_wrapper(mat, vec.contiguous())))


def test_gemv_copies_a_row_strided_matrix_exactly_once():
    rng = np.random.default_rng(4)
    X = NBXTensor.from_numpy((rng.standard_normal((256, 64)) * 0.05).astype(np.float16))   # (K, N)
    mat = X.t()                                   # (N, K) with strided rows: the kernel's loads need K-contiguous rows
    vec = NBXTensor.from_numpy((rng.standard_normal(256) * 0.05).astype(np.float32))
    with _Count() as c:
        out = _nbx_linalg_wrappers.mv_wrapper(mat, vec)
    assert c.copies == 1, "the one justified copy"
    assert np.array_equal(_d2h(out), _d2h(_nbx_linalg_wrappers.mv_wrapper(mat.contiguous(), vec)))



def _act16(M, K, seed=5):
    rng = np.random.default_rng(seed)
    return NBXTensor.from_numpy((rng.standard_normal((M, K)) * 0.05).astype(np.float16))


@pytest.mark.parametrize("M", [1, 4, 16, 64])
def test_fp16_activation_is_widened_in_registers_not_materialised(M, monkeypatch):
    """On a card without native bf16 the fp16 activation used to be copied to fp32 before every
    matmul; the kernels widen it on load now — the same numbers, no copy. The reference is the
    same kernel handed the pre-widened activation (the former path, still reachable).
    The same numbers AT THE SAME LAUNCH CONFIG: the two activations are two autotune keys, and on a cache that holds
    neither (no certified setting at this test's shape) each was swept on its own and could seat another config —
    another summation order, one ulp apart (the Mac, 2026-10-29, M = 1 and 4). The GEMV is held to one candidate."""
    from nbxtensor.ops.gemv_vec import gemv_vec_kernel
    monkeypatch.setattr(gemv_vec_kernel, "configs", gemv_vec_kernel.configs[:1])
    monkeypatch.setattr(gemv_vec_kernel, "cache", {})
    Wt, a16 = _weight(96, 128), _act16(M, 128)
    b = Wt.t()
    a32 = a16.to(NBXDtype.float32)
    ref = _nbx_linalg_wrappers.mm(a32, b)                            # promote_a False (fp32 in), promote_b True: the old path
    _nbx_linalg_wrappers.mm(a16, b)  # warm: a first call on a cold replay cache sweeps, and the sweep's copies are the autotune's, not the op's
    with _Count() as c:
        out = _nbx_linalg_wrappers.mm(a16, b)
    assert c.copies == 0, "no activation upcast copy, no weight copy"
    assert out._dtype == ref._dtype == NBXDtype.float32
    assert np.array_equal(_d2h(out), _d2h(ref))


def test_rms_norm_keeps_the_pre_cast_input_the_certified_rows_ran_with():
    """The kernel widening an fp16 input on load is another compilation than the fp32 input:
    at T5's shapes 12–15 % of the elements differ (PixArt-XL-2, 2026-09-08), so rms_norm does
    not declare `_nbx_widens_on_load` and the dtype engine's wrap pre-casts as it always did.
    The kernel's fp32 store from an fp32 input is the certified form."""
    assert not getattr(_nbx_norm_wrappers.rms_norm, "_nbx_widens_on_load", False)
    rng = np.random.default_rng(7)
    x16 = NBXTensor.from_numpy((rng.standard_normal((6, 256)) * 0.5).astype(np.float16))
    w = NBXTensor.from_numpy((1.0 + rng.standard_normal(256) * 0.1).astype(np.float16))
    ref32 = _nbx_norm_wrappers.rms_norm(x16.to(NBXDtype.float32), w)
    assert ref32._dtype == NBXDtype.float32 and np.isfinite(_d2h(ref32)).all()


def test_the_fp32_internal_wrap_asks_a_widening_wrapper_for_its_output_dtype(monkeypatch):
    from neurobrix.triton import dtype as D
    from tests.unit._compute_kept import set_for_test
    calls = []

    def widening(x, out_dtype=None):
        calls.append((x, out_dtype)); return x
    widening._nbx_widens_on_load = True
    eng = D.TritonDtypeEngine.__new__(D.TritonDtypeEngine)
    eng.compute_dtype = NBXDtype.float16
    eng.graph_dtype = "float16"      # set by __init__ (bb89cde9); the fp16 rule never reads it
    x16 = NBXTensor.from_numpy(np.ones((2, 8), dtype=np.float16))
    set_for_test(monkeypatch, activations_fp16_safe=False)
    with _Count() as c:
        eng._wrap_fp32_internal_compute_dtype_output(widening)(x16)
    assert c.copies == 0 and calls[-1][0] is x16 and calls[-1][1] == NBXDtype.float32, "conservative: fp32 asked, no input copy"
    set_for_test(monkeypatch, activations_fp16_safe=True)
    x32 = NBXTensor.from_numpy(np.ones((2, 8), dtype=np.float32))
    with _Count() as c:
        out = eng._wrap_fp32_internal_compute_dtype_output(widening)(x32)
    assert calls[-1][1] == NBXDtype.float32 and out.nbx_dtype == NBXDtype.float16 and c.copies == 1, \
        "cast back on: fp32 stored as every certified row ran it, the cast back a copy (VibeVoice, 2026-09-08)"


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_index_select_along_any_axis_needs_no_layout_copy(dim):
    """A gather along a middle axis used to move the axis last (a copy), gather, and permute the
    result back (a copy): the middle-axis kernel writes the output in its final layout. The
    reference is numpy's take on the same data."""
    rng = np.random.default_rng(11)
    data = (rng.standard_normal((5, 7, 6)) * 0.5).astype(np.float16)
    n = data.shape[dim]
    idx = np.array([n - 1, 0, n // 2, n // 2, 1], dtype=np.int64)[:n]      # within [0, n)
    x = NBXTensor.from_numpy(data); index = NBXTensor.from_numpy(idx)
    with _Count() as c:
        out = _nbx_index_wrappers.index_select_wrapper(x, dim, index)
    assert c.copies == 0
    assert list(out.shape) == [data.shape[0] if dim != 0 else len(idx), data.shape[1] if dim != 1 else len(idx), data.shape[2] if dim != 2 else len(idx)]
    assert np.array_equal(_d2h(out).reshape(out.shape), np.take(data, idx, axis=dim))


class _Launches(_Count):
    """Every kernel launched through the launcher during a block, by name."""
    def __enter__(self):
        super().__enter__()
        me = self
        me.names = []
        orig = L.launch

        def naming(kernel, grid, *a, **k):
            me.names.append(getattr(kernel, "__name__", ""))
            return orig(kernel, grid, *a, **k)
        L.launch = naming
        return self


def test_a_size_one_dim_may_carry_any_stride():
    """PyTorch's contiguity: a transposed single-token head block (1, 32, 64, 1) and an
    expanded (1, 32, 1, 64) view are dense row-major; they are read in place by an
    element-wise kernel and re-viewed without a copy."""
    rng = np.random.default_rng(3)
    data = (rng.standard_normal((1, 32, 1, 64))).astype(np.float32)
    x = NBXTensor.from_numpy(data)
    t = x.transpose(2, 3)                       # (1, 32, 64, 1), strides (2048, 64, 1, 64)
    assert t.is_contiguous()
    with _Count() as c:
        y = _nbx_elementwise_wrappers.mul(t, 2.0)
        v = x.expand(1, 32, 1, 64).view(1, 32, 64)
    assert c.copies == 0
    assert np.array_equal(_d2h(y).reshape(1, 32, 64, 1), data.transpose(0, 1, 3, 2) * 2.0)
    assert list(v.shape) == [1, 32, 64]
    # a dim that is walked keeps the rule
    assert not x.transpose(1, 3).is_contiguous()


def test_a_strided_write_into_a_strided_slice_casts_in_one_launch():
    """The KV cache's write: a head-strided fp32 V into an fp16 slice of the buffer. One launch
    of the nd copy, no contiguous copy of the source, no cast transient, no scatter; the bytes
    are those of the cast-then-scatter path (numpy's round-to-nearest fp16)."""
    rng = np.random.default_rng(4)
    src_np = (rng.standard_normal((1, 4, 8, 1, 64)) * 3).astype(np.float32)
    v = NBXTensor.from_numpy(src_np)[:, :, 0]                  # (1, 4, 1, 64), heads at stride 512
    assert not v.is_contiguous()
    buf = NBXTensor.from_numpy(np.zeros((1, 4, 16, 64), dtype=np.float16))
    with _Launches() as l:
        buf[:1, :, 5:6, :] = v
    assert l.names == ["strided_copy_nd_kernel"], l.names
    got = _d2h(buf).reshape(1, 4, 16, 64)
    assert np.array_equal(got[:, :, 5], src_np[:, :, 0, 0].astype(np.float16))
    assert not got[:, :, :5].any() and not got[:, :, 6:].any()


def test_a_cast_of_a_strided_source_is_one_launch():
    rng = np.random.default_rng(5)
    data = (rng.standard_normal((6, 5)) * 3).astype(np.float32)
    x = NBXTensor.from_numpy(data).transpose(0, 1)             # (5, 6) strided
    with _Launches() as l:
        y = x.to(NBXDtype.float16)
    assert l.names == ["strided_copy_nd_kernel"], l.names
    assert np.array_equal(_d2h(y).reshape(5, 6), data.T.astype(np.float16))


def test_copy_into_a_strided_view_broadcasts_the_source():
    """`buf[:, :3] = row` with a (3,) row: torch's copy_ semantics, the source broadcast by a
    stride 0 — no read past the source, one launch."""
    buf = NBXTensor.from_numpy(np.zeros((4, 8), dtype=np.float32))
    row = NBXTensor.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    with _Launches() as l:
        buf[:, :3].copy_(row)
    assert l.names == ["strided_copy_nd_kernel"], l.names
    got = _d2h(buf).reshape(4, 8)
    assert np.array_equal(got[:, :3], np.tile([1.0, 2.0, 3.0], (4, 1))) and not got[:, 3:].any()


@pytest.mark.parametrize("q_dt,table_dt,S,copies", [(np.float16, np.float32, 1, 0), (np.float32, np.float16, 37, 2),
                                                     (np.float16, np.float16, 37, 0)])
def test_rope_casts_the_tables_in_kernel_to_the_bytes_of_the_cast_copy(q_dt, table_dt, S, copies):
    """A table wider than Q (fp32 tables, fp16 Q: the decode case) is rounded on load with no
    copy; a table narrower than Q (fp16 tables, fp32 Q: Sana's Gemma-2 encoder) keeps its two
    widening copies (the fp32 rotation's contraction moved when widened on load); tables of Q's
    dtype pass as they are. Every case: the bytes of the path that cast the tables beforehand."""
    rng = np.random.default_rng(6)
    B, Hq, Hk, D = 1, 32, 4, 64
    q_np = (rng.standard_normal((B, S, Hq, D)) * 0.5).astype(q_dt)
    k_np = (rng.standard_normal((B, S, Hk, D)) * 0.5).astype(q_dt)
    ang = rng.uniform(-np.pi, np.pi, (B, 1, S, D)).astype(np.float32)
    cos_np, sin_np = np.cos(ang).astype(table_dt), np.sin(ang).astype(table_dt)

    def run(cos_t, sin_t):
        q = NBXTensor.from_numpy(q_np).transpose(1, 2)      # (B, Hq, S, D) view, physical B,S,H,D
        k = NBXTensor.from_numpy(k_np).transpose(1, 2)
        with _Count() as c:
            qo, ko = _nbx_elementwise_wrappers.rope_fused_wrapper(q, k, cos_t, sin_t)
        return c.copies, _d2h(qo), _d2h(ko)

    copies_ref, q_ref, k_ref = run(NBXTensor.from_numpy(cos_np.astype(q_dt)),
                                   NBXTensor.from_numpy(sin_np.astype(q_dt)))
    n_copies, q_out, k_out = run(NBXTensor.from_numpy(cos_np), NBXTensor.from_numpy(sin_np))
    assert n_copies == copies and copies_ref == 0
    assert np.array_equal(q_out, q_ref) and np.array_equal(k_out, k_ref)
    assert not np.array_equal(q_out, q_np.reshape(-1))     # the rotation happened


def test_decode_attention_reads_a_wider_q_in_the_cache_dtype_without_a_copy(monkeypatch):
    """The KV cache asks for Q in its dtype: on the vector decode route the kernel rounds the
    fp32 Q on load; the bytes are those of casting Q to fp16 first, with no copy launched.
    The same bytes AT THE SAME LAUNCH CONFIG: an fp32 Q and an fp16 Q are two autotune keys, and on a cache that holds
    neither each was swept on its own and could seat another config — another summation order, one ulp apart (V100
    16 GB, 2026-11-15: 8 warps against 4, one element of 512). The vector decode kernel is held to one candidate, as the
    fp16-widening cell holds the GEMV."""
    from nbxtensor.ops.decode_attn_vec import decode_attn_vec_split_kernel
    monkeypatch.setattr(decode_attn_vec_split_kernel, "configs", decode_attn_vec_split_kernel.configs[:1])
    monkeypatch.setattr(decode_attn_vec_split_kernel, "cache", {})
    monkeypatch.setenv("NBX_DECODE_VEC", "1")
    rng = np.random.default_rng(7)
    B, H, H_kv, T_k, D = 1, 8, 2, 40, 64
    q_np = (rng.standard_normal((B, H, 1, D))).astype(np.float32)
    k_np = (rng.standard_normal((B, H_kv, T_k, D))).astype(np.float16)
    v_np = (rng.standard_normal((B, H_kv, T_k, D))).astype(np.float16)
    k, v = NBXTensor.from_numpy(k_np), NBXTensor.from_numpy(v_np)
    scale = 1.0 / np.sqrt(D)
    with _Count() as c:
        out = _nbx_attention_wrappers.scaled_dot_product_attention_wrapper(NBXTensor.from_numpy(q_np), k, v, scale=scale,
                                                     k_pre_transposed=False, q_dtype_of_kv=True)
    assert c.copies == 0
    assert out.nbx_dtype == NBXDtype.float16
    ref = _nbx_attention_wrappers.scaled_dot_product_attention_wrapper(NBXTensor.from_numpy(q_np.astype(np.float16)), k, v,
                                                 scale=scale, k_pre_transposed=False)
    assert np.array_equal(_d2h(out), _d2h(ref))


@pytest.mark.parametrize("op", ["add", "mul", "sub", "div"])
def test_a_broadcast_or_strided_binary_operand_is_read_by_its_strides(op):
    """A conv bias (C,) over an (N, C, H, W) image, an adaLN vector (B, 1, D) over (B, S, D),
    and a transposed operand: the strided kernels read them in place — no expand+contiguous
    transient, no copy launched — with the bytes of the flat kernel on materialised operands."""
    from nbxtensor.ops.add import add_forward_kernel
    from nbxtensor.ops.mul import mul_forward_kernel
    from nbxtensor.ops.sub import sub_forward_kernel
    from nbxtensor.ops.div import div_forward_kernel
    rng = np.random.default_rng(8)
    fn = {"add": _nbx_elementwise_wrappers.add, "mul": _nbx_elementwise_wrappers.mul, "sub": _nbx_elementwise_wrappers.sub, "div": _nbx_elementwise_wrappers.div}[op]
    cases = [
        ((2, 8, 16, 16), (1, 8, 1, 1)),        # a conv bias over the channels
        ((2, 64, 48), (2, 1, 48)),             # an adaLN shift over the tokens
        ((2, 64, 48), "transposed"),           # a transposed right operand
    ]
    for a_shape, b_spec in cases:
        a_np = rng.standard_normal(a_shape).astype(np.float16)
        if b_spec == "transposed":
            b_src = rng.standard_normal((2, 48, 64)).astype(np.float16)
            b = NBXTensor.from_numpy(b_src).transpose(1, 2); b_np = np.transpose(b_src, (0, 2, 1))
        else:
            b_np = rng.standard_normal(b_spec).astype(np.float16); b = NBXTensor.from_numpy(b_np)
        a = NBXTensor.from_numpy(a_np)
        with _Launches() as l:
            out = fn(a, b)
        assert not any("copy" in n for n in l.names), l.names
        assert l.names == [f"{op}_strided_nd_kernel"], l.names
        # the reference: the flat kernel on materialised operands (the copying path's bytes)
        bm = NBXTensor.from_numpy(np.ascontiguousarray(np.broadcast_to(b_np, a_shape)))
        ref = NBXTensor.from_numpy(np.zeros(a_shape, dtype=np.float16))
        n = ref.numel()
        if op in ("add", "sub"):
            L.launch(add_forward_kernel if op == "add" else sub_forward_kernel, (n // 1024 + 1,), a, bm, ref, n, 1.0, BLOCK_SIZE=1024, num_warps=4)
        else:
            L.launch(mul_forward_kernel if op == "mul" else div_forward_kernel, (n // 1024 + 1,), a, bm, ref, n, BLOCK_SIZE=1024, num_warps=4)
        assert np.array_equal(_d2h(out), _d2h(ref)), (a_shape, b_spec)


@pytest.mark.parametrize("M", [16, 64])
def test_addmm_takes_the_activation_weight_and_bias_as_they_are(M):
    """addmm on the card without native bf16: the fp16 activation is widened in registers, the
    pre-transposed fp16 weight walked by its strides, the fp16 bias widened on load — no copy
    launched — with the bytes of the path that copied all three beforehand."""
    N, K = 96, 80
    a = _act(M, K).to(NBXDtype.float16)                     # an fp16 activation
    w = _weight(N, K)                                       # (N, K) fp16, the loader's layout
    rng = np.random.default_rng(9)
    bias = NBXTensor.from_numpy((rng.standard_normal(N) * 0.1).astype(np.float16))
    _nbx_linalg_wrappers.addmm(bias, a, w.t())  # warm: a first call on a cold replay cache sweeps, and the sweep's copies are the autotune's, not the op's
    with _Count() as c:
        out = _nbx_linalg_wrappers.addmm(bias, a, w.t())
    assert c.copies == 0
    # the path that copies: all three widened, or, where the matrix unit takes two fp16 operands as they are in
    # memory (launch_keys.matrix_unit_takes), the weight alone made contiguous (the unit's sums at fp16 operands)
    from nbxtensor.ops import launch_keys as LK
    if LK.matrix_unit_takes(NBXDtype.float16, NBXDtype.float16, M):
        ref = _nbx_linalg_wrappers.addmm(bias, a, w.t().contiguous())
    else:
        ref = _nbx_linalg_wrappers.addmm(bias.to(NBXDtype.float32), a.to(NBXDtype.float32), w.t().contiguous())
    assert out.nbx_dtype == ref.nbx_dtype
    assert np.array_equal(_d2h(out), _d2h(ref))


def test_a_mixed_dtype_contiguous_add_casts_exactly_once():
    """An fp16 residual added to an fp32 stream (the same shape, both contiguous) takes the flat
    path after ONE widening cast — the strided preparation hands its aligned operands on instead
    of the caller casting again (45 extra casts a token on TinyLlama, 2026-09-08)."""
    rng = np.random.default_rng(10)
    a = NBXTensor.from_numpy(rng.standard_normal((4, 64)).astype(np.float32))
    b = NBXTensor.from_numpy(rng.standard_normal((4, 64)).astype(np.float16))
    with _Launches() as l:
        out = _nbx_elementwise_wrappers.add(a, b)
    assert l.names == ["copy_kernel", "add_forward_kernel"], l.names
    assert out.nbx_dtype == NBXDtype.float32


def test_rope_widens_the_step_tables_once_per_run_not_once_per_layer():
    """Every layer receives its own view of the step's fp16 tables and needs them fp32 (the
    widening case): the wrapper widens once per run for a base tensor and reuses it for every
    view; a new run, or another base, widens again."""
    rng = np.random.default_rng(13)
    B, S, Hq, Hk, D = 1, 1, 32, 4, 64
    q_np = rng.standard_normal((B, S, Hq, D)).astype(np.float32); k_np = rng.standard_normal((B, S, Hk, D)).astype(np.float32)
    ang = rng.uniform(-np.pi, np.pi, (B, 1, S, D)).astype(np.float32)
    cos_base = NBXTensor.from_numpy(np.cos(ang).astype(np.float16)); sin_base = NBXTensor.from_numpy(np.sin(ang).astype(np.float16))
    def layer():
        q = NBXTensor.from_numpy(q_np).transpose(1, 2); k = NBXTensor.from_numpy(k_np).transpose(1, 2)
        return _nbx_elementwise_wrappers.rope_fused_wrapper(q, k, cos_base[:, :, :, :], sin_base[:, :, :, :])      # a fresh view per layer
    _nbx_elementwise_wrappers.begin_run()
    with _Count() as c:
        (q1, _), (q2, _), (q3, _) = layer(), layer(), layer()
    assert c.copies == 2, c.copies                          # cos and sin, once
    assert np.array_equal(_d2h(q1), _d2h(q2)) and np.array_equal(_d2h(q2), _d2h(q3))
    _nbx_elementwise_wrappers.begin_run()
    with _Count() as c:
        layer()
    assert c.copies == 2
    other = NBXTensor.from_numpy(np.cos(ang).astype(np.float16))
    with _Count() as c:
        _nbx_elementwise_wrappers.rope_fused_wrapper(NBXTensor.from_numpy(q_np).transpose(1, 2), NBXTensor.from_numpy(k_np).transpose(1, 2), other, sin_base[:, :, :, :])
    assert c.copies == 1                                    # another base for cos; sin cached


def test_rms_norm_stores_fp16_through_the_protected_conversion():
    """An fp16 stream whose normalised, weighted values pass 65504: the old path stored fp32 and the
    dtype engine's cast copy clamped finite values to ±65504; the kernel storing fp16 itself must
    clamp the same way, not overflow to inf (VibeVoice's Qwen2, the final gate of 2026-09-08)."""
    rng = np.random.default_rng(14)
    x = (rng.standard_normal((4, 64)) * 0.5).astype(np.float16); x[0, 3] = 60000.0
    w = np.full(64, 1.0, dtype=np.float16); w[3] = 10000.0; w[5] = -10000.0; x[1, 5] = 60000.0
    xt, wt = NBXTensor.from_numpy(x), NBXTensor.from_numpy(w)
    out = _nbx_norm_wrappers.rms_norm(xt, wt, 1e-6, out_dtype=NBXDtype.float16)
    ref = _nbx_norm_wrappers.rms_norm(xt.to(NBXDtype.float32), wt.to(NBXDtype.float32), 1e-6).to(NBXDtype.float16)
    got, exp = _d2h(out), _d2h(ref)
    assert np.isfinite(got).all() and got.max() == 65504.0 and got.min() == -65504.0
    assert np.array_equal(got, exp)


@pytest.mark.parametrize("op", ["add", "mul"])
def test_a_strided_tensor_with_a_host_scalar_is_read_by_its_strides(op):
    """`1 + scale` on a chunk of the adaLN vector — a (2, 1, 48) slice of (2, 6, 48) — used to be
    copied contiguous first; the strided scalar kernel reads it in place, with the flat scalar
    kernel's bytes. A scalar on the left is normalised the same way."""
    from nbxtensor.ops.add import add_scalar_kernel
    from nbxtensor.ops.mul import mul_scalar_kernel
    rng = np.random.default_rng(15)
    base = rng.standard_normal((2, 6, 48)).astype(np.float16)
    chunk = NBXTensor.from_numpy(base)[:, 2:3, :]                    # strides (288, 48, 1), not dense
    assert not chunk.is_contiguous()
    fn = _nbx_elementwise_wrappers.add if op == "add" else _nbx_elementwise_wrappers.mul
    with _Launches() as l:
        out = fn(1.0, chunk) if op == "add" else fn(chunk, 0.5)
    assert l.names == [f"{op}_scalar_strided_nd_kernel"], l.names
    dense = NBXTensor.from_numpy(np.ascontiguousarray(base[:, 2:3, :]))
    ref = NBXTensor.from_numpy(np.zeros((2, 1, 48), dtype=np.float16)); n = ref.numel()
    if op == "add":
        L.launch(add_scalar_kernel, (n // 1024 + 1,), dense, ref, n, 1.0, BLOCK_SIZE=1024, num_warps=4)
    else:
        L.launch(mul_scalar_kernel, (n // 1024 + 1,), dense, ref, n, 0.5, BLOCK_SIZE=1024, num_warps=4)
    assert np.array_equal(_d2h(out), _d2h(ref))
