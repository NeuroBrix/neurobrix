"""FP32-island product ops keep narrow constant weights narrow and in their stored layout.

Covers:
1. `fp32_island_narrow_weight_index` (single source of truth in `triton/dtype.py`) on direct
   `param::`/`buffer::` operands and pure view chains (`aten::t`, `aten::detach`, etc.), plus
   exclusions (`baddbmm`, `convolution`, non-constant activations, 1D `matmul`).
2. `fp32_constant_names` excluding narrow constant weights of fp32-island products while keeping
   biases, convolutions, and `baddbmm` weights.
3. `TritonDtypeEngine._wrap_fp32` preserving weight object identity, dtype, and non-contiguous
   layout (zero copy, zero `.to()`, zero `.contiguous()`).
4. `runtime_widths.py` (`operand_casts`, `own=False` vs `own=True`, `_aligned` for `mm`, `addmm`,
   `bmm`, `bmm_epilogue`, `matmul`, `linear`, `convolution`, `baddbmm`).
5. On CUDA: real `mm` wrapped by `TritonDtypeEngine` on a transposed fp16 weight at M=1 and M=16
   with zero weight-sized allocator allocations and bit-identical fp32 output vs full-fp32 copy.
"""
import numpy as np
import pytest

from nbxtensor import DType, Tensor
from neurobrix.triton.dtype import (
    TritonDtypeEngine,
    fp32_constant_names,
    fp32_island_narrow_weight_index,
)
from neurobrix.triton.prism.runtime_widths import PrecisionContract, runtime_dtypes


def _op(uid, kind, ins, out):
    return {
        "op_uid": uid,
        "op_type": kind,
        "input_tensor_ids": list(ins),
        "output_tensor_ids": [out],
        "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins], "kwargs": {}},
    }


def _dag(ops, shapes, dtypes=None, graph_dtype="bfloat16"):
    dtypes = dtypes or {}
    return {
        "torch_dtype": graph_dtype,
        "symbolic_context": {},
        "execution_order": [o["op_uid"] for o in ops],
        "ops": {o["op_uid"]: o for o in ops},
        "tensors": {
            tid: {"tensor_id": tid, "shape": list(sh), "dtype": dtypes.get(tid, graph_dtype)}
            for tid, sh in shapes.items()
        },
        "input_tensor_ids": [t for t in shapes if t.startswith("input::")],
        "output_tensor_ids": [ops[-1]["output_tensor_ids"][0]] if ops else [],
    }


class _SpyTensor:
    """Minimal float tensor stub that records `.to()` and `.contiguous()` calls (CPU, zero torch)."""

    def __init__(self, nbx_dtype: DType, shape, contiguous: bool = True):
        self.nbx_dtype = nbx_dtype
        self.dtype = nbx_dtype
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self._contiguous = contiguous
        self.to_calls = []
        self.contiguous_calls = 0

    def is_floating_point(self) -> bool:
        return True

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self):
        self.contiguous_calls += 1
        return _SpyTensor(self.nbx_dtype, self.shape, contiguous=True)

    def to(self, target):
        self.to_calls.append(target)
        return _SpyTensor(target, self.shape, contiguous=self._contiguous)


# ---------------------------------------------------------------------------
# 1. Decision function & fp32_constant_names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("op_type,ins,expected_idx", [
    ("aten::mm", ("input::x", "param::w"), 1),
    ("custom::mm_epilogue", ("input::x", "param::w"), 1),
    ("aten::bmm", ("input::x", "buffer::w"), 1),
    ("custom::bmm_epilogue", ("input::x", "param::w"), 1),
    ("aten::linear", ("input::x", "param::w", "param::b"), 1),
    ("aten::matmul", ("input::x", "param::w"), 1),
    ("aten::addmm", ("param::b", "input::x", "param::w"), 2),
    ("custom::addmm_epilogue", ("param::b", "input::x", "param::w"), 2),
])
def test_decision_recognizes_direct_constant_weights(op_type, ins, expected_idx):
    op = _op("p0", op_type, ins, "y")
    shapes = {t: (4, 8) for t in ins}
    shapes["y"] = (4, 8)
    dag = _dag([op], shapes)
    assert fp32_island_narrow_weight_index(op_type, op, dag) == expected_idx


def test_decision_recognizes_pure_view_chain_and_rejects_non_constants():
    ops = [
        _op("d0", "aten::detach", ("param::w",), "w_det"),
        _op("t0", "aten::t", ("w_det",), "w_t"),
        _op("mm0", "aten::mm", ("input::x", "w_t"), "y0"),
        _op("act0", "aten::silu", ("input::x",), "act_w"),
        _op("mm_act", "aten::mm", ("input::x", "act_w"), "y1"),
        _op("mv0", "aten::matmul", ("input::x", "param::vec"), "y2"),
        _op("badd", "aten::baddbmm", ("param::b", "input::x3", "param::w3"), "y3"),
        _op("conv", "aten::convolution", ("input::img", "param::cw"), "y4"),
    ]
    shapes = {
        "param::w": (16, 8), "w_det": (16, 8), "w_t": (8, 16),
        "input::x": (1, 8), "y0": (1, 16), "act_w": (8, 16), "y1": (1, 16),
        "param::vec": (8,), "y2": (1,),
        "param::b": (1, 4, 8), "input::x3": (1, 4, 8), "param::w3": (1, 8, 8), "y3": (1, 4, 8),
        "input::img": (1, 3, 8, 8), "param::cw": (4, 3, 3, 3), "y4": (1, 4, 6, 6),
    }
    dag = _dag(ops, shapes)
    assert fp32_island_narrow_weight_index("aten::mm", dag["ops"]["mm0"], dag) == 1
    assert fp32_island_narrow_weight_index("aten::mm", dag["ops"]["mm_act"], dag) is None
    assert fp32_island_narrow_weight_index("aten::matmul", dag["ops"]["mv0"], dag) is None
    assert fp32_island_narrow_weight_index("aten::baddbmm", dag["ops"]["badd"], dag) is None
    assert fp32_island_narrow_weight_index("aten::convolution", dag["ops"]["conv"], dag) is None


def test_fp32_constant_names_excludes_island_product_weights_only():
    ops = [
        _op("mm_direct", "aten::mm", ("input::x", "param::w_mm"), "y0"),
        _op("t0", "aten::t", ("param::w_t",), "w_tv"),
        _op("mm_view", "aten::mm", ("input::x", "w_tv"), "y1"),
        _op("addmm0", "aten::addmm", ("param::bias_addmm", "input::x", "param::w_addmm"), "y2"),
        _op("conv0", "aten::convolution", ("input::img", "param::w_conv"), "y3"),
        _op("badd0", "aten::baddbmm", ("param::bias_badd", "input::x3", "param::w_badd"), "y4"),
    ]
    shapes = {
        "input::x": (1, 8), "param::w_mm": (8, 16), "y0": (1, 16),
        "param::w_t": (16, 8), "w_tv": (8, 16), "y1": (1, 16),
        "param::bias_addmm": (16,), "param::w_addmm": (8, 16), "y2": (1, 16),
        "input::img": (1, 3, 8, 8), "param::w_conv": (4, 3, 3, 3), "y3": (1, 4, 6, 6),
        "param::bias_badd": (1, 4, 8), "input::x3": (1, 4, 8), "param::w_badd": (1, 8, 8), "y4": (1, 4, 8),
    }
    dag = _dag(ops, shapes)
    islands = frozenset({"mm_direct", "mm_view", "addmm0", "conv0", "badd0"})
    names = fp32_constant_names(dag, fp32_op_uids=islands)
    assert "w_mm" not in names
    assert "w_t" not in names
    assert "w_addmm" not in names
    assert "bias_addmm" in names
    assert "w_conv" in names
    assert "w_badd" in names


# ---------------------------------------------------------------------------
# 2. _wrap_fp32 runtime behavior (CPU stub)
# ---------------------------------------------------------------------------

def test_wrap_fp32_keeps_narrow_weight_untouched_and_widens_others():
    ops = [
        _op("t0", "aten::t", ("param::w",), "w_t"),
        _op("mm_view", "aten::mm", ("input::x", "w_t"), "y0"),
        _op("mm_direct", "aten::mm", ("input::x", "param::w"), "y1"),
        _op("addmm0", "aten::addmm", ("param::b", "input::x", "w_t"), "y2"),
        _op("conv0", "aten::convolution", ("input::img", "param::cw"), "y3"),
        _op("badd0", "aten::baddbmm", ("param::bb", "input::x3", "param::bw"), "y4"),
    ]
    shapes = {
        "param::w": (16, 8), "w_t": (8, 16), "input::x": (1, 8), "y0": (1, 16), "y1": (1, 16),
        "param::b": (16,), "y2": (1, 16),
        "input::img": (1, 3, 8, 8), "param::cw": (4, 3, 3, 3), "y3": (1, 4, 6, 6),
        "param::bb": (1, 4, 8), "input::x3": (1, 4, 8), "param::bw": (1, 8, 8), "y4": (1, 4, 8),
    }
    dag = _dag(ops, shapes)
    eng = TritonDtypeEngine(DType.float16, has_native_bf16=False, graph_dtype="bfloat16", stores_fp64=True, dag=dag)
    eng.set_precision_contract(True, fp32_op_uids={"mm_view", "mm_direct", "addmm0", "conv0", "badd0"})

    seen = {}
    def capture(*args, **kwargs):
        seen["args"] = args
        return args[0]

    # mm with transposed view weight on raw DAG: activation -> fp32, weight untouched (identity + non-contiguous)
    for uid in ("mm_view", "mm_direct"):
        x = _SpyTensor(DType.float16, (1, 8), contiguous=True)
        w = _SpyTensor(DType.float16, (8, 16), contiguous=False)
        wrapped = eng.wrap_op("mm", capture, op_uid=uid, op_record=dag["ops"][uid])
        wrapped(x, w)
        a_in, w_in = seen["args"]
        assert a_in.nbx_dtype == DType.float32
        assert w_in is w
        assert w_in.nbx_dtype == DType.float16
        assert not w_in.is_contiguous()
        assert w.to_calls == [] and w.contiguous_calls == 0

    # addmm: bias and activation -> fp32, weight at index 2 untouched
    b = _SpyTensor(DType.float16, (16,), contiguous=True)
    x = _SpyTensor(DType.float16, (1, 8), contiguous=True)
    w = _SpyTensor(DType.float16, (8, 16), contiguous=False)
    eng.wrap_op("addmm", capture, op_uid="addmm0", op_record=dag["ops"]["addmm0"])(b, x, w)
    b_in, x_in, w_in = seen["args"]
    assert b_in.nbx_dtype == DType.float32 and x_in.nbx_dtype == DType.float32
    assert w_in is w and w.to_calls == [] and w.contiguous_calls == 0

    # convolution and baddbmm keep full fp32 copy on weight
    img = _SpyTensor(DType.float16, (1, 3, 8, 8), contiguous=True)
    cw = _SpyTensor(DType.float16, (4, 3, 3, 3), contiguous=False)
    eng.wrap_op("convolution", capture, op_uid="conv0", op_record=dag["ops"]["conv0"])(img, cw)
    assert seen["args"][1].nbx_dtype == DType.float32 and cw.to_calls == [DType.float32]

    bb = _SpyTensor(DType.float16, (1, 4, 8), contiguous=True)
    x3 = _SpyTensor(DType.float16, (1, 4, 8), contiguous=True)
    bw = _SpyTensor(DType.float16, (1, 8, 8), contiguous=False)
    eng.wrap_op("baddbmm", capture, op_uid="badd0", op_record=dag["ops"]["badd0"])(bb, x3, bw)
    assert seen["args"][2].nbx_dtype == DType.float32 and bw.to_calls == [DType.float32]


# ---------------------------------------------------------------------------
# 3. Prism operand_casts (own=False vs own=True)
# ---------------------------------------------------------------------------

def test_operand_casts_matches_engine_for_products_and_conv():
    ops = [
        _op("t0", "aten::t", ("param::w_mm",), "w_t"),
        _op("mm0", "aten::mm", ("input::x", "w_t"), "y_mm"),
        _op("addmm0", "aten::addmm", ("param::b", "input::x", "w_t"), "y_addmm"),
        _op("bmm0", "aten::bmm", ("input::x3", "param::w_bmm"), "y_bmm"),
        _op("lin2d", "aten::linear", ("input::x", "param::w_mm"), "y_lin2d"),
        _op("lin3d", "aten::linear", ("input::x3", "param::w_mm"), "y_lin3d"),
        _op("conv_plain", "aten::convolution", ("input::img", "param::w_conv"), "y_conv_plain"),
        _op("conv0", "aten::convolution", ("input::img", "param::w_conv"), "y_conv"),
        _op("badd_plain", "aten::baddbmm", ("param::bb", "input::x3", "param::w_badd"), "y_badd_plain"),
        _op("badd0", "aten::baddbmm", ("param::bb", "input::x3", "param::w_badd"), "y_badd"),
    ]
    shapes = {
        "param::w_mm": (16, 8), "w_t": (8, 16), "input::x": (1, 8),
        "y_mm": (1, 16), "param::b": (16,), "y_addmm": (1, 16),
        "input::x3": (2, 4, 8), "param::w_bmm": (2, 8, 16), "y_bmm": (2, 4, 16),
        "y_lin2d": (1, 16), "y_lin3d": (2, 4, 16),
        "input::img": (1, 3, 8, 8), "param::w_conv": (4, 3, 3, 3), "y_conv_plain": (1, 4, 6, 6), "y_conv": (1, 4, 6, 6),
        "param::bb": (2, 4, 16), "param::w_badd": (2, 8, 16), "y_badd_plain": (2, 4, 16), "y_badd": (2, 4, 16),
    }
    dag = _dag(ops, shapes)
    islands = frozenset({"mm0", "addmm0", "bmm0", "lin2d", "lin3d", "conv0", "badd0"})
    contract = PrecisionContract(True, islands, frozenset(), "test")

    # Volta (native_bf16=False): mm, addmm, bmm, lin2d, lin3d all widen fp16 weight in-kernel
    casts_v, handed_v = {}, {}
    dtypes_v = runtime_dtypes(
        dag, "float16", "triton", has_native_bf16=False,
        attention_operands="fp16", contract=contract, stores_fp64=True,
        casts=casts_v, handed=handed_v,
    )
    for uid, w_tid in (("mm0", "w_t"), ("addmm0", "w_t"), ("bmm0", "param::w_bmm"),
                       ("lin2d", "param::w_mm"), ("lin3d", "param::w_mm")):
        assert w_tid not in dict(handed_v.get(uid, ()))
        assert w_tid not in dict(casts_v.get(uid, ()))
        assert dtypes_v[dag["ops"][uid]["output_tensor_ids"][0]] == "float32"
    # Narrow weights of island products stay float16 at load (not promoted by fp32_constant_names)
    assert dtypes_v["param::w_mm"] == "float16"
    assert dtypes_v["param::w_bmm"] == "float16"
    # Conv and baddbmm still cast their fp16 weight to fp32
    assert dict(casts_v["conv0"]).get("param::w_conv") == "float32"
    assert dict(casts_v["badd0"]).get("param::w_badd") == "float32"

    # Ampere (native_bf16=True): mm and lin2d still promote in-kernel; addmm, bmm, lin3d copy b
    # inside the wrapper (`own=True` in `casts`, NOT in `handed` `own=False`)
    casts_a, handed_a = {}, {}
    runtime_dtypes(
        dag, "float16", "triton", has_native_bf16=True,
        attention_operands="fp16", contract=contract, stores_fp64=True,
        casts=casts_a, handed=handed_a,
    )
    assert "w_t" not in dict(casts_a.get("mm0", ()))
    assert "param::w_mm" not in dict(casts_a.get("lin2d", ()))
    for uid, w_tid in (("addmm0", "w_t"), ("bmm0", "param::w_bmm"), ("lin3d", "param::w_mm")):
        assert w_tid not in dict(handed_a.get(uid, ()))
        assert dict(casts_a.get(uid, ())).get(w_tid) == "float32"


# ---------------------------------------------------------------------------
# 4. CUDA end-to-end: zero weight-sized alloc + bit-exact output (M=1 and M=16)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("M", [1, 16])
def test_cuda_fp32_island_mm_zero_weight_copy_and_bit_exact(needs_device, declared_profile, M):
    import nbxtensor as nt

    K, N = 512, 1024
    rng = np.random.default_rng(42 + M)
    a_np = rng.standard_normal((M, K)).astype(np.float16)
    w_nk_np = rng.standard_normal((N, K)).astype(np.float16)

    a_gpu = Tensor.from_numpy(a_np, device="cuda:0")
    w_nk_gpu = Tensor.from_numpy(w_nk_np, device="cuda:0")
    w_t = w_nk_gpu.t()  # (K, N) non-contiguous transposed view
    assert not w_t.is_contiguous()
    weight_bytes = w_nk_gpu.numel() * 2

    ops = [
        _op("t0", "aten::t", ("param::w",), "w_t"),
        _op("mm0", "aten::mm", ("input::x", "w_t"), "y"),
    ]
    dag = _dag(ops, {"param::w": (N, K), "w_t": (K, N), "input::x": (M, K), "y": (M, N)})
    eng = TritonDtypeEngine(DType.float16, has_native_bf16=False, graph_dtype="bfloat16", stores_fp64=True, dag=dag)
    eng.set_precision_contract(True, fp32_op_uids={"mm0"})
    wrapped = eng.wrap_op("mm", nt.functional.mm, op_uid="mm0", op_record=dag["ops"]["mm0"])

    # Warmup (compile/autotune cache)
    out_warm = wrapped(a_gpu, w_t)
    assert out_warm.nbx_dtype == DType.float32

    # Reference: old path (explicit fp32 contiguous copy of both operands)
    ref = nt.functional.mm(
        a_gpu.to(DType.float32).contiguous(),
        w_t.to(DType.float32).contiguous(),
        contract_half=False,
    )
    ref_np = ref.to("cpu").numpy()

    # Measure allocator peak delta during wrapped call
    nt.device.synchronize()
    nt.memory.reset_bytes_peak(0)
    before = nt.memory.bytes_in_use(0)
    out = wrapped(a_gpu, w_t)
    nt.device.synchronize()
    peak_delta = nt.memory.bytes_peak(0) - before

    out_np = out.to("cpu").numpy()
    assert out.nbx_dtype == DType.float32
    assert np.array_equal(out_np, ref_np), f"M={M}: max abs diff {np.max(np.abs(out_np - ref_np))}"
    # Output is M*N*4 bytes, activation copy is M*K*4 bytes; must be strictly below one fp16 weight copy
    assert peak_delta < weight_bytes, f"M={M}: peak_delta={peak_delta} >= weight_bytes={weight_bytes}"
