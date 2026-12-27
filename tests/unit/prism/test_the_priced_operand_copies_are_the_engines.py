"""The operand copies Prism prices (`runtime_widths.operand_casts`) are the ones each engine's dtype wrapper makes.

Prism cannot call a wrapper (the ATen one imports torch; a Triton one needs a device), so it MIRRORS their choice of
copies. This file is the drift door: each engine's own wrapper - `DtypeEngine.compile_op`
(pytorch/core/dtype/engine.py) and `TritonDtypeEngine.wrap_op` (triton/dtype.py) - is handed real tensors and a spy
kernel; every operand the spy receives as ANOTHER object than the one passed is a copy, at the dtype it arrives in.
Prism's list for the same op, over the same operand dtypes, must be that list. The self-managed Triton wrappers (mm,
bmm, addmm, conv2d) align their operands inside the kernel wrapper by `launch_keys` functions that Prism calls itself:
not mirrored, not tested here.

What it would do if the mirror drifted: a class whose wrapper changes (an op moved between AMP sets, a promote
threshold changed, the squaring guard dropped) gives a list that differs - red, naming the op.
"""
from __future__ import annotations

import pytest

from neurobrix.pytorch.prism import runtime_widths as pytorch_widths
from neurobrix.triton.prism import runtime_widths as triton_widths
from tests._no_device import triton_device

torch = pytest.importorskip("torch")


def _widths(engine):
    """The Prism that prices `engine`: the Triton branch's for the Triton engines, the PyTorch branch's for the ATen
    ones (the PyTorch resolver refuses a Triton engine by name)."""
    return triton_widths if engine in triton_widths.TRITON_ENGINES else pytorch_widths

# (op_type, operand dtypes, the same tensor twice)
CASES = [
    ("aten::convolution", ["float32", "float16"], False),          # lower precision: x to fp16
    ("aten::mm", ["float16", "float16"], False),                   # fp16 needing fp32: both up
    ("aten::bmm", ["float32", "float16"], False),
    ("aten::native_group_norm", ["float16", "float16", "float16"], False),   # AMP_FP32: all up
    ("aten::layer_norm", ["float32", "float16"], False),
    ("aten::add", ["float32", "float16"], False),                  # promote: the narrower widened
    ("aten::cat", ["float16", "float16"], False),                  # promote, nothing wider than 2 bytes
    ("aten::mul", ["float16", "float16"], True),                   # the fp16 squaring guard
    ("aten::mul", ["float16", "float32"], False),
    ("aten::mul", ["float16", 33.941125], False),                  # the fp16 large-scalar guard, either side
    ("aten::mul", [33.941125, "float16"], False),
    ("aten::mul", ["float16", 0.125], False),                      # a scalar that amplifies nothing: no copy
    ("aten::gelu", ["float32"], False),                            # no class: no copy
]


def _prism(op_type, dtypes, same, engine):
    """The operand copies Prism prices for one op: [(argument, dtype)]."""
    return _priced(op_type, dtypes, same, engine)[0]


def _priced(op_type, dtypes, same, engine, rw=None):
    """(the operand copies, the output's dtype) Prism prices for one op, `rw` the pricing module (`_widths`)."""
    args = [d if isinstance(d, float) else "input::a" if same else f"input::x{i}" for i, d in enumerate(dtypes)]
    ins = [a for a in args if isinstance(a, str)]                  # a scalar is an argument, never an input tensor
    T = {t: {"shape": [4, 4], "dtype": d, "is_input": True, "seam_alias_of": "test"} for t, d in zip(args, dtypes)
         if isinstance(t, str)}
    T["out"] = {"shape": [4, 4], "dtype": "float16"}
    op = {"op_uid": "op::0", "op_type": op_type, "input_tensor_ids": ins, "output_tensor_ids": ["out"],
          "attributes": {"args": [{"type": "tensor", "tensor_id": a} if isinstance(a, str) else
                                  {"type": "scalar", "value": a} for a in args]}}
    dag = {"tensors": T, "ops": {"op::0": op}, "execution_order": ["op::0"], "input_tensor_ids": sorted(set(ins)),
           "output_tensor_ids": ["out"], "torch_dtype": "float16"}
    casts = {}
    rw = rw or _widths(engine)
    widths = rw.runtime_dtypes(dag, "float16", engine, has_native_bf16=False, attention_operands="narrowest",
                      contract=rw.conservative_contract("test: no contract"), stores_fp64=False, casts=casts)
    return sorted((args.index(t) if not same else 0, d) for t, d in casts.get("op::0", [])), widths["out"]


def _spied(wrap, args):
    seen = []

    def spy(*a, **k):
        seen.extend(a)
        return a[0]
    wrap(spy)(*args)
    return sorted((0 if args[0] is args[-1] and len(args) == 2 and args[0] is args[1] else i, _dtype(x))
                  for i, (x, orig) in enumerate(zip(seen, args)) if x is not orig)


def _dtype(x):
    d = getattr(x, "dtype", None)
    name = str(getattr(d, "name", None) or d).replace("torch.", "")
    return {"fp16": "float16", "fp32": "float32", "bf16": "bfloat16"}.get(name, name)     # DType's short names


@pytest.mark.parametrize("op_type,dtypes,same", CASES, ids=[f"{c[0]}:{'/'.join(map(str, c[1]))}{':same' if c[2] else ''}"
                                                          for c in CASES])
def test_the_compiled_engine_s_copies_are_priced(op_type, dtypes, same):
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine
    eng = DtypeEngine(torch.float16, graph_dtype=torch.float16)
    if same:
        t = torch.zeros(4, 4, dtype=getattr(torch, dtypes[0]))
        args = (t, t)
    else:
        args = tuple(d if isinstance(d, float) else torch.zeros(4, 4, dtype=getattr(torch, d)) for d in dtypes)
    got = _spied(lambda f: eng.compile_op(op_type, f, {}, "op::0"), args)
    assert _prism(op_type, dtypes, same, "compiled") == got, f"{op_type} {dtypes}: Prism vs the engine's {got}"


@pytest.mark.parametrize("engine", ["triton", "triton_sequential"])
def test_a_triton_engine_s_copies_are_priced_by_triton_prism(engine):
    # no device: the pricing side alone. The PyTorch resolver refuses a Triton engine by name, so a Triton case handed
    # to it raised before the GPU test below could compare anything. Each engine reads its own rules: a Triton mm
    # aligns its operands inside the kernel wrapper (no copy priced), the compiled one widens both fp16 operands.
    assert _prism("aten::mm", ["float16", "float16"], False, engine) == []
    assert _prism("aten::mm", ["float16", "float16"], False, "compiled") == [(0, "float32"), (1, "float32")]


@pytest.mark.parametrize("engine", ["triton", "triton_sequential", "compiled"])
@pytest.mark.parametrize("dtypes,same,copies,stored", [
    (["float16", "float16"], True, [(0, "float32"), (0, "float32")], "float32"),      # x * x: one copy per argument
    (["float16", 33.941125], False, [(0, "float32")], "float32"),
    ([33.941125, "float16"], False, [(1, "float32")], "float32"),
    (["float16", -2.0], False, [(0, "float32")], "float32"),                          # the magnitude, not the sign
    (["float16", 1.0], False, [], "float16"),
    (["float16", 0.125], False, [], "float16"),
    (["float16", "float16"], False, [], "float16"),                                   # two tensors: no guard
    (["float32", 33.941125], False, [], "float32"),
], ids=["square", "scalar", "scalar-first", "negative", "one", "fraction", "two-tensors", "fp32"])
def test_the_triton_price_of_a_guarded_product(engine, dtypes, same, copies, stored):
    """The copies and the stored dtype of a product under fp16 compute, stated as `TritonDtypeEngine._wrap_mul_safe`
    makes them, and by the Triton Prism's own rules of the compiled engine. Arithmetic: no device, so it judges the
    price on a seat without a card too."""
    got, out = _priced("aten::mul", dtypes, same, engine, rw=triton_widths)
    assert (got, out) == (copies, stored)


@pytest.mark.skipif(not triton_device(), reason="the Triton wrappers' copies are Tensors on a device")
@pytest.mark.parametrize("engine", ["triton", "triton_sequential"])
@pytest.mark.parametrize("op_type,dtypes,same", [c for c in CASES if c[0] not in ("aten::mm", "aten::bmm")],
                         ids=[f"{c[0]}:{'/'.join(map(str, c[1]))}{':same' if c[2] else ''}" for c in CASES
                              if c[0] not in ("aten::mm", "aten::bmm")])
def test_the_triton_engine_s_copies_are_priced(op_type, dtypes, same, engine):
    import numpy as np
    from nbxtensor import Tensor
    from nbxtensor import DType
    from neurobrix.triton.dtype import TritonDtypeEngine
    eng = TritonDtypeEngine(DType.float16, has_native_bf16=False, graph_dtype="float16", stores_fp64=False)

    def nbx(d):
        return Tensor.from_numpy(np.zeros((4, 4), dtype=np.float32)).to(DType[d])
    if same:
        t = nbx(dtypes[0])
        args = (t, t)
    else:
        args = tuple(d if isinstance(d, float) else nbx(d) for d in dtypes)
    name = op_type.split("::")[-1]
    got = _spied(lambda f: eng.wrap_op(name, f, "op::0", {}), args)
    assert _prism(op_type, dtypes, same, engine) == got, f"{op_type} {dtypes}: Prism vs the engine's {got}"


# (op_type, operand dtypes, pinned in fp32_op_uids): the operand at index 0 is an fp32 transpose
LAYOUT_CASES = [
    ("aten::mm", ["float32", "float16"], False),                   # fp16 needing fp32: the fp32 wrapper
    ("aten::layer_norm", ["float32", "float16"], False),           # AMP_FP32
    ("aten::add", ["float32", "float32"], True),                   # a vendor's fp32 pin, every operand at fp32
    ("aten::atan2", ["float32", "float16"], False),                # promote: the fp16 one widened, the fp32 one kept
]


@pytest.mark.parametrize("op_type,dtypes,pinned", LAYOUT_CASES, ids=[c[0] for c in LAYOUT_CASES])
@pytest.mark.parametrize("strided", [True, False], ids=["strided", "contiguous"])
def test_an_fp32_operand_the_fp32_wrapper_makes_contiguous_is_priced_only_when_strided(op_type, dtypes, pinned,
                                                                                       strided):
    """`_make_fp32_wrapper` casts no fp32 operand, and off its GEMM path still `.contiguous()`s one that reaches it
    strided (a transposed fp32 weight): Prism names it beside the casts (`ExecutedWidths.layout`), and the captured step's reserve copies it
    where it is strided (`sequence_graph_reserve._op_events`)."""
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine
    pin = frozenset({"op::0"}) if pinned else frozenset()
    eng = DtypeEngine(torch.float16, graph_dtype=torch.float16, fp32_op_uids=pin)
    first = torch.zeros(4, 4, dtype=torch.float32)
    args = (first.t() if strided else first, torch.zeros(4, 4, dtype=getattr(torch, dtypes[1])))
    got = _spied(lambda f: eng.compile_op(op_type, f, {}, "op::0"), args)

    ins = [f"input::x{i}" for i in range(len(dtypes))]
    T = {t: {"shape": [4, 4], "dtype": d, "is_input": True, "seam_alias_of": "test"} for t, d in zip(ins, dtypes)}
    T["out"] = {"shape": [4, 4], "dtype": "float16"}
    op = {"op_uid": "op::0", "op_type": op_type, "input_tensor_ids": ins, "output_tensor_ids": ["out"],
          "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins]}}
    dag = {"tensors": T, "ops": {"op::0": op}, "execution_order": ["op::0"], "input_tensor_ids": ins,
           "output_tensor_ids": ["out"], "torch_dtype": "float16"}
    casts, layout = {}, {}
    pytorch_widths.runtime_dtypes(dag, "float16", "compiled", has_native_bf16=False, attention_operands="narrowest",
                                  contract=pytorch_widths.PrecisionContract(False, pin, frozenset(), "test"),
                                  stores_fp64=False, casts=casts, layout=layout)
    priced = [(ins.index(t), d) for t, d in casts.get("op::0", [])]
    priced += [(ins.index(t), "float32") for t in layout.get("op::0", []) if strided and t == ins[0]]
    assert sorted(priced) == got, f"{op_type} {dtypes}: Prism {sorted(priced)} vs the engine's {got}"
    # under the fp32 wrapper every fp32 operand and no other (a half one is copied by its cast, never priced twice);
    # the promote wrapper and the fp32 wrapper's GEMM path (an unpinned mm: its operands keep their strides) make no
    # layout copy
    wrapped = op_type != "aten::atan2" and (op_type != "aten::mm" or pinned)
    assert layout.get("op::0", []) == [t for t, d in zip(ins, dtypes) if d == "float32" and wrapped]


# the results a kernel stores fp32 and its wrapper brings back to the half dtype: (op_type, operand dtypes, narrow set)
RAISED_CASES = [
    ("aten::layer_norm", ["float16", "float16"], True),            # AMP_FP32, cast back under the record's narrow set
    ("custom::rms_norm", ["float16", "float16"], True),
    ("aten::softmax", ["float16"], True),
    ("aten::layer_norm", ["float32", "float16"], True),            # an operand already fp32: its result is raised too
    ("aten::add", ["float16", "float16"], False),                  # promote: computed and stored at once
    ("aten::gelu", ["float16"], False),
]


def _raised(op_type, dtypes, narrow, engine="triton", pinned=False, explicit=None):
    """(copies, wide results, the output's dtype) of one op of the Triton Prism, in the record's narrow set or its fp32
    pins, `explicit` the dtype its call names."""
    ins = [f"input::x{i}" for i in range(len(dtypes))]
    T = {t: {"shape": [4, 4], "dtype": d, "is_input": True, "seam_alias_of": "test"} for t, d in zip(ins, dtypes)}
    T["out"] = {"shape": [4, 4], "dtype": "float16"}
    op = {"op_uid": "op::0", "op_type": op_type, "input_tensor_ids": ins, "output_tensor_ids": ["out"],
          "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins]}}
    if explicit:
        op["attributes"]["args"].append({"type": "dtype", "value": explicit})
    dag = {"tensors": T, "ops": {"op::0": op}, "execution_order": ["op::0"], "input_tensor_ids": ins,
           "output_tensor_ids": ["out"], "torch_dtype": "float16"}
    one = frozenset({"op::0"})
    contract = triton_widths.PrecisionContract(False, one if pinned else frozenset(), one if narrow else frozenset(), "test")
    casts, raised = {}, {}
    out = triton_widths.runtime_dtypes(dag, "float16", engine, has_native_bf16=False, attention_operands="narrowest",
                                       contract=contract, stores_fp64=False, casts=casts, raised=raised)["out"]
    return casts.get("op::0", []), raised.get("op::0", []), out


@pytest.mark.parametrize("op_type,dtypes,narrow", RAISED_CASES, ids=[f"{c[0]}:{'/'.join(c[1])}" for c in RAISED_CASES])
def test_the_wide_result_a_wrapper_brings_back_is_priced(op_type, dtypes, narrow):
    """No device: the price of an op whose kernel stores fp32 for a half output (Sana 4K's decoder, rms_norm: 4160 MB of
    fp32 result beside its fp32 copy, unpriced, out of memory on 16 GB)."""
    casts, raised, out = _raised(op_type, dtypes, narrow)
    assert out == "float16"
    assert raised == ([("out", "float32")] if narrow else [])
    if narrow:
        assert casts == [(f"input::x{i}", "float32") for i, d in enumerate(dtypes) if d == "float16"]


def test_a_result_kept_fp32_is_the_output_itself():
    casts, raised, out = _raised("aten::layer_norm", ["float16", "float16"], False, pinned=True)
    assert (raised, out) == ([], "float32")             # nothing brought back: the output is priced at its own width


def test_an_op_told_a_half_dtype_stores_it_at_once():
    assert _raised("aten::softmax", ["float16"], True, explicit="float16")[1:] == ([], "float16")
    assert _raised("aten::softmax", ["float16"], True)[1:] == ([("out", "float32")], "float16")


@pytest.mark.skipif(not triton_device(), reason="the Triton wrappers' results are Tensors on a device")
@pytest.mark.parametrize("op_type,dtypes,narrow", RAISED_CASES, ids=[f"{c[0]}:{'/'.join(c[1])}" for c in RAISED_CASES])
def test_the_triton_engine_s_wide_results_are_priced(op_type, dtypes, narrow):
    import numpy as np
    from nbxtensor import DType, Tensor
    from neurobrix.triton.dtype import TritonDtypeEngine
    eng = TritonDtypeEngine(DType.float16, has_native_bf16=False, graph_dtype="float16", stores_fp64=False)
    eng.set_precision_contract(False, narrow_op_uids={"op::0"} if narrow else ())
    stored = []

    def spy(*a, **k):
        stored.append(_dtype(a[0]))
        return a[0]
    args = [Tensor.from_numpy(np.zeros((4, 4), dtype=np.float32)).to(DType[d]) for d in dtypes]
    # the graph states a norm's epsilon, and the engine refuses an rms_norm record that does not
    record = {"attributes": {"kwargs": {"epsilon": 1e-5}}} if op_type.endswith("_norm") else {}
    back = _dtype(eng.wrap_op(op_type.split("::")[-1], spy, "op::0", record)(*args))
    _casts, raised, out = _raised(op_type, dtypes, narrow)
    assert back == out
    assert [d for _t, d in raised] == ([stored[0]] if stored[0] != back else [])


@pytest.mark.parametrize("casts,raised,held", [
    ([("x", 4)], [], 400),                              # the operand copy alone
    ([("x", 4)], [("o", 4)], 600),                      # copy 400 + wide result 400, the output (200) not yet made
    ([], [("o", 4)], 400),                              # the cast back: the wide result beside the made output
    ([("s", 4)], [("o", 4)], 400),                      # a small copy: the cast back is the worse moment
], ids=["copies", "kernel", "cast-back", "small-copy"])
def test_what_a_wrapper_holds_is_its_worse_moment(casts, raised, held):
    widths = triton_widths.ExecutedWidths({"x": 2, "o": 2, "s": 2})
    widths.casts, widths.raised = {"op": casts}, {"op": raised}
    assert widths.held_beside("op", {"x": 100, "o": 100, "s": 10}.__getitem__) == held
    assert widths.held_beside("another", {}.__getitem__) == 0


@pytest.mark.parametrize("rows", [64, 16])
def test_a_wide_result_without_a_copy_is_on_the_op_s_figure(rows):
    """The layer partition's curve and the walk of a component held whole, at the symbols they are asked."""
    from neurobrix.triton.prism.layer_partition import LayerPartitioner
    from neurobrix.triton.prism.profiler import ActivationProfiler, InputConfig
    from tests.unit.prism.test_a_piece_holds_the_operand_casts_of_its_ops import _graph
    g = _graph()
    plain, wide = (triton_widths.ExecutedWidths({"input::x": 4, "a": 4, "c": 4}) for _ in range(2))
    plain.casts, wide.casts, plain.raised = {}, {}, {}
    wide.raised = {"gelu::0": [("c", 4)]}
    held = 8 * rows * 64 * 4
    curve, more = (LayerPartitioner(g, {}, symbol_map={"s0": rows}, compute_dtype_bytes=2, widths=w).op_peak_curve()
                   for w in (plain, wide))
    assert [b - a for a, b in zip(curve, more)] == [0, held]
    fixed = {**g, "tensors": {t: {**m, "shape": [1, 8, rows, 64]} for t, m in g["tensors"].items()}}
    low, high = (ActivationProfiler(fixed).estimate_peak_memory(InputConfig(), dtype_bytes=2, safety=1.0, widths=w)
                 for w in (plain, wide))
    assert high.peak_bytes - low.peak_bytes == held


def test_the_fp32_copies_are_freed_before_the_result_is_cast_back():
    """The price above frees the copies between the two moments: so does the wrapper."""
    import gc
    import weakref
    from nbxtensor import DType
    from neurobrix.triton.dtype import TritonDtypeEngine
    copies, alive = [], []

    class _Fake:
        def __init__(self, dtype):
            self.nbx_dtype = dtype

        def is_floating_point(self):
            return True

        def contiguous(self):
            return self

        def is_contiguous(self):
            return True

        def to(self, dtype):
            if dtype == DType.float16:
                gc.collect()
                alive.extend(r() is not None for r in copies)
                return _Fake(dtype)
            made = _Fake(dtype)
            copies.append(weakref.ref(made))
            return made
    eng = TritonDtypeEngine(DType.float16, has_native_bf16=False, graph_dtype="float16", stores_fp64=False)
    eng.set_precision_contract(False, narrow_op_uids={"op::0"})
    out = eng.wrap_op("layer_norm", lambda *a, **k: _Fake(DType.float32), "op::0", {})(_Fake(DType.float16))
    assert out.nbx_dtype == DType.float16 and alive == [False]
