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


def _triton_device() -> bool:
    """Whether the library has a device here, CUDA or Metal: what a Triton cell needs (never torch's answer)."""
    try:
        import nbxtensor
        return nbxtensor.device.count() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _triton_device(), reason="the Triton wrappers' copies are Tensors on a device")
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
