"""The width a product stores its result in is the Triton DtypeEngine's decision, per op, handed to the library by
argument (#3667).

Before: the engine pushed the component's precision contract into a process-wide library flag
(`Compute.activations_fp16_safe`), and every product wrapper read it at call time; the fp32-class ops' cast back read
it too. The library is a tensor library: it decides nothing about a model's precision. Now the DtypeEngine answers
`store_half(op_uid, op_record)` for each product op of the graph (fp16 compute under the contract, not an island of the
calibration record, not the build's own fp32 island), binds the answer into the op's call as `contract_half` once, at
compile, and binds its contract into the cast back of the fp32-class ops when it wraps them. A product called outside
the graph by a flow asks `out_of_graph_store_half()` (conservative).

What this test would do if the code were wrong: a library flag read or set anywhere in the engine (red), a product
op dispatched without its `contract_half` or with another answer than `store_half` (red), an island or a component
without contract storing half (red), the cast back following the library instead of the engine (red)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nbxtensor import DType

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


def _engine(compute=DType.float16, graph="float16"):
    from neurobrix.triton.dtype import TritonDtypeEngine
    return TritonDtypeEngine(compute, has_native_bf16=False, graph_dtype=graph, stores_fp64=False)


def test_no_engine_file_reads_or_sets_a_library_contract_flag():
    """The library keeps no contract: no engine file calls its old getter or setter, or hands the field to
    `set_compute`."""
    gone = {"get_activations_fp16_safe", "set_activations_fp16_safe"}
    found = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in gone:
                found.append(f"{path.relative_to(SRC)}:{node.lineno} {node.id}")
            elif isinstance(node, ast.alias) and node.name in gone:
                found.append(f"{path.relative_to(SRC)}:{node.lineno} import {node.name}")
            elif isinstance(node, ast.Attribute) and node.attr in gone:
                found.append(f"{path.relative_to(SRC)}:{node.lineno} .{node.attr}")
            elif (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None))
                  == "set_compute" and any(k.arg == "activations_fp16_safe" for k in node.keywords)):
                found.append(f"{path.relative_to(SRC)}:{node.lineno} set_compute(activations_fp16_safe=)")
    assert not found, found


@pytest.mark.parametrize("compute, contract, uid, record, want", [
    (DType.float16, True, "aten.mm::0", {}, True),                        # under the contract: half
    (DType.float16, False, "aten.mm::0", {}, False),                      # no contract: conservative
    (DType.float16, True, "aten.mm::island", {}, False),                  # an island of the record
    (DType.float16, True, "aten.mm::1", {"input_dtypes": ["float32", "float32"], "output_dtypes": ["float32"]}, False),   # the build's own fp32 island
    (DType.bfloat16, True, "aten.mm::0", {}, False),                      # the contract is an fp16 one
    (DType.float32, True, "aten.mm::0", {}, False),
])
def test_store_half_is_decided_per_op(compute, contract, uid, record, want):
    eng = _engine(compute)
    eng.set_precision_contract(contract, fp32_op_uids={"aten.mm::island"})
    assert eng.store_half(uid, record) is want


def test_a_store_contract_alone_moves_stores_not_operand_casts():
    """A const-fold sub-sequence carries the flag without the islands (`TritonSequence.set_store_contract`): its stores
    follow the flag, the operand casts of its self-managed GEMMs stay those of a component without a record."""
    eng = _engine()
    eng.set_store_contract(True)
    assert eng.store_half("aten.mm::0", {}) is True
    raw = lambda a, b, **kw: kw                                            # noqa: E731
    assert eng.wrap_op("mm", raw, op_uid="aten.mm::0", op_record={}) is raw   # no lower-precision operand wrap


def test_the_sequential_dispatcher_hands_each_product_its_decision(monkeypatch):
    from neurobrix.triton import sequential as S
    monkeypatch.setattr(S, "_has_bf16", lambda: False)
    seen = {}

    def product(*args, **kwargs):
        seen["kw"] = kwargs
        return "out"

    def other(*args, **kwargs):
        seen["other_kw"] = kwargs
        return "out"
    monkeypatch.setattr(S, "bound_op", lambda name, attrs: None)
    monkeypatch.setattr(S, "kernel_dispatch", lambda name: product if name == "mm" else other)
    disp = S.TritonSequentialDispatcher(0, DType.float16, precision_contract=(True, {"aten.mm::island"}, ()),
                                        stores_fp64=False)
    rec = {"op_type": "aten::mm"}
    disp.dispatch("aten::mm", [object(), object()], {}, op_uid="aten.mm::0", op_record=rec)
    assert seen["kw"] == {"contract_half": True}
    disp.dispatch("aten::mm", [object(), object()], {}, op_uid="aten.mm::island", op_record=rec)
    assert seen["kw"] == {"contract_half": False}
    disp.dispatch("aten::relu", [object()], {}, op_uid="aten.relu::0", op_record={"op_type": "aten::relu"})
    assert "contract_half" not in seen["other_kw"], "a non-product op was handed a store width"
    assert disp.store_width_kwargs("aten::_scaled_dot_product_efficient_attention", "a::0", {}) == \
        {"contract_half": True}
    assert disp.store_width_kwargs("aten::arange", "a::0", {}) == {}


def test_the_cast_back_follows_the_engine_not_the_library(monkeypatch):
    """An fp32-class op under fp16 compute: its output comes back to fp16 when the ENGINE's contract says so, whatever
    the library holds (it holds nothing now)."""
    from neurobrix.triton import dtype as T
    cast = []
    monkeypatch.setattr(T, "_cast_floats_to", lambda result, dt: cast.append(dt) or result)
    for contract, want in ((True, [DType.float16]), (False, [])):
        cast.clear()
        eng = _engine()
        eng.set_store_contract(contract)
        fn = eng.wrap_op("softmax", lambda *a, **k: "r", op_uid="aten.softmax::0", op_record={})
        assert fn(3) == "r"
        assert cast == want


def test_with_store_width_binds_once_and_keeps_what_the_callable_declares():
    from neurobrix.triton.dtype import with_store_width

    def interceptor(*a, **kw):
        return kw
    interceptor.self_manages_dtype = True
    bound = with_store_width(interceptor, True)
    assert bound() == {"contract_half": True}
    assert bound(contract_half=False) == {"contract_half": False}       # an explicit caller argument wins
    assert bound.self_manages_dtype is True and bound.store_half is True


def test_a_product_outside_the_graph_stores_conservative():
    from neurobrix.triton.dtype import out_of_graph_store_half
    assert out_of_graph_store_half() is False


def test_every_store_width_op_takes_the_keyword_in_the_library():
    """The engine binds `contract_half` only on ops whose library callable takes it (an op outside the list would
    raise TypeError at its first call)."""
    import inspect
    from nbxtensor.tuning import resolve_op
    from neurobrix.triton.dtype import STORE_WIDTH_OPS
    for name in sorted(STORE_WIDTH_OPS - {"indexed_bmm"}):
        fn = resolve_op(name)
        assert fn is not None, name
        params = inspect.signature(fn).parameters
        assert "contract_half" in params or any(p.kind is p.VAR_KEYWORD for p in params.values()), name


def test_the_compiled_sequence_binds_each_product_s_decision_into_its_call():
    """The compiled path every real run takes (`TritonSequence._compile_op`) hands the DtypeEngine's per-op decision to
    the call: a product under the contract binds half, a product the record islands binds fp32, a non-product binds
    nothing. Without the binding the run would stay conservative everywhere and silently lose the contract."""
    import neurobrix.triton.sequence as S
    from neurobrix.triton.dtype import TritonDtypeEngine
    from nbxtensor import DType
    seq = object.__new__(S.TritonSequence)
    seq._op_uid_interceptors, seq._op_interceptors, seq._sdpa_k_layout, seq._tid_to_slot = {}, {}, {}, {}
    seq.use_quantized_weights, seq.dag = False, {"component_name": "model", "tensors": {}}
    seq._dtype_engine = TritonDtypeEngine(DType.float16, graph_dtype="float16", stores_fp64=False)
    seq._dtype_engine.set_precision_contract(True, frozenset({"aten::mm::1"}), frozenset())

    def op(uid, op_type):
        return {"op_type": op_type, "attributes": {"args": [], "kwargs": {}}, "input_tensor_ids": [],
                "output_tensor_ids": [f"{uid}::out_0"], "input_dtypes": ["float16", "float16"]}
    contracted = seq._compile_op("aten::mm::0", op("aten::mm::0", "aten::mm"), {}, ())
    islanded = seq._compile_op("aten::mm::1", op("aten::mm::1", "aten::mm"), {}, ())
    plain = seq._compile_op("aten::add::0", op("aten::add::0", "aten::add"), {}, ())
    assert contracted.func.store_half is True
    assert islanded.func.store_half is False
    assert not hasattr(plain.func, "store_half")
