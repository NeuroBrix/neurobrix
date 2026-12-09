"""A streamed piece decodes its graph constants once and keeps the decoded form on the host between its loads
(`core/runtime/host_held.decoded_constant`), every piece, held in host RAM or not. Prism reads those bytes at plan time
from the graph's constant table (`layer_partition.piece_constant_bytes`, priced by the solver's `_graph_constant_bytes`),
at the dtype the decode keeps: the figure the plan's host-RAM ledger adds. Both engines. No card.

Each figure is checked against the engine's own decode (`GraphExecutor._load_constants_from_graph` on a piece): the bytes
the reader gives are the bytes the piece keeps.
"""
import base64
import importlib
import io
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

MB = 1 << 20
PIECES = 4
#: one rotary table per piece: 262 144 float32 = 1 MB decoded
ROPE = [262144]

BRANCHES = ["pytorch", "triton"]


def _branch(branch):
    def mod(m):
        return importlib.import_module(f"neurobrix.{branch}.prism.{m}")
    return mod("layer_partition"), mod("solver")


def _counted(branch, graph, part, stores_fp64, compute=None):
    """The reader's figure, priced by the branch's `_graph_constant_bytes` at its store."""
    lp, sv = _branch(branch)
    extra = () if compute is None else (compute,)
    return lp.piece_constant_bytes(graph, part, lambda g: sv._graph_constant_bytes(g, stores_fp64), *extra)


def _const(name, dtype="float32", shape=ROPE, **extra):
    return {"is_parameter": True, "constant": True, "constant_data": "eA==", "weight_name": name,
            "shape": list(shape), "dtype": dtype, **extra}


def _op(i, ins, attr_refs=()):
    """One op of the chain: reads `x{i}` and the tensors `ins`, makes `x{i+1}`; `attr_refs`, tensors it reads from its
    attributes only (`build_segment_graph` keeps them in its piece)."""
    return {"op_type": "aten::add", "input_tensor_ids": [f"x{i}", *ins], "output_tensor_ids": [f"x{i + 1}"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in attr_refs]}}


def _graph(ops):
    """A chain of `ops` (`_op`), one per piece, over `PIECES` weights and one rotary table per piece."""
    t = {f"x{i}": {"shape": [1], "dtype": "float32"} for i in range(len(ops) + 1)}
    t.update({f"param::w{i}": {"is_parameter": True, "weight_name": f"model.layers.{i}.w", "shape": [1],
                               "dtype": "float32"} for i in range(PIECES)})
    t.update({f"param::rope{i}": _const(f"model.layers.{i}.rope") for i in range(PIECES)})
    return {"tensors": t, "ops": {f"op{i}": o for i, o in enumerate(ops)},
            "execution_order": [f"op{i}" for i in range(len(ops))], "output_tensor_ids": [f"x{len(ops)}"]}


def _partition(lp, graph, n):
    """One piece per op of the chain, naming the parameters its op reads as inputs, as the partitioner names them
    (`LayerPartitioner._op_weight_names`)."""
    def names(i):
        ts = graph["tensors"]
        return {ts[t].get("weight_name") or t for t in graph["ops"][f"op{i}"]["input_tensor_ids"]
                if (ts.get(t) or {}).get("is_parameter")}
    segs = [lp.Segment(index=i, first_op=f"op{i}", last_op=f"op{i}", op_count=1, weight_names=names(i))
            for i in range(n)]
    return lp.Partition(segments=segs, total_weight_bytes=0, peak_resident_bytes=0, peak_live_bytes=0)


# ───────────────────── the figure, from the graph's constant table ─────────────────────

@pytest.mark.parametrize("branch", BRANCHES)
def test_each_piece_counts_the_constants_its_graph_keeps(branch):
    """What a piece keeps is what its own graph (`build_segment_graph`) holds and its load decodes."""
    lp, _sv = _branch(branch)
    ops = [_op(i, [f"param::w{i}", f"param::rope{i}"]) for i in range(PIECES)]
    g = _graph(ops)
    # one 1 MB table per piece, each piece its own decoded copy
    assert _counted(branch, g, _partition(lp, g, PIECES), True) == PIECES * MB
    # a constant two pieces read is decoded and kept by both
    for o in ops[:2]:
        o["input_tensor_ids"].append("param::shared")
    g = _graph(ops)
    g["tensors"]["param::shared"] = _const("model.shared", shape=[1024])
    assert _counted(branch, g, _partition(lp, g, PIECES), True) == PIECES * MB + 2 * 1024 * 4
    # a constant no piece reads, a computable buffer, a constant without a weight name: not decoded by a load
    ops[0]["input_tensor_ids"] += ["param::comp", "param::anon"]
    g = _graph(ops)
    g["tensors"].update({"param::shared": _const("model.shared", shape=[1024]),
                         "param::idle": _const("model.idle", shape=[4096]),
                         "param::comp": _const("model.layers.0.comp", shape=[4096], is_computable=True),
                         "param::anon": _const(None, shape=[4096])})
    assert _counted(branch, g, _partition(lp, g, PIECES), True) == PIECES * MB + 2 * 1024 * 4
    # a graph without constants: nothing
    g = _graph([_op(i, [f"param::w{i}"]) for i in range(PIECES)])
    assert _counted(branch, g, _partition(lp, g, PIECES), True) == 0


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_constant_read_from_an_ops_attributes_only_is_counted(branch):
    """`build_segment_graph` keeps in a piece a constant an op reads from its attributes only, and the piece's load
    decodes and keeps it: the figure counts it, in that piece only."""
    lp, _sv = _branch(branch)
    ops = [_op(i, [f"param::w{i}", f"param::rope{i}"], attr_refs=["param::attr"] if i == 1 else ())
           for i in range(PIECES)]
    g = _graph(ops)
    g["tensors"]["param::attr"] = _const("model.layers.1.attr", shape=[2048])
    assert _counted(branch, g, _partition(lp, g, PIECES), True) == PIECES * MB + 2048 * 4


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_width_is_the_decoded_one_the_cache_keeps(branch):
    """The loader's own rule for the host form it keeps: float64 narrowed where the branch stores no fp64, on both
    engines; a bfloat16 constant decoded by the Triton engine to its compute dtype (`constant_load_dtype`), kept as
    stored by the compiled engine (`DtypeEngine.storage_dtype`)."""
    lp, _sv = _branch(branch)

    def g(dt):
        graph = _graph([_op(0, ["param::c"])])
        graph["tensors"] = {k: v for k, v in graph["tensors"].items() if k.startswith("x")}
        graph["tensors"]["param::c"] = _const("c", dtype=dt, shape=[1024])
        return graph
    part = _partition(lp, g("float32"), 1)
    assert _counted(branch, g("float64"), part, True) == 1024 * 8
    assert _counted(branch, g("float64"), part, False) == 1024 * 4
    assert _counted(branch, g("bfloat16"), part, False) == 1024 * 2
    if branch == "triton":
        assert _counted(branch, g("bfloat16"), part, False, compute="float32") == 1024 * 4
        assert _counted(branch, g("torch.bfloat16"), part, False, compute="float16") == 1024 * 2
        assert _counted(branch, g("float64"), part, False, compute="float32") == 1024 * 4


# ───────────────────── the figure is what the piece's decode keeps ─────────────────────

def _real_constants(torch):
    v = torch.linspace(-3.0, 3.0, 24, dtype=torch.float32).reshape(4, 6) * 1.37
    return {"rope.cos": v.to(torch.bfloat16), "rope.inv_freq": v[0].clone(), "rope.scale": v[1].to(torch.float64),
            "rope.attr": v[2].clone()}


def _real_graph(torch):
    """Two ops, one piece each: the first reads three real archived constants as inputs and a fourth from its
    attributes only; the second reads none of them."""
    def b64(t):
        buf = io.BytesIO()
        torch.save(t, buf)
        return base64.b64encode(buf.getvalue()).decode()
    consts = _real_constants(torch)
    tensors = {f"x{i}": {"shape": [1], "dtype": "float32"} for i in range(3)}
    tensors.update({f"const::{n}": {"is_parameter": True, "constant": True, "constant_data": b64(t), "weight_name": n,
                                    "shape": list(t.shape), "dtype": str(t.dtype)} for n, t in consts.items()})
    ops = [_op(0, [f"const::{n}" for n in consts if n != "rope.attr"], attr_refs=["const::rope.attr"]), _op(1, [])]
    return {"tensors": tensors, "ops": {"op0": ops[0], "op1": ops[1]}, "execution_order": ["op0", "op1"],
            "output_tensor_ids": ["x2"]}


def _piece(torch, lp, graph, mode, compute, narrow):
    """A streamed piece (`_component_from` set, as `_piece_executor` sets it) over the first piece's own graph, as the
    strategy cuts it (`build_segment_graph`)."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype, ex.vendor, ex.arch = mode, compute, "nvidia", "volta"
    ex.device = "cuda:0" if mode == "triton" else "cpu"
    ex._weights, ex._component_from = {}, NS()
    ex._dtype_engine = NS(storage_dtype=lambda dt: torch.float32 if narrow and dt == torch.float64 else dt,
                          convert_constant=lambda t: t.to(torch.float32))
    ex._dag = lp.build_segment_graph(graph, _partition(lp, graph, 1).segments[0])
    return ex


@pytest.mark.parametrize("compute", ["float16", "float32"])
def test_the_triton_figure_is_the_bytes_the_triton_decode_keeps(compute, monkeypatch):
    torch = pytest.importorskip("torch")
    from nbxtensor import Tensor
    from nbxtensor.dtype.nbx_dtype import parse_dtype
    def _fake_from_numpy(arr, dtype=None, device=None):
        dt = parse_dtype(dtype if dtype is not None else arr.dtype.name)
        return NS(arr=arr, nbx_dtype=dt, dtype=dt, to=lambda target: NS(arr=arr, nbx_dtype=target, dtype=target))
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(_fake_from_numpy))
    lp, _sv = _branch("triton")
    g = _real_graph(torch)
    ex = _piece(torch, lp, g, "triton", compute, narrow=False)
    ex._load_constants_from_graph()
    kept = sum(np.asarray(v[0]).nbytes for v in ex.decoded_constants.values())
    assert len(ex.decoded_constants) == len(_real_constants(torch))      # the attribute-only one among them
    assert _counted("triton", g, _partition(lp, g, 1), ex._triton_stores_fp64(), compute=compute) == kept


@pytest.mark.parametrize("narrow", [False, True])
def test_the_compiled_figure_is_the_bytes_the_native_decode_keeps(narrow):
    torch = pytest.importorskip("torch")
    lp, _sv = _branch("pytorch")
    g = _real_graph(torch)
    ex = _piece(torch, lp, g, "compiled", "float32", narrow=narrow)
    ex._load_constants_from_graph()
    kept = sum(t.numel() * t.element_size() for t in ex.decoded_constants.values())
    assert len(ex.decoded_constants) == len(_real_constants(torch))      # the attribute-only one among them
    assert _counted("pytorch", g, _partition(lp, g, 1), not narrow) == kept
