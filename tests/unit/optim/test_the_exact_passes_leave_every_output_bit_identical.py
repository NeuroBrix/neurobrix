"""The exact passes (const_fold, algebraic, cse) run at every compile. A graph gives the same bytes with and without
them, on both branches: at the recorded length and at others, over two compilations, with a tensor kept for a decode loop,
an interceptor, a write in place, a view that changes the dtype, an expand that is an identity at one length only.

"Without" is the engine's own door for a calibration (`SequenceSteps._exact_passes_off`). The Triton branch runs its
real sequence and closures; only the kernels, which need a card, answer from numpy."""
from __future__ import annotations

import copy
import random
import types

import numpy as np
import pytest

pytest.importorskip("torch")

ONE = {"alpha": {"type": "scalar", "value": 1}}
T_LEN, Z_LEN = "s1", "s2"


def _sym(sid, value):
    return {"type": "symbol", "symbol_id": sid, "id": sid, "trace_value": value}


def _ref(tid):
    return {"type": "tensor", "tensor_id": tid}


class _Graph:
    """A recorded graph, op by op. A dim is an int or a symbol."""

    def __init__(self):
        self.tensors, self.ops, self.order, self.outputs = {}, {}, [], []

    def tensor(self, tid, dims, dtype="float32", **extra):
        self.tensors[tid] = {"shape": [d["trace_value"] if isinstance(d, dict) else d for d in dims],
                             "symbolic_shape": {"dims": list(dims)}, "dtype": dtype, **extra}
        return tid

    def input(self, name, dims):
        return self.tensor(f"input::{name}", dims, is_input=True, input_name=name)

    def param(self, name, dims):
        return self.tensor(f"param::{name}", dims, is_parameter=True, weight_name=name)

    def op(self, op_type, args, dims, out=None, dtype="float32", kwargs=None):
        uid = f"aten.{op_type}::{len(self.order)}"
        out = self.tensor(out or f"{uid}::out", dims, dtype)
        recorded = [_ref(a) if isinstance(a, str) else a for a in args]
        self.ops[uid] = {"op_uid": uid, "op_type": f"aten::{op_type}",
                         "attributes": {"args": recorded, "kwargs": kwargs or {}},
                         "input_tensor_ids": [a for a in args if isinstance(a, str)], "output_tensor_ids": [out]}
        self.order.append(uid)
        return out

    def dag(self, outputs, symbols):
        for i, tid in enumerate(outputs):
            self.tensors[tid].update(is_output=True, output_name=f"out_{i}")
        return {"format": "tensor_dag", "version": "0.1", "component_name": "toy_exact_passes", "torch_dtype": "float32",
                "input_tensor_ids": [t for t, m in self.tensors.items() if m.get("is_input")],
                "output_tensor_ids": list(outputs), "tensors": self.tensors, "ops": self.ops,
                "execution_order": self.order, "symbolic_context": {"symbols": symbols}}


def _scalar(v):
    return {"type": "scalar", "value": v}


def _shape(*dims):
    return {"type": "list", "value": [d if isinstance(d, dict) else _scalar(d) for d in dims]}


def _every_case():
    """One op of each case the passes must tell apart; the tensors a test names carry their own name."""
    t, z = _sym(T_LEN, 5), _sym(Z_LEN, 1)
    g = _Graph()
    x, y, zz = g.input("x", [1, t, 4]), g.input("y", [1, 1, 4]), g.input("z", [1, z, 4])
    w, b = g.param("w", [4, 4]), g.param("b", [4])
    w2 = g.op("mul", [w, _scalar(2.0)], [4, 4])
    w3 = g.op("add", [w2, w], [4, 4], "folded", kwargs=ONE)
    m1, m2 = (g.op("mul", [x, b], [1, t, 4], n) for n in ("first", "second"))
    same = g.op("view", [m2, _shape(1, t, 4)], [1, t, 4], "same_view")          # an identity at every length
    p1, p2 = g.op("matmul", [m1, w3], [1, t, 4], "p1"), g.op("matmul", [same, w3], [1, t, 4], "p2")   # through both
    total = g.op("add", [p1, p2], [1, t, 4], "total", kwargs=ONE)
    wide = g.op("expand", [y, _shape(1, z, 4)], [1, z, 4], "wide")              # an identity at a length of 1 only
    wider = g.op("mul", [wide, _scalar(3.0)], [1, z, 4], "wider")
    cat = g.op("add", [zz, wide], [1, z, 4], "joined", kwargs=ONE)
    bits = g.op("view", [m1, {"type": "dtype", "value": "torch.int32"}], [1, t, 4], "bits", "int32")
    twice = g.op("add", [bits, bits], [1, t, 4], "twice", "int32", kwargs=ONE)   # reads integers, never the floats
    a1, a2 = (g.op("add", [x, b], [1, t, 4], n, kwargs=ONE) for n in ("written", "untouched"))
    seen = g.op("view", [a1, _shape(1, t, 4)], [1, t, 4], "seen")
    before = g.op("mul", [a1, _scalar(3.0)], [1, t, 4], "before")
    done = g.op("copy", [seen, x], [1, t, 4], "done")                           # writes into `written`, not into its twin
    late = g.op("add", [a1, done], [1, t, 4], "late", kwargs=ONE)
    again = g.op("mul", [a1, _scalar(3.0)], [1, t, 4], "again")                 # the same record, after the write
    moved = g.op("add", [before, again], [1, t, 4], "moved", kwargs=ONE)
    after = g.op("mul", [a2, _scalar(0.1)], [1, t, 4], "after")
    symbols = {T_LEN: {"name": "frames", "trace_value": 5, "source": "input::x::dim_1"},
               Z_LEN: {"name": "steps", "trace_value": 1, "source": "input::z::dim_1"}}
    return g.dag([total, after, cat, twice, late, wider, moved], symbols)


def _drawn(seed):
    """A random graph over a few values, rich in repeats: 40 ops among products, sums, views and writes."""
    r = random.Random(seed)
    t = _sym(T_LEN, 5)
    g = _Graph()
    dims = [1, t, 4]
    pool = [g.input("x", dims), g.input("z", dims)]
    params = [g.param("w", [4, 4]), g.param("u", [4, 4])]
    for i in range(40):
        kind = "copy" if i % 9 == 8 else r.choice(["mul", "mul", "add", "matmul", "view", "scale", "param", "param"])
        pick = pool[:2] if r.random() < 0.5 else pool
        if kind in ("mul", "add"):
            pool.append(g.op(kind, [r.choice(pick), r.choice(pick)], dims, kwargs=ONE if kind == "add" else None))
        elif kind == "scale":
            pool.append(g.op("mul", [r.choice(pick), _scalar(0.5)], dims))
        elif kind == "matmul":
            pool.append(g.op("matmul", [r.choice(pick), r.choice(params)], dims))
        elif kind == "view":
            pool.append(g.op("view", [r.choice(pool), _shape(1, t, 4)], dims))
        elif kind == "param":
            params.append(g.op("mul", [r.choice(params), _scalar(r.choice([0.5, 0.25]))], [4, 4]))
        elif len(pool) > 2:
            pool.append(g.op("copy", [r.choice(pool[2:]), r.choice(pool)], dims))
    outputs = r.sample(pool[2:], 3)
    return g.dag(outputs, {T_LEN: {"name": "frames", "trace_value": 5, "source": "input::x::dim_1"}})


def _values(dag, lengths, seed=0):
    rng = np.random.default_rng(seed)
    inputs, weights = {}, {}
    for tid, meta in dag["tensors"].items():
        if not (meta.get("is_input") or meta.get("is_parameter")):
            continue
        dims = [lengths[d["id"]] if isinstance(d, dict) else d for d in meta["symbolic_shape"]["dims"]]
        value = rng.standard_normal(dims).astype(np.float32)
        (inputs if meta.get("is_input") else weights)[meta.get("input_name") or meta["weight_name"]] = value
    return inputs, weights


# the two branches

def _host_kernels():
    from nbxtensor import Tensor

    def host(fn):
        def kernel(*args, contract_half=None, **kw):
            plain = [a.numpy() if isinstance(a, Tensor) else a for a in args]
            return Tensor.from_numpy(np.ascontiguousarray(fn(*plain, **kw)), device="cpu")
        return kernel

    def view(a, shape):
        if isinstance(shape, (list, tuple)):
            return a.view(*[int(d) for d in shape])
        return Tensor.from_numpy(a.numpy().view(np.int32), device="cpu")

    def copy_(a, b):
        a.copy_(b)
        return a

    return {"aten::mul": host(lambda a, b: a * np.float32(b) if np.isscalar(b) else a * b),
            "aten::add": host(lambda a, b, alpha=1: a + b), "aten::matmul": host(np.matmul),
            "aten::expand": host(lambda a, shape: np.broadcast_to(a, [int(d) for d in shape])),
            "aten::view": view, "aten::copy": copy_}


@pytest.fixture(params=["pytorch", "triton"])
def branch(request, monkeypatch):
    """`run(dag, passes, runs, touch)`: what the graph's outputs are, run after run of ONE executor."""
    if request.param == "triton":
        from neurobrix import branch_door
        from neurobrix.triton import sequence
        from neurobrix.triton.core.runtime import graph_executor_triton as door
        from nbxtensor.dtype import set_compute
        from tests.unit._compute_kept import keep_compute
        kernels = _host_kernels()
        monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
        keep_compute(monkeypatch)
        monkeypatch.setattr(door._nbx_device, "select", lambda _i: None)
        monkeypatch.setattr(door._nbx_device, "select_for_launch", lambda _i: None)
        monkeypatch.setattr(sequence, "_kernel_for", lambda op_type, attrs=None: kernels.get(op_type))
        card = types.SimpleNamespace(brand="nvidia", vendor="nvidia", architecture="volta", index=0)
        set_compute(hardware_profile=types.SimpleNamespace(devices=[card]), native_bf16=False)
    from neurobrix.core.runtime.sequence_steps import SequenceSteps

    def run(dag, passes, runs, touch=None, recompile=False):
        with monkeypatch.context() as m:
            if not passes:
                m.setattr(SequenceSteps, "_exact_passes_off", lambda self: True)
            ex, got = _executor(request.param), []
            ex.load_graph_from_dict(copy.deepcopy(dag))
            ex._component_name = "toy_exact_passes"
            if touch:
                touch(ex)
            for inputs, weights in runs:
                ex._weights = {k: _tensor(request.param, v) for k, v in weights.items()}
                fed = {k: _tensor(request.param, v) for k, v in inputs.items()}
                out = ex._run_triton(fed) if request.param == "triton" else ex.run(fed)
                got.append([(name, _host(v)) for name, v in out.items()])
                got[-1] += [(f"kept {t}", _host(v)) for t, v in ex.tensors_of_last_run(_kept(ex)).items()]
                if recompile:
                    _forget_the_sequence(request.param, ex)
            return got, ex
    run.name = request.param
    return run


def _executor(name):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    return GraphExecutor(family="tts", vendor="nvidia", arch="volta", device="cpu", dtype="float32",
                         mode="compiled" if name == "pytorch" else "triton")


def _kept(ex):
    return sorted(getattr(ex, "_persistent_tensor_ids", None) or ())


def _tensor(name, value):
    if name == "pytorch":
        import torch
        return torch.from_numpy(value.copy())
    from nbxtensor import Tensor
    return Tensor.from_numpy(value.copy(), device="cpu")


def _host(value):
    return np.array(value.numpy())


def _forget_the_sequence(name, ex):
    if name == "pytorch":
        ex._compiled_seq, ex._interceptors_dirty = None, True
    else:
        ex._triton_seq = ex._triton_declared_output_ids = None


def _compiled(ex):
    return getattr(ex, "_triton_seq", None) or ex._compiled_seq


def _uids(ex):
    return {op.op_uid for op in _compiled(ex)._ops}


def _maker(dag, tid):
    return next(u for u, op in dag["ops"].items() if tid in op["output_tensor_ids"])


def _same_bits(one, other):
    assert len(one) == len(other)
    for a, b in zip(one, other):
        assert [n for n, _ in a] == [n for n, _ in b]
        for (name, u), (_, v) in zip(a, b):
            assert u.dtype == v.dtype and u.shape == v.shape, name
            assert u.tobytes() == v.tobytes(), name


LENGTHS = [{T_LEN: 5, Z_LEN: 1}, {T_LEN: 3, Z_LEN: 4}, {T_LEN: 9, Z_LEN: 2}]


def _runs(dag):
    return [_values(dag, lengths, seed) for seed, lengths in enumerate(LENGTHS)]


@pytest.mark.parametrize("recompile", [False, True])
def test_every_case_gives_the_same_bytes(branch, recompile):
    dag = _every_case()
    runs = _runs(dag)
    plain, ex_off = branch(dag, False, runs, recompile=recompile)
    passed, ex_on = branch(dag, True, runs + runs[:1], recompile=recompile)
    _same_bits(plain + plain[:1], passed)
    if recompile:
        return
    assert _uids(ex_off) == set(dag["ops"])
    gone = _uids(ex_off) - _uids(ex_on)
    for tid in ("folded", "second", "same_view", "p2"):
        assert _maker(dag, tid) in gone, tid
    for tid in ("wide", "bits", "written", "untouched", "before", "again"):
        assert _maker(dag, tid) not in gone, tid


def test_the_declared_order_of_the_outputs_is_kept(branch):
    dag = _every_case()
    (out,), _ex = branch(dag, True, _runs(dag)[:1])
    assert [n for n, _ in out] == [f"out_{i}" for i in range(7)]


@pytest.mark.parametrize("tid", ["second", "folded", "same_view", "p2"])
def test_a_tensor_kept_for_the_loop_reads_the_same(branch, tid):
    """A decode loop asks for a tensor by its own name: the passes would have renamed it or folded it away."""
    dag = _every_case()
    keep = lambda ex: ex.protect_tensor_id(tid)                                  # noqa: E731
    plain, _ = branch(dag, False, _runs(dag), keep)
    passed, _ = branch(dag, True, _runs(dag), keep)
    assert [n for n, _ in passed[0]][-1] == f"kept {tid}"
    _same_bits(plain, passed)


@pytest.mark.parametrize("seed", range(12))
def test_a_drawn_graph_gives_the_same_bytes(branch, seed):
    dag = _drawn(seed)
    runs = _runs(dag)
    plain, _ = branch(dag, False, runs)
    passed, _ = branch(dag, True, runs, recompile=True)
    _same_bits(plain, passed)


def test_the_drawn_graphs_exercise_the_passes(branch):
    removed = 0
    for seed in range(12):
        dag = _drawn(seed)
        _, ex = branch(dag, True, _runs(dag)[:1])
        removed += len(dag["ops"]) - len(_uids(ex))
    assert removed > 60
