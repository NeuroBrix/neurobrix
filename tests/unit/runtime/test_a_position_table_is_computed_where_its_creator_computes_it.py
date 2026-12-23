"""A creator writes a position table in float64. On a chip that holds none, the container says where the creator computes it
(`components.<c>.config.position_table`): on the processor, in float64, whatever the chip (`host`) or at the size the
model was built for (`host_at_sample_size`), else on the chip in float32 (`device`). Before, every table was narrowed.

What these cells would do if the code were wrong: a table still narrowed - its values are the float32 formula's, red
against the float64 one; an operand handed at the compute dtype - red at the executor's cell; a table kept from another
size - red at the second request; a container that says nothing - the error must name the key."""
import copy

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime import position_table as P

DIM = 8
CONFIG = {"position_table": "host_at_sample_size", "sample_size": 6}


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _s(value):
    return {"type": "scalar", "value": value}


def _sym(sid):
    return {"type": "symbol", "id": sid, "trace": 3}


F64, F32 = ({"dtype": {"type": "dtype", "value": f"torch.{d}"}, "device": {"type": "device", "value": "cuda:0"}}
            for d in ("float64", "float32"))


def _graph(narrowed=True):
    """x [2, 4, H, W] -> sin(rows * 1/10000^(i/8)) in float64, counted from x's own height -> float32 -> x's mean + it."""
    steps = [  # name, op, args, kwargs, output dtype, built shape
        ("sel0", "select", [_t("input::x"), _s(0), _s(0)], {}, "float32", (4, 3, 3)),
        ("sel1", "select", [_t("sel0"), _s(0), _s(0)], {}, "float32", (3, 3)),
        ("sel2", "select", [_t("sel1"), _s(1), _s(0)], {}, "float32", (3,)),
        ("ones", "ones_like", [_t("sel2")], F32, "float32", (3,)),
        ("cum", "cumsum", [_t("ones"), _s(0)], {"dtype": _s(None)}, "float32", (3,)),
        ("pos", "sub", [_t("cum"), _s(1.0), _s(1)], {}, "float32", (3,)),
        ("ar", "arange", [_s(DIM)], F64, "float64", (DIM,)),
        ("fr", "div", [_t("ar"), _s(float(DIM))], {}, "float64", (DIM,)),
        ("pw", "pow", [_s(10000.0), _t("fr")], {}, "float64", (DIM,)),
        ("inv", "reciprocal", [_t("pw")], {}, "float64", (DIM,)),
        ("col", "view", [_t("pos"), {"type": "list", "value": [_sym("s0"), 1]}], {}, "float32", (3, 1)),
        ("ang", "mul", [_t("col"), _t("inv")], {}, "float64", (3, DIM)),
        ("sin", "sin", [_t("ang")], {}, "float64", (3, DIM)),
        ("out", "_to_copy" if narrowed else "neg", [_t("sin")], F32 if narrowed else {}, "float32", (3, DIM)),
        ("y", "add", [_t("out"), _s(0.0), _s(1)], {}, "float32", (3, DIM)),
    ]
    spec = lambda shape, dtype, **k: {"shape": list(shape), "dtype": dtype, **k}                     # noqa: E731
    H, W, B = _sym("s0"), _sym("s1"), _sym("s2")
    tensors = {"input::x": spec((2, 4, 3, 3), "float32", is_input=True, input_name="x", symbolic_shape={"dims": [B, 4, H, W]})}
    ops = {}
    for name, op, args, kwargs, dtype, shape in steps:
        tensors[name] = spec(shape, dtype, symbolic_shape={"dims": [H if d == 3 else d for d in shape]})
        ops[f"aten.{op}::{name}"] = {"op_type": f"aten::{op}", "attributes": {"args": args, "kwargs": kwargs},
                                     "input_tensor_ids": [a["tensor_id"] for a in args if a["type"] == "tensor"],
                                     "output_tensor_ids": [name]}
    symbols = {s: {"name": n, "trace_value": t, "source": f"input::x::dim_{i}", "constraints": {"min": 1}}
               for s, n, t, i in (("s0", "height", 3, 2), ("s1", "width", 3, 3), ("s2", "batch", 2, 0))}
    return {"format": "tensor_dag", "version": "0.1", "component_name": "transformer", "torch_dtype": "float32",
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"], "tensors": tensors, "ops": ops,
            "symbolic_context": {"symbols": symbols}, "execution_order": list(ops)}


def _wanted(rows, width=np.float64):
    pos = np.arange(rows, dtype=np.float32)[:, None]
    return np.sin(pos * np.reciprocal(np.power(width(10000.0), np.arange(DIM, dtype=width) / width(DIM)))).astype(np.float32)


class _Sized:
    def __init__(self, *shape):
        self.shape = shape


def _evaluators():
    from nbxtensor import host_ops
    found = [pytest.param(host_ops.evaluate, id="triton")]
    try:
        from neurobrix.pytorch.core.runtime.graph_executor_torch import _host_op
        found.append(pytest.param(_host_op, id="pytorch"))
    except ImportError:
        pass
    return found


@pytest.mark.parametrize("evaluate", _evaluators())
def test_the_processor_keeps_float64_at_the_size_the_creator_does(evaluate):
    dag = _graph()
    whole = copy.deepcopy(dag)
    graph, tables = P.hosted(dag, P.rule(CONFIG, "transformer"), CONFIG, evaluate, lambda a: a)
    assert dag == whole and [u.split("::")[-1] for u in graph["execution_order"]] == ["out", "y"]
    assert not P.carries_double(graph) and graph["input_tensor_ids"] == ["input::x"]
    native, other = (tables.feed({"x": _Sized(2, 4, n, n)}) for n in (6, 9))
    table = lambda fed: next(v for k, v in fed.items() if k != "x")                                   # noqa: E731
    assert table(native).dtype == np.float32 and np.array_equal(table(native), _wanted(6))
    assert not np.array_equal(_wanted(6), _wanted(6, np.float32))        # the cell could tell the two widths apart
    assert table(other).shape == (9, DIM) and np.allclose(table(other), _wanted(9, np.float32), rtol=0, atol=1e-6)
    assert np.array_equal(table(tables.feed({"x": _Sized(2, 4, 6, 6)})), _wanted(6))
    _, always = P.hosted(dag, "host", CONFIG, evaluate, lambda a: a)
    assert np.array_equal(table(always.feed({"x": _Sized(2, 4, 9, 9)})), _wanted(9))


def test_a_table_the_creator_computes_on_the_chip_leaves_the_graph_alone(caplog):
    dag = _graph()
    with caplog.at_level("INFO"):
        assert P.hosted(dag, "device", CONFIG, None, None) == (dag, None)
    assert "float32" in caplog.text


@pytest.mark.parametrize("config,named", [({}, "components.transformer.config.position_table"),
                                          ({"position_table": "processor"}, "'processor'"),
                                          ({"position_table": "host_at_sample_size"}, "config.sample_size")])
def test_a_container_that_does_not_say_is_refused_by_name(config, named):
    with pytest.raises(ContractRefusal, match=named.replace(".", r"\.")):
        P.rule(config, "transformer")


def test_what_the_host_cannot_make_is_refused_by_name():
    values = _graph()
    values["ops"]["aten.cumsum::cum"]["input_tensor_ids"] = ["sel2"]
    with pytest.raises(ContractRefusal, match="reads the values of 'input::x'"):
        P.hosted(values, "host", CONFIG, None, None)
    with pytest.raises(ContractRefusal, match="does not narrow it"):
        P.hosted(_graph(narrowed=False), "host", CONFIG, None, None)
    cut = _graph()
    cut["output_tensor_ids"] = ["y", "sin"]
    with pytest.raises(ContractRefusal, match="'sin'"):
        P.hosted(cut, "host", CONFIG, None, None)


@pytest.mark.parametrize("mode", ["sequential", "compiled"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_an_executor_on_a_chip_without_float64_runs_it(monkeypatch, tmp_path, mode, dtype):
    torch = pytest.importorskip("torch")
    import json
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.core.runtime import graph_executor_torch as side
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": CONFIG}))
    monkeypatch.setattr(side, "holds_fp64", lambda self: False)
    ex = GraphExecutor(family="image", vendor="nvidia", arch="volta", device="cpu", dtype=dtype, mode=mode)
    ex._cache_path = str(tmp_path)
    ex.load_graph_from_dict(_graph())
    ex._weights = {}
    assert "aten.sin::sin" in ex._dag["ops"]              # whole until it runs: a streamed component is cut on the file's graph
    for n in (6, 6, 9):
        got = next(iter(ex.run({"x": torch.zeros(2, 4, n, n)}).values()))
        want = _wanted(n) if n == 6 else _wanted(n, np.float32)
        assert got.dtype == torch.float32 and np.allclose(got.numpy(), want, rtol=0, atol=0 if n == 6 else 1e-6)
    assert "aten.sin::sin" not in ex._dag["ops"]


def _metal() -> bool:
    try:
        from nbxtensor.backend import runtime
        return runtime.gpu_backend() == "metal"
    except Exception:                    # no device on this host
        return False


@pytest.mark.skipif(not _metal(), reason="the chips without float64 the engine runs on are Apple's")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("mode", ["triton", "triton_sequential", "compiled", "sequential"])
def test_every_mode_runs_it_on_a_chip_without_float64(request, tmp_path, mode, dtype):
    """The same values in the four modes, on the chip itself: the processor's float64 table at the size the model was
    built for, the float32 one elsewhere, and a request at another size between two at the same one."""
    if mode.startswith("triton"):
        request.getfixturevalue("declared_profile")
    else:
        from neurobrix import branch_door
        branch_door.choose(mode)                       # the side a run would take, whose half of the vendor file is read
    import json
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": CONFIG}))
    ex = GraphExecutor(family="image", vendor="apple", arch="apple_silicon", device="mps:0", dtype=dtype, mode=mode)
    ex._cache_path = str(tmp_path)
    ex.load_graph_from_dict(_graph())
    ex._weights = {}
    for n in (6, 9, 6):
        zeros = np.zeros((2, 4, n, n), np.float32)
        if mode.startswith("triton"):
            from nbxtensor import Tensor
            got = next(iter(ex.run({"x": Tensor.from_numpy(zeros)}).values())).numpy()
        else:
            torch = pytest.importorskip("torch")
            got = next(iter(ex.run({"x": torch.from_numpy(zeros).to("mps")}).values())).cpu().numpy()
        want = _wanted(n) if n == 6 else _wanted(n, np.float32)
        assert got.dtype == np.float32 and np.allclose(got, want, rtol=0, atol=0 if n == 6 else 1e-6)
