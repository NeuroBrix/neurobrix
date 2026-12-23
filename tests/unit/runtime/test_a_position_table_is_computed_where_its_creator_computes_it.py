"""A creator writes a position table in float64. On a chip that holds none, the container says where the creator computes it
(`components.<c>.config.position_table`): on the processor, in float64, whatever the chip (`host`) or at the size the
model was built for (`host_at_sample_size`), on the processor in float32 (`host_float32_without_float64`), else on the
chip in float32 (`device`). Before, every table was narrowed.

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


def _single(evaluate, rows):
    """The table in float32 from end to end, in the branch's own functions: its creator's, on a chip without float64."""
    powers = evaluate("pow", [10000.0, evaluate("div", [np.arange(DIM, dtype=np.float32), float(DIM)], {})], {})
    column = np.arange(rows, dtype=np.float32)[:, None]
    return evaluate("sin", [evaluate("mul", [column, evaluate("reciprocal", [powers], {})], {})], {})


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
    assert table(other).dtype == np.float32 and np.array_equal(table(other), _single(evaluate, 9))
    assert np.array_equal(table(tables.feed({"x": _Sized(2, 4, 6, 6)})), _wanted(6))
    for h, w in ((9, 9), (12, 12), (6, 9), (9, 6)):     # one after the other: a table kept is of its own size, both sides
        assert np.array_equal(table(tables.feed({"x": _Sized(2, 4, h, w)})), _single(evaluate, h)), (h, w)
    entry = graph["tensors"][f"{P.INPUT}0"]           # it enters in float32, whatever the compute dtype
    assert (entry["dtype"], entry["seam_alias_of"], entry["is_input"]) == ("float32", "sin", True)
    _, always = P.hosted(dag, "host", CONFIG, evaluate, lambda a: a)
    assert np.array_equal(table(always.feed({"x": _Sized(2, 4, 9, 9)})), _wanted(9))
    _, single = P.hosted(dag, P.rule({"position_table": "host_float32_without_float64"}, "transformer"), {}, evaluate,
                         lambda a: a)
    for n in (6, 9):
        assert np.array_equal(table(single.feed({"x": _Sized(2, 4, n, n)})), _single(evaluate, n))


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


def _lone(dtype):
    return {"tensors": {"z": {"dtype": f"torch.{dtype}"}, "r": {"dtype": "float32"}},
            "ops": {"a": {"output_tensor_ids": ["r"]}, "b": {"output_tensor_ids": ["r", "z"]}}}


@pytest.mark.parametrize("dtype, wide", [("float64", True), ("complex128", True), ("complex64", False), ("float32", False)])
def test_a_complex128_tensor_alone_is_as_wide_as_a_float64_one(dtype, wide):
    assert P.carries_double(_lone(dtype)) is wide


@pytest.mark.parametrize("said, asked", [("host", "complex128"), ("host_float32_without_float64", "complex64")])
def test_a_complex128_the_creator_asks_for_is_made_in_the_width_the_rule_says(said, asked):
    dag, got = _graph(), []
    dag["ops"]["aten.sin::sin"]["attributes"]["kwargs"] = {"dtype": {"type": "dtype", "value": "torch.complex128"}}

    def evaluate(name, args, kwargs):
        if name == "sin":
            got.append(kwargs["dtype"])
        return np.zeros((6, DIM))
    _, tables = P.hosted(dag, said, {}, evaluate, lambda a: a)
    tables.feed({"x": _Sized(2, 4, 6, 6)})
    assert got == [asked]


@pytest.mark.parametrize("mode", ["sequential", "compiled"])
def test_a_chip_with_float64_runs_the_graph_whole_and_asks_the_container_nothing(monkeypatch, tmp_path, mode):
    torch = pytest.importorskip("torch")
    import json
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.core.runtime import graph_executor_torch as side
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {}}))
    for holds in (True, False):
        monkeypatch.setattr(side, "holds_fp64", lambda self, holds=holds: holds)
        ex = GraphExecutor(family="image", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode=mode)
        ex._cache_path = str(tmp_path)
        if not holds:
            with pytest.raises(ContractRefusal, match="position_table"):
                ex.load_graph_from_dict(_graph())
            continue
        ex.load_graph_from_dict(_graph())
        ex._weights = {}
        got = next(iter(ex.run({"x": torch.zeros(2, 4, 9, 9)}).values()))
        assert np.allclose(got.numpy(), _wanted(9), rtol=0, atol=1e-7) and "aten.sin::sin" in ex._dag["ops"]


@pytest.mark.parametrize("mode", ["sequential", "compiled"])
def test_an_executor_turns_by_a_stored_table_on_a_chip_without_float64(monkeypatch, tmp_path, mode):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime import graph_executor_torch as side
    monkeypatch.setattr(side, "holds_fp64", lambda self: False)
    _turns_by_a_stored_table(tmp_path, mode, "nvidia", "volta", "cpu", torch.from_numpy, lambda t: t.numpy())


def _turns_by_a_stored_table(folder, mode, vendor, arch, device, place, read):
    import json
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    (folder / "components" / "transformer").mkdir(parents=True)
    (folder / "components" / "transformer" / "profile.json").write_text(json.dumps(
        {"config": {"position_table": "host_float32_without_float64"}}))
    (folder / "topology.json").write_text(json.dumps({"components": {"transformer": {}}}))
    ex = GraphExecutor(family="video", vendor=vendor, arch=arch, device=device, dtype="float32", mode=mode)
    ex._cache_path = str(folder)
    ex._weights = {}
    ex.load_graph_from_dict(_rotation())
    x = np.random.default_rng(0).standard_normal((2, 5, DIM)).astype(np.float32)
    got = read(next(iter(ex.run({"x": place(x)}).values())))
    turned = (x[..., 0::2] + 1j * x[..., 1::2]) * _turns()
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, np.stack([turned.real, turned.imag], -1).reshape(x.shape), rtol=0, atol=1e-6)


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


def _rotation(table="constant"):
    """x [2, N, DIM] turned by a complex128 table [N, DIM / 2]: the container's constant, or handed by another piece."""
    freqs = "param::freqs" if table == "constant" else "input::freqs"
    steps = [
        ("wide", "_to_copy", [_t("input::x")], F64, "float64", (2, 5, DIM)),
        ("pairs", "view", [_t("wide"), {"type": "list", "value": [2, 5, DIM // 2, 2]}], {}, "float64", (2, 5, DIM // 2, 2)),
        ("cx", "view_as_complex", [_t("pairs")], {}, "complex128", (2, 5, DIM // 2)),
        ("turned", "mul", [_t("cx"), _t(freqs)], {}, "complex128", (2, 5, DIM // 2)),
        ("real", "view_as_real", [_t("turned")], {}, "float64", (2, 5, DIM // 2, 2)),
        ("flat", "view", [_t("real"), {"type": "list", "value": [2, 5, DIM]}], {}, "float64", (2, 5, DIM)),
        ("y", "_to_copy", [_t("flat")], F32, "float32", (2, 5, DIM)),
    ]
    spec = lambda shape, dtype, **k: {"shape": list(shape), "dtype": dtype, **k}                     # noqa: E731
    tensors = {"input::x": spec((2, 5, DIM), "float32", is_input=True, input_name="x")}
    if table == "constant":
        import base64
        tensors[freqs] = spec((5, DIM // 2), "complex128", is_parameter=True, constant=True, weight_name="freqs",
                              constant_encoding="view_as_real",
                              constant_inline=base64.b64encode(_turns().tobytes()).decode())
    else:
        tensors[freqs] = spec((5, DIM // 2), "complex128", is_input=True, input_name="freqs")
    ops = {}
    for name, op, args, kwargs, dtype, shape in steps:
        tensors[name] = spec(shape, dtype, producer_op_uid=f"aten.{op}::{name}")
        ops[f"aten.{op}::{name}"] = {"op_type": f"aten::{op}", "attributes": {"args": args, "kwargs": kwargs},
                                     "input_tensor_ids": [a["tensor_id"] for a in args if a["type"] == "tensor"],
                                     "output_tensor_ids": [name], "output_dtypes": [dtype]}
    return {"format": "tensor_dag", "version": "0.1", "component_name": "transformer", "torch_dtype": "float32",
            "input_tensor_ids": [t for t in tensors if t.startswith("input::")], "output_tensor_ids": ["y"],
            "tensors": tensors, "ops": ops, "execution_order": list(ops)}


def _turns():
    angles = np.arange(5, dtype=np.float64)[:, None] / 10000.0 ** (np.arange(0, DIM, 2, dtype=np.float64) / DIM)
    return np.cos(angles) + 1j * np.sin(angles)


@pytest.mark.parametrize("table", ["constant", "handed"])
def test_a_table_already_made_leaves_nothing_to_the_host(table, caplog):
    """The rotation of a creator whose table the container stores: it reads the values of the request, so no part of it is
    the host's. Where the creator computes the table whatever the chip, the host cannot, and says so."""
    dag = _rotation(table)
    assert P.carries_double(dag)
    with caplog.at_level("INFO"):
        assert P.hosted(dag, "host_float32_without_float64", {}, None, None) == (dag, None)
    assert "float32" in caplog.text
    with pytest.raises(ContractRefusal, match="reads the values of"):
        P.hosted(dag, "host", {}, None, None)


def test_a_complex_table_is_made_on_the_host_and_handed_over_as_its_real_view():
    """polar in complex128, read as real pairs and narrowed: complex128 is as wide as the float64 it is made of."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph_executor_torch import _host_op
    dag, base = _graph(), _graph()["tensors"]["sin"]
    for name, op, args, dtype, shape in (("one", "ones_like", [_t("ang")], "float64", (3, DIM)),
                                         ("cx", "polar", [_t("one"), _t("ang")], "complex128", (3, DIM)),
                                         ("two", "view_as_real", [_t("cx")], "float64", (3, DIM, 2))):
        dag["tensors"][name] = {**base, "dtype": dtype, "shape": list(shape),
                                "symbolic_shape": {"dims": [_sym("s0"), *shape[1:]]}}
        dag["ops"][f"aten.{op}::{name}"] = {"op_type": f"aten::{op}", "attributes": {"args": args, "kwargs": {}},
                                            "input_tensor_ids": [a["tensor_id"] for a in args], "output_tensor_ids": [name]}
    out = dag["ops"]["aten._to_copy::out"]
    out["input_tensor_ids"], out["attributes"]["args"] = ["two"], [_t("two")]
    del dag["ops"]["aten.sin::sin"]
    order = [u for u in dag["execution_order"] if u in dag["ops"]]
    at = order.index("aten._to_copy::out")
    dag["execution_order"] = order[:at] + ["aten.ones_like::one", "aten.polar::cx", "aten.view_as_real::two"] + order[at:]
    for said, width in (("host", torch.float64), ("host_float32_without_float64", torch.float32)):
        graph, tables = P.hosted(dag, said, {}, _host_op, lambda a: a)
        assert not P.carries_double(graph)
        fed = next(v for k, v in tables.feed({"x": _Sized(2, 4, 9, 9)}).items() if k != "x")
        powers = torch.pow(10000.0, torch.arange(DIM, dtype=width) / float(DIM))
        angles = torch.arange(9, dtype=torch.float32)[:, None] * torch.reciprocal(powers)
        wanted = torch.view_as_real(torch.polar(torch.ones_like(angles), angles)).to(torch.float32).numpy()
        assert fed.dtype == np.float32 and np.array_equal(fed, wanted), said


@pytest.mark.skipif(not _metal(), reason="the chips without float64 the engine runs on are Apple's")
@pytest.mark.parametrize("mode", ["triton", "triton_sequential", "compiled", "sequential"])
def test_every_mode_turns_by_a_stored_table_on_a_chip_without_float64(request, tmp_path, mode):
    if mode.startswith("triton"):
        request.getfixturevalue("declared_profile")
        from nbxtensor import Tensor
        place, read = Tensor.from_numpy, lambda t: t.numpy()
    else:
        torch = pytest.importorskip("torch")
        from neurobrix import branch_door
        branch_door.choose(mode)
        place, read = lambda a: torch.from_numpy(a).to("mps"), lambda t: t.cpu().numpy()
    _turns_by_a_stored_table(tmp_path, mode, "apple", "apple_silicon", "mps:0", place, read)
