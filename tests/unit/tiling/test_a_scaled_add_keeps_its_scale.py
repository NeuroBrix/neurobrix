"""`aten::add(a, b, alpha)` is a + alpha * b wherever the plan writes it in place or streams it in a chain.

Before: the Triton chain node dropped `alpha`; an add whose SECOND input dies computed b + alpha * a, on both branches;
and a residual chain took such an add for a plain one. None of them said anything: the values were wrong.

What each cell does if the code is wrong: the node or the interceptor that loses or misplaces `alpha` gives another
number (red); a plan that offers the second input's buffer to a scaled add, or a chain that swallows one, is not empty
(red); at alpha 1 the same graph must still be taken, or the guard has closed the door on every add (red)."""
from types import SimpleNamespace

import pytest

from neurobrix import branch_door

A, B = 3.0, 5.0
SHAPE = [1, 128, 4096, 4096]          # 8 GiB in fp32: over both detectors' thresholds


def _engine(branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.module import operation_splitter as tiling_engine
        from neurobrix.pytorch.prism.solver import PrismSolver
    else:
        from neurobrix.triton.core.module import operation_splitter as tiling_engine
        from neurobrix.triton.prism.solver import PrismSolver
    return tiling_engine, PrismSolver


@pytest.fixture(params=["pytorch", "triton"])
def branch(request, monkeypatch):
    monkeypatch.setattr(branch_door, "_CHOSEN", [request.param])
    return request.param


@pytest.fixture
def library_add(monkeypatch):
    """The library's add on host numbers: what is held here is the operands' order and the scale it is asked with."""
    import nbxtensor.tuning
    monkeypatch.setattr(nbxtensor.tuning, "resolve_op", lambda name: {"add": lambda a, b, alpha=1.0: a + alpha * b}[name])


@pytest.mark.parametrize("alpha", [1.0, 2.0, -1.0])
@pytest.mark.parametrize("dies", [None, 0, 1])
@pytest.mark.parametrize("stated", ["by name", "by position"])
def test_a_triton_chain_node_adds_with_its_scale(library_add, alpha, dies, stated):
    from neurobrix.triton.core.module.operation_splitter import _natural_add
    args, kwargs = ((A, B), {"alpha": alpha}) if stated == "by name" else ((A, B, alpha), {})
    assert _natural_add(args, kwargs, dies) == A + alpha * B


@pytest.mark.parametrize("alpha, written", [(1.0, True), (2.0, False), (-1.0, False)])
@pytest.mark.parametrize("dies", [0, 1])
def test_a_triton_chain_node_writes_in_place_a_plain_add_only(library_add, monkeypatch, alpha, written, dies):
    """`add_inplace` knows no scale: a scaled add reaches the library's add, whichever operand dies."""
    import nbxtensor
    import nbxtensor.nn.functional as functional
    from neurobrix.triton.core.module.operation_splitter import _natural_add
    into = []
    monkeypatch.setattr(nbxtensor, "Tensor", float)
    monkeypatch.setattr(functional, "add_inplace", lambda t, o: into.append(t) or t + o, raising=False)
    assert _natural_add((A, B), {"alpha": alpha}, dies) == A + alpha * B
    assert into == ([(A, B)[dies]] if written else [])


@pytest.mark.parametrize("alpha", [1.0, 2.0, -1.0])
@pytest.mark.parametrize("dies", [None, 0, 1])
@pytest.mark.parametrize("stated", ["by name", "by position"])
def test_a_torch_chain_node_adds_with_its_scale(alpha, dies, stated):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.module import operation_splitter as tiling_engine
    (node,) = [c for c in vars(tiling_engine).values() if isinstance(c, type) and "_natural_add" in vars(c)]
    a, b = torch.full((2, 2), A), torch.full((2, 2), B)
    want = torch.add(a, b, alpha=alpha)
    args, kwargs = ((a, b), {"alpha": alpha}) if stated == "by name" else ((a, b, alpha), {})
    got = node._natural_add(SimpleNamespace(reuse_index=dies), args, kwargs)
    assert torch.equal(got, want)
    in_place = dies == 0 or (dies == 1 and alpha == 1.0)
    assert (got.data_ptr() in (a.data_ptr(), b.data_ptr())) is in_place


@pytest.mark.parametrize("alpha", [2.0, -1.0])
@pytest.mark.parametrize("dies", [0, 1])
def test_a_triton_in_place_add_keeps_its_operands_in_order(library_add, monkeypatch, alpha, dies):
    import nbxtensor
    from neurobrix.triton.core.module.operation_splitter import OperationSplitter
    monkeypatch.setattr(nbxtensor, "Tensor", float)
    plan = SimpleNamespace(component_name="vae", tiled_ops={}, fusion_pairs=[], inplace_adds=[("add", dies)],
                           inplace_unary={}, broadcast_clone_chains=[], residual_chains=[])
    taken = {}
    OperationSplitter(plan).register_into_graph_executor(SimpleNamespace(
        mode="triton", graph=SimpleNamespace(nodes=[]),
        register_op_uid_interceptors=lambda interceptors, **kw: taken.update(interceptors)))
    assert taken["add"](A, B, alpha=alpha) == A + alpha * B


@pytest.mark.parametrize("alpha", [1.0, 2.0, -1.0])
@pytest.mark.parametrize("dies", [0, 1])
def test_a_torch_in_place_add_is_torchs(alpha, dies):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.operation_splitter import _inplace_add_interceptor
    a, b = torch.full((2, 2), A), torch.full((2, 2), B)
    want = torch.add(a, b, alpha=alpha)
    assert torch.equal(_inplace_add_interceptor(dies)(a.clone(), b.clone(), alpha=alpha), want)


def _op(uid, kind, ins, out, alpha=None, position=False):
    factor = [] if alpha is None else [{"type": "scalar", "value": alpha}]
    kwargs = {"alpha": factor.pop()} if factor and not position else {}
    return uid, {"op_uid": uid, "op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": [out],
                 "input_shapes": [SHAPE] * len(ins), "output_shapes": [SHAPE],
                 "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins] + factor, "kwargs": kwargs}}


def _graph(*ops, out):
    return {"ops": dict(ops), "execution_order": [uid for uid, _ in ops], "input_tensor_ids": ["x"],
            "output_tensor_ids": [out], "tensors": {}}


POSITION = pytest.mark.parametrize("position", [False, True], ids=["by name", "by position"])


@POSITION
@pytest.mark.parametrize("alpha, offered", [(1, [("add", 1)]), (2, []), (-1, [])])
def test_the_plan_offers_the_second_inputs_buffer_to_a_plain_add_only(branch, alpha, offered, position):
    solver = _engine(branch)[1]()
    graph = _graph(_op("f", "aten::relu", ["x"], "a"), _op("g", "aten::relu", ["x"], "b"),
                   _op("add", "aten::add", ["a", "b"], "s", alpha, position), _op("late", "aten::mul", ["s", "a"], "o"), out="o")
    solver._request_shape_of = lambda graph, input_config: None
    assert solver._identify_inplace_add_candidates_static(graph) == offered


@POSITION
@pytest.mark.parametrize("merge, inner, chains", [(1, 1, 1), (2, 1, 0), (1, 2, 0)])
def test_a_scaled_add_is_in_no_residual_chain(branch, merge, inner, chains, position):
    detect = _engine(branch)[0].OperationSplitter._detect_residual_chains
    graph = _graph(_op("fork", "aten::relu", ["x"], "t"), _op("c1", "aten::silu", ["t"], "c1"),
                   _op("c2", "aten::add", ["c1", "param::shift"], "c2", inner, position), _op("c3", "aten::silu", ["c2"], "c3"),
                   _op("merge", "aten::add", ["t", "c3"], "o", merge, position), out="o")
    assert len(detect(SimpleNamespace(_dag=graph))) == chains
