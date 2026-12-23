"""An operation's arguments are read at the place the graph writes them, whatever the graph spells out.

A container may omit an argument that asks nothing (`alpha=1`, `dropout_p=0.0`, `is_causal=False`, a null layout) or
write it; it may also repeat an argument as a named attribute, and that copy may go. The three writings are one call:
every fusion must find its pattern in each, every executor run it to the same values, every planner price it the same.

What was wrong: a writing with every argument present lost the fused modulation of a diffusion block, the fused gated
unit's cast and the causal flag of an attention, and a planner without the named copies priced a stride of 1.

Each cell holds one operation in several writings, on random tensors, in both engine branches; and beside each, an
argument that DOES ask something, which must still be refused."""
import copy
import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.op_arguments import asks_only_a_dtype, op_argument

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
MB = 1024 * 1024


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _s(value):
    return {"type": "scalar", "value": value}


def _l(*values):
    return {"type": "list", "value": list(values)}


F32 = {"type": "dtype", "value": "torch.float32"}


def _op(kind, ins, outs, args=None, kwargs=None, **named):
    return {"op_type": kind, "input_tensor_ids": list(ins), "output_tensor_ids": list(outs),
            "attributes": {"args": [_t(i) for i in ins] if args is None else args, "kwargs": kwargs or {}, **named}}


def _twin(branch, module):
    return importlib.import_module(f"neurobrix.{branch}.prism.{module}")


# ───────────────────────────── the reader ─────────────────────────────

@pytest.mark.parametrize("attrs, read", [
    ({"args": [_t("x"), _s(2)]}, 2),
    ({"args": [_t("x"), _l(3, 4)]}, [3, 4]),
    ({"args": [_t("x")], "kwargs": {"dim": _s(5)}}, 5),
    ({"args": [_t("x")], "kwargs": {"dim": 6}}, 6),
    ({"args": [_t("x"), _s(None)], "kwargs": {"dim": _s(7)}}, 7),
    ({"args": [_t("x"), _s(2)], "dim": 9}, 2),
    ({"args": [_t("x")], "kwargs": {"dim": _s(5)}, "dim": 9}, 5),
    ({"args": [_t("x"), _s(None)]}, "schema"),
])
def test_an_argument_is_read_at_its_place(attrs, read):
    assert op_argument(attrs, "dim", 1, op="aten::test", when_none="schema") == read


def test_an_absent_argument_is_refused_by_name():
    with pytest.raises(match="dim"):
        op_argument({"args": [_t("x")]}, "dim", 1, op="aten::test", when_none="schema")


def test_a_keyword_only_argument_is_never_read_among_the_positions():
    attrs = {"args": [_s("tanh")], "kwargs": {"approximate": _s("none")}}
    assert op_argument(attrs, "approximate", None, op="aten::gelu", when_none="schema") == "none"
    with pytest.raises(match="approximate"):
        op_argument({"args": [_s("tanh")]}, "approximate", None, op="aten::gelu", when_none="schema")


ASKS_NOTHING = {"dtype": F32, "layout": _s(None), "device": _s(None), "pin_memory": _s(None),
                "non_blocking": _s(False), "memory_format": _s(None)}


def test_a_cast_that_asks_only_a_dtype():
    assert asks_only_a_dtype({"kwargs": {"dtype": F32}})
    assert asks_only_a_dtype({"kwargs": ASKS_NOTHING})
    for name, value in (("device", {"type": "device", "value": "cuda:0"}), ("non_blocking", _s(True)),
                        ("memory_format", {"type": "unknown", "value": "torch.channels_last"})):
        assert not asks_only_a_dtype({"kwargs": {**ASKS_NOTHING, name: value}}), name


# ───────────────────────────── the fusions ─────────────────────────────

def _modulation(gain=(), bias=(), gain_kw=None, bias_kw=None):
    """norm -> scale + 1 -> x * that -> + shift, the two additions with the arguments given after their operands."""
    x, mod = [2, 64, 32], [2, 1, 32]
    tensors = {t: {"shape": x if t in ("n", "m", "o") else mod, "dtype": "float32"}
               for t in ("n", "scale", "shift", "g", "m", "o")}
    ops = {"norm": _op("aten::native_layer_norm", ["h"], ["n"]),
           "gain": _op("aten::add", ["scale"], ["g"], [_t("scale"), _s(1), *gain], gain_kw),
           "mul": _op("aten::mul", ["n", "g"], ["m"]),
           "bias": _op("aten::add", ["m", "shift"], ["o"], [_t("m"), _t("shift"), *bias], bias_kw)}
    ops["bias"].update(output_shapes=[x], output_dtypes=["float32"])
    return tensors, ops, list(ops)


@pytest.mark.parametrize("how, fused", [
    ({"gain": (_s(None),), "bias": (_s(None),)}, True),
    ({"gain": (_s(1),), "bias": (_s(1),)}, True),
    ({"gain_kw": {"alpha": _s(1)}, "bias_kw": {"alpha": _s(1)}}, True),
    ({"gain": (_s(2),), "bias": (_s(1),)}, False), ({"gain_kw": {"alpha": _s(2)}, "bias": (_s(1),)}, False),
    ({"gain": (_s(1),), "bias": (_s(2),)}, False), ({"gain": (_s(1),), "bias_kw": {"alpha": _s(2)}}, False),
])
def test_a_block_s_modulation_is_fused_whatever_its_additions_write(how, fused):
    from neurobrix.core.optim.adaln_match import find_adaln_chains
    assert len(find_adaln_chains(*_modulation(**how))) == int(fused)


def _store(branch):
    return importlib.import_module({"pytorch": "neurobrix.pytorch.kernels.ops.fusion_store_torch",
                                    "triton": "neurobrix.triton.fusion_store"}[branch])


@BRANCHES
def test_a_plain_cast_to_float32_is_recognised_with_its_null_arguments(branch):
    plain = _store(branch)._is_pure_fp32_cast
    cast = lambda kw: _op("aten::_to_copy", ["x"], ["y"], kwargs=kw)            # noqa: E731
    assert plain(cast({"dtype": F32})) and plain(cast(ASKS_NOTHING))
    assert not plain(cast({**ASKS_NOTHING, "dtype": {"type": "dtype", "value": "torch.float16"}}))
    assert not plain(cast({**ASKS_NOTHING, "device": {"type": "device", "value": "cuda:0"}}))


def test_an_addition_s_factor_is_read_where_it_is_written():
    from neurobrix.core.runtime.op_arguments import adds_unscaled as one
    ab = [_t("a"), _t("b")]
    assert one(_op("aten::add", "ab", "c", [*ab, _s(None)])) and one(_op("aten::add", "ab", "c", [*ab, _s(1)]))
    with pytest.raises(match="alpha"):
        one(_op("aten::add", "ab", "c", ab))
    assert not one(_op("aten::add", "ab", "c", [*ab, _s(2)]))
    assert not one(_op("aten::add", "ab", "c", ab, {"alpha": _s(2)}))


@BRANCHES
@pytest.mark.parametrize("args, kwargs, fused", [((_s(None),), {}, 1), ((_s(1),), {}, 1), ((), {"alpha": _s(1)}, 1),
                                                 ((_s(2),), {}, 0), ((), {"alpha": _s(2)}, 0)])
def test_a_norm_absorbs_a_plain_residual_addition_only(branch, args, kwargs, fused):
    shape = [2, 8, 16]
    tensors = {t: {"shape": [16] if t == "param::w" else shape, "dtype": "float32"}
               for t in ("x", "r", "param::w", "s", "n")}
    ops = {"add": _op("aten::add", ["x", "r"], ["s"], [_t("x"), _t("r"), *args], kwargs),
           "norm": _op("custom::rms_norm", ["s", "param::w"], ["n"], None, {"epsilon": _s(1e-5)})}
    for uid, op in ops.items():
        op.update(op_uid=uid, output_shapes=[shape], output_dtypes=["float32"])
    order = list(ops)
    if branch == "pytorch":
        got = _store(branch).apply_pytorch_fusion_store(tensors, ops, order, {"n"})["residual_rms_norm"]
    else:
        got = _store(branch).fuse_residual_rms_norm_ops(tensors, ops, order)
    assert got == fused and len(order) == 2 - fused


@BRANCHES
@pytest.mark.parametrize("written", [{"kwargs": {"epsilon": 3e-5}}, {"kwargs": {"epsilon": _s(3e-5)}}])
def test_a_norm_s_epsilon_is_the_one_its_graph_writes(branch, written):
    norm = {"input_tensor_ids": ["s", "w"], "output_tensor_ids": ["n"], "attributes": {"args": [], **written}}
    if branch == "pytorch":
        assert _store(branch)._rms_epsilon(norm) == 3e-5
    else:
        fused = _store(branch)._build_residual_rms_op("x", "r", "s", {}, norm, {t: {} for t in "xrswn"})
        assert _s(3e-5) in (fused["attributes"]["kwargs"]["epsilon"], _s(fused["attributes"]["kwargs"]["epsilon"]))


def _gated_unit(kwargs):
    """gelu(gate) * up, then the projection down that reads it: the gated unit's activation and product."""
    tensors = {t: {"shape": [2, 8, 16], "dtype": "float32"} for t in ("gate", "up", "a", "p")}
    ops = {"gelu": _op("aten::gelu", ["gate"], ["a"], kwargs=kwargs), "mul": _op("aten::mul", ["a", "up"], ["p"])}
    return tensors, ops, list(ops)


@pytest.mark.parametrize("kwargs, read", [({"approximate": _s(None)}, "none"), ({"approximate": _s("tanh")}, "tanh"),
                                          ({"approximate": _s("none")}, "none"), ({"approximate": _s("fast")}, None)])
def test_a_gelu_s_approximation_is_read_and_an_unknown_one_is_fused_by_no_pass(kwargs, read):
    from neurobrix.core.optim.passes import fusion_vertical
    op = _op("aten::gelu", ["gate"], ["a"], kwargs=kwargs)
    assert fusion_vertical._gelu_approximate(op) == read
    assert _store("pytorch")._gelu_approximate(op) == read
    tensors, ops, order = _gated_unit(kwargs)
    n = _store("triton").fuse_geglu_ops(tensors, ops, order, set())
    assert n == int(read is not None)
    if n:
        fused = next(o for o in ops.values() if o["op_type"].startswith("custom::"))
        assert read in repr(fused["attributes"])


@pytest.mark.parametrize("written, identity", [({"dtype": F32}, True), (ASKS_NOTHING, True),
                                               ({**ASKS_NOTHING, "non_blocking": _s(True)}, False)])
def test_a_cast_to_its_own_dtype_is_an_identity_with_or_without_its_null_arguments(written, identity):
    from neurobrix.core.optim.analyzer import GraphAnalyzer
    cast = {**_op("aten::_to_copy", ["input::x"], ["y"], kwargs=written), "op_uid": "c", "input_dtypes": ["float32"],
            "output_dtypes": ["float32"]}
    dag = {"tensors": {t: {"shape": [2], "dtype": "float32"} for t in ("input::x", "y")}, "ops": {"c": cast},
           "execution_order": ["c"], "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"]}
    assert ("cast to same dtype" in repr(vars(GraphAnalyzer("m", "c", dag, b"").run()))) is identity


@pytest.mark.parametrize("flags, repeated", [((False, False), True), ((False, True), False)])
def test_an_argument_written_bare_is_part_of_what_the_analysis_compares(flags, repeated):
    """A flag at its position may be a plain value, not a wrapped one: two calls that differ by it are two calls."""
    from neurobrix.core.optim.analyzer import GraphAnalyzer
    ops = {u: {**_op("aten::scaled_dot_product_attention", ["input::x"] * 3, [y],
                     [_t("input::x")] * 3 + [_s(None), _s(0.0), flag]), "op_uid": u}
           for u, y, flag in zip("ab", ("y0", "y1"), flags)}
    dag = {"tensors": {t: {"shape": [1, 1, 2, 2], "dtype": "float32"} for t in ("input::x", "y0", "y1")}, "ops": ops,
           "execution_order": ["a", "b"], "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y0", "y1"]}
    found = [f for f in GraphAnalyzer("m", "c", dag, b"").run().findings if f.category == "cse"]
    assert bool(found) is repeated


# ───────────────────────────── attention ─────────────────────────────

B, H, S, D = 1, 2, 5, 4
CHAIN_END = "t::mask"


def _masked_attention(*after_mask, kwargs=None):
    """ones -> tril -> not -> where(-inf, 0) -> attention, the attention's arguments after its mask as given."""
    q, k, v = "input::q", "input::k", "input::v"
    ops = {"ones": _op("aten::ones", [], ["ones"], [_l(S, S)], {"dtype": {"type": "dtype", "value": "torch.bool"}}),
           "tril": _op("aten::tril", ["ones"], ["tril"], [_t("ones"), _s(0)]),
           "not": _op("aten::logical_not", ["tril"], ["not"]),
           "inf": _op("aten::scalar_tensor", [], ["inf"], [_s(float("-inf"))]),
           "zero": _op("aten::scalar_tensor", [], ["zero"], [_s(0.0)]),
           "where": _op("aten::where", ["not", "inf", "zero"], [CHAIN_END]),
           "sdpa": _op("aten::scaled_dot_product_attention", [q, k, v, CHAIN_END], ["out"],
                       [_t(q), _t(k), _t(v), _t(CHAIN_END), *after_mask], kwargs)}
    ops["sdpa"]["attributes"]["nbx_k_pre_transposed"] = False
    tensors = {i: {"shape": [B, H, S, D], "dtype": "float32"} for i in (q, k, v, "out")}
    tensors.update({CHAIN_END: {"shape": [S, S], "dtype": "float32"}})
    return {"component_name": "toy", "torch_dtype": "float32", "input_tensor_ids": [q, k, v],
            "output_tensor_ids": ["out"], "symbolic_context": {"symbols": {}}, "tensors": tensors, "ops": ops,
            "execution_order": list(ops)}


WRITINGS = {"explicit null": ((_s(None), _s(None)), {}), "written": ((_s(0.0), _s(False)), {"scale": _s(None), "enable_gqa": _s(False)}),
            "written to the dropout": ((_s(0.0), _s(None)), {}), "by name": ((), {"dropout_p": _s(0.0), "is_causal": _s(False)})}


@pytest.mark.parametrize("writing", WRITINGS)
def test_a_causal_mask_spelled_out_becomes_the_flag_at_the_flag_s_place(writing):
    from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
    args, kwargs = WRITINGS[writing]
    dag = _masked_attention(*args, kwargs=copy.deepcopy(kwargs))
    order = dag["execution_order"]
    eliminate_dead_causal_mask_ops(dag["ops"], order)
    assert order == ["sdpa"]
    attrs = dag["ops"]["sdpa"]["attributes"]
    assert dag["ops"]["sdpa"]["input_tensor_ids"] == ["input::q", "input::k", "input::v"]
    assert attrs["args"][3] == _s(None), "the mask's place holds null, so what follows keeps its own"
    assert op_argument(attrs, "is_causal", 5, op="aten::scaled_dot_product_attention", when_none=False) is True
    assert op_argument(attrs, "dropout_p", 4, op="aten::scaled_dot_product_attention", when_none=0.0) == 0.0
    if len(attrs["args"]) > 5:
        assert "is_causal" not in attrs["kwargs"], "one argument written twice is refused by the call"


def test_an_attention_already_causal_beside_its_mask_keeps_both():
    from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
    for args, kwargs in (((_s(0.0), _s(True)), {}), ((), {"is_causal": _s(True)})):
        dag = _masked_attention(*args, kwargs=kwargs)
        eliminate_dead_causal_mask_ops(dag["ops"], dag["execution_order"])
        assert len(dag["execution_order"]) == 7


@pytest.mark.parametrize("writing", WRITINGS)
def test_the_compiled_attention_gives_the_same_values_whatever_is_written(writing):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    args, kwargs = WRITINGS[writing]
    seq = CompiledSequence(_masked_attention(*args, kwargs=copy.deepcopy(kwargs)), torch.device("cpu"), torch.float32)
    seq.compile()
    assert [op.op_type for op in seq._ops] == ["aten::scaled_dot_product_attention"]
    q, k, v = torch.randn(3, B, H, S, D, generator=torch.Generator().manual_seed(1))
    seq.bind_weights({})
    seq.bind_inputs({"input::q": q, "input::k": k, "input::v": v})
    seq.run()
    out = seq.gather_outputs(["out"])["out"]
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, want, atol=1e-6)
    assert not torch.allclose(out, torch.nn.functional.scaled_dot_product_attention(q, k, v), atol=1e-3)


@pytest.mark.parametrize("attrs", [{"args": [_t("q"), _t("k"), _t("v"), _s(None), _s(0.0), _s(True)], "kwargs": {}},
                                   {"args": [_t("q"), _t("k"), _t("v")], "kwargs": {"is_causal": _s(True)}}])
def test_the_compiled_attention_reads_its_causal_flag_at_its_position(attrs):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine
    ops = CompiledOpResolver(DtypeEngine(torch.device("cpu"), torch.float32), torch.device("cpu"))
    fn = ops._make_attention("scaled_dot_product_attention", {**attrs, "nbx_k_pre_transposed": False})
    q, k, v = torch.randn(3, B, H, S, D, generator=torch.Generator().manual_seed(2))
    tail = [a["value"] for a in attrs["args"][3:]]
    assert torch.allclose(fn(q, k, v, *tail), torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True),
                          atol=1e-6)


# ───────────────────────────── the planners ─────────────────────────────

def _spellings(kind, ins, args, names):
    """One call written by position, and written only as named attributes beside its operands."""
    n = len(ins)
    by_position = _op(kind, ins, ["y"], [*[_t(i) for i in ins], *args])
    said = {k: (a["value"]) for k, a in zip(names, args)}
    return by_position, _op(kind, ins, ["y"], [_t(i) for i in ins[:n]], None, **said)


CONV = ["stride", "padding", "dilation", "transposed", "output_padding", "groups"]


def _convolution(branch, x, w, y, args):
    out = []
    for op in _spellings("aten::convolution", ["x", "w"], [_s(None), *args], ["bias", *CONV]):
        g = {"tensors": {"x": {"shape": x, "dtype": "float16"}, "w": {"shape": w, "dtype": "float16"},
                         "y": {"shape": y, "dtype": "float16"}}, "ops": {"c": op}, "execution_order": ["c"],
             "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]}
        out.append((g, op, _twin(branch, "profiler").ActivationProfiler(g)))
    return out


@BRANCHES
def test_a_video_convolution_is_chunked_on_the_arguments_its_graph_writes(branch):
    """At a stride of 2 the one-shot path fits the budget; read as 1, it holds eight times more and is cut. A padding
    adds frames, a dilation takes some away."""
    def cut(stride, budget, transposed=False, padding=1, dilation=1):
        args = [_l(*[stride] * 3), _l(padding, 1, 1), _l(dilation, 1, 1), _s(transposed), _l(0, 0, 0), _s(1)]
        found = []
        for g, _op_, p in _convolution(branch, [1, 64, 65, 512, 512], [64, 64, 3, 3, 3], [1, 64, 65, 512, 512], args):
            solver = _twin(branch, "solver").PrismSolver()
            found.append(solver._conv3d_chunk_uids(SimpleNamespace(graph=g, name="vae"), p,
                                                   _twin(branch, "profiler").InputConfig(), 2, budget))
        assert found[0] == found[1]
        return found[0]
    budgets = [n * 256 * MB for n in range(1, 64)]
    one, two = ([cut(st, b) == ["c"] for b in budgets] for st in (1, 2))
    assert sum(one) > sum(two), "the stride changes what the convolution holds"
    padded, dilated = (sum(cut(1, b, **more) == ["c"] for b in budgets) for more in ({"padding": 16}, {"dilation": 16}))
    assert padded > sum(one) > dilated > 0
    b = budgets[one.index(False) - 1]
    assert cut(1, b) == ["c"] and cut(2, b) == [] and cut(1, b, transposed=True) == []


@BRANCHES
def test_a_tiled_band_is_priced_at_the_convolution_s_own_stride_padding_and_dilation(branch):
    def band(stride, padding, dilation):
        args = [_l(stride, stride), _l(padding, padding), _l(dilation, dilation), _s(False), _l(0, 0), _s(1)]
        a, b = (p.tiled_conv_band_bytes(op, {}, None, 2, 4)
                for _g, op, p in _convolution(branch, [1, 32, 512, 512], [32, 32, 3, 3], [1, 32, 512, 512], args))
        assert a == b
        return a
    assert len({band(1, 1, 1), band(2, 1, 1), band(1, 8, 1), band(1, 1, 7)}) == 4


def test_a_video_convolution_s_declared_cost_follows_the_arguments_its_graph_writes(monkeypatch):
    solver = _twin("triton", "solver").PrismSolver()
    solver._mode = "triton_sequential"
    declared = solver._conv3d_workspace(_twin("triton", "loader").load_profile("v100-16g"), "float16")

    def cost(stride=1, padding=1, dilation=1, groups=1):
        args = [_s(None), _l(stride, 1, 1), _l(padding, 1, 1), _l(dilation, 1, 1), _s(False), _l(0, 0, 0), _s(groups)]
        x, w = (1, 64, 17, 64, 64), (64, 64 // groups, 3, 3, 3)
        a, b = (declared(x, w, op["attributes"], 2, 2)
                for op in _spellings("aten::convolution", ["x", "w"], args, ["bias", *CONV]))
        assert a == b
        return a
    assert len({cost(), cost(stride=2), cost(padding=4), cost(dilation=2), cost(groups=2)}) == 5
    # The count of groups moves the cost through the weight's shape alone: what is handed over is read itself.
    from nbxtensor import tuning
    handed, true_cost = [], tuning.conv3d_cost
    monkeypatch.setattr(tuning, "conv3d_cost", lambda *a, **k: (handed.append(a[5]), true_cost(*a, **k))[1])
    declared = solver._conv3d_workspace(_twin("triton", "loader").load_profile("v100-16g"), "float16")
    cost(groups=2)
    assert set(handed) == {2}


@BRANCHES
def test_a_cast_s_dtype_is_read_at_its_position(branch):
    read = _twin(branch, "runtime_widths")._explicit_dtype
    assert read(_op("aten::to", ["x"], ["y"], [_t("x"), F32, _s(False), _s(False), _s(None)])) == "float32"
    assert read(_op("aten::_to_copy", ["x"], ["y"], kwargs=ASKS_NOTHING)) == "float32"
    assert read(_op("aten::softmax", ["x"], ["y"], [_t("x"), _s(-1), _s(None)])) is None


def _sym(i):
    return {"type": "symbol", "id": i, "trace": 8}


def _one_op_axis(branch, op, x_dims, y_dims, more=None):
    """The verdict of one operation for the axis s1 of its input."""
    def tensor(dims):
        return {"shape": [d if isinstance(d, int) else 8 for d in dims], "dtype": "float32",
                "symbolic_shape": {"dims": dims}}
    g = {"tensors": {"x": tensor(x_dims), "y": tensor(y_dims), **{k: tensor(v) for k, v in (more or {}).items()}},
         "ops": {"o": op}, "execution_order": ["o"], "input_tensor_ids": ["x"], "output_tensor_ids": ["y"],
         "symbolic_context": {"symbols": {"s1": {"trace_value": 8}}}}
    ax = _twin(branch, "chunked_region").TokenAxis(g, "s1")
    return ax.verdicts[0].kind


@BRANCHES
@pytest.mark.parametrize("kind, args, along, across", [
    ("aten::softmax", lambda d: [_s(d), _s(None)], 1, 2),
    ("aten::flip", lambda d: [_l(d)], 1, 2),
    ("aten::unbind", lambda d: [_s(d)], 1, 0),
    ("aten::slice", lambda d: [_s(d), _s(0), _s(4), _s(1)], 1, 2),
    ("aten::chunk", lambda d: [_s(4), _s(d)], 1, 2),        # its count, read as a dimension, would name the axis
])
def test_an_axis_is_followed_through_the_dimension_the_graph_writes(branch, kind, args, along, across):
    CR = _twin(branch, "chunked_region")
    x = [4, _sym("s1"), 16]
    y = {0: [_sym("s1"), 16], 1: x, 2: x}[across] if kind == "aten::unbind" else [4, _sym("s1"), 4 if kind in ("aten::slice", "aten::chunk") else 16]
    assert _one_op_axis(branch, _op(kind, ["x"], ["y"], [_t("x"), *args(across)]), x, y) == CR.SLICE
    assert _one_op_axis(branch, _op(kind, ["x"], ["y"], [_t("x"), *args(along)]), x, y) != CR.SLICE


@BRANCHES
def test_a_flip_s_dimensions_are_read_under_their_own_name(branch):
    """`flip` names its dimensions `dims`, where the other operations name one `dim`."""
    x = [4, _sym("s1"), 16]
    across, along = (_one_op_axis(branch, _op("aten::flip", ["x"], ["y"], kwargs={"dims": _l(d)}), x, x) for d in (2, 1))
    assert across == _twin(branch, "chunked_region").SLICE != along


@BRANCHES
@pytest.mark.parametrize("tail, kwargs, sliced", [
    ((_s(None), _s(None), _s(None)), {}, True), ((_s(None), _s(0.0), _s(False)), {"scale": _s(None)}, True),
    ((), {"dropout_p": _s(0.0), "is_causal": _s(False)}, True),
    ((_s(None), _s(0.0), _s(True)), {}, False), ((), {"dropout_p": _s(0.0), "is_causal": _s(True)}, False),
    ((_s(None), _s(0.1), _s(False)), {}, False), ((), {"dropout_p": _s(0.1), "is_causal": _s(False)}, False)])
def test_an_attention_s_queries_are_sliced_only_when_its_flags_allow_it(branch, tail, kwargs, sliced):
    q, kv = [1, 2, _sym("s1"), 16], [1, 2, 32, 16]
    op = _op("aten::scaled_dot_product_attention", ["x", "k", "v"], ["y"], [_t("x"), _t("k"), _t("v"), *tail], kwargs)
    kind = _one_op_axis(branch, op, q, q, {"k": kv, "v": kv})
    assert (kind == _twin(branch, "chunked_region").SLICE) is sliced


# ───────────────────────────── the routed experts and the speech graph ─────────────────────────────

def test_the_router_s_choice_reads_its_count_and_its_order():
    from neurobrix.core.runtime.graph import moe_choice_fusion as M
    topk = _op("aten::topk", ["x"], ["v", "i"], [_t("x"), _s(6), _s(-1), _s(False), _s(True)])
    assert (M.topk_k(topk), M._topk_largest(topk)) == (6, False)
    bare = _op("aten::topk", ["x"], ["v", "i"], [_t("x"), _s(6), _s(-1), _s(None)])
    assert (M.topk_k(bare), M._topk_largest(bare)) == (6, True)


@pytest.mark.parametrize("dim, keep, taken", [(_l(-1), True, True), (_l(-1), False, False), (_l(0), True, False)])
def test_the_gathered_weights_are_renormalised_over_their_own_dimension(dim, keep, taken):
    from neurobrix.core.runtime.graph import moe_choice_fusion as M

    class Declined(Exception):
        pass
    ops = {"sum": _op("aten::sum", ["w"], ["s"], [_t("w"), dim, _s(keep)], {"dtype": _s(None)}),
           "div": _op("aten::div", ["w", "s"], ["d"])}
    got = M._parse_renorm_pair(ops, {"w": ["sum", "div"], "s": ["div"]}, "w", ["sum", "div"], set(), Declined)
    assert (got == ("d", 0.0)) is taken and isinstance(got, Declined) is not taken


def test_a_speech_graph_s_axes_are_read_where_they_are_written():
    from neurobrix.core.flow import speech_cfm as SP
    tensors = {"x": {"shape": [1, 2, 8, 16], "dtype": "float32"}}
    mixes = lambda op: SP._op_mixes_sequence_axis("o", op, set(), tensors)      # noqa: E731
    assert not mixes(_op("aten::cat", ["x", "x"], ["y"], [{"type": "tensor_tuple", "tensor_ids": ["x", "x"]}, _s(-1)]))
    assert mixes(_op("aten::cat", ["x", "x"], ["y"], [{"type": "tensor_tuple", "tensor_ids": ["x", "x"]}, _s(2)]))
    assert mixes(_op("aten::slice", ["x"], ["y"], [_t("x"), _s(2), _s(1), _s(8), _s(1)]))
    assert not mixes(_op("aten::slice", ["x"], ["y"], [_t("x"), _s(2), _s(0), _s(8), _s(1)]))
    assert not mixes(_op("aten::slice", ["x"], ["y"], [_t("x"), _s(3), _s(1), _s(8), _s(1)]))
    causal = lambda *tail, **kw: SP._op_is_causal_sdpa(                          # noqa: E731
        _op("aten::scaled_dot_product_attention", ["q", "k", "v"], ["y"], [_t("q"), _t("k"), _t("v"), *tail], kw), {}, set())
    assert causal(_s(None), _s(0.0), _s(True)) and causal(is_causal=_s(True)) and causal(is_causal=True)
    assert not causal(_s(None), _s(0.0), _s(False)) and not causal(_s(None), _s(0.0), _s(None))


@pytest.mark.parametrize("kind, args, safe", [
    ("transpose", [_s(1), _s(2)], True), ("transpose", [_s(3), _s(1)], False), ("transpose", [_s(1), _s(-1)], False),
    ("permute", [_l(0, 2, 1, 3)], True), ("permute", [_l(0, 1, 3, 2)], False)])
def test_a_speech_graph_s_axis_moves_are_read_where_they_are_written(kind, args, safe):
    """An exchange that leaves the feature axis last mixes no position into it; any other needs a proof."""
    from neurobrix.core.flow import speech_cfm as SP
    op = _op(f"aten::{kind}", ["x"], ["y"], [_t("x"), *args])
    tensors = {"x": {"shape": [1, 2, 8, 16], "dtype": "float32"}}
    assert SP._op_is_safe_axis_move("o", op, {"o": op}, tensors, {}, {}, set(), set(), set()) is safe
