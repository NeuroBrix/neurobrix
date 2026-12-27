"""A causal encoder given one image keeps its first frame, and its strided convolution over the time axis adds none.

Wan2.1-VACE's VAE encoder halves the time as `cat(x[:, :, :1], conv(x))`, kernel 3 and stride 2: at one frame the shape
algebra of its graph gives the convolution `(1 - 3) // 2 + 1 == 0` frames, and torch as nbxtensor refuse to run it. The
run answers it without them, whoever serves the op: the resolved kernel, a function registered before the compile, one
swapped in after it. Both branches' real sequences, on the processor (the
Triton kernel itself runs on a card only: it is given the inputs it must not be called for).

What these cells would do if the code were wrong: the library's refusal comes out - red at one frame; an output of
another dtype or of other sides - red at the cat; every short input answered - the stride-1 cell passes in silence instead of
being refused; the convolution itself answered - red at the values of three and five frames."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.empty_window import empty_without_a_window

pytestmark = pytest.mark.cardless
CONV = "aten::convolution::1"
T = {"type": "symbol", "symbol_id": "s1", "id": "s1", "trace_value": 5}
C = {"type": "add", "left": {"type": "floordiv", "left": {"type": "add", "left": T, "right": -3}, "right": 2}, "right": 1}
OUT = {"type": "add", "left": C, "right": 1}
W = np.arange(12, dtype=np.float32).reshape(2, 2, 3, 1, 1) - 4


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _s(value):
    return {"type": "scalar", "value": value}


def _l(*value):
    return {"type": "list", "value": list(value)}


def _graph(stride=2, dtype="float32"):
    def spec(shape, dims, **extra):
        return {"shape": list(shape), "symbolic_shape": {"dims": list(dims)}, "dtype": dtype, **extra}
    ops = {
        "aten::slice::0": ("aten::slice", [_t("input::x"), _s(2), _s(0), _s(1), _s(1)], ["input::x"], "t::head"),
        CONV: ("aten::convolution", [_t("input::x"), _t("param::w"), _s(None), _l(stride, 1, 1), _l(0, 0, 0), _l(1, 1, 1),
                                     _s(False), _l(0, 0, 0), _s(1)], ["input::x", "param::w"], "t::c"),
        "aten::cat::2": ("aten::cat", [_l(_t("t::head"), _t("t::c")), _s(2)], ["t::head", "t::c"], "t::y"),
    }
    built = {uid: {"op_uid": uid, "op_type": kind, "attributes": {"args": args, "kwargs": {}}, "input_tensor_ids": ins,
                   "output_tensor_ids": [out]} for uid, (kind, args, ins, out) in ops.items()}
    return {
        "format": "tensor_dag", "version": "0.1", "component_name": "toy", "torch_dtype": dtype,
        "input_tensor_ids": ["input::x"], "output_tensor_ids": ["t::y"],
        "symbolic_context": {"symbols": {"s1": {"name": "frames", "trace_value": 5, "source": "input::x::dim_2"}}},
        "tensors": {"input::x": spec((1, 2, 5, 4, 3), (1, 2, T, 4, 3), is_input=True, input_name="x"),
                    "param::w": spec(W.shape, W.shape, is_parameter=True, weight_name="w"),
                    "t::head": spec((1, 2, 1, 4, 3), (1, 2, 1, 4, 3)), "t::c": spec((1, 2, 2, 4, 3), (1, 2, C, 4, 3)),
                    "t::y": spec((1, 2, 3, 4, 3), (1, 2, OUT, 4, 3))},
        "ops": built, "execution_order": list(built),
    }


def _x(frames):
    return np.arange(24 * frames, dtype=np.float32).reshape(1, 2, frames, 4, 3) - 7


def _windows(x, stride):
    return [np.einsum("bcthw,oct->bohw", x[:, :, i:i + 3], W[..., 0, 0])[:, :, None]
            for i in range(0, x.shape[2] - 2, stride)]


def _wanted(frames, stride=2):
    return np.concatenate([_x(frames)[:, :, :1]] + _windows(_x(frames), stride), axis=2)


def _compiled(graph, given, dtype):
    torch = pytest.importorskip("torch")
    from neurobrix.core.runtime.symbols import SymbolResolver
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    kind = getattr(torch, dtype)
    seq = CompiledSequence(graph, torch.device("cpu"), kind)
    serve = lambda x, w, b, *a: torch.convolution(x, w, b, *a)                                       # noqa: E731
    if given == "before":
        seq.register_op_uid_interceptor(CONV, serve)
    seq.compile()
    if given == "swapped":
        seq.update_op_uid_interceptors({CONV: serve})
    seq.bind_weights({"param::w": torch.from_numpy(W).to(kind)})
    resolver = SymbolResolver(graph["symbolic_context"])

    def run(x):
        x = torch.from_numpy(x).to(kind)
        resolver.bind_from_inputs({"x": x})
        seq.bind_symbols(resolver)
        seq.bind_inputs({"input::x": x})
        seq.run()
        y = seq.gather_outputs(["t::y"])["t::y"]
        assert y.dtype == kind
        return y.float().numpy()
    return run


def _triton(graph, given, dtype):
    """The compiled sequence's own functions and resolvers, op after op, on processor tensors: what `run` calls, without a
    card."""
    import nbxtensor as nt
    from neurobrix.triton.sequence import TritonSequence
    kind = getattr(nt.DType, dtype)
    seq = TritonSequence(graph, 0, kind, stores_fp64=False)

    def serve(x, _w, _b, stride, *_, **_kw):             # numpy's windows; the library's own need a card
        return nt.Tensor.from_numpy(np.concatenate(_windows(x.numpy(), stride[0]), axis=2), device="cpu").to(kind)
    if given == "before":
        seq.register_op_uid_interceptor(CONV, serve)
    seq.compile()
    if given == "swapped":
        seq.update_op_uid_interceptors({CONV: serve})

    def run(x):
        x = nt.Tensor.from_numpy(x, device="cpu").to(kind)
        seq.bind_symbols({"input::x": x})
        arena = seq._arena
        arena[seq._tid_to_slot["input::x"]] = x
        arena[seq._tid_to_slot["param::w"]] = nt.Tensor.from_numpy(W, device="cpu").to(kind)
        for op in seq._ops:
            arena[op.output_slots[0]] = op.func(*op.args_resolver(arena), **op.kwargs_resolver(arena))
        y = arena[seq._tid_to_slot["t::y"]]
        assert y.nbx_dtype == kind
        return y.to(nt.DType.float32).numpy()
    return run


BRANCHES = pytest.mark.parametrize("branch", [_compiled, _triton], ids=["compiled", "triton"])
GIVEN = pytest.mark.parametrize("given", ["kernel", "before", "swapped"])


@BRANCHES
@GIVEN
def test_one_image_keeps_its_frame_and_a_clip_its_windows(branch, given):
    run = branch(_graph(), given, "float32")
    needs_a_card = branch is _triton and given == "kernel"
    for frames in (1, 2) if needs_a_card else (1, 3, 5, 1, 2):           # one sequence, an image between two clips
        np.testing.assert_array_equal(run(_x(frames)), _wanted(frames))


@BRANCHES
def test_the_empty_output_is_of_the_run_s_dtype(branch):
    np.testing.assert_array_equal(branch(_graph(dtype="float16"), "kernel", "float16")(_x(1)), _wanted(1))


@BRANCHES
def test_an_input_too_short_for_a_whole_stride_stays_refused(branch):
    """Stride 1: one frame gives `(1 - 3) // 1 + 1 == -1`, which is no tensor."""
    run = branch(_graph(stride=1), "kernel", "float32")
    np.testing.assert_array_equal(run(_x(2)), _wanted(2, 1))
    with pytest.raises(Exception):
        run(_x(1))


def _op(kind="aten::convolution", padding=0, dilation=1, transposed=False, sides=(3, 1, 1)):
    return {"tensors": {"w": {"shape": [2, 2, *sides]}}, "ops": {"c": {
        "op_type": kind, "input_tensor_ids": ["x", "w"], "attributes": {"kwargs": {}, "args": [
            _t("x"), _t("w"), _s(None), _l(2), _l(padding), _l(dilation), _s(transposed), _l(0), _s(1)]}}}}


@pytest.mark.parametrize("graph, wrapped", [
    (_op(), True), (_op(kind="aten::_convolution"), True), (_op(padding=1), False), (_op(padding=1, dilation=2), True),
    (_op(transposed=True), False), (_op(sides=(1, 1, 1)), False), (_op(kind="aten::mul"), False),
    (_op(sides=(T, 1, 1)), False)],
    ids=["plain", "underscored", "padded", "dilated", "transposed", "one_wide", "another_op", "unknown_kernel"])
def test_only_a_convolution_an_input_may_not_fill_is_watched(graph, wrapped):
    def func(*_a):
        return "ran"
    func.layout = "NCDHW"
    given = empty_without_a_window(graph, "c", func)
    assert (given is not func) == wrapped and given.layout == "NCDHW"
    if wrapped:                          # kernel 3 (or 5, less its two margins), stride 2: 0 windows at 1 frame, -1 at none
        x = {n: SimpleNamespace(shape=(1, 2, n, 4, 4), new_empty=tuple) for n in (0, 1, 3)}
        assert given(x[1])[:3] == (1, 2, 0) and given(x[0]) == given(x[3]) == "ran"
