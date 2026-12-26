"""A value cut in several (`split`, `split_with_sizes`, `chunk`, `unbind`) is read in place by both engines: the cut
allocates nothing, and the whole storage lives until its last part dies. Both walks of a graph's activations, the
placement estimate (`ActivationProfiler`) and the partitioner's reserve (`LayerPartitioner`), on both branches, hold it
so, by one rule (`core/runtime/liveness.ViewStorage`).

The figures of `MEASURED` are what the library's allocator held at its peak on an M4 Pro, its pool off, while each graph
ran on Metal."""
from __future__ import annotations

import importlib
import math

import pytest

from neurobrix.core.runtime.liveness import ViewStorage

MB = 1024 * 1024
BRANCHES = ("triton", "pytorch")
WHOLE, ROWS, COLUMNS, STACKED = [1, 2048, 2048], [1, 1024, 2048], [1, 2048, 1024], [1, 2, 1024, 2048]      # 8 and 4 MB, fp16


def _graph(*ops):
    """`ops`: (op type, inputs, arguments after the tensors, {output: shape}); the last op's first output is the graph's."""
    tensors, table = {"input::x": {"shape": ROWS, "dtype": "float16", "is_input": True, "input_name": "x"}}, {}
    for i, (kind, reads, arguments, makes) in enumerate(ops):
        tensors.update({t: {"shape": s, "dtype": "float16"} for t, s in makes.items()})
        kw = {"alpha": 1} if kind == "add" else ({"approximate": "none"} if kind == "gelu" else ({"step": 1} if kind == "slice" and len(arguments) == 3 else {}))
        table[f"op{i}"] = {"op_type": f"aten::{kind}", "input_tensor_ids": reads, "output_tensor_ids": list(makes),
                           "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in reads]
                                          + [{"type": "list" if isinstance(a, list) else "scalar", "value": a} for a in arguments],
                                          "kwargs": kw}}
    return {"tensors": tensors, "ops": table, "execution_order": list(table),
            "input_tensor_ids": ["input::x"], "output_tensor_ids": [next(iter(ops[-1][3]))]}


DOUBLED = ("repeat", ["input::x"], [[1, 2, 1]], {"h": WHOLE})
STRETCHED = "a stretched view, copied by the kernel that reads it"
ACROSS = "halves across the rows, copied by the kernel that reads them"
TURNED = "a turned view through a term by term, copied by the softmax after it"
RESHAPED = "a turned view given another shape"
INNER = "a softmax along an inner axis"
MEASURED = {
    "both halves read": (12, _graph(DOUBLED, ("split", ["h"], [1024, 1], {"p": ROWS, "q": ROWS}),
                                    ("mul", ["p", "q"], [], {"r": ROWS}), ("neg", ["r"], [], {"z": ROWS}))),
    "one half outlives the other": (16, _graph(
        DOUBLED, ("split_with_sizes", ["h"], [[1024, 1024], 1], {"p": ROWS, "q": ROWS}), ("gelu", ["p"], [], {"r": ROWS}),
        ("add", ["r", "q"], [], {"z": ROWS}))),
    "a stack undone": (12, _graph(DOUBLED, ("view", ["h"], [STACKED], {"w": STACKED}), ("unbind", ["w"], [1], {"p": ROWS, "q": ROWS}),
                                  ("mul", ["p", "q"], [], {"r": ROWS}), ("neg", ["r"], [], {"z": ROWS}))),
    ACROSS: (20, _graph(
        DOUBLED, ("chunk", ["h"], [2, 2], {"p": COLUMNS, "q": COLUMNS}), ("mul", ["p", "q"], [], {"r": COLUMNS}),
        ("gelu", ["q"], [], {"t": COLUMNS}), ("add", ["r", "t"], [], {"z": COLUMNS}))),
    "one part left of a dead value": (20, _graph(
        DOUBLED, ("slice", ["h"], [1, 0, 1024], {"p": ROWS}), ("neg", ["p"], [], {"r": ROWS}),
        ("repeat", ["r"], [[1, 2, 1]], {"t": WHOLE}), ("slice", ["t"], [1, 0, 1024], {"u": ROWS}),
        ("add", ["u", "p"], [], {"z": ROWS}))),
    "one part left of a view of a dead value": (20, _graph(
        DOUBLED, ("view", ["h"], [STACKED], {"w": STACKED}), ("unbind", ["w"], [1], {"p": ROWS, "q": ROWS}),
        ("neg", ["p"], [], {"r": ROWS}), ("repeat", ["r"], [[1, 2, 1]], {"t": WHOLE}), ("slice", ["t"], [1, 0, 1024], {"u": ROWS}),
        ("add", ["u", "q"], [], {"z": ROWS}))),
    "a cut counted from the last dimension": (12, _graph(
        DOUBLED, ("split", ["h"], [1024, -2], {"p": ROWS, "q": ROWS}), ("mul", ["p", "q"], [], {"r": ROWS}),
        ("neg", ["r"], [], {"z": ROWS}))),
    STRETCHED: (20, _graph(
        ("neg", ["input::x"], [], {"a": ROWS}), ("expand", ["a"], [[2, 1024, 2048]], {"e": [2, 1024, 2048]}),
        ("neg", ["e"], [], {"z": [2, 1024, 2048]}))),
    "a stretched view, read term by term": (12, _graph(
        ("neg", ["input::x"], [], {"a": ROWS}), ("expand", ["a"], [[2, 1024, 2048]], {"e": [2, 1024, 2048]}),
        ("mul", ["e"], [2.0], {"z": [2, 1024, 2048]}))),
    "a stretched part of a dead value": (16, _graph(
        DOUBLED, ("split", ["h"], [1024, 1], {"p": ROWS, "q": ROWS}), ("expand", ["p"], [[2, 1024, 2048]], {"e": [2, 1024, 2048]}),
        ("mul", ["e"], [2.0], {"z": [2, 1024, 2048]}))),
    TURNED: (12, _graph(
        ("neg", ["input::x"], [], {"a": ROWS}), ("permute", ["a"], [[0, 2, 1]], {"t": COLUMNS}), ("gelu", ["t"], [], {"g": COLUMNS}),
        ("softmax", ["g"], [-1], {"z": COLUMNS}))),
    RESHAPED: (8, _graph(
        ("neg", ["input::x"], [], {"a": ROWS}), ("transpose", ["a"], [1, 2], {"t": COLUMNS}), ("neg", ["t"], [], {"b": COLUMNS}),
        ("view", ["b"], [[1, 2048, 32, 32]], {"v": [1, 2048, 32, 32]}), ("neg", ["v"], [], {"z": [1, 2048, 32, 32]}))),
    "a turned view, read term by term": (12, _graph(
        ("neg", ["input::x"], [], {"a": ROWS}), ("transpose", ["a"], [1, 2], {"t": COLUMNS}), ("neg", ["t"], [], {"b": COLUMNS}),
        ("mul", ["t", "b"], [], {"z": COLUMNS}))),
    INNER: (24, _graph(DOUBLED, ("softmax", ["h"], [1], {"z": WHOLE}), ("slice", ["z"], [1, 0, 1024], {"y": ROWS}))),
}


def _walks(branch):
    prism = f"neurobrix.{branch}.prism"
    return (importlib.import_module(f"{prism}.profiler").ActivationProfiler,
            importlib.import_module(f"{prism}.layer_partition"))


def _peak(branch, graph, **asked):
    profile = _walks(branch)[0](graph).estimate_peak_memory(None, dtype_bytes=2, mode=branch if branch == "triton" else "compiled", **asked)
    return profile.peak_bytes / MB


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("case", MEASURED)
def test_the_plan_holds_what_the_allocator_held(branch, case):
    held, graph = MEASURED[case]
    if branch == "pytorch":                     # PyTorch reads these, term by term, where they lie: no copy
        held -= {ACROSS: 4, STRETCHED: 8, INNER: 8}.get(case, 0)
    assert _peak(branch, graph, handed_inputs=True) == held


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("case", MEASURED)
def test_the_two_walks_of_a_graph_hold_one_figure(branch, case):
    _, graph = MEASURED[case]
    assert max(_walks(branch)[1].LayerPartitioner(graph).op_peak_curve()) / MB == _peak(branch, graph)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_last_part_gives_the_whole_storage_back(branch):
    """After each op of `one part left of a dead value`: 8 MB stay while the 4 MB part lives, and leave with it."""
    curve = _walks(branch)[1].LayerPartitioner(MEASURED["one part left of a dead value"][1]).live_activation_curve()
    assert [b / MB for b in curve] == [8, 8, 12, 16, 16, 4]


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_parts_of_a_cut_weight_are_made_where_they_are_read(branch):
    """A cut weight is a view of a weight: the piece that reads one part loads the weight and cuts it again, and no seam
    carries the part out of the piece that loaded it."""
    graph = _graph(("neg", ["input::x"], [], {"a": ROWS}), ("split", ["param::w"], [1024, 1], {"p": ROWS, "q": ROWS}),
                   ("mul", ["a", "p"], [], {"b": ROWS}), ("mul", ["b", "q"], [], {"z": ROWS}))
    graph["tensors"]["param::w"] = {"shape": WHOLE, "dtype": "float16", "is_parameter": True, "weight_name": "w"}
    views = _walks(branch)[1].weight_views(graph)
    assert {t: views[t][1] for t in ("p", "q")} == {"p": ["param::w"], "q": ["param::w"]}


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_cut_is_never_an_op_too_large_for_the_card(branch):
    """The scan that feeds the tiling flags what an op allocates: a cut allocates nothing."""
    graph = MEASURED["both halves read"][1]
    profile = _walks(branch)[0](graph).estimate_peak_memory(None, dtype_bytes=2, vram_per_gpu_bytes=12 * MB)
    assert "op1" not in [flagged[0] for flagged in profile.overflow_ops]


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_state_of_a_stream_is_a_copy_and_holds_nothing_else(branch):
    """The slice a temporal stream keeps for its next chunk is copied where it is made
    (`temporal_stream_runner.materialize_state`): its 8 MB source dies at its last reader, the 4 MB state stays."""
    def graph(state):
        made = _graph(DOUBLED, ("neg", ["h"], [], {"z": WHOLE}), ("slice", ["h"], [1, 0, 1024], {"p": ROWS}),
                      ("neg", ["z"], [], {"y": WHOLE}))
        made["ops"][state] = made["ops"].pop("op2")
        made["execution_order"][2] = state
        return {**made, "output_tensor_ids": ["y", "p"]}

    after = {state: _walks(branch)[1].LayerPartitioner(graph(state)).live_activation_curve()[-1] / MB
             for state in ("a_slice", "stream.state_out::0")}
    assert after == {"a_slice": 16, "stream.state_out::0": 12}
    assert _peak(branch, graph("stream.state_out::0")) == 20


def _rules(branch):
    module = importlib.import_module(f"neurobrix.{branch}.prism.operand_rules")
    return module.LibraryRules() if branch == "triton" else module.TorchRules()


def _reader(branch, shapes, *views):
    """What an op copies of the values `views` (kind, source, view, its arguments) lay out, two bytes an element; `to`: the
    shape of its result, its first operand's when not said."""
    storage = ViewStorage(_rules(branch))
    for i, (kind, source, view, arguments) in enumerate(views):
        storage.laid(f"v{i}", {"op_type": f"aten::{kind}", "input_tensor_ids": [source],
                               "attributes": {"args": [None, *arguments]}}, view, shapes.get)

    def read(kind, *tids, args=(), to=None):
        sizes = {**shapes, "made": to or shapes[tids[0]]}
        op = {"op_type": f"aten::{kind}", "input_tensor_ids": list(tids), "output_tensor_ids": ["made"],
              "attributes": {"args": [None] * len(tids) + list(args)}}
        return storage.layouts.copied(op, sizes.get, lambda t: 2 * math.prod(sizes[t]))
    return read


def test_the_allocation_log_replays_to_the_bytes_the_walk_counts():
    """What a dead storage still holds is written in the walk's logs, and taken out with its last part."""
    log, live = [], {"h": 8, "p": 4, "q": 4}
    storage = ViewStorage(_rules("triton"), logs=(log, None))
    cut = {"op_type": "aten::split", "input_tensor_ids": ["h"], "attributes": {"args": [None, None, 0]}}
    for part in "pq":
        storage.made("cut", cut, part, live, None)
    assert [storage.freed(t, live[t]) for t in "hpq"] == [0, 4, -4]
    assert log == [("alloc", ("held", "h"), 4), ("free", ("held", "h"), 0)]


def test_a_view_of_a_part_cut_across_the_rows_is_copied_as_the_part_is():
    """A stepped slice, or a part of the last dimension, does not lie in one run; a view of it does not either."""
    read = _reader("triton", {"h": [2, 8], "p": [2, 4], "v": [1, 2, 4], "s": [2, 4]}, ("slice", "h", "s", (1, 0, 8, 2)),
                   ("chunk", "h", "p", (2, 1)), ("unsqueeze", "p", "v", (0,)))
    assert [read("neg", t) for t in "hspv"] == [0, 16, 16, 16]
    assert read("cat", "s", "v") == 32 and read("cat", "s", "s") == 16           # one value read twice is copied once
    assert read("mul", "s", "p") == 0 and read("sub", "s") == 16                 # by strides in pairs, not beside a number


def test_a_view_of_a_stretched_view_is_a_view_in_both_engines_and_the_softmax_after_it_copies():
    shapes = {"a": [1, 4], "e": [8, 4], "v": [2, 4, 4], "same": [1, 4]}
    views = (("expand", "a", "e", ()), ("view", "e", "v", ()), ("expand", "a", "same", ()))
    for branch in BRANCHES:
        read = _reader(branch, shapes, *views)
        assert (read("view", "e", to=[2, 4, 4]), read("gelu", "a"), read("gelu", "same"), read("clone", "e")) == (0, 0, 0, 0)
        assert [read("softmax", t, args=(-1,)) for t in "ev"] == [64, 64]
    assert _reader("triton", shapes, *views)("gelu", "e") == 64


def test_a_view_that_no_strides_can_say_is_a_copy_of_its_own_in_triton():
    """The rows of a stretched value run together, or a turned one laid flat: copied once, and row-major after."""
    shapes = {"a": [1, 4], "e": [8, 4], "flat": [32], "h": [4, 8], "t": [8, 4], "line": [32]}
    read = _reader("triton", shapes, ("expand", "a", "e", ()), ("view", "e", "flat", ()), ("transpose", "h", "t", (0, 1)),
                   ("view", "t", "line", ()))
    assert [read("view", t, to=[32]) for t in "eth"] == [64, 64, 0]
    assert [read("softmax", t, args=(-1,)) for t in ("flat", "line")] == [0, 0]


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("kind", ["softmax", "layer_norm"])
def test_a_kernel_that_wants_one_run_copies_in_both_engines(branch, kind):
    """4 MB copied, beside the 8 MB cut and the 4 MB made; the 8 MB of a stretched copy, beside 4 and 8."""
    last = [-1] if kind == "softmax" else [[1024]]
    cut = _graph(DOUBLED, ("chunk", ["h"], [2, 2], {"p": COLUMNS, "q": COLUMNS}), (kind, ["p"], last, {"z": COLUMNS}))
    stretched = _graph(("neg", ["input::x"], [], {"a": ROWS}), ("expand", ["a"], [[2, 1024, 2048]], {"e": [2, 1024, 2048]}),
                       (kind, ["e"], last, {"z": [2, 1024, 2048]}))
    assert (_peak(branch, cut, handed_inputs=True), _peak(branch, stretched, handed_inputs=True)) == (16, 20)
    for graph in (cut, stretched):
        assert max(_walks(branch)[1].LayerPartitioner(graph).op_peak_curve()) / MB == _peak(branch, graph)


def test_a_product_of_pytorch_takes_the_stride_of_a_cut_and_copies_a_stretched_operand():
    read = _reader("pytorch", {"h": [3, 2, 8], "p": [3, 2, 4], "e": [3, 2, 8], "o": [3, 1, 8], "t": [3, 8, 2], "s": [3, 2, 4]},
                   ("chunk", "h", "p", (2, 2)), ("expand", "o", "e", ()), ("transpose", "h", "t", (1, 2)), ("slice", "h", "s", (2, 0, 8, 2)))
    assert [read("bmm", t) for t in "hpets"] == [0, 0, 96, 0, 48]
    one_column = _reader("pytorch", {"c": [3, 8, 1], "w": [3, 8, 2]}, ("expand", "c", "w", ()))
    assert one_column("bmm", "w") == 96                              # its rows one by one, its columns all the same
    assert [read("native_group_norm", t) for t in "hpet"] == [0, 48, 96, 96]
    assert [read("gelu", t) for t in "hpets"] == [0] * 5


def test_a_term_by_term_result_lies_as_its_operand_and_the_next_reader_copies_it():
    """A transposed value through gelu, silu, relu, neg: read where it lies, the result transposed too, copied by the
    softmax after it. A product of the two makes a row-major one in Triton."""
    shapes = {t: [2, 8, 4] for t in "tgnmc"} | {"h": [2, 4, 8]}
    for branch in BRANCHES:
        read = _reader(branch, shapes, ("transpose", "h", "t", (1, 2)), ("gelu", "t", "g", ()), ("neg", "g", "n", ()), ("mul", "n", "m", (2.0,)),
                       ("softmax", "n", "c", (-1,)))
        assert [read("gelu", t) for t in "tgn"] == [0, 0, 0] and [read("softmax", t, args=(-1,)) for t in "htgnc"] == [0, 128, 128, 128, 0]
        assert read("softmax", "m", args=(-1,)) == (0 if branch == "triton" else 128)


def test_a_function_along_an_inner_axis_turns_its_operand_and_a_turned_one_is_read_as_it_lies():
    read = _reader("triton", {"h": [2, 4, 8], "t": [2, 8, 4]}, ("transpose", "h", "t", (1, 2)))
    assert [read(kind, "h", args=(axis,)) for kind in ("sum", "_softmax") for axis in (2, 1)] == [0, 128, 0, 128]
    assert [read("sum", "t", args=(axis,)) for axis in (2, [1])] == [128, 0]
    assert read("sum", "h", args=([0, 1],)) == 128 and read("sum", "h") == 0 and read("linalg_vector_norm", "h", args=(2, [1])) == 128


def test_what_the_engine_converts_first_is_read_row_major_at_its_new_width():
    storage, shapes = ViewStorage(_rules("triton")), {"h": [2, 4, 8], "t": [2, 8, 4]}
    storage.laid("v", {"op_type": "aten::transpose", "input_tensor_ids": ["h"], "attributes": {"args": [None, 1, 2]}}, "t", shapes.get)
    read = lambda axis, cast: storage.layouts.copied({"op_type": "aten::sum", "input_tensor_ids": ["t"], "output_tensor_ids": ["t"], "attributes": {"args": [None, axis]}},   # noqa: E731
                                             shapes.get, lambda t: 128, cast)
    assert (read(2, {}), read(2, {"t": 256}), read(1, {}), read(1, {"t": 256})) == (128, 0, 0, 256)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_view_of_a_weight_or_of_an_input_is_copied_as_any_other(branch):
    """The weight and the input are counted elsewhere; what a kernel copies of their views is not."""
    turned = [1, 2048, 1024]
    for source in ("input::x", "param::w"):
        graph = _graph(("transpose", [source], [1, 2], {"t": turned}), ("softmax", ["t"], [-1], {"z": turned}))
        graph["tensors"]["param::w"] = {"shape": ROWS, "dtype": "float16", "is_parameter": True, "weight_name": "w"}
        without = _graph(("transpose", [source], [1, 2], {"t": turned}), ("mul", ["t"], [2.0], {"z": turned}))
        without["tensors"]["param::w"] = graph["tensors"]["param::w"]
        assert _peak(branch, graph) - _peak(branch, without) == 4


def _viewed_part(to):
    """The left half of 8 MB seen in the shape `to` once the 8 MB have no other reader."""
    return _graph(DOUBLED, ("slice", ["h"], [2, 0, 1024], {"p": COLUMNS}), ("view", ["p"], [to], {"v": to}),
                  ("neg", ["input::x"], [], {"b": ROWS}), ("neg", ["v"], [], {"z": to}))


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_view_of_a_part_holds_the_whole_storage(branch):
    """Its columns taken two by two: strides say it, nothing is copied and the 8 MB live as long as the view."""
    graph = _viewed_part([1, 2048, 512, 2])
    cutter = _walks(branch)[1].LayerPartitioner(graph)
    assert ([b / MB for b in cutter.live_activation_curve()[:4]], cutter.op_peak_curve()[2] / MB) == ([8, 8, 8, 8], 8)
    assert _peak(branch, graph) == max(cutter.op_peak_curve()) / MB


def test_a_view_triton_copied_holds_nothing_of_what_it_showed():
    """Its rows taken two by two: no strides say it. The 4 MB of the copy lie beside the 8 MB while it is made; the 8 MB
    die then with their last reader."""
    graph = _viewed_part([1, 1024, 1024, 2])
    cutter = _walks("triton")[1].LayerPartitioner(graph)
    assert ([b / MB for b in cutter.live_activation_curve()[:4]], cutter.op_peak_curve()[2] / MB) == ([8, 8, 4, 4], 12)
    assert _peak("triton", graph) == max(cutter.op_peak_curve()) / MB


def test_a_state_of_a_stream_lies_row_major():
    """`materialize_state` copies it: who reads it next copies nothing."""
    storage, shapes = ViewStorage(_rules("triton")), {"h": [2, 8], "s": [2, 4], "p": [2, 4]}
    cut = {"op_type": "aten::slice", "input_tensor_ids": ["h"], "attributes": {"args": [None, 1, 0, 4]}}
    storage.laid("stream.state_out::0", cut, "s", shapes.get)
    storage.laid("a_slice", cut, "p", shapes.get)
    assert [storage.layouts.copied({"op_type": "aten::neg", "input_tensor_ids": [t], "output_tensor_ids": [t]}, shapes.get, lambda _: 16) for t in "sp"] == [0, 16]


def test_a_transposed_convolution_copies_the_planes_a_convolution_walks():
    shapes = {"h": [2, 24, 8, 32], "t": [2, 8, 24, 32], "w": [8, 8, 3, 3]}
    read = _reader("triton", shapes, ("transpose", "h", "t", (1, 2)))
    rest = lambda transposed: (None, [1, 1], [1, 1], [1, 1], transposed, [0, 0], 1)      # noqa: E731
    assert [read("convolution", "t", "w", args=rest(turned)) for turned in (False, True)] == [0, 2 * 2 * 8 * 24 * 32]


def test_a_matmul_of_pytorch_folds_its_batch_axes_by_a_copy_where_no_view_does():
    shapes = {"h": [2, 24, 8, 32], "t": [2, 8, 24, 32], "k": [2, 8, 32, 24], "b": [4, 2, 24, 32], "c": [2, 4, 24, 32]}
    read = _reader("pytorch", shapes, ("transpose", "h", "t", (1, 2)), ("transpose", "c", "b", (0, 1)))
    assert (read("matmul", "t", "k"), read("matmul", "c", "k")) == (2 * 2 * 8 * 24 * 32, 0)


def test_the_profiler_counts_a_converted_operand_once():
    """The softmax's transposed operand is converted to four bytes first: 8 MB beside its 4 and the 4 of the result, and no
    copy of the 4 MB it was."""
    from neurobrix.triton.prism.runtime_widths import ExecutedWidths
    graph = MEASURED[TURNED][1]
    widths = ExecutedWidths({t: 2 for t in graph["tensors"]})
    for casts, held in (({}, 12), ({"op3": [("g", 4)]}, 16)):
        widths.casts = casts
        assert _peak("triton", graph, widths=widths, handed_inputs=True) == held


def test_a_product_of_a_few_rows_copies_the_matrix_it_does_not_read_along_the_axis_it_sums():
    """The rows of a small product are read along the summed axis: a weight stored turned is read there, one stored the
    other way is copied, though it lies row-major; a product of many rows walks both. PyTorch's walks both always."""
    shapes = {"few": [2, 40], "many": [64, 40], "w": [40, 48], "stored": [48, 40], "turned": [40, 48], "batch": [3, 24, 48]}
    for branch in BRANCHES:
        read = _reader(branch, shapes, ("t", "stored", "turned", ()))
        whole = 2 * 40 * 48 if branch == "triton" else 0
        assert [read("mm", rows, w) for rows in ("few", "many") for w in ("w", "turned")] == [whole, 0, 0, 0]
        assert read("linear", "batch", "stored") == whole                # one matrix over the batch, copied once


def test_an_operand_that_lies_row_major_is_not_copied_beside_one_that_does_not():
    shapes = {"h": [2, 4, 8], "t": [2, 8, 4], "w": [4]}
    for branch in BRANCHES:
        read = _reader(branch, shapes, ("transpose", "h", "t", (1, 2)))
        assert read("layer_norm", "t", "w") == 128


def test_a_norm_that_writes_in_its_copy_holds_one_buffer_and_two_when_its_result_is_wider():
    """The library's root-mean-square norm of a turned value: 4 MB in, 4 MB out, the copy is the result. PyTorch's makes
    both. A result twice as wide lies beside the copy."""
    from neurobrix.triton.prism.runtime_widths import ExecutedWidths
    graph = _graph(("neg", ["input::x"], [], {"a": ROWS}), ("permute", ["a"], [[0, 2, 1]], {"t": COLUMNS}), ("rms_norm", ["t"], [], {"z": COLUMNS}))
    graph["ops"]["op2"]["op_type"] = "custom::rms_norm"
    assert [_peak(branch, graph, handed_inputs=True) for branch in BRANCHES] == [8, 12]
    widths = ExecutedWidths({t: 2 for t in graph["tensors"]} | {"z": 4})
    widths.casts = {}
    assert _peak("triton", graph, widths=widths, handed_inputs=True) == 4 + 4 + 8


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_partitioner_counts_a_converted_operand_as_the_estimate_does(branch):
    """The softmax's turned operand converted to four bytes. The library's conversion leaves it row-major: no copy beside
    it. PyTorch's keeps the order of the view (`preserve_format`), and the softmax copies it still."""
    widths_of = importlib.import_module(f"neurobrix.{branch}.prism.runtime_widths").ExecutedWidths
    graph = MEASURED[TURNED][1]
    widths = widths_of({t: 2 for t in graph["tensors"]})
    for casts, held in (({}, 12), ({"op3": [("g", 4)]}, 16 if branch == "triton" else 20)):
        widths.casts = casts
        cutter = _walks(branch)[1].LayerPartitioner(graph, symbol_map={}, compute_dtype_bytes=2, widths=widths)
        assert max(cutter.op_peak_curve()) / MB == held == _peak(branch, graph, widths=widths, handed_inputs=True)


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_op_whose_values_are_parked_still_holds_the_copy_it_makes(branch):
    """Alone in its piece, the softmax holds the 4 MB it reads, the 4 it makes and the 4 it copied."""
    cutter = _walks(branch)[1].LayerPartitioner(MEASURED[TURNED][1])
    assert [b / MB for b in cutter._parked_op_curve()] == [8, 4, 8, 12]
    parked = _walks(branch)[1].LayerPartitioner(MEASURED[TURNED][1], {}, swap_values=True)
    assert parked._greedy_swapped(12 * MB).fits and not parked._greedy_swapped(12 * MB - 1).fits
