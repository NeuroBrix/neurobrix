"""A value cut in several (`split`, `split_with_sizes`, `chunk`, `unbind`) is read in place by both engines: the cut
allocates nothing, and the whole storage lives until its last part dies. Both walks of a graph's activations, the
placement estimate (`ActivationProfiler`) and the partitioner's reserve (`LayerPartitioner`), on both branches, hold it
so, by one rule (`core/runtime/liveness.ViewStorage`).

The figures of `MEASURED` are what the library's allocator held at its peak on an M4 Pro, its pool off, while each graph
ran on Metal."""
from __future__ import annotations

import importlib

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
        held -= {ACROSS: 4, STRETCHED: 8}.get(case, 0)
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


def test_the_allocation_log_replays_to_the_bytes_the_walk_counts():
    """What a dead storage still holds is written in the walk's logs, and taken out with its last part."""
    log, live = [], {"h": 8, "p": 4, "q": 4}
    storage = ViewStorage(logs=(log, None))
    cut = {"op_type": "aten::split", "input_tensor_ids": ["h"], "attributes": {"args": [None, None, 0]}}
    for part in "pq":
        storage.made("cut", cut, part, live, lambda _: [2, 4])
    assert [storage.freed(t, live[t]) for t in "hpq"] == [0, 4, -4]
    assert log == [("alloc", ("held", "h"), 4), ("free", ("held", "h"), 0)]


def test_a_view_of_a_part_cut_across_the_rows_is_copied_as_the_part_is():
    """A stepped slice, or a part of the last dimension, does not lie in one run; a view of it does not either."""
    storage, live = ViewStorage(), {"h": 8, "p": 4, "v": 4, "s": 4}
    shape = lambda _: [1, 8]
    storage.made("a", {"op_type": "aten::slice", "input_tensor_ids": ["h"], "attributes": {"args": [None, 1, 0, 8, 2]}}, "s", live, shape)
    storage.made("b", {"op_type": "aten::chunk", "input_tensor_ids": ["h"], "attributes": {"args": [None, 2, 1]}}, "p", live, lambda _: [2, 4])
    storage.made("c", {"op_type": "aten::unsqueeze", "input_tensor_ids": ["p"]}, "v", live, shape)
    read = lambda *tids: storage.copied({"op_type": "aten::mul", "input_tensor_ids": list(tids)})
    assert (read("h"), read("s"), read("p"), read("v"), read("s", "v")) == (0, 4, 4, 4, 8)
    assert storage.copied({"op_type": "aten::view", "input_tensor_ids": ["p"]}) == 0


def test_a_view_of_a_stretched_view_is_copied_at_its_own_size():
    storage, live = ViewStorage(), {"a": 4, "e": 0, "v": 0, "s": 0, "same": 0}
    shapes = {"a": [1, 4], "e": [8, 4], "v": [32], "s": [8], "same": [1, 4]}
    for kind, source, view in (("expand", "a", "e"), ("view", "e", "v"), ("slice", "v", "s"), ("expand", "a", "same")):
        attrs = {"kwargs": {"dim": 0, "step": 1}} if kind == "slice" else {}
        storage.made(kind, {"op_type": f"aten::{kind}", "input_tensor_ids": [source], "attributes": attrs}, view, live, shapes.get)
    read = lambda kind, tid: storage.copied({"op_type": f"aten::{kind}", "input_tensor_ids": [tid]})     # noqa: E731
    assert [read("gelu", t) for t in ("a", "e", "v", "s", "same")] == [0, 32, 32, 8, 0]
    assert read("_scaled_dot_product_efficient_attention", "e") == read("clone", "e") == read("mul", "v") == 0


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
    storage, live = ViewStorage(), {"h": 8, "p": 4, "e": 0}
    storage.made("a", {"op_type": "aten::chunk", "input_tensor_ids": ["h"], "attributes": {"args": [None, 2, 1]}}, "p", live, lambda _: [2, 4])
    storage.made("b", {"op_type": "aten::expand", "input_tensor_ids": ["h"]}, "e", live, {"h": [2, 4], "e": [3, 2, 4]}.get)
    read = lambda kind: [storage.copied_by_torch({"op_type": f"aten::{kind}", "input_tensor_ids": [t]}) for t in "hpe"]   # noqa: E731
    assert (read("bmm"), read("native_group_norm"), read("gelu")) == ([0, 0, 24], [0, 4, 24], [0, 0, 0])
