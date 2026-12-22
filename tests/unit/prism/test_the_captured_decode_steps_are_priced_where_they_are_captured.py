"""The PyTorch Prism prices the device memory the compiled engine's captured decode step holds
(`ComponentMemory.sequence_graph_bytes`, pytorch/prism/sequence_graph_reserve.py), beside the decoder's weights, and only
where a decode step is captured.

Why: the compiled engine replays the stateful decoder's decode step as sequence graphs
(pytorch/core/runtime/graph/sequence_graph.py). A V100-SXM2-16GB measured, graphs on against off (128 tokens,
temperature 0, batch 1, one step key captured): torch's reserved peak +204 MiB for TinyLlama-1.1B (+124 MiB once its
uncalibrated fp16 GEMMs stopped copying their operands to fp32) and +44 MiB for granite-3.1-1b-a400m, the device's used memory +326 and +166 - the 122 MiB beyond torch's pool identical for both, the
driver's.

What the price is: torch's caching allocator (pytorch/prism/caching_pool_replay.py) replayed on the captured step's
allocations at one decode token, once for the graphs' private pool and once for the warm-up stream's blocks
(`sequence_graph_reserve.step_events`), plus the driver's graph memory where the device measured it: its base and its
cost per captured node times the step's captured ops (`memory.compiled_sequence_graph_driver_mb`,
`memory.compiled_sequence_graph_driver_kb_per_node`, `hardware_facts.sequence_graph_driver_measured`), said unpriced
where either is not measured. Where it counts: in `total_bytes`, in the whole-component figure (`_whole_component_mb`) and in the lifecycle rung's
resident sum, on a device the engine's own gate captures on (`sequence_graph_refusal`).

What this file does if the code is wrong:
1. `total_bytes` leaves the reserve out, or a saved plan drops it or its sentence - red;
2. the whole-component figure or the lifecycle rung accepts a decoder whose reserve does not fit - red;
3. the allocator replay leaves a freed block unreused, reuses a block it should not, misrounds a segment or a page,
   or returns bytes to the device - red, on hand-made sequences with their literal bytes;
4. the step's sequence counts a view, misses the strided operand's second copy, frees a tensor read past its segment
   in the pool or keeps it past its segment on the warm-up stream, or prices an eager op's tensors - red;
5. the driver's measured memory is not added, not base + cost x the captured ops, counts an eager op, or an unmeasured
   one (either key) is invented or left unsaid - red;
6. a CPU or Apple silicon placement, the sequential engine, the diagnostic switch or a component that is not the
   stateful decoder is charged a reserve - red;
7. on the installed TinyLlama-1.1B and granite-3.1-1b-a400m, the v100-16g price is not the card's reserved rise
   (124 and 44 MiB, within the 2 MiB pages the price rounds to) - red.
8. a speculating request (`--speculative ngram`) is priced one step key, or each of its kept keys (the one-token step
   and a verify step of each row count, `sequence_graph.kept_step_rows`) a pool of its own, or the driver's base once
   per key - red.

No card. Run: python -m pytest tests/unit/prism/test_the_captured_decode_steps_are_priced_where_they_are_captured.py
"""
from __future__ import annotations

import itertools
import re
from types import SimpleNamespace

import pytest

from neurobrix.pytorch.core.runtime.graph import sequence_graph as cg
from neurobrix.pytorch.prism import sequence_graph_reserve as cgr
from neurobrix.pytorch.prism.caching_pool_replay import CachingPool, expandable_segments, reserved_bytes
from neurobrix.pytorch.prism.profiler import ActivationProfiler, InputConfig
from neurobrix.pytorch.prism.runtime_widths import ExecutedWidths
from neurobrix.pytorch.prism.solver import ComponentMemory, DeviceState, ExecutionPlan, PrismSolver
from tests.unit.prism._pinned_machine import APPLE_M4_PRO, V100_16GB, profile

pytestmark = [pytest.mark.usefixtures("branch_side"), pytest.mark.branch_side("pytorch")]   # tests/conftest.py

_MB = 1024 * 1024
_KB = 1024


@pytest.fixture(autouse=True)
def _switch_unset(monkeypatch):
    monkeypatch.delenv(cg.DISABLE_SWITCH, raising=False)
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)


# --- 1. the record: total_bytes and a saved plan ---

def test_the_reserve_is_in_total_bytes_and_a_saved_plan_keeps_it_and_its_sentence(tmp_path):
    m = ComponentMemory("model", weight_bytes=2000 * _MB, activation_bytes=80 * _MB, overhead_bytes=0,
                        sequence_graph_bytes=204 * _MB, sequence_graph_note="captured decode step: ...")
    assert m.total_bytes == (2000 + 80 + 204) * _MB
    plan = ExecutionPlan(components={}, target_dtype="float16", total_memory_mb=m.total_mb, strategy="single_gpu",
                         component_memory={"model": m})
    path = tmp_path / "plan.json"
    plan.save(path)
    back = ExecutionPlan.load(path).component_memory["model"]
    assert back.sequence_graph_bytes == 204 * _MB and back.total_bytes == m.total_bytes
    assert back.sequence_graph_note == "captured decode step: ..."


# --- 2. the two rungs read it where the step is captured ---

def _solver(mode="compiled"):
    s = PrismSolver()
    s._mode = mode
    s._get_component_dtype = lambda _c, _n: "float16"
    s._arena_over_allocation = lambda *_a, **_k: None
    s._lifecycle_transient = []
    return s


_DECODER = ComponentMemory("model", weight_bytes=2000 * _MB, activation_bytes=80 * _MB, overhead_bytes=0,
                           sequence_graph_bytes=330 * _MB)


@pytest.mark.parametrize("device, mode, switch, held", [
    ("cuda:0", "compiled", None, 330.0),
    ("cpu", "compiled", None, 0.0),             # a decoder placed on the host is never captured
    ("mps:0", "compiled", None, 0.0),           # torch exposes no sequence-graph backend for Apple silicon
    ("cuda:0", "sequential", None, 0.0),        # the op-by-op engine runs no compiled sequence
    ("cuda:0", "compiled", "1", 0.0),           # the diagnostic switch keeps every step eager
])
def test_the_whole_component_figure_holds_the_reserve_only_where_the_step_is_captured(
        monkeypatch, device, mode, switch, held):
    if switch:
        monkeypatch.setenv(cg.DISABLE_SWITCH, switch)
    s = _solver(mode)
    s._live_activation_mb = lambda mem, dev=None: mem.activation_mb
    dev = DeviceState(device, capacity_mb=16000.0, budget_mb=16000.0)
    assert s._whole_component_mb(None, "model", _DECODER, dev) == pytest.approx(2000 + 80 + held)


@pytest.mark.parametrize("persistent", [True, False])
def test_the_lifecycle_rung_holds_the_reserve_with_the_weights(monkeypatch, persistent):
    names = ({"model"}, set()) if persistent else (set(), {"model"})
    comps = [("model", _DECODER)]
    def card():             # 2 080 MB of weights and activation fit, 2 410 with the reserve do not
        return [DeviceState("cuda:0", capacity_mb=2200.0, budget_mb=2200.0)]
    s = _solver()
    s._classify_lifecycle = lambda _c: names
    assert s._try_single_gpu_lifecycle(comps, {"model": _DECODER}, card(), {}, None, None) is None
    monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    assert s._try_single_gpu_lifecycle(comps, {"model": _DECODER}, card(), {}, None, None) is not None


@pytest.mark.parametrize("serve", [True, False])
def test_the_single_card_rung_holds_every_resident_reserve_with_the_weights(monkeypatch, serve):
    """The decoder's 4 000 MB of weights and 1 500 MB of activation with a resident sibling's 10 000 MB and 1 000 MB: 15 500
    MB fit a 16 000 MB card; with the decoder's 2 000 MB captured step they need 17 500 and the rung declines, in serve
    and run alike. Where no step is captured, the same placement is kept."""
    dec = ComponentMemory("model", weight_bytes=4000 * _MB, activation_bytes=1500 * _MB, overhead_bytes=0,
                          sequence_graph_bytes=2000 * _MB)
    sib = ComponentMemory("vision", weight_bytes=10000 * _MB, activation_bytes=1000 * _MB, overhead_bytes=0)
    comps = [("vision", sib), ("model", dec)]
    def card():
        return [DeviceState("cuda:0", capacity_mb=16000.0, budget_mb=16000.0)]
    s = _solver()
    s._serve_mode, s._needs_kv_cache = serve, True
    s._effective_capacity_mb = lambda dev: dev.capacity_mb
    assert s._try_single_gpu(comps, dict(comps), card(), {}, None, None) is None
    monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    assert s._try_single_gpu(comps, dict(comps), card(), {}, None, None) is not None


# --- 3. torch's caching allocator, replayed: hand-made sequences, literal bytes ---

def _pool(expandable, *events):
    return reserved_bytes(events, expandable)


def test_a_freed_large_block_serves_a_later_request_it_holds():
    seq = [("alloc", "a", 16 * _MB), ("free", "a"), ("alloc", "b", 2 * _MB), ("free", "b"),
           ("alloc", "c", 44 * _MB), ("alloc", "d", 44 * _MB)]
    # fixed segments: a's 16 MiB segment serves b; c and d each take a segment of their size
    assert _pool(False, *seq) == (16 + 44 + 44) * _MB
    # expandable: one segment of 20 MiB pages: 16 -> 20, c grows the free tail to 60, d to 100
    assert _pool(True, *seq) == 100 * _MB


def test_fixed_segments_round_by_their_class():
    assert _pool(False, ("alloc", "a", 4 * _MB)) == 20 * _MB                       # 1-10 MiB: a 20 MiB segment
    assert _pool(False, ("alloc", "a", 4 * _MB), ("alloc", "b", 4 * _MB)) == 20 * _MB    # its rest serves the next
    assert _pool(False, ("alloc", "a", 11 * _MB + 1)) == 12 * _MB                  # from 10 MiB: 2 MiB rounding
    assert _pool(False, ("alloc", "a", 600), ("alloc", "b", 600)) == 2 * _MB        # small: one 2 MiB segment
    assert _pool(False, ("alloc", "a", _MB), ("alloc", "b", _MB + 512)) == 22 * _MB  # 1 MiB is small, past it large
    # a large block's rest under 1 MiB serves no large request: the 20 MiB segment held by 19.5 MiB serves no other
    assert _pool(False, ("alloc", "a", 19 * _MB + 512 * _KB), ("alloc", "b", 2 * _MB)) == 40 * _MB


def test_a_fixed_large_block_keeps_a_rest_of_1_mib_or_less_and_frees_it_with_itself():
    """torch's shouldSplit: a fixed segment's large block is split only where its rest exceeds 1 MiB. d (3.5 MiB) takes
    b's freed 4 MiB block whole; c's freed 12 MiB then merges with nothing, and e (12.25 MiB) needs a 14 MiB segment."""
    seq = [("alloc", "a", 4 * _MB), ("alloc", "b", 4 * _MB), ("alloc", "c", 12 * _MB), ("free", "b"),
           ("alloc", "d", 3 * _MB + 512 * _KB), ("free", "c"), ("alloc", "e", 12 * _MB + 256 * _KB)]
    assert _pool(False, *seq) == (20 + 14) * _MB
    # a rest past 1 MiB is split off and serves the next request in the same segment
    assert _pool(False, ("alloc", "a", 4 * _MB), ("alloc", "b", 2 * _MB), ("free", "a"), ("alloc", "c", 2 * _MB),
                 ("alloc", "d", 2 * _MB)) == 20 * _MB


def test_expandable_segments_map_pages_and_grow_their_free_tail():
    assert _pool(True, ("alloc", "a", 600)) == 2 * _MB
    assert _pool(True, ("alloc", "a", 4 * _MB), ("alloc", "b", 17 * _MB)) == 40 * _MB    # b past a's page
    # a held last block: the next request is mapped after it, whole pages
    assert _pool(True, ("alloc", "a", 20 * _MB), ("alloc", "b", 1 * _MB + 512)) == 40 * _MB
    # a block's rest is split off: free at the segment's end, the next growth starts in it (19.5 + 20.5: 40 MiB, where
    # a rest kept in the block would put b on fresh pages, 60)
    assert _pool(True, ("alloc", "a", 19 * _MB + 512 * _KB), ("alloc", "b", 20 * _MB + 512 * _KB)) == 40 * _MB
    # nothing goes back: what was reserved at the peak stays reserved after every free
    assert _pool(True, ("alloc", "a", 30 * _MB), ("free", "a"), ("alloc", "b", 2 * _MB)) == 40 * _MB


def test_a_freed_block_merges_with_its_free_neighbours():
    pool = CachingPool(expandable=False)
    for key in "abc":
        pool.alloc(key, 4 * _MB)              # three blocks of one 20 MiB segment, 8 MiB free after them
    pool.free("a")
    pool.free("b")                            # a and b merge: 8 MiB at the segment's head
    pool.alloc("d", 8 * _MB)
    assert pool.reserved == 20 * _MB
    pool.alloc("e", 8 * _MB + 512)            # neither 8 MiB hole holds it: a new segment
    assert pool.reserved == 40 * _MB


@pytest.mark.parametrize("settings, expected", [("expandable_segments:True", True), ("expandable_segments:False", False),
                                                (None, False), ("pinned_use_cuda_host_register:True,expandable_segments:true", True),
                                                ("backend:native,per_process_memory_fraction:0.9", False)])
def test_the_allocator_settings_say_whether_segments_expand(settings, expected):
    assert expandable_segments(settings) is expected


@pytest.mark.parametrize("settings, refused", [("max_split_size_mb:128,expandable_segments:true", "max_split_size_mb:128"),
                                               ("roundup_power2_divisions:1", "roundup_power2_divisions:1"),
                                               ("garbage_collection_threshold:0.6", "garbage_collection_threshold:0.6"),
                                               ("backend:cudaMallocAsync", "backend:cudaMallocAsync")])
def test_an_allocator_setting_the_replay_does_not_model_is_refused_by_name(settings, refused):
    with pytest.raises(ValueError, match=f"ZERO FALLBACK: the caching allocator setting {refused} changes the blocks a "
                                         f"pool reserves"):
        expandable_segments(settings)


# --- 4. the captured step's sequence, from the graph ---

H, F = 1024, 2816                          # a feed-forward projection: its fp32 weight copy is 11 MiB


def _t(shape, dtype="float16", **kw):
    return {"shape": shape, "dtype": dtype, **kw}


def _op(kind, inputs, outputs):
    return {"op_type": kind, "input_tensor_ids": inputs, "output_tensor_ids": outputs, "attributes": {"args": []}}


def _step_graph(attention=False):
    """x [1, 1, H] -> mm(x, W^T) under the fp32 wrapper (its operands copied to fp32, the weight's transpose strided)
    -> silu -> the output; with `attention`, an eager attention reads the mm's output between the two."""
    t = {"input::x": _t([1, H], is_input=True), "param::w": _t([F, H], is_parameter=True),
         "wt": _t([H, F]), "y": _t([1, F], "float32"), "o": _t([1, F]), "a": _t([1, F])}
    ops = {"aten.t::0": _op("aten::t", ["param::w"], ["wt"]),
           "aten.mm::0": _op("aten::mm", ["input::x", "wt"], ["y"])}
    if attention:
        ops["aten.scaled_dot_product_attention::0"] = _op("aten::scaled_dot_product_attention", ["y", "y", "y"], ["a"])
    ops["aten.silu::0"] = _op("aten::silu", ["y"], ["o"])
    outputs = ["o", "a"] if attention else ["o"]
    return {"tensors": t, "ops": ops, "execution_order": list(ops), "input_tensor_ids": ["input::x"],
            "output_tensor_ids": outputs}


def _widths(graph):
    w = ExecutedWidths({tid: (4 if meta["dtype"] == "float32" else 2) for tid, meta in graph["tensors"].items()})
    w.casts = {"aten.mm::0": [("input::x", 4), ("wt", 4)]}       # `_make_fp32_wrapper`: every float operand to fp32
    return w


def _events(graph):
    return cgr.step_events(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), _widths(graph))


def test_the_step_sequence_is_its_ops_allocations_a_strided_copy_twice_and_no_view():
    pool, side, copies, nodes = _events(_step_graph())
    assert nodes == 3                                                  # t, mm, silu: one node each
    weight = F * H * 4
    assert pool == side == [
        ("alloc", ("copy", "aten.mm::0", 0), H * 4),                  # x to fp32
        ("alloc", ("copy", "aten.mm::0", 1), weight),                 # W^T to fp32, strided as its view
        ("alloc", ("dense", "aten.mm::0", 1), weight),                # ... then contiguous, both held a moment
        ("free", ("copy", "aten.mm::0", 1)),
        ("alloc", "y", F * 4),
        ("free", ("copy", "aten.mm::0", 0)), ("free", ("dense", "aten.mm::0", 1)),
        ("alloc", "o", F * 2),                                         # the transpose allocated nothing
        ("free", "y"),                                                 # o is handed to the caller: held
    ]
    # expandable: the two 11 MiB copies map two 20 MiB pages, the small tensors one 2 MiB page; fixed: two 12 MiB
    # segments and a 2 MiB one
    assert reserved_bytes(pool, True) == 42 * _MB and reserved_bytes(pool, False) == 26 * _MB
    assert copies == [("alloc", ("input", 0, "input::x"), H * 2)]        # the graph input, the weight never


def test_a_strided_fp32_operand_the_fp32_wrapper_keeps_at_its_width_is_copied_contiguous_while_the_op_runs():
    """An fp32 weight: the fp32 wrapper casts only x, and still makes W^T contiguous (`ExecutedWidths.layout`). The
    copy is allocated with the op and freed as it returns; x, contiguous, is read as it is."""
    graph = _step_graph()
    graph["tensors"]["param::w"]["dtype"] = graph["tensors"]["wt"]["dtype"] = "float32"
    w = _widths(graph)
    w.casts = {"aten.mm::0": [("input::x", 4)]}
    w.layout = {"aten.mm::0": ["wt", "input::x"]}
    pool, side, _, _ = cgr.step_events(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), w)
    assert pool == side == [
        ("alloc", ("layout", "aten.mm::0", "wt"), F * H * 4),          # W^T made contiguous, at fp32
        ("alloc", ("copy", "aten.mm::0", 0), H * 4),                  # x to fp32
        ("alloc", "y", F * 4),
        ("free", ("layout", "aten.mm::0", "wt")), ("free", ("copy", "aten.mm::0", 0)),
        ("alloc", "o", F * 2),
        ("free", "y"),
    ]


def _call(*args, **named):
    """A view's attributes as the graph writes its call: the input tensor, then its arguments as scalars or lists (a
    dict, a symbol, as it is)."""
    def wrap(v):
        return v if isinstance(v, dict) else {"type": "list" if isinstance(v, list) else "scalar", "value": v}
    return {"args": [{"type": "tensor", "tensor_id": "in"}, *map(wrap, args)], "kwargs": {}, **named}


@pytest.mark.parametrize("kind, attrs, src, out, strided, real", [
    ("aten::slice", _call(1, 0, 8, 2, dim=1, start=0, end=8), [2, 8], [2, 4], True, lambda x: x[:, 0:8:2]),
    ("aten::slice", {"dim": 0, "step": 2}, [8, 4], [4, 4], True, lambda x: x[0:8:2]),
    ("aten::slice", _call(0, 0, 4), [8, 4], [4, 4], False, lambda x: x[:4]),      # leading rows: one block
    ("aten::slice", {"dim": 1}, [2, 8], [2, 4], True, lambda x: x[:, :4]),          # a part of each row
    ("aten::slice", {"dim": 1}, [1, 8], [1, 4], False, lambda x: x[:, :4]),         # one row: dense
    ("aten::slice", {"dim": -1}, [2, 8], [2, 8], False, lambda x: x[..., :8]),      # the whole dimension
    ("aten::narrow", _call(1, 0, 3), [2, 8], [2, 3], True, lambda x: x.narrow(1, 0, 3)),
    ("aten::split", _call(512, -1), [4, 1024], [4, 512], True, lambda x: x.split(512, -1)[0]),
    ("aten::chunk", {"dim": 0}, [4, 1024], [2, 1024], False, lambda x: x.chunk(2, 0)[0]),
    ("aten::select", {"dim": 1}, [2, 8, 4], [2, 4], True, lambda x: x.select(1, 0)),
    ("aten::select", _call(0, 0), [2, 8, 4], [8, 4], False, lambda x: x.select(0, 0)),
    ("aten::unbind", {}, [3, 4], [4], False, lambda x: x.unbind(0)[0]),
    ("aten::expand", {}, [1, 4], [3, 4], True, lambda x: x.expand(3, 4)),         # stride 0 along the widened dim
    ("aten::expand", {}, [3, 4], [3, 4], False, lambda x: x.expand(3, 4)),
    ("aten::broadcast_to", {}, [4], [2, 4], True, lambda x: x.broadcast_to(2, 4)),
    ("aten::as_strided", {"stride": [4, 1]}, [16], [4, 4], False, lambda x: x.as_strided([4, 4], [4, 1])),
    ("aten::as_strided", _call([4, 4], [1, 4]), [16], [4, 4], True, lambda x: x.as_strided([4, 4], [1, 4])),
    ("aten::transpose", _call(0, 0), [2, 8], [2, 8], False, lambda x: x.transpose(0, 0)),     # swaps nothing
    ("aten::transpose", _call(1, 2, dim0=1, dim1=2), [1, 23, 32, 64], [1, 32, 23, 64], True,
     lambda x: x.transpose(1, 2)),
    ("aten::transpose", _call(1, 2), [2, 1, 1, 4], [2, 1, 1, 4], False, lambda x: x.transpose(1, 2)),  # two 1s
    ("aten::transpose", {"dim0": 0, "dim1": 1}, [1, 8], [8, 1], False, lambda x: x.transpose(0, 1)),
    ("aten::permute", _call([0, 2, 1]), [2, 1, 4], [2, 4, 1], False, lambda x: x.permute(0, 2, 1)),
    ("aten::permute", _call([0, 2, 1]), [2, 3, 4], [2, 4, 3], True, lambda x: x.permute(0, 2, 1)),
    ("aten::t", {"args": []}, [2, 8], [8, 2], True, lambda x: x.t()),
    ("aten::t", {"args": []}, [1, 8], [8, 1], False, lambda x: x.t()),
    ("aten::view", {}, [2, 8], [16], False, lambda x: x.view(16)),
])
def test_a_view_is_strided_as_torch_reads_its_layout(kind, attrs, src, out, strided, real):
    """The reserve copies an fp32 operand the fp32 wrapper makes contiguous only where it reaches the op strided: each
    view's strides are the ones torch gives (checked against a real tensor here), its arguments read where the graph
    writes the call (`args`, then the named attributes); its layout kind is the one torch's cast reads (a permuted
    layout kept by `.float()`, a row-major one compacted)."""
    import torch
    strides = cgr._view_strides("u", {"op_type": kind, "attributes": attrs}, src, cgr._dense(src), out)
    layout = cgr._layout_kind(out, strides)
    view = real(torch.zeros(src, dtype=torch.float16))       # half: its `.float()` is a real cast
    assert list(view.shape) == out and view.is_contiguous() is not strided and (layout is not None) is strided
    assert [st for n, st in zip(out, strides) if n != 1] == [st for n, st in zip(out, view.stride()) if n != 1]
    if strided:
        assert view.float().is_contiguous() is (layout == "compacted")



def _keyed(**named):
    """A view's attributes as the graph writes a call whose arguments are passed by keyword: the input tensor alone in
    `args`, every argument in `kwargs`."""
    return {"args": [{"type": "tensor", "tensor_id": "in"}],
            "kwargs": {k: {"type": "list" if isinstance(v, list) else "scalar", "value": v} for k, v in named.items()}}


@pytest.mark.parametrize("kind, attrs, src, out, real", [
    ("aten::slice", _keyed(dim=1, start=0, end=8, step=2), [2, 8], [2, 4], lambda x: x[:, 0:8:2]),
    ("aten::transpose", _keyed(dim0=0, dim1=1), [2, 8], [8, 2], lambda x: x.transpose(0, 1)),
    ("aten::permute", _keyed(dims=[1, 0]), [2, 8], [8, 2], lambda x: x.permute(1, 0)),
    ("aten::select", _keyed(dim=1, index=0), [2, 8, 4], [2, 4], lambda x: x.select(1, 0)),
])
def test_a_view_whose_arguments_the_graph_records_by_keyword_is_read_at_them(kind, attrs, src, out, real):
    """A recorded call may hold its view arguments in `kwargs` rather than in `args`: the strides are the ones torch
    gives for those arguments, never the schema default's (a slice read at dim 0 and step 1 would be dense) and never
    a refusal of a transpose whose dims sit in `kwargs`."""
    import torch
    strides = cgr._view_strides("u", {"op_type": kind, "attributes": attrs}, src, cgr._dense(src), out)
    view = real(torch.zeros(src, dtype=torch.float16))
    assert list(view.shape) == out and not view.is_contiguous() and cgr._layout_kind(out, strides) is not None
    assert [st for n, st in zip(out, strides) if n != 1] == [st for n, st in zip(out, view.stride()) if n != 1]


def test_a_split_reads_its_dim_at_its_own_slot_past_the_split_size():
    """`aten::split(self, split_size, dim)`: the dim sits in the third slot. A split on dim 1 whose split size is a
    symbol of the request is priced (its pieces keep the input's strides); one whose dim itself is a symbol is
    refused by name, as its layout is not settled."""
    import torch
    size = {"type": "symbol", "id": "s3"}
    strides = cgr._view_strides("u", {"op_type": "aten::split", "attributes": _call(size, 1)}, [4, 1024],
                                cgr._dense([4, 1024]), [4, 512])
    assert strides == list(torch.zeros(4, 1024).split(512, 1)[0].stride())
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: the captured step's view u \(aten::split\) has the dim"):
        cgr._view_strides("u", {"op_type": "aten::split", "attributes": _call(512, size)}, [4, 1024],
                          cgr._dense([4, 1024]), [4, 512])

def _chain(src, views):
    """Each view of the chain applied to the strides of the last (`_view_strides`): (its shape, its strides)."""
    shape, strides = list(src), cgr._dense(src)
    for kind, attrs, out in views:
        strides = cgr._view_strides("u", {"op_type": kind, "attributes": attrs}, shape, strides, out)
        shape = list(out)
    return shape, strides


@pytest.mark.parametrize("src, views, real, layout", [
    ([2, 8], [("aten::transpose", _call(0, 1), [8, 2]), ("aten::transpose", _call(0, 1), [2, 8])],
     lambda x: x.transpose(0, 1).transpose(0, 1), None),                      # transposed back: dense again
    ([2, 8], [("aten::t", {"args": []}, [8, 2]), ("aten::t", {"args": []}, [2, 8])], lambda x: x.t().t(), None),
    ([2, 4, 8], [("aten::permute", _call([2, 0, 1]), [8, 2, 4]), ("aten::permute", _call([1, 2, 0]), [2, 4, 8])],
     lambda x: x.permute(2, 0, 1).permute(1, 2, 0), None),
    ([2, 8], [("aten::slice", _call(1, 0, 8, 2), [2, 4]), ("aten::transpose", _call(0, 1), [4, 2])],
     lambda x: x[:, ::2].transpose(0, 1), "permuted"),                       # its cast keeps the column order
    ([2, 8], [("aten::transpose", _call(0, 1), [8, 2]), ("aten::slice", _call(0, 0, 4), [4, 2])],
     lambda x: x.transpose(0, 1)[:4], "permuted"),                             # leading rows of W^T: no gap
    ([2, 8], [("aten::transpose", _call(0, 1), [8, 2]), ("aten::unsqueeze", _call(0), [1, 8, 2])],
     lambda x: x.transpose(0, 1).unsqueeze(0), "permuted"),
    ([2, 8], [("aten::slice", _call(1, 0, 4), [2, 4]), ("aten::select", _call(0, 1), [4])], lambda x: x[:, :4].select(0, 1),
     None),                                                                     # one row of a part: dense again
    ([2, 8], [("aten::expand", {}, [3, 2, 8]), ("aten::select", _call(0, 0), [2, 8])],
     lambda x: x.expand(3, 2, 8).select(0, 0), None),
    ([2, 8], [("aten::transpose", _call(0, 1), [8, 2]), ("aten::view", {}, [16])], None, "permuted"),   # not followed
])
def test_a_chain_of_views_is_read_at_the_strides_its_last_view_gives(src, views, real, layout):
    """A view's layout is its chain's: a later view that gives a dense layout back is read dense (no copy priced), a
    stepped slice transposed is still copied twice, its cast keeping the transposed order. A strided input regrouped by a reshape is not followed: it reads
    "permuted", the larger price (torch refuses that view, a reshape copies)."""
    import torch
    shape, strides = _chain(src, views)
    assert cgr._layout_kind(shape, strides) == layout
    if real is not None:
        v = real(torch.zeros(src, dtype=torch.float16))
        assert list(v.shape) == shape and v.is_contiguous() is (layout is None)
        assert [st for n, st in zip(shape, strides) if n != 1] == [st for n, st in zip(shape, v.stride()) if n != 1]
        if layout:
            assert v.float().is_contiguous() is (layout == "compacted")


def test_a_view_whose_layout_its_attributes_do_not_settle_is_refused_by_name():
    with pytest.raises(RuntimeError, match=r"ZERO FALLBACK: the captured step's view u \(aten::slice\) has the step "
                                           r"\{'type': 'symbol'"):
        cgr._view_strides("u", {"op_type": "aten::slice", "attributes": {"dim": 0, "step": {"type": "symbol"}}},
                          [8, 4], [4, 1], [4, 4])
    with pytest.raises(RuntimeError, match=r"\(aten::slice\) has the step \{'type': 'symbol', 'id': 's0'"):
        cgr._view_strides("u", {"op_type": "aten::slice", "attributes": _call(0, 0, 4, {"type": "symbol", "id": "s0"})},
                          [8, 4], [4, 1], [4, 4])
    with pytest.raises(RuntimeError, match=r"\(aten::as_strided\) has the stride None, not a number"):
        cgr._view_strides("u", {"op_type": "aten::as_strided", "attributes": {}}, [16], [1], [4, 4])
    with pytest.raises(RuntimeError, match=r"\(aten::transpose\) has the dim0 None, not a number"):
        cgr._view_strides("u", {"op_type": "aten::transpose", "attributes": {"args": []}}, [2, 8], [8, 1], [8, 2])


@pytest.mark.parametrize("kind, attrs, wide, copied", [
    ("aten::slice", _call(1, 0, 2 * F, 2, dim=1, start=0, end=2 * F), [H, 2 * F], True),    # the step in `args` alone
    ("aten::slice", _call(0, 0, H, dim=0, start=0, end=H), [2 * H, F], False),
    ("aten::transpose", _call(0, 0), [H, F], False),
])
def test_an_fp32_operand_a_view_makes_strided_is_copied_contiguous_and_a_dense_one_is_read_as_it_is(
        kind, attrs, wide, copied):
    """x [1, H] @ W' [H, F], W' a view of an fp32 weight under the fp32 wrapper: the step prices the contiguous copy
    `ExecutedWidths.layout` makes of W' where the view, read from the graph's call, leaves it strided, and none where
    it is dense."""
    t = {"input::x": _t([1, H], is_input=True), "param::w": _t(wide, "float32", is_parameter=True),
         "wv": _t([H, F], "float32"), "y": _t([1, F], "float32"), "o": _t([1, F])}
    ops = {"aten.view::0": {**_op(kind, ["param::w"], ["wv"]), "attributes": attrs},
           "aten.mm::0": _op("aten::mm", ["input::x", "wv"], ["y"]), "aten.silu::0": _op("aten::silu", ["y"], ["o"])}
    graph = {"tensors": t, "ops": ops, "execution_order": list(ops), "input_tensor_ids": ["input::x"],
             "output_tensor_ids": ["o"]}
    w = ExecutedWidths({tid: (4 if meta["dtype"] == "float32" else 2) for tid, meta in t.items()})
    w.casts, w.layout = {"aten.mm::0": [("input::x", 4)]}, {"aten.mm::0": ["wv", "input::x"]}
    pool, _, _, _ = cgr.step_events(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), w)
    layout = [e for e in pool if e[0] == "alloc" and e[1][0] == "layout"]
    assert layout == ([("alloc", ("layout", "aten.mm::0", "wv"), H * F * 4)] if copied else [])


@pytest.mark.parametrize("views, priced", [
    ([("aten::slice", _call(1, 0, 2 * F, 2), [H, F])], ["copy"]),                       # compacted by its cast
    ([("aten::transpose", _call(0, 1), [H, F])], ["copy", "dense"]),                    # the cast keeps W^T's order
    ([("aten::transpose", _call(0, 1), [2 * F, H]), ("aten::transpose", _call(0, 1), [H, 2 * F]),
      ("aten::slice", _call(1, 0, 2 * F, 2), [H, F])], ["copy"]),                        # transposed back, then stepped
])
def test_a_half_operand_is_copied_once_where_its_cast_compacts_it_and_twice_where_it_keeps_a_permuted_order(
        views, priced):
    """x [1, H] @ W' [H, F], W' a view chain of an fp16 weight cast to fp32 by the wrapper (`a.float().contiguous()`):
    the cast of a row-major strided W' is contiguous, one allocation; a transposed one keeps its order and is copied
    again. The chain is read whole: a transpose undone is no transpose."""
    src = [H, 2 * F] if views[0][0] == "aten::slice" else ([F, H] if len(views) == 1 else [H, 2 * F])
    t = {"input::x": _t([1, H], is_input=True), "param::w": _t(src, is_parameter=True), "y": _t([1, F], "float32"),
         "o": _t([1, F])}
    ops, prev = {}, "param::w"
    for i, (kind, attrs, out) in enumerate(views):
        tid = f"v{i}"
        t[tid] = _t(out)
        ops[f"aten.view::{i}"] = {**_op(kind, [prev], [tid]), "attributes": attrs}
        prev = tid
    ops["aten.mm::0"] = _op("aten::mm", ["input::x", prev], ["y"])
    ops["aten.silu::0"] = _op("aten::silu", ["y"], ["o"])
    graph = {"tensors": t, "ops": ops, "execution_order": list(ops), "input_tensor_ids": ["input::x"],
             "output_tensor_ids": ["o"]}
    w = ExecutedWidths({tid: (4 if meta["dtype"] == "float32" else 2) for tid, meta in t.items()})
    w.casts = {"aten.mm::0": [("input::x", 4), (prev, 4)]}
    pool, _, _, _ = cgr.step_events(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), w)
    assert [e[1][0] for e in pool if e[0] == "alloc" and isinstance(e[1], tuple) and e[1][2] == 1] == priced


def _fp32_view_chain_step(views, src):
    """x [1, H] @ V, V the last view of a chain on an fp32 weight `src`, the fp32 wrapper's layout list naming it: the
    step's allocations."""
    t = {"input::x": _t([1, H], is_input=True), "param::w": _t(src, "float32", is_parameter=True),
         "y": _t([1, F], "float32"), "o": _t([1, F])}
    ops, prev = {}, "param::w"
    for i, (kind, attrs, out) in enumerate(views):
        t[f"v{i}"] = _t(out, "float32")
        ops[f"aten.view::{i}"] = {**_op(kind, [prev], [f"v{i}"]), "attributes": attrs}
        prev = f"v{i}"
    ops["aten.mm::0"] = _op("aten::mm", ["input::x", prev], ["y"])
    ops["aten.silu::0"] = _op("aten::silu", ["y"], ["o"])
    graph = {"tensors": t, "ops": ops, "execution_order": list(ops), "input_tensor_ids": ["input::x"],
             "output_tensor_ids": ["o"]}
    w = ExecutedWidths({tid: (4 if meta["dtype"] == "float32" else 2) for tid, meta in t.items()})
    w.casts, w.layout = {"aten.mm::0": [("input::x", 4)]}, {"aten.mm::0": [prev, "input::x"]}
    pool, _, _, _ = cgr.step_events(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), w)
    return [e for e in pool if e[0] == "alloc" and isinstance(e[1], tuple) and e[1][0] == "layout"]


def test_a_transpose_undone_by_a_second_one_is_read_contiguous_and_copied_nowhere():
    """`W.t().t()` of a contiguous fp32 weight is W: the wrapper reads it as it is, no layout copy priced; one `t()` is
    copied contiguous."""
    t = ("aten::t", {"args": []})
    assert _fp32_view_chain_step([(*t, [F, H]), (*t, [H, F])], [H, F]) == []
    assert _fp32_view_chain_step([(*t, [H, F])], [F, H]) == [("alloc", ("layout", "aten.mm::0", "v0"), H * F * 4)]


def test_a_view_whose_arguments_do_not_settle_its_layout_is_refused_after_a_strided_view_too():
    """A stepped slice whose step is a symbol, read after a transpose and after a regrouping view whose strides are
    not followed: refused by name in both, never priced from the strided input's flag alone."""
    step = _call(1, 0, 2 * F, {"type": "symbol", "id": "s9"})
    for views, src in ([("aten::t", {"args": []}, [H, 2 * F]), ("aten::slice", step, [H, F])], [2 * F, H]), \
                      ([("aten::t", {"args": []}, [H, 2 * F]), ("aten::view", {}, [2 * H, F]),
                        ("aten::slice", step, [2 * H, F // 2])], [2 * F, H]):
        with pytest.raises(RuntimeError, match=r"view aten.view::\d \(aten::slice\) has the step \{'type': 'symbol'"):
            _fp32_view_chain_step(views, src)


def test_each_segment_copies_what_it_reads_from_outside_the_captured_ops_and_keeps_it():
    """After the eager attention, segment 1 reads the attention's output and the graph's input again: each is copied
    into a buffer of that segment (`SequenceGraph._capture_segment`), none freed; y, segment 0's output, is the
    graph's own and is not copied."""
    graph = _step_graph(attention=True)
    graph["tensors"]["m"] = _t([1, F])
    graph["ops"]["aten.mul::0"] = _op("aten::mul", ["a", "input::x"], ["m"])
    graph["execution_order"].append("aten.mul::0")
    _, _, copies, nodes = _events(graph)
    assert nodes == 4
    assert copies == [("alloc", ("input", 0, "input::x"), H * 2), ("alloc", ("input", 1, "a"), F * 2),
                      ("alloc", ("input", 1, "input::x"), H * 2)]


def test_a_tensor_an_eager_op_reads_is_held_by_the_pool_and_dropped_by_the_warm_up_at_its_segment_end():
    pool, side, _, nodes = _events(_step_graph(attention=True))
    assert nodes == 3, "the eager attention is no node of a graph"
    assert not any(e[1] == "a" for e in pool + side), "the eager attention's output is no graph tensor"
    assert ("free", "y") not in pool, "read past its segment: the graph holds it"
    # the warm-up's y is replaced by the capture's before the next segment warms up
    assert side[side.index(("alloc", "y", F * 4)) + 1:] == [
        ("free", ("copy", "aten.mm::0", 0)), ("free", ("dense", "aten.mm::0", 1)),
        ("free", "y"),                                                 # segment 0 ends at the eager attention
        ("alloc", "o", F * 2)]


def test_a_fused_moe_op_runs_eagerly_and_allocates_nothing_in_the_pool():
    graph = _step_graph()
    graph["ops"]["aten.mm::0"]["op_type"] = "custom::moe_fused"      # the mm as the fused MoE the executed graph runs
    pool, _, _, nodes = _events(graph)
    assert pool == [("alloc", "o", F * 2)] and nodes == 2


def test_the_eager_rule_reads_the_engines_tables():
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import INTERCEPTED_OPS
    eager = cgr.eager_rule()
    assert eager("u", {"op_type": "custom::moe_fused"}, set())                   # routes on the host
    assert all(eager("u", {"op_type": kind}, set()) for kind in INTERCEPTED_OPS)
    assert eager("u", {"op_type": "aten::item"}, set()) and eager("u", {"op_type": "aten::randn"}, set())
    assert eager("u", {"op_type": "aten::index_put_", "input_tensor_ids": ["cache"]}, set())
    assert not eager("u", {"op_type": "aten::index_put_", "input_tensor_ids": ["mine"]}, {"mine"})
    assert not eager("u", {"op_type": "aten::mm", "input_tensor_ids": ["x"]}, set())


# --- 5. the price: the two pools and the driver's measured memory ---

def _priced(monkeypatch, driver_mb=None, node_kb=None, settings=None, prof=None, mode="compiled", is_decode=True):
    from neurobrix.pytorch.prism import attention_scratch
    memory = {"compiled_allocator_settings": "expandable_segments:True"}
    if driver_mb is not None:
        memory[cgr.DRIVER_BASE_KEY] = driver_mb
    if node_kb is not None:
        memory[cgr.DRIVER_NODE_KEY] = node_kb
    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda device: dict(memory))
    if settings is not None:
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", settings)
    graph = _step_graph()
    return cgr.decode_reserve(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), is_decode,
                              prof or profile(V100_16GB), mode, _widths(graph))


def test_an_unmeasured_driver_is_not_priced_and_the_plan_says_so(monkeypatch):
    price = _priced(monkeypatch)
    assert (price.pool_bytes, price.warm_up_bytes, price.input_copy_bytes, price.driver_bytes) == (
        42 * _MB, 42 * _MB, 2 * _MB, None)
    assert price.total_bytes == 86 * _MB and price.unmeasured_on == ("nvidia/volta",)
    assert ("memory.compiled_sequence_graph_driver_mb and memory.compiled_sequence_graph_driver_kb_per_node are "
            "unmeasured on nvidia/volta") in price.note
    assert ("pool 42 MiB, the warm-up stream's blocks 42 MiB and its segments' input copies 2 MiB (expandable "
            "segments)") in price.note


def test_a_profile_holding_the_base_alone_is_not_priced_and_says_the_key_it_lacks(monkeypatch):
    """A profile measured before the driver's memory had a cost per node: its base alone prices nothing (the
    first --compiled launch measures the probe again, `hardware_facts.measurements_owed`)."""
    price = _priced(monkeypatch, driver_mb=22)
    assert price.driver_bytes is None and price.total_bytes == 86 * _MB
    assert "memory.compiled_sequence_graph_driver_kb_per_node is unmeasured on nvidia/volta" in price.note
    assert "memory.compiled_sequence_graph_driver_mb " not in price.note


def test_a_measured_driver_is_its_base_and_its_cost_per_captured_node_beside_the_pools(monkeypatch):
    """The step captures 3 ops (t, mm, silu): 22 MiB + 3 x 64 KiB = 22.1875 MiB. Red: the base alone (22 MiB), the
    nodes left out of the note, a view not counted (2 nodes: 22.125 MiB)."""
    price = _priced(monkeypatch, driver_mb=22, node_kb=64)
    assert price.driver_bytes == 22 * _MB + 3 * 64 * _KB
    assert price.total_bytes == (42 + 42 + 2 + 22) * _MB + 3 * 64 * _KB
    assert "the driver's graph memory 22 MiB (22 MiB + 64 KiB x 3 captured nodes), measured on nvidia/volta" in price.note


@pytest.mark.parametrize("base_mb, node_kb, nodes, priced", [
    (22, 64, 1939, 22 * _MB + 1939 * 64 * _KB),      # TinyLlama-1.1B's decode step on a V100: 143.2 MiB
    (22, 64, 2091, 22 * _MB + 2091 * 64 * _KB),      # granite-3.1-1b-a400m's: 152.7 MiB
    (22, 0, 5000, 22 * _MB),                          # a driver whose graphs cost nothing per node
    (0, 0.5, 3, 1536),                               # a fraction of a KiB a node, rounded up to the byte
    (22, None, 10, None), (None, 64, 10, None),       # either key unmeasured: not priced
])
def test_the_driver_rule_is_base_plus_cost_per_node_times_nodes(base_mb, node_kb, nodes, priced):
    memory = {k: v for k, v in ((cgr.DRIVER_BASE_KEY, base_mb), (cgr.DRIVER_NODE_KEY, node_kb)) if v is not None}
    assert cgr.driver_bytes(memory, nodes) == priced


def test_the_operators_allocator_settings_win_over_the_vendor_files(monkeypatch):
    price = _priced(monkeypatch, settings="expandable_segments:False")
    assert price.total_bytes == (2 * 26 + 2) * _MB and "(fixed segments)" in price.note


def test_the_step_is_priced_on_each_card_model_and_the_largest_price_kept(monkeypatch):
    """A profile of a 16 GB volta and an 80 GB ampere: the decoder is placed after it is priced, on either. The
    ampere's driver costs more per node; reading the smaller card's vendor file alone priced the volta's 108 MiB."""
    from neurobrix.pytorch.prism import attention_scratch
    driver = {"volta": (22, 64), "ampere": (40, 128)}
    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda d: {
        "compiled_allocator_settings": "expandable_segments:True", cgr.DRIVER_BASE_KEY: driver[d.architecture][0],
        cgr.DRIVER_NODE_KEY: driver[d.architecture][1]})
    cards = SimpleNamespace(devices=[
        SimpleNamespace(get_device_string=lambda: "cuda:0", memory_mb=16384, brand="nvidia", architecture="volta"),
        SimpleNamespace(get_device_string=lambda: "cuda:1", memory_mb=81920, brand="nvidia", architecture="ampere")])
    graph = _step_graph()
    price = cgr.decode_reserve(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), True, cards,
                               "compiled", _widths(graph))
    assert price.driver_bytes == 40 * _MB + 3 * 128 * _KB
    assert price.total_bytes == (42 + 42 + 2 + 40) * _MB + 3 * 128 * _KB
    assert "measured on nvidia/ampere" in price.note
    assert "the largest of its card models' prices (nvidia/volta 108 MiB, nvidia/ampere 126 MiB)" in price.note


def test_a_card_model_whose_driver_share_is_unmeasured_is_named_beside_the_largest_price(monkeypatch):
    """The volta measured, the ampere not: the volta's price is the largest, and the note names the ampere's price as
    lacking its driver share, so the largest is not read as a bound over it."""
    from neurobrix.pytorch.prism import attention_scratch
    driver = {"volta": {cgr.DRIVER_BASE_KEY: 22, cgr.DRIVER_NODE_KEY: 64}, "ampere": {}}
    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda d: {
        "compiled_allocator_settings": "expandable_segments:True", **driver[d.architecture]})
    cards = SimpleNamespace(devices=[
        SimpleNamespace(get_device_string=lambda: "cuda:0", memory_mb=16384, brand="nvidia", architecture="volta"),
        SimpleNamespace(get_device_string=lambda: "cuda:1", memory_mb=81920, brand="nvidia", architecture="ampere")])
    graph = _step_graph()
    price = cgr.decode_reserve(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23), True, cards,
                               "compiled", _widths(graph))
    assert price.driver_bytes == 22 * _MB + 3 * 64 * _KB
    assert "(nvidia/volta 108 MiB, nvidia/ampere 86 MiB (driver unmeasured))" in price.note, price.note
    assert price.unmeasured_on == ("nvidia/ampere",)


def test_a_fit_holding_a_reserve_short_of_its_driver_share_is_stated_as_no_bound_in_the_plan(tmp_path):
    """The gates keep the reserve's fit (the share is measured at the first --compiled launch, before its plan); the
    plan carries the card models where it lacks the driver share and states every fit holding it is no bound there."""
    m = ComponentMemory("model", weight_bytes=2000 * _MB, activation_bytes=80 * _MB, overhead_bytes=0,
                        sequence_graph_bytes=86 * _MB, sequence_graph_note="captured decode step: ...",
                        sequence_graph_unmeasured_on=("nvidia/ampere",))
    assert "driver's graph memory on nvidia/ampere, unmeasured there: no bound" in cgr.plan_fields(m)["sequence_graph_fit"]
    plan = ExecutionPlan(components={}, target_dtype="float16", total_memory_mb=m.total_mb, strategy="single_gpu",
                         component_memory={"model": m})
    plan.save(tmp_path / "plan.json")
    assert ExecutionPlan.load(tmp_path / "plan.json").component_memory["model"].sequence_graph_unmeasured_on == (
        "nvidia/ampere",)
    measured = ComponentMemory("model", weight_bytes=0, activation_bytes=0, overhead_bytes=0,
                               sequence_graph_bytes=86 * _MB, sequence_graph_note="captured decode step: ...")
    assert "sequence_graph_fit" not in cgr.plan_fields(measured)


def test_a_dimension_that_does_not_evaluate_at_the_request_is_refused_not_read_at_its_build_value():
    """x's batch is an expression of a symbol the request does not bind: the activation walk reads its build value
    (1), the captured step's allocations refuse it by name."""
    graph = _step_graph()
    graph["tensors"]["input::x"]["symbolic_shape"] = {"dims": [{"type": "symbol", "id": "s_unbound", "trace": 1}, H]}
    prof = ActivationProfiler(graph)
    symbols = prof.build_symbol_map(InputConfig(batch_size=1, seq_len=1))
    assert prof._resolve_shape(graph["tensors"]["input::x"], symbols) == [1, H]
    with pytest.raises(ValueError, match=r"ZERO FALLBACK: a dimension of input::x is an expression that does not "
                                         r"evaluate to a size at this request \(unbound symbol s_unbound\)"):
        prof.tensor_shape("input::x", symbols)


@pytest.mark.parametrize("dim, said", [("hidden_dim", "'hidden_dim' is bound by no symbol of the request"),
                                        (2.5, "2.5 is neither a size nor a symbol")])
def test_a_legacy_dimension_no_symbol_binds_is_refused_not_read_as_1(dim, said):
    """A shape without symbolic dims, its dimension a name the request does not bind (or neither an int nor a name):
    the activation walk reads 1 for it, the captured step's allocations refuse it by name."""
    graph = _step_graph()
    graph["tensors"]["input::x"].pop("symbolic_shape", None)
    graph["tensors"]["input::x"]["shape"] = [dim, H]
    prof = ActivationProfiler(graph)
    symbols = prof.build_symbol_map(InputConfig(batch_size=1, seq_len=1))
    assert prof._resolve_shape(graph["tensors"]["input::x"], symbols) == [1, H]
    with pytest.raises(ValueError, match=f"ZERO FALLBACK: a dimension of input::x .*{re.escape(said)}"):
        prof.tensor_shape("input::x", symbols)


@pytest.mark.parametrize("case", ["not the decoder", "host only", "apple silicon", "sequential", "switch"])
def test_no_reserve_where_no_step_is_captured(monkeypatch, case):
    host = SimpleNamespace(devices=[SimpleNamespace(get_device_string=lambda: "cpu", memory_mb=0)])
    kw = {"not the decoder": {"is_decode": False}, "host only": {"prof": host},
          "apple silicon": {"prof": profile(APPLE_M4_PRO)}, "sequential": {"mode": "sequential"}, "switch": {}}[case]
    if case == "switch":
        monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    price = _priced(monkeypatch, driver_mb=22, node_kb=64, **kw)
    assert price.total_bytes == 0 and price.note == ""


def test_the_gate_is_the_engines():
    assert cg.sequence_graph_refusal("cuda") == "" and cg.sequence_graph_refusal("cpu") != ""


# --- 6. on the installed decoders: the card's reserved rise ---

@pytest.mark.parametrize("model, reserved_mb, nodes", [("TinyLlama-1.1B-Chat-v1.0", 126, 1939),
                                                       ("granite-3.1-1b-a400m-instruct", 46, 2115)])
def test_compute_memory_prices_the_cards_reserved_rise_for_the_decoder_alone(monkeypatch, model, reserved_mb, nodes):
    """V100-SXM2-16GB, --compiled, 128 tokens, batch 1: torch's reserved peak rose by 204 MiB (TinyLlama) and 44 MiB
    (granite, its experts in the fused eager op) with the graphs on; the committed v100-16g profile measured no driver
    memory, so the price is the two pools and the segments' input copies (one 2 MiB page each: 206 and 46 MiB).
    TinyLlama's 204 MiB was measured while its conservative fp16 GEMMs copied every operand to a contiguous fp32
    tensor; they now read their half operands through the `.dtype` overload, and the captured step is priced without
    those copies: 126 MiB, against a reserved rise measured at 124 MiB on the same card with the copies gone (2318
    against 2194 MiB, graphs on against off, two runs each, identical bytes).
    With the driver measured at 22 MiB and 64 KiB a node, the step's captured ops (1939 and 2115) add 143 and 154
    MiB, over the 122 MiB the card held beyond torch's pool for each. granite's are counted on the graph the engine
    runs: its fusion's routing softmax, one a layer, is captured, its fused MoE op is not."""
    from tests.conftest import installed_container
    cache = installed_container(model)
    from neurobrix.nbx import NBXContainer
    from neurobrix.pytorch.prism.loader import load_profile
    container = NBXContainer.load(str(cache))
    comps = container.get_neural_components()
    request = InputConfig(batch_size=1, seq_len=23, max_tokens=128)

    def priced(mode="compiled"):
        s = PrismSolver()
        s._mode, s._model_category, s._needs_kv_cache = mode, "llm", True
        s._component_dtypes = {c.name: "float16" for c in comps}                                # bfloat16 creators, on Volta
        return s._compute_memory(container, comps, request, profile=load_profile("v100-16g"),
                                 component_dtypes=s._component_dtypes)

    on = priced()
    decoder = next(n for n, m in on.items() if m.sequence_graph_bytes)
    assert all(m.sequence_graph_bytes == 0 for n, m in on.items() if n != decoder)
    assert on[decoder].sequence_graph_bytes == reserved_mb * _MB
    assert "are unmeasured on nvidia/volta" in on[decoder].sequence_graph_note
    assert priced("sequential")[decoder].sequence_graph_bytes == 0
    monkeypatch.setenv(cg.DISABLE_SWITCH, "1")
    off = priced()
    assert off[decoder].sequence_graph_bytes == 0
    assert on[decoder].total_bytes - off[decoder].total_bytes == on[decoder].sequence_graph_bytes
    from neurobrix.pytorch.prism import attention_scratch
    measured = attention_scratch.vendor_memory
    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda device: {
        **measured(device), cgr.DRIVER_BASE_KEY: 22, cgr.DRIVER_NODE_KEY: 64})
    monkeypatch.delenv(cg.DISABLE_SWITCH)
    driven = priced()[decoder]
    assert driven.sequence_graph_bytes == reserved_mb * _MB + 22 * _MB + nodes * 64 * _KB
    assert f"(22 MiB + 64 KiB x {nodes} captured nodes), measured on nvidia/volta" in driven.sequence_graph_note


# --- 8. the kept step keys of a speculating request: one pool shared, each key's nodes and copies ---

def test_a_speculating_request_prices_every_kept_key_through_one_shared_pool(monkeypatch):
    """`--speculative ngram`: the engine keeps the one-token step and a verify step of 2..5 rows. Their captures share
    one pool and one warm-up stream: the 11 MiB fp32 copies one key frees serve the next, so the pools stay 42 MiB
    (five pools of their own: 210); each key holds its own input copies (in the one 2 MiB page here) and its own
    graphs' nodes (5 x 3), the driver's base counted once."""
    from neurobrix.pytorch.prism import attention_scratch
    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda device: {
        "compiled_allocator_settings": "expandable_segments:True", cgr.DRIVER_BASE_KEY: 22, cgr.DRIVER_NODE_KEY: 64})
    graph = _step_graph()
    price = cgr.decode_reserve(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23, speculative="ngram"),
                               True, profile(V100_16GB), "compiled", _widths(graph))
    assert (price.pool_bytes, price.warm_up_bytes, price.input_copy_bytes) == (42 * _MB, 42 * _MB, 2 * _MB)
    assert price.driver_bytes == 22 * _MB + 5 * 3 * 64 * _KB
    assert price.note.startswith("5 captured decode steps (one token and verify steps of 2, 3, 4, 5 rows, one pool "
                                 "shared): its graphs' pool 42 MiB"), price.note
    assert "64 KiB x 15 captured nodes" in price.note


def test_the_kept_keys_events_are_each_keys_own_under_its_rows():
    graph = _step_graph()
    one = _events(graph)
    per_key = cgr.kept_steps_events(
        ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23, speculative="ngram"), _widths(graph))
    rows = cg.kept_step_rows("ngram")
    assert tuple(per_key) == rows
    for r in rows:
        assert per_key[r][3] == one[3]
        for got, single in zip(per_key[r][:3], one[:3]):
            assert got == [(e[0], (r, e[1])) + tuple(e[2:]) for e in single]
    pool, _side, _copies, nodes = cgr.captured_in_order(per_key, (3, 1))
    assert nodes == 2 * one[3] and pool == per_key[3][0] + per_key[1][0]


def test_the_kept_keys_are_priced_at_the_capture_order_that_reserves_most(monkeypatch):
    """The engine captures the keys in the order the steps arrive: each key allocates a temporary of 320 KiB a row,
    keeps an output of 64 KiB a row and frees the temporary. What the shared pool reserves depends on the order, so
    the price is the largest over every order, never the ascending one alone."""
    from neurobrix.pytorch.prism import attention_scratch
    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda device: {})
    per_key = {r: ([("alloc", (r, "t"), r * 320 * _KB), ("alloc", (r, "o"), r * 64 * _KB), ("free", (r, "t"))],
                   [], [], 1) for r in cg.kept_step_rows("ngram")}
    monkeypatch.setattr(cgr, "kept_steps_events", lambda *a: per_key)
    expandable = cgr.expandable_segments(cgr.allocator_settings({}))
    reserve = {o: cgr.reserved_bytes(cgr.captured_in_order(per_key, o)[0], expandable)
               for o in itertools.permutations(per_key)}
    assert max(reserve.values()) > reserve[tuple(sorted(per_key))], "the case must make the order matter"
    graph = _step_graph()
    price = cgr.decode_reserve(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23, speculative="ngram"),
                               True, profile(V100_16GB), "compiled", _widths(graph))
    assert price.pool_bytes == max(reserve.values())


def test_a_request_that_does_not_speculate_prices_its_one_token_key_alone(monkeypatch):
    price = _priced(monkeypatch, driver_mb=22, node_kb=64)
    assert price.note.startswith("captured decode step: its graphs' pool 42 MiB")
    assert price.driver_bytes == 22 * _MB + 3 * 64 * _KB


def test_a_speculative_mode_with_no_kept_set_is_refused_by_name_where_the_step_is_priced(monkeypatch):
    from neurobrix.pytorch.prism import attention_scratch
    monkeypatch.setattr(attention_scratch, "vendor_memory", lambda device: {})
    import neurobrix.core.state.price as price      # a mode the validator would admit, with no kept set here
    monkeypatch.setattr(price, "validate_speculative_option", lambda mode: "medusa")
    graph = _step_graph()
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: no captured decode step set for --speculative 'medusa'"):
        cgr.decode_reserve(ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23, speculative="medusa"),
                           True, profile(V100_16GB), "compiled", _widths(graph))


def _step_graph_over_rows():
    """`_step_graph` with its activations over the symbolic row axis (`seq_len`, bound to a key's rows): x [rows, H]
    -> mm under the fp32 wrapper -> y [rows, F] fp32 -> silu -> o [rows, F]."""
    g = _step_graph()
    for tid in ("input::x", "y", "o"):
        g["tensors"][tid]["shape"] = ["seq_len"] + g["tensors"][tid]["shape"][1:]
    return g


def test_each_kept_key_allocates_its_activations_at_its_own_rows():
    """Every key's allocations are sized at its rows, read off the graph independently here: the mm's fp32 output
    `rows x F x 4`, the step input's copy `rows x H x 2`. A reserve that bound one row for every key prices the verify
    steps at the one-token step's bytes (red)."""
    graph = _step_graph_over_rows()
    per_key = cgr.kept_steps_events(
        ActivationProfiler(graph), InputConfig(batch_size=1, seq_len=23, speculative="ngram"), _widths(graph))
    rows = cg.kept_step_rows("ngram")
    pool, _side, copies, _nodes = cgr.captured_in_order(per_key, rows)
    assert len(rows) > 1 and rows[0] == 1
    out = {e[1][0]: e[2] for e in pool if e[0] == "alloc" and e[1][1] == "y"}
    assert out == {r: r * F * 4 for r in rows}, out
    x_copy = {e[1][0]: e[2] for e in copies if e[0] == "alloc" and e[1][1][-1] == "input::x"}
    assert x_copy == {r: r * H * 2 for r in rows}, x_copy
