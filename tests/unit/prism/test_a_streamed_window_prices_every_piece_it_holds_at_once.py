"""A layer-streamed component whose device holds several pieces at once (the piece computing and the ones loading ahead
of it, `layer_partition.prefetch_depth`) is cut so that ANY `depth` consecutive pieces fit beside the activations: each
piece's weights get their share of what the activations leave, and the peak the plan announces is the window's. A cut
the window cannot hold falls back to one piece at a time, never to a refusal one piece at a time would not give.

The depth is the device's vendor-file fact (`memory.layer_stream_prefetch_depth`), refused by name when absent, and one
piece at a time wherever a load has nothing to overlap with (unified memory, a device torch gives no second stream, the
Triton engine). No card."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism import layer_partition as LP
from neurobrix.pytorch.prism.layer_partition import LayerPartitioner, Partition, Segment, record_partitions, window_peak

MB = 1024 * 1024


def _chain(n_blocks: int, weight_mb: int, act_mb: int = 1) -> dict:
    """`n_blocks` repeated blocks, each one weighted op (bfloat16), no module names."""
    w_elems, a_elems = weight_mb * MB // 2, act_mb * MB // 2
    tensors = {"x0": {"shape": [a_elems], "dtype": "bfloat16", "is_parameter": False}}
    ops, order, prev = {}, [], "x0"
    for i in range(n_blocks):
        tensors[f"p{i}"] = {"shape": [w_elems], "dtype": "bfloat16", "is_parameter": True, "weight_name": f"w{i}"}
        tensors[f"x{i + 1}"] = {"shape": [a_elems], "dtype": "bfloat16", "is_parameter": False}
        ops[f"o{i}"] = {"input_tensor_ids": [prev, f"p{i}"], "output_tensor_ids": [f"x{i + 1}"]}
        order.append(f"o{i}")
        prev = f"x{i + 1}"
    return {"tensors": tensors, "ops": ops, "execution_order": order}


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("budget_mb", [40, 64, 100])
def test_every_window_of_depth_pieces_fits_beside_the_activations(depth, budget_mb):
    part = LayerPartitioner(_chain(12, weight_mb=5, act_mb=2), prefetch_depth=depth).partition(budget_mb * MB)
    assert part.fits, part.refusal
    assert part.prefetch_depth == depth
    sizes = [s.weight_bytes for s in part.segments]
    for i in range(len(sizes) - depth + 1):
        assert sum(sizes[i:i + depth]) + part.peak_live_bytes <= budget_mb * MB, (i, sizes)
    assert part.peak_resident_bytes == window_peak(part.segments, depth) + part.peak_live_bytes
    assert part.peak_resident_bytes <= budget_mb * MB


def test_a_deeper_window_cuts_smaller_pieces_than_one_piece_at_a_time():
    g = _chain(12, weight_mb=5, act_mb=2)
    one = LayerPartitioner(g).partition(64 * MB)
    two = LayerPartitioner(g, prefetch_depth=2).partition(64 * MB)
    assert one.prefetch_depth == 1 and two.prefetch_depth == 2
    assert max(s.weight_bytes for s in two.segments) <= (64 * MB - two.peak_live_bytes) // 2
    assert len(two.segments) > len(one.segments)
    assert sum(s.op_count for s in two.segments) == 12


def test_a_window_the_budget_cannot_hold_falls_back_to_one_piece_at_a_time():
    """Each 10 MB op needs the whole room the activations leave in 14 MB: a window of two cannot hold two of them, one
    piece at a time can - the cut is the one every streamed plan made before, never a refusal."""
    g = _chain(6, weight_mb=10, act_mb=1)
    part = LayerPartitioner(g, prefetch_depth=2).partition(14 * MB)
    assert part.fits, part.refusal
    assert part.prefetch_depth == 1
    assert part.peak_resident_bytes == LayerPartitioner(g).partition(14 * MB).peak_resident_bytes


def test_depth_one_is_the_cut_every_plan_made_before():
    g = _chain(12, weight_mb=5, act_mb=2)
    a, b = LayerPartitioner(g).partition(40 * MB), LayerPartitioner(g, prefetch_depth=1).partition(40 * MB)
    assert [(s.first_op, s.last_op) for s in a.segments] == [(s.first_op, s.last_op) for s in b.segments]
    assert a.peak_resident_bytes == max(s.weight_bytes for s in a.segments) + a.peak_live_bytes


def test_a_window_below_one_piece_is_refused():
    with pytest.raises(ValueError):
        LayerPartitioner(_chain(2, weight_mb=1), prefetch_depth=0)


def test_a_held_cut_prices_the_streamed_window_at_its_depth():
    """Pieces held between runs sit beside the window: the window is its `depth` largest streamed pieces."""
    seg = [Segment(index=i, first_op=f"o{i}", last_op=f"o{i}", op_count=1, weight_bytes=w * MB)
           for i, w in enumerate((8, 6, 5, 4))]
    part = Partition(segments=seg, total_weight_bytes=23 * MB, peak_resident_bytes=0, peak_live_bytes=2 * MB,
                     prefetch_depth=2)
    held, peak = LayerPartitioner(_chain(1, weight_mb=1))._held_pieces(part, 22 * MB)
    streamed = sorted((seg[i].weight_bytes for i in range(4) if i not in held), reverse=True)
    assert peak == sum(seg[i].weight_bytes for i in held) + sum(streamed[:2]) + 2 * MB
    assert held == {0} and peak == 21 * MB, (held, peak)   # 8 held + window 6 + 5 + 2 live; any second held one is 25


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_re_entered_cut_holds_pieces_beside_a_window_of_its_depth(depth):
    """The cut of a component run again every token holds pieces between runs beside the streaming window: the window
    is the device's `depth` largest streamed pieces, whatever cut they came from, within the whole budget."""
    budget = 40 * MB
    part = LayerPartitioner(_chain(12, weight_mb=5, act_mb=2), prefetch_depth=depth).hybrid(budget)
    assert part.fits, part.refusal
    assert part.prefetch_depth == depth
    streamed = sorted((s.weight_bytes for i, s in enumerate(part.segments) if i not in part.resident), reverse=True)
    window = sum(part.segments[i].weight_bytes for i in part.resident) + sum(streamed[:depth]) + part.peak_live_bytes
    assert part.resident and window <= budget
    assert part.peak_resident_bytes == window


def test_the_plan_carries_the_depth_of_each_component_that_holds_more_than_one_piece():
    def part(depth):
        return Partition(segments=[Segment(index=0, first_op="a", last_op="b", op_count=2)], total_weight_bytes=0,
                         peak_resident_bytes=0, peak_live_bytes=0, prefetch_depth=depth)
    plan = SimpleNamespace(selection_reason="streamed")
    record_partitions(plan, {"lm": part(3), "vae": part(1)})
    assert plan.layer_stream_prefetch == {"lm": 3}
    assert plan.layer_stream_plan == {"lm": [["a", "b"]], "vae": [["a", "b"]]}
    assert "lm: 2 piece(s) loading ahead" in plan.selection_reason


# -- the depth a device holds: its vendor file's fact --------------------------------------------------------------

def _device(brand="nvidia", unified=False):
    return SimpleNamespace(brand=SimpleNamespace(value=brand), architecture="arch", compute_capability="7.0",
                           name="card", has_unified_memory=unified)


@pytest.fixture
def vendor_file(monkeypatch):
    stated = {"memory": {"layer_stream_prefetch_depth": 3}}
    import neurobrix.core.config.loader as loader
    monkeypatch.setattr(loader, "vendor_config_for_device", lambda *a, **k: stated)
    monkeypatch.delenv("NBX_PRISM_PREFETCH_DEPTH", raising=False)
    return stated


def test_the_depth_is_read_from_the_device_s_vendor_file(vendor_file):
    assert LP.prefetch_depth(_device("nvidia"), "compiled") == 3
    assert LP.prefetch_depth(_device("amd"), "compiled") == 3


def test_a_vendor_file_that_states_no_depth_is_refused_by_name(vendor_file):
    vendor_file["memory"].clear()
    with pytest.raises(RuntimeError, match="layer_stream_prefetch_depth"):
        LP.prefetch_depth(_device(), "compiled")


def test_the_process_may_set_the_depth(vendor_file, monkeypatch):
    monkeypatch.setenv("NBX_PRISM_PREFETCH_DEPTH", "2")
    assert LP.prefetch_depth(_device(), "compiled") == 2
    monkeypatch.setenv("NBX_PRISM_PREFETCH_DEPTH", "0")
    with pytest.raises(ValueError):
        LP.prefetch_depth(_device(), "compiled")


@pytest.mark.parametrize("device,mode", [(_device("apple"), "compiled"), (_device("cpu"), "compiled"),
                                         (_device("intel"), "compiled"), (_device("nvidia", unified=True), "compiled"),
                                         (_device("nvidia"), "triton")])
def test_a_load_with_nothing_to_overlap_holds_one_piece_at_a_time(vendor_file, device, mode):
    assert LP.prefetch_depth(device, mode) == 1


def test_a_plan_with_no_device_is_refused(vendor_file):
    with pytest.raises(RuntimeError, match="no device"):
        LP.prefetch_depth(None, "compiled")
