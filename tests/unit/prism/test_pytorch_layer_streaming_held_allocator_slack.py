"""Unit tests for #4018 Point 2: PyTorch layer_streaming held pieces replayed through
caching_pool_replay.reserved_bytes so allocator fragmentation / expandable_segments tail
fits budget_bytes."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from neurobrix.pytorch.prism.caching_pool_replay import reserved_bytes
from neurobrix.pytorch.prism.layer_partition import LayerPartitioner
from neurobrix.pytorch.prism.profiler import InputConfig
from neurobrix.pytorch.prism.structure import DeviceBrand, DeviceSpec

MIB = 1024 * 1024


def _build_fragmenting_chain_graph(num_layers: int = 12, weight_mb: int = 16, act_mb: int = 4, seam_mb: int = 2):
    """Linear chain of `num_layers` ops, each reading its own weight (`weight_mb`) and
    producing a seam activation (`seam_mb`, consumed by the next op) plus a transient
    activation (`act_mb`, freed at the same op). When some segments are held and others
    streamed, seam activations live across held-weight loads and trap holes in CachingPool."""
    tensors = {
        "x_in": {"shape": [1, seam_mb * MIB // 2], "dtype": "float16"},
    }
    ops = {}
    order = []
    weight_sizes = {}
    prev = "x_in"
    for i in range(num_layers):
        wn = f"layers.{i}.proj.weight"
        wid = f"w_{i}"
        tid_tmp = f"tmp_{i}"
        tid_out = f"h_{i}"
        tensors[wid] = {
            "is_parameter": True,
            "weight_name": wn,
            "shape": [1, weight_mb * MIB // 2],
            "dtype": "float16",
        }
        weight_sizes[wn] = weight_mb * MIB
        tensors[tid_tmp] = {"shape": [1, act_mb * MIB // 2], "dtype": "float16"}
        tensors[tid_out] = {"shape": [1, seam_mb * MIB // 2], "dtype": "float16"}
        op_tmp = f"op_tmp_{i}"
        op_out = f"op_out_{i}"
        ops[op_tmp] = {
            "op_type": "aten::mm",
            "input_tensor_ids": [prev, wid],
            "output_tensor_ids": [tid_tmp],
        }
        ops[op_out] = {
            "op_type": "aten::add",
            "input_tensor_ids": [tid_tmp, prev],
            "output_tensor_ids": [tid_out],
        }
        order.extend([op_tmp, op_out])
        prev = tid_out
    graph = {
        "component_name": "model.language_model",
        "input_tensor_ids": ["x_in"],
        "output_tensor_ids": [prev],
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
    }
    return graph, weight_sizes


def test_hybrid_replays_caching_pool_and_drops_held_pieces_to_fit_budget():
    """When allocator_expandable=True (or False), hybrid() replays the real segment/op
    allocation sequence through caching_pool_replay.reserved_bytes and drops held pieces
    until the reserved bytes fit budget_bytes."""
    graph, ws = _build_fragmenting_chain_graph(num_layers=10, weight_mb=17, act_mb=6, seam_mb=3)
    # Tight budget: plain needs >= 17 + 12 = 29 MB; at 100 MB, alloc-only holds 4 pieces (4*17 + 17 + 12 = 97 MB),
    # while expandable_segments (20 MiB pages + seam holes between held weights) reserves > 100 MB.
    budget = 96 * MIB

    lp_no_replay = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=None)
    part_no_replay = lp_no_replay.hybrid(budget)
    assert part_no_replay.fits and len(part_no_replay.resident) >= 4

    lp_exp = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=True)
    part_exp = lp_exp.hybrid(budget)
    assert part_exp.fits
    assert len(part_exp.resident) < len(part_no_replay.resident), (
        f"expected expandable_segments replay to drop at least 1 held piece "
        f"(got {len(part_exp.resident)} vs {len(part_no_replay.resident)})"
    )
    assert part_exp.peak_resident_bytes <= budget

    lp_fixed = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=False)
    part_fixed = lp_fixed.hybrid(budget)
    assert part_fixed.fits
    assert len(part_fixed.resident) <= len(part_exp.resident)
    assert part_fixed.peak_resident_bytes <= budget


def test_hybrid_falls_back_to_plain_when_no_held_piece_fits_allocator_replay():
    """If dropping held pieces under allocator replay empties `resident`, hybrid() returns
    the plain cut (never refuses a plain cut and never keeps a 0-held over-chopped cut)."""
    graph, ws = _build_fragmenting_chain_graph(num_layers=6, weight_mb=17, act_mb=6, seam_mb=3)
    # Budget big enough for 1 held piece by raw allocated bytes (17 + 17 + 12 = 46 MB),
    # but fixed-segment CachingPool (20 MiB segments) reserves >= 60 MB.
    budget = 48 * MIB
    lp = LayerPartitioner(graph, ws, compute_dtype_bytes=2, prefetch_depth=1, allocator_expandable=False)
    plain = lp.partition(budget)
    assert plain.fits
    part = lp.hybrid(budget)
    assert part.fits
    assert part.resident == []
    assert len(part.segments) == len(plain.segments)


def test_solver_passes_allocator_expandable_from_vendor_profile_and_env(monkeypatch):
    """PrismSolver._try_layer_streaming_against reads allocator_settings(vendor_memory(target.spec))
    on CUDA devices (Volta -> expandable=True, env override -> False) and leaves it None on MPS/CPU."""
    from neurobrix import branch_door
    from neurobrix.pytorch.prism.attention_scratch import vendor_memory
    from neurobrix.pytorch.prism.caching_pool_replay import expandable_segments
    from neurobrix.pytorch.prism.sequence_graph_reserve import allocator_settings

    monkeypatch.setattr(branch_door, "_chosen", "pytorch", raising=False)
    if branch_door.chosen() is None:
        branch_door.choose("compiled")

    volta = DeviceSpec(
        index=0, name="Tesla V100-SXM2-32GB", memory_mb=32501,
        compute_capability="7.0", supports_dtypes=["float32", "float16"],
        architecture="volta", brand=DeviceBrand.NVIDIA,
    )
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    expandable_segments_for = LayerPartitioner.expandable_segments_for

    assert expandable_segments_for(volta) is True
    assert expandable_segments_for(None) is None

    mps = DeviceSpec(
        index=0, name="Apple M4 Pro", memory_mb=24576,
        compute_capability="metal", supports_dtypes=["float32", "float16"],
        architecture="apple_m4", brand=DeviceBrand.APPLE,
    )
    assert expandable_segments_for(mps) is None

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    assert expandable_segments_for(volta) is False

    # Verify solver wires expandable_segments_for into LayerPartitioner
    import inspect
    from neurobrix.pytorch.prism.solver import PrismSolver
    src = inspect.getsource(PrismSolver._try_layer_streaming_against)
    assert "allocator_expandable=LayerPartitioner.expandable_segments_for(" in src
