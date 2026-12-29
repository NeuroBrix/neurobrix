"""The experts of two stacked slabs read from the container's files, on both branches: an expert is one run of its
slab's bytes, the slab itself is never loaded, the experts the plan pins in such a slab are copied out of its map, and
a slab stored (in x out), whose experts are no run of its file, is refused by name.

Unit scope: one synthetic shard on disk, no card."""
from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.runtime.expert_files import file_held_keys, locate_experts
from neurobrix.core.runtime.expert_residency import FILE, PINNED, routed_layers, stacked_layers
from neurobrix.core.runtime.graph_executor import GraphExecutor
from tests.unit.runtime.test_stacked_expert_store_both_branches import E, F, H, W_IN, W_OUT, _arrays, _dag

COMPONENT = "language_model"
DENSE = ["block.1.ffn.router.per_expert_scale", "block.1.ffn.router.e_score_correction_bias"]
ONE_EXPERT = 3 * F * H * 2                                       # gate + up + down, two bytes a value
BRANCHES = ["compiled", "triton"]


def _component(root, sf_dtype, **stored_otherwise):
    """The stacked weights in one shard; {name: the values as stored, in float32}."""
    folder = root / "components" / COMPONENT
    (folder / "weights").mkdir(parents=True)
    header, blobs, at, values = {}, [], 0, {}
    for name, a in {**_arrays(1, 1), **stored_otherwise}.items():
        if sf_dtype == "BF16":
            stored = (a.view(np.uint32) >> 16).astype(np.uint16)
            values[name] = (stored.astype(np.uint32) << 16).view(np.float32)
        else:
            stored = a.astype(np.float16)
            values[name] = stored.astype(np.float32)
        raw = stored.tobytes()
        header[name] = {"dtype": sf_dtype, "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    head = json.dumps(header).encode()
    (folder / "weights" / "s0.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    (folder / "weights_index.json").write_text(json.dumps(
        {"tensors": {n: {"shard": "s0.safetensors", "dtype": h["dtype"]} for n, h in header.items()}}))
    return values


def _executor(mode, dag, pinned_experts):
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype, ex._dag, ex._component_name = mode, "float16", dag, COMPONENT
    ex._pending_weight_binding, ex._cache_path = None, None
    ex._expert_files = pinned_experts is None
    ex.expert_host_pinned_mb = None if pinned_experts is None else pinned_experts * ONE_EXPERT / 2 ** 20
    return ex


def _f16(mode):
    if mode == "compiled":
        return pytest.importorskip("torch").float16
    from nbxtensor import DType
    return DType.float16


def _values(mode, t):
    """(the dtype's name, the values in float32) of a branch's host tensor, bf16 included."""
    if mode == "compiled":
        return str(t.dtype).split(".")[-1], t.float().numpy()
    import ctypes
    name = str(t.nbx_dtype).split(".")[-1]
    raw = np.frombuffer(ctypes.string_at(t.data_ptr(), int(np.prod(t.shape)) * 2), np.uint16).reshape(tuple(t.shape))
    return name, ((raw.astype(np.uint32) << 16).view(np.float32) if name == "bfloat16"
                  else raw.view(np.float16).astype(np.float32))


@pytest.mark.parametrize("mode", BRANCHES)
@pytest.mark.parametrize("sf_dtype,held_name", [("BF16", "bfloat16"), ("F16", "float16")])
@pytest.mark.parametrize("pinned", [None, 0, 2])
def test_each_expert_is_its_run_of_the_slab_and_the_slab_is_never_loaded(tmp_path, mode, sf_dtype, held_name, pinned):
    f16 = _f16(mode)
    dag = _dag(True, 3, dtype="float16", gate_offset=F)
    values = _component(tmp_path, sf_dtype)
    ex = _executor(mode, dag, pinned)
    load, mapped = ex._split_expert_files(set(values), None, tmp_path, COMPONENT)
    assert load == set(DENSE), "a slab whose experts stay in the files was loaded"
    assert {W_IN, W_OUT} <= mapped
    (layer, _), = routed_layers(dag).items()
    homes = ex._expert_homes[layer]
    assert [homes[e] for e in range(E)] == [PINNED] * (pinned or 0) + [FILE] * (E - (pinned or 0))

    given_back = []
    ex.release_mapped_expert_pages = given_back.append
    views = ex._expert_file_views(tmp_path, COMPONENT, mapped, f16)
    slabs = stacked_layers(dag)[layer]
    for e in range(E):
        for name, (first_row, slab) in zip(slabs.expert_names(e), ((F, W_IN), (0, W_IN), (0, W_OUT))):
            dtype, got = _values(mode, views[name])
            stored = values[slab][e][first_row:first_row + F] if slab == W_IN else values[slab][e]
            in_ram = homes[e] == PINNED
            assert dtype == ("float16" if in_ram else held_name)
            assert np.array_equal(got, stored.astype(np.float16).astype(np.float32) if in_ram else stored), name
            assert (id(views[name]) in ex._expert_view_ids) is (not in_ram and bool(ex._expert_view_ids))
    assert len(given_back) == 3 * (pinned or 0), "a pinned expert's pages stay mapped beside its copy"


@pytest.mark.parametrize("in_axis,out_in_axis,named", [(0, 1, W_IN), (1, 0, W_OUT)])
def test_a_slab_stored_in_by_out_is_never_read_from_its_file(tmp_path, in_axis, out_in_axis, named):
    values = _component(tmp_path, "F16")
    dag = _dag(False, 3, in_axis=in_axis, out_in_axis=out_in_axis)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the experts of .*" + named.replace(".", r"\.")):
        file_held_keys(dag, None, set(values), tmp_path, COMPONENT, None)


def test_a_slab_of_another_geometry_than_the_graph_reads_is_refused(tmp_path):
    values = _component(tmp_path, "F16")
    dag = _dag(False, 3)
    next(o for o in dag["ops"].values() if o["op_type"] == "custom::moe_fused")[
        "attributes"]["stacked_experts"].update(ffn_dim=F // 2)
    slabs, = stacked_layers(dag).values()
    assert slabs.ffn == F // 2
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the stacked slabs of"):
        locate_experts(dag, None, tmp_path, COMPONENT, set(values) | set(slabs.expert_names(0)))


@pytest.mark.parametrize("name", [W_IN, W_OUT])
def test_a_slab_the_files_hold_in_another_shape_is_refused(tmp_path, name):
    values = _component(tmp_path, "F16", **{name: _arrays(1, 1)[name][:, :-1]})
    dag = _dag(False, 3)
    slabs, = stacked_layers(dag).values()
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the stacked slabs of"):
        locate_experts(dag, None, tmp_path, COMPONENT, set(values) | set(slabs.expert_names(0)))


@pytest.mark.parametrize("a_page_wide,dtype,in_place", [(True, "float16", True), (False, "float16", False),
                                                      (True, "bfloat16", False)])
def test_triton_experts_narrower_than_a_page_or_stored_in_another_dtype_are_copied_not_bound(a_page_wide, dtype, in_place):
    import os
    from nbxtensor import DType
    from neurobrix.triton.strategies.expert_store import binds_in_place
    elements = os.sysconf("SC_PAGESIZE") // 2 - (0 if a_page_wide else 1)
    views = [SimpleNamespace(numel=lambda: elements, element_size=lambda: 2, nbx_dtype=getattr(DType, dtype))] * 4
    assert binds_in_place(views, DType.float16) is in_place
