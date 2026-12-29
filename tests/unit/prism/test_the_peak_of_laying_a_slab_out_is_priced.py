"""An expert store lays a stacked slab stored (in x out) out in host memory before it serves it. Both Prism twins price
that peak: the plan pins the experts only where the host holds them and the peak, refuses by name otherwise, keeps zero3
where only the peak is missing, and the host footprint counts it as a transient.

Unit scope: a synthetic routed topology on a stubbed card and host, no container, no card.
"""
import json
from types import SimpleNamespace as NS

import pytest

from neurobrix.core import workspace
from neurobrix.core.dtype.creator import held_weight_factor
from neurobrix.pytorch.prism import host_footprint as pt_host
from neurobrix.triton.prism import host_footprint as tr_host
from tests.unit.prism import test_an_expert_store_is_never_refused_for_the_host_budget as routed
from tests.unit.prism.test_an_expert_store_is_never_refused_for_the_host_budget import (
    EXPERT_MB, EXPERTS, LAYERS, MB, TWINS, WEIGHT_MB, _plan, _solver)

pytestmark = pytest.mark.usefixtures("branch_side")

ROUTED_MB = LAYERS * EXPERTS * EXPERT_MB
SLAB_IN_MB, SLAB_OUT_MB = EXPERTS * EXPERT_MB * 2 // 3, EXPERTS * EXPERT_MB // 3
PROCESSORS = 8


def _stacked(topo_mod, transposed=True):
    layers = []
    for i in range(LAYERS):
        slabs = (f"block.{i}.w_in", f"block.{i}.w_out")
        layers.append(topo_mod.RoutedLayer(
            op_uid=f"moe::{i}", block=i, n_experts=EXPERTS, top_k=routed.TOP_K, norm_topk_prob=None, stacked=True,
            expert_bytes=EXPERT_MB * MB, shared_bytes=0, expert_weight_names=(), slab_weight_names=slabs,
            transposed_slabs=dict(zip(slabs, (SLAB_IN_MB * MB, SLAB_OUT_MB * MB))) if transposed else {},
            key=f"param::block.{i}.stacked::gate::0"))
    return topo_mod.ExpertTopology(component="lm", layers=layers)


def _peak_mb(mode):
    """PyTorch turns the widest slab into a second one; Triton one expert's matrix per processor."""
    return SLAB_IN_MB if mode == "compiled" else SLAB_IN_MB / EXPERTS * PROCESSORS


@pytest.fixture(autouse=True)
def _eight_processors(monkeypatch):
    monkeypatch.setattr(workspace, "processors", lambda: PROCESSORS)


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_peak_is_one_slab_and_a_row_major_layer_has_none(solver_mod, topo_mod, mode):
    assert topo_mod.transposition_mb(_stacked(topo_mod)) == pytest.approx(_peak_mb(mode), rel=1e-6)
    assert topo_mod.transposition_mb(_stacked(topo_mod, False)) == topo_mod.transposition_mb(None) == 0
    plan = _plan(solver_mod)
    topologies = {"lm": _stacked(topo_mod), "absent": _stacked(topo_mod)}
    assert topo_mod.transposition_bytes(topologies, plan) == {}, "zero3 lays no slab out"
    plan.components["lm"].strategy = "expert_store"
    assert topo_mod.transposition_bytes(topologies, plan) == {"lm": pytest.approx(_peak_mb(mode) * MB, abs=2)}


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_only_a_slab_stored_out_by_in_is_read_from_the_files_and_then_whole(tmp_path, solver_mod, topo_mod, mode):
    if mode == "compiled":
        pytest.importorskip("torch")                      # the reader of the files' dtypes is the branch's own
    direct, turned = _stacked(topo_mod, False), _stacked(topo_mod)
    names = {n for l in direct.layers for n in l.slab_weight_names}
    folder = tmp_path / "components" / "lm"
    folder.mkdir(parents=True)
    (folder / "weights_index.json").write_text(json.dumps(
        {"tensors": {n: {"shard": "s0", "dtype": "float16"} for n in names}}))
    engine = {"engine": mode} if solver_mod.__name__.startswith("neurobrix.triton") else {}
    container = NS(cache_path=tmp_path)
    assert topo_mod.can_read_discrete_expert_files(direct, container, "float16", **engine)
    assert not topo_mod.can_read_discrete_expert_files(turned, container, "float16", **engine)
    assert topo_mod.experts_are_file_runs({"lm": direct}, "lm") and topo_mod.experts_are_file_runs({}, "lm")
    assert not topo_mod.experts_are_file_runs({"lm": turned}, "lm")
    assert topo_mod.file_held_experts(direct, None, NS(expert_host_pinned_mb=0.0)) == names


def _pin(solver_mod, topo_mod, mode, topo, host_mb):
    plan = _plan(solver_mod)
    engine = {"engine": mode} if solver_mod.__name__.startswith("neurobrix.triton") else {}
    topo_mod.pin_experts_to_host_budget(
        lambda n, w, m: topo_mod.expert_store_floor({"lm": topo}, n, w, m), lambda profile: host_mb,
        lambda device, profile: False, lambda *a: None, None, plan, "lm", plan.components["lm"],
        NS(cpu=NS(ram_mb=host_mb * 2)), topo=topo, others_mb_fn=lambda p, n: 0.0, **engine)
    return plan.components["lm"]


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_experts_are_pinned_only_where_the_host_holds_the_peak_too(solver_mod, topo_mod, mode):
    topo, need = _stacked(topo_mod), WEIGHT_MB + _peak_mb(mode)
    assert _pin(solver_mod, topo_mod, mode, topo, need + 1).expert_host_pinned_mb is None
    with pytest.raises(Exception, match="lm") as refused:
        _pin(solver_mod, topo_mod, mode, topo, need - 1)
    assert type(refused.value).__name__ == "HostDenseBudgetError"


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
@pytest.mark.parametrize("beside,strategy", [(+1, "expert_store"), (-1, "zero3")])
def test_a_host_lacking_only_the_peak_keeps_zero3(solver_mod, topo_mod, mode, beside, strategy):
    s, prof, devs = _solver(solver_mod, topo_mod, mode, host_mb=WEIGHT_MB + _peak_mb(mode) + beside)
    s._expert_topology = {"lm": _stacked(topo_mod)}
    plan = _plan(solver_mod)
    s._zero3_resident_budgets(None, plan, devs, prof)
    assert plan.components["lm"].strategy == strategy


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
def test_the_footprint_counts_the_peak_as_a_transient(solver_mod, topo_mod, mode):
    plan = NS(components={"lm": NS(device="cuda:0", dtype="float16", shard_map={"s0": "cpu"}, strategy="expert_store")},
              component_memory={"lm": NS(weight_bytes=100 * MB, activation_bytes=0, overhead_bytes=0)}, loading_mode="lazy")
    keys, shards = {"lm": {"w": MB}}, {"lm": {"s0": MB}}

    def price(peak):
        kw = dict(load_workers=1, pinned_in_flight=1, transposition_bytes={"lm": peak})
        dt = {"float16": 2, "bfloat16": 2, "float32": 4}
        if mode == "compiled":
            return pt_host.host_footprint(plan, keys, shards, None, dt, **kw)
        return tr_host.host_footprint(plan, keys, shards, mode, None, dt, lambda k: True, **kw)
    assert price(4096 * MB)["transient_bytes"] == 4096 * MB
    assert price(4096 * MB)["steady"] == price(0)["steady"]


@pytest.mark.parametrize("solver_mod,topo_mod,mode", TWINS)
@pytest.mark.parametrize("served,width", [("float16", 2), ("float32", 4)])
def test_a_slab_is_weighed_by_its_own_dtype_never_by_the_components_mean(solver_mod, topo_mod, mode, served, width):
    """A component stored in two dtypes: its bf16 slabs beside float32 weights as heavy as they are."""
    from tests.unit.runtime.test_stacked_expert_store_both_branches import E, F, H, W_IN, W_OUT, _dag
    dag = _dag(False, 3, in_axis=0)
    shapes = {W_IN: [E, H, 2 * F], W_OUT: [E, H, F]}
    index = {"tensors": {n: {"shape": s, "dtype": "bfloat16", "size_bytes": E * H * F * (4 if n == W_IN else 2)}
                         for n, s in shapes.items()}}
    index["tensors"]["other"] = {"shape": [E * H * F * 2], "dtype": "float32", "size_bytes": E * H * F * 8}
    mean = held_weight_factor(index, served, "lm")
    layer, = topo_mod.read_expert_topology("lm", dag, index, mean, served=served).layers
    assert layer.expert_bytes == 3 * H * F * width
    assert layer.transposed_slabs == {W_IN: E * H * 2 * F * width}
