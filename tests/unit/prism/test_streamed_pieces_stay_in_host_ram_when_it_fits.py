"""Prism holds a re-entered component's streamed pieces in HOST memory when the measured free RAM allows; the disk is the
slow tier only for what the RAM cannot hold (`layer_partition.hold_on_host`, both engines).

Before: a 12 GB card, 63 GB of RAM (~55 GB free), Qwen3-30B-A3B at float16, 57.6 GB of weights in 49 pieces - 8 pieces
(8 950 MB) held on the card and the other 41 (48 692 MB) re-read from the container at every token, the host plan saying
"held 0 MB (lazy)" and the serving residency "disk_stream" (all-or-nothing: the weights exceed the host budget). The
plan now holds the streamed pieces in host RAM up to the budget (the free reading rounded down onto the memory ladder,
less the plan's other host needs), prices them as steady host bytes, and answers a partial residency. No card.
"""
from types import SimpleNamespace as NS

import pytest

from neurobrix.core.state.residency_tier import compute_residency_plan

MB = 1 << 20
RAM_MB = 63 * 1024
CARD_PIECES, CARD_MB = 8, 8950
STREAMED_PIECES, STREAMED_MB = 41, 48692
OTHER_HOST_MB = 3000          # the plan's host footprint beyond this process's resident memory
RESIDENT_MB = 1500


def _branch(branch):
    import importlib
    lp = importlib.import_module(f"neurobrix.{branch}.prism.layer_partition")
    hf = importlib.import_module(f"neurobrix.{branch}.prism.host_footprint")
    cc = importlib.import_module(f"neurobrix.{branch}.prism.cpu_config")
    sv = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    return lp, hf, cc, sv


def _partition(lp):
    """The #112 cut: pieces 0..7 held on the card, 41 streamed - 49 pieces, 57 642 MB."""
    card = [CARD_MB * MB // CARD_PIECES] * CARD_PIECES
    streamed = [STREAMED_MB * MB // STREAMED_PIECES] * STREAMED_PIECES
    segs = [lp.Segment(index=i, first_op=f"a{i}", last_op=f"b{i}", op_count=1, weight_bytes=b)
            for i, b in enumerate(card + streamed)]
    return lp.Partition(segments=segs, total_weight_bytes=sum(card + streamed), peak_resident_bytes=0,
                        peak_live_bytes=0, resident=list(range(CARD_PIECES)))


def _plan(strategy="layer_streaming", streamed=("model",)):
    return NS(strategy=strategy, layer_stream_plan={n: [["a", "b"]] for n in streamed}, selection_reason="chosen",
              host_footprint={"total_bytes": (RESIDENT_MB + OTHER_HOST_MB) * MB, "resident_bytes": RESIDENT_MB * MB})


def _profile(cc, unified=False):
    cpu = cc.CPUConfig(model="cpu", cores=8, threads=16, ram_mb=RAM_MB, architecture="x86_64")
    return NS(devices=[NS(has_unified_memory=unified, memory_mb=12282)], cpu=cpu)


def _rung_mb(free_mb):
    from neurobrix.pytorch.prism.memory_budget import rung_down_mb
    return float(rung_down_mb(free_mb))


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_issue_machine_holds_streamed_pieces_up_to_the_budget(branch):
    lp, _hf, cc, _sv = _branch(branch)
    plan, part = _plan(), _partition(lp)
    assert lp.hold_on_host(plan, {"model": part}, lambda: {"model"}, _rung_mb(55 * 1024), _profile(cc))
    held = plan.layer_stream_host_held["model"]
    budget = (_rung_mb(55 * 1024) - OTHER_HOST_MB) * MB
    assert 0 < held["bytes"] <= budget
    assert held["bytes"] > budget - part.segments[-1].weight_bytes      # nothing a piece could still fill
    assert not set(held["pieces"]) & set(part.resident)                 # the card's pieces are not held twice
    assert held["bytes"] < STREAMED_MB * MB                              # 55 GB free: part, the disk serves the rest
    assert held["pinned_bytes"] <= cc.pinned_cap_mb(_profile(cc).cpu.ram_mb) * MB
    assert set(held["pinned"]) <= set(held["pieces"]) and held["pinned"]
    assert "held in host RAM between runs" in plan.selection_reason


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_little_free_ram_holds_only_part_and_the_disk_the_rest(branch):
    lp, _hf, cc, _sv = _branch(branch)
    plan, part = _plan(), _partition(lp)
    assert lp.hold_on_host(plan, {"model": part}, lambda: {"model"}, _rung_mb(8 * 1024), _profile(cc))
    held = plan.layer_stream_host_held["model"]
    assert 0 < held["bytes"] <= (8192 - OTHER_HOST_MB) * MB
    assert len(held["pieces"]) < STREAMED_PIECES


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_largest_streamed_pieces_go_first(branch):
    lp, *_ = _branch(branch)
    segs = [lp.Segment(index=i, first_op="a", last_op="b", op_count=1, weight_bytes=b * MB)
            for i, b in enumerate([50, 10, 40, 30, 20])]
    part = lp.Partition(segments=segs, total_weight_bytes=150 * MB, peak_resident_bytes=0, peak_live_bytes=0,
                        resident=[0])
    out = lp.host_pieces({"lm": part}, 75 * MB, 40 * MB)
    # 40 then 30 (70 MB); 20 no longer fits, 10 does not either (80 > 75); the card's 50 is never a candidate
    assert out == {"lm": {"pieces": [2, 3], "bytes": 70 * MB, "pinned": [2], "pinned_bytes": 40 * MB}}
    assert lp.host_pieces({"lm": part}, 5 * MB, 0) == {}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("case", ["not_reentered", "unified", "no_stream", "no_footprint"])
def test_nothing_is_held_where_holding_gains_nothing(branch, case):
    lp, _hf, cc, _sv = _branch(branch)
    plan, part = _plan(), _partition(lp)
    reentered, profile = {"model"}, _profile(cc)
    if case == "not_reentered":
        reentered = set()
    elif case == "unified":
        profile = _profile(cc, unified=True)
    elif case == "no_stream":
        plan = _plan(strategy="zero3", streamed=())
    else:
        plan.host_footprint = {}
    before = dict(vars(plan))
    held = lp.hold_on_host(plan, {"model": part}, lambda: reentered, _rung_mb(55 * 1024), profile)
    assert not held
    assert not getattr(plan, "layer_stream_host_held", None)
    assert plan.selection_reason == before["selection_reason"]


# the PyTorch twin prices the compiled engine alone (no engine argument); the Triton twin is told its engine
@pytest.mark.parametrize("branch,engine", [("pytorch", None), ("triton", "compiled"), ("triton", "triton")])
def test_the_held_pieces_are_steady_host_bytes(branch, engine):
    _lp, hf, _cc, _sv = _branch(branch)
    keys = {f"model.layers.{i}.w": 10 * MB for i in range(4)}
    plan = NS(components={"model": NS(device="cuda:0", dtype="float16", shard_map={})},
              component_memory={"model": NS(weight_bytes=40 * MB, activation_bytes=0, overhead_bytes=0)},
              loading_mode="lazy", layer_stream_host_held={})
    kw = dict(streamed_loads={"model": [{k} for k in keys]}, load_workers=1, pinned_in_flight=1)   # a piece a layer
    if engine is None:
        args = (plan, {"model": keys}, {"model": {"s0": 40 * MB}}, None, {"float16": 2}, {"model": {"float16"}})
    else:
        args = (plan, {"model": keys}, {"model": {"s0": 40 * MB}}, engine, None, {"float16": 2}, lambda k: True,
                {"model": {"float16"}})
    before = hf.host_footprint(*args, **kw)
    assert before["steady_bytes"] == 0 and "held 0 MB" in hf.summary(before)
    plan.layer_stream_host_held = {"model": {"pieces": [1, 2], "bytes": 20 * MB, "pinned": [1], "pinned_bytes": 10 * MB}}
    after = hf.host_footprint(*args, **kw)
    assert after["steady_bytes"] == 20 * MB and after["steady"] == {"model": 20 * MB}
    assert after["total_bytes"] == before["total_bytes"] + 20 * MB
    assert "held 20 MB" in hf.summary(after)


def _exec_plan(sv, host_held=None):
    alloc = sv.ComponentAllocation(name="model", devices=["cuda:0"], dtype="float16", memory_mb=11000.0,
                                   architecture="ada", vendor="nvidia", sharded=False)
    mem = sv.ComponentMemory(component_name="model", weight_bytes=(CARD_MB + STREAMED_MB) * MB, activation_bytes=0,
                             overhead_bytes=0)
    plan = sv.ExecutionPlan(components={"model": alloc}, target_dtype="float16", total_memory_mb=11000.0,
                            strategy="layer_streaming", component_memory={"model": mem}, loading_mode="lazy")
    if host_held:
        plan.layer_stream_host_held = host_held
    return plan


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_residency_answers_partial_and_keeps_its_other_answers(branch):
    _lp, _hf, cc, sv = _branch(branch)
    structure = __import__(f"neurobrix.{branch}.prism.structure", fromlist=["PrismProfile"])
    dev = structure.DeviceSpec(index=0, name="GPU-0", brand=structure.DeviceBrand.NVIDIA, architecture="ada",
                               compute_capability="8.9", memory_mb=12282, supports_dtypes=["float16"])
    profile = structure.PrismProfile(id="t", vendor="nvidia", devices=[dev],
                                     topology=structure.InterconnectTopology(default_bandwidth_gbps=32.0),
                                     cpu=_profile(cc).cpu)
    assert compute_residency_plan(_exec_plan(sv), profile).residency_tier == "disk_stream"
    held = {"model": {"pieces": list(range(8, 46)), "bytes": 45000 * MB, "pinned": [], "pinned_bytes": 0}}
    rp = compute_residency_plan(_exec_plan(sv, held), profile)
    assert rp.residency_tier == "host_partial"
    assert "45000 MB" in rp.reason and rp.to_dict()["residency_tier"] == "host_partial"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_record_carries_the_host_held_pieces(branch):
    _lp, _hf, _cc, sv = _branch(branch)
    held = {"model": {"pieces": [8, 9], "bytes": 2 * MB, "pinned": [8], "pinned_bytes": MB}}
    plan = _exec_plan(sv, held)
    rec = sv.plan_record(plan)
    assert rec["layer_stream_host_held"] == held and rec["layer_stream_host_held"] is not held
    assert "layer_stream_host_held" not in sv.plan_record(_exec_plan(sv))


def test_a_replan_that_moves_host_held_pieces_changes_the_components_signature():
    from neurobrix.core.runtime.replan import signature
    a = NS(components={"model": NS()}, strategy="layer_streaming", loading_mode="lazy", kv_cache_plan=None,
           layer_stream_host_held={"model": {"pieces": [8], "bytes": 1}})
    b = NS(**{**vars(a), "layer_stream_host_held": {"model": {"pieces": [8, 9], "bytes": 2}}})
    assert signature(a, "model") != signature(b, "model")
