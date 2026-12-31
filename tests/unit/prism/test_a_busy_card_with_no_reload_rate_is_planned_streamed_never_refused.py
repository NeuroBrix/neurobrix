"""A card another program holds most of is planned on the memory free now - streamed, slower, through the slow-plan
consent - and never refused because a measure could not be taken there (the owner: no card is ever refused, slow is
acceptable). Before: Sana on a V100-16GB another process held 11 868 MB of; the plan of the card's facts did not fit the
3 972 MB free, the busy re-plan priced a streamed plan, owed the reload rate, probed a 4.9 GB component in a child that
died out of memory, and the launch was refused as "no plan fits it either". The door's refusal said "the device's free
memory is below its declared capacity" while 11 868 MB were held by others.

What each test would do if the code were wrong, in both Prism twins: the out-of-memory probe stops the planning (red);
the busy re-plan is not the streamed plan, or it is not stated as busy, or it escapes the slow-plan consent (red); the
door's refusal does not name the memory other processes hold (red)."""
from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest
import yaml

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

GB = 1 << 30
DECLARED_MB, FREE_MB, HELD_MB = 15845.0, 3972.0, 11868.0
TORCH_OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB." + " in use." * 80
NBX_OOM = "RuntimeError: GPU malloc failed: out of memory" + " noise" * 80


def _busy_card_solver(branch, monkeypatch, tmp_path, *, rate_known=False):
    """A V100-16GB whose plan of the facts is streamed (only `layer_streaming` offered, its window half the card it is
    sized on), 3 972 MB free now, a generated profile owing its BF16 reload rate, and a reload child that dies out of
    memory on every component (the branch's own allocator refusal) - `rate_known`: the profile states the rate."""
    P = f"neurobrix.{branch}.prism"
    mod = importlib.import_module(f"{P}.solver")
    A = importlib.import_module(f"{P}.autodetect")
    AP = importlib.import_module(f"{P}.arena_probe")
    structure = importlib.import_module(f"{P}.structure")
    CPUConfig = importlib.import_module(f"{P}.cpu_config").CPUConfig
    mode = "triton" if branch == "triton" else "compiled"
    import neurobrix.core.paths as paths

    spec = structure.DeviceSpec(
        index=0, name="Tesla V100-SXM2-16GB", memory_mb=16151, compute_capability="7.0",
        supports_dtypes=["float32", "float16", "bfloat16"], architecture="volta",
        brand=structure.DeviceBrand.NVIDIA, unified_memory=False)
    spec.measured = {"memory_gbps": 900.0}               # timed facts: a streamed candidate's time can decide the plan
    profile = structure.PrismProfile(id="default-abc", vendor="nvidia", devices=[spec],
                                     cpu=CPUConfig(model="Xeon", cores=16, threads=32, ram_mb=257530,
                                                   architecture="x86_64"))

    # the generated profile owes the reload rate; the asked model's only BF16 component is 4.9 GB
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(A, "ACTIVE_HARDWARE_ID", "default-abc")
    (tmp_path / "default-abc.yml").write_text(yaml.safe_dump({
        "id": "default-abc", "cpu": {"model": "x"},
        "devices": [{"brand": "nvidia", "model": "Tesla V100-SXM2-16GB", "memory_mb": 16151}],
        **({"host_measured": {"weight_reload_gbps": {mode: {"BF16": 1.0}}}} if rate_known else {})}))
    cache = tmp_path / "cache"
    c = cache / "Sana" / "components" / "text_encoder"
    c.mkdir(parents=True)
    (c / "weights_index.json").write_text(json.dumps({"tensors": {"w": {"dtype": "bfloat16", "size_bytes": 1}}}))
    with open(c / "w.safetensors", "wb") as f:
        f.truncate(4900 << 20)
    monkeypatch.setattr(paths, "cache_dir", lambda: cache)
    probes, run = [], AP.subprocess.run

    def _child_dies_out_of_memory(cmd, *a, **kw):
        if AP.__name__ not in cmd:
            return run(cmd, *a, **kw)                   # what the planning runs besides the probe is left as it is
        probes.append(cmd[-1])
        return SimpleNamespace(returncode=1, stdout="", stderr=TORCH_OOM if mode == "compiled" else NBX_OOM)
    monkeypatch.setattr(AP.subprocess, "run", _child_dies_out_of_memory)

    comp = SimpleNamespace(name="text_encoder", graph=None, profile={"config": {"creator_dtype": "bfloat16"}})

    class _Container:
        cache_path = cache / "Sana"           # a Path, as NBXContainer.cache_path is

        def get_manifest(self):
            return {"family": "image"}

        def get_neural_components(self):
            return [comp]

        def get_component(self, name):
            return comp if name == "text_encoder" else None

        def get_graph(self, name):
            return {}

        def get_shard_sizes(self):
            return {}

    solver = mod.PrismSolver()

    def _prepare_devices(_profile):
        busy = (getattr(solver, "_busy_caps", None) or {}).get("cuda:0")
        cap = DECLARED_MB if busy is None else min(DECLARED_MB, busy)
        d = mod.DeviceState(device_string="cuda:0", capacity_mb=cap, used_mb=0.0, live_free_mb=FREE_MB,
                            budget_mb=cap, recommended_mb=DECLARED_MB, spec=spec)
        d.live_held_mb = HELD_MB               # what the reading said others hold (`_prepare_devices`)
        return [d]

    def _layer_streaming(sorted_comps, comp_mem, devices, *a, **kw):
        window = 0.5 * devices[0].capacity_mb
        solver._layer_stream_window_bytes = int(window * (1 << 20))
        solver._layer_stream_partitions = {"text_encoder": SimpleNamespace(
            segments=[SimpleNamespace(index=0, first_op="op0", last_op="op1", op_count=2, weight_bytes=GB, weight_names=["w"])],
            chunks=[], sizes={}, swapped=False, host_staged=[], swapped_pinned=None, budget_bytes=0, card_mb=0.0, resident=[], total_weight_bytes=5 * GB)}
        solver._layer_stream_graphs, solver._layer_stream_moe, solver._layer_stream_tilings = {}, {}, {}
        solver._layer_stream_cut_graphs = {"text_encoder": {"tensors": {}, "execution_order": ["op0", "op1"], "ops": {op: {"op_type": "aten::add", "input_tensor_ids": [], "output_tensor_ids": [], "attributes": {}} for op in ("op0", "op1",)}}}
        solver._layer_stream_cost = {"text_encoder": int(window * (1 << 20))}
        solver._lm_component_name = None
        return {"text_encoder": ("cuda:0", None)}, list(devices)

    monkeypatch.setattr(solver, "_prepare_devices", _prepare_devices)
    monkeypatch.setattr(solver, "_busy_readings", lambda _p: ({"cuda:0": FREE_MB}, None, HELD_MB))
    monkeypatch.setattr(solver, "_compute_memory", lambda *a, **kw: {"text_encoder": mod.ComponentMemory(
        component_name="text_encoder", weight_bytes=5 * GB, activation_bytes=GB, overhead_bytes=0)})
    for _strat in ("_try_single_gpu", "_try_single_gpu_lifecycle", "_try_component_placement",
                   "_try_pipeline_parallel", "_try_block_scatter", "_try_weight_sharding", "_try_lazy_sequential",
                   "_try_component_placement_lazy", "_try_zero3", "_try_operation_split", "_try_cpu_execution",
                   "_try_cpu_streaming"):
        if hasattr(solver, _strat):
            monkeypatch.setattr(solver, _strat, lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_try_layer_streaming", _layer_streaming)
    # the estimate of a streamed candidate with no reload rate: not estimated, said by name (`time_estimate.reload_bps`)
    monkeypatch.setattr(solver, "_estimate_times", lambda group, *a, **kw: {
        n: "not estimated: host: no measured `weight_reload_gbps`" for _s, n, _a, _d in group})
    monkeypatch.setattr(solver, "_detect_operation_split_pairs", lambda *a, **kw: {})
    monkeypatch.setattr(solver, "_flow_topology", lambda *a, **kw: {})
    monkeypatch.setattr(solver, "_declared_vae_scale", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_read_lm_config", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_weight_sizes_by_component", lambda *a, **kw: {"text_encoder": {"w": 5 * GB}})
    if hasattr(solver, "_assign_drain_cliffs"):       # the Triton twin's drain cliffs
        monkeypatch.setattr(solver, "_assign_drain_cliffs", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_assign_attention_budgets", lambda *a, **kw: None)
    return solver, _Container(), profile, mod.InputConfig(batch_size=1), mode, probes


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_busy_card_with_no_reload_rate_is_re_planned_streamed(branch, monkeypatch, tmp_path):
    solver, container, profile, ic, mode, probes = _busy_card_solver(branch, monkeypatch, tmp_path)
    plan = solver.solve_smart(container, profile, ic, mode=mode)
    assert probes == ["compiled" if mode == "compiled" else "triton"], "the 4.9 GB probe was tried once, idle-sized"
    assert plan.strategy == "layer_streaming", plan.strategy
    assert plan.busy_replan is not None and not plan.execution_door, (plan.busy_replan, plan.execution_door)
    assert abs(plan.busy_replan["free_now_mb"] - FREE_MB) < 1
    assert "machine busy" in plan.selection_reason and "not estimated" in plan.selection_reason, plan.selection_reason


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_streamed_busy_plan_goes_through_the_slow_plan_consent(branch, monkeypatch, tmp_path):
    solver, container, profile, ic, mode, _probes = _busy_card_solver(branch, monkeypatch, tmp_path)
    plan = solver.solve_smart(container, profile, ic, mode=mode)
    slow_plan = importlib.import_module(f"neurobrix.{branch}.prism.slow_plan")
    got = slow_plan.assess_slow_plan(plan, profile)
    assert got.requires_slow_consent and got.estimate_s is None, got


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_doors_refusal_names_the_memory_other_processes_hold(branch, monkeypatch, tmp_path):
    solver, container, profile, ic, mode, _probes = _busy_card_solver(branch, monkeypatch, tmp_path, rate_known=True)
    plan = solver.solve_smart(container, profile, ic, mode=mode, replan=False)       # the facts' plan, the door said
    assert plan.execution_door and "11868 MB held by other processes" in plan.execution_door, plan.execution_door
    assert "below its declared capacity" not in plan.execution_door


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_devices_reading_carries_what_others_hold_to_the_door(branch, monkeypatch):
    """`_prepare_devices` keeps the reading's held figure beside its free one (the door's words), the budget unmoved."""
    P = f"neurobrix.{branch}.prism"
    mod = importlib.import_module(f"{P}.solver")
    structure = importlib.import_module(f"{P}.structure")
    reading = importlib.import_module(f"{P}.memory_budget").DeviceReading(
        kind="device", capacity_mb=16151, free_mb=FREE_MB, held_by_others_mb=HELD_MB, own_context_mb=306,
        measured=True, source="injected: a V100-16GB another process holds 11 868 MB of")
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    monkeypatch.setattr(mod, "read_device_sharing", lambda _index: reading)
    spec = structure.DeviceSpec(
        index=0, name="Tesla V100-SXM2-16GB", memory_mb=16151, compute_capability="7.0",
        supports_dtypes=["float32", "float16", "bfloat16"], architecture="volta",
        brand=structure.DeviceBrand.NVIDIA, unified_memory=False)
    spec.runtime_total_mb, spec.runtime_context_mb = 16151, 306
    profile = structure.PrismProfile(id="v100", vendor="nvidia", devices=[spec])
    solver = mod.PrismSolver()
    solver._mode = "triton" if branch == "triton" else "compiled"
    d, = solver._prepare_devices(profile)
    assert d.live_free_mb == FREE_MB and d.live_held_mb == HELD_MB, (d.live_free_mb, getattr(d, "live_held_mb", None))
    assert d.external_used_mb == 0.0, "the plan's budget never takes what others hold off (the door decides)"
