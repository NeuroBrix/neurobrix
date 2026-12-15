"""Prism prices a plan's host footprint from the plan it chose - on the compiled engine, from the runtime's own
rules - so a host ledger reserves what the plan says and a measured peak can judge it.

The owner's rule of 2026-09-27 14:27: never a per-model table; the plan's placement on this profile.
Each case below is one rule of pytorch/prism/host_footprint.py, read from the runtime; before this branch
the module does not exist and every case fails.
"""
from types import SimpleNamespace as NS

from neurobrix.pytorch.prism import host_footprint as H

MB = 1 << 20
DT = {"float16": 2, "bfloat16": 2, "float32": 4}


def _plan(loading="lazy", **comps):
    components, memory = {}, {}
    for name, (device, dtype, shard_map, w, a, o) in comps.items():
        components[name] = NS(device=device, dtype=dtype, shard_map=shard_map)
        memory[name] = NS(weight_bytes=w, activation_bytes=a, overhead_bytes=o)
    return NS(components=components, component_memory=memory, loading_mode=loading)


def test_compiled_host_compute_holds_fp32_weights_and_activations():
    plan = _plan(vae=("cpu", "float16", {"s0": "cpu"}, 100 * MB, 30 * MB, 5 * MB))
    f = H.host_footprint(plan, {"vae": {"w": 100 * MB}}, {"vae": {"s0": 100 * MB}},
                         None, DT, load_workers=1)
    assert f["steady"]["vae"] == 200 * MB + 30 * MB + 5 * MB


def test_compiled_zero3_holds_the_share_of_weights_on_host_shards():
    plan = _plan(lm=("cuda:0", "float16", {"s0": "cpu", "s1": "cpu", "s2": "cuda:0", "s3": "cuda:0"},
                     400 * MB, 50 * MB, 10 * MB))
    f = H.host_footprint(plan, {"lm": {f"w{i}": 100 * MB for i in range(4)}}, {"lm": {f"s{i}": 100 * MB for i in range(4)}},
                         None, DT, load_workers=1, pinned_in_flight=1)
    assert f["steady"]["lm"] == 200 * MB


def test_lazy_holds_the_largest_eager_holds_them_all():
    comps = dict(a=("cpu", "float32", {"s": "cpu"}, 10 * MB, 0, 0), b=("cpu", "float32", {"s": "cpu"}, 30 * MB, 0, 0))
    sizes, shards = {"a": {"w": 1}, "b": {"w": 1}}, {"a": {"s": 1}, "b": {"s": 1}}
    assert H.host_footprint(_plan("lazy", **comps), sizes, shards, None, DT,
                            load_workers=1)["steady_bytes"] == 30 * MB
    assert H.host_footprint(_plan("eager", **comps), sizes, shards, None, DT,
                            load_workers=1)["steady_bytes"] == 40 * MB


def test_a_compiled_whole_load_is_priced_per_read_and_a_host_held_component_unpinned():
    # Every compiled load reads one shard per worker by positioned reads of at most the load's bound (the read size,
    # never above the largest tensor), through a ring of `pinned_in_flight` pinned slots onto a card, and empties the
    # pinned host cache when the component ends (core/io/weight_loader.py, core/io/direct_safetensors.py); a component
    # HELD on the host loads there unpinned and is copied, one weight at a time, into one block registered once filled
    # (pytorch/strategies/pinned_block.py). What this does if the price were wrong: the whole component read and pinned
    # (2 x its bytes: Qwen3-Coder-30B priced 115 GB of loading for 57.6 GB of weights, measured 62.5 GB peak) - red.
    keys = {"lm": {f"w{i}": (i + 1) * MB for i in range(20)}}
    shards = {"lm": {f"s{i}": 21 * MB for i in range(10)}}
    lm = sum(range(1, 21)) * MB
    on_card = _plan(lm=("cuda:0", "float16", {}, 0, 0, 0))
    f = H.host_footprint(on_card, keys, shards, None, DT, {"lm": {"float16"}},
                         load_workers=2, pinned_in_flight=1)
    # the bound: the largest tensor, 20 MB (under the 64 MiB read size), pinned at its class, 32 MiB; 2 workers, each a
    # read of the bound and 1 slot, twice (10 shards for 2 workers: a ring of a smaller class may stay cached)
    assert f["transient_bytes"] == 2 * (20 + 1 * 2 * 32) * MB < 2 * lm
    held = _plan(lm=("cuda:0", "float16", {f"s{i}": "cpu" for i in range(10)}, lm, 0, 0))
    g = H.host_footprint(held, keys, shards, None, DT, {"lm": {"float16"}},
                         load_workers=2, pinned_in_flight=1)
    # unpinned: one run per worker, at most the bound (no conversion: stored at the plan's width)
    assert g["transient_bytes"] == 2 * 20 * MB and g["steady"]["lm"] == lm


def test_the_base_is_the_profiles_measurement_or_is_said_to_be_missing():
    plan = _plan(lm=("cuda:0", "float16", {}, 0, 0, 0))
    f = H.host_footprint(plan, {"lm": {}}, {"lm": {}}, 512, DT)
    assert f["base_bytes"] == 512 * MB and f["base_measured"] and f["total_bytes"] == 512 * MB
    f = H.host_footprint(plan, {"lm": {}}, {"lm": {}}, None, DT)
    assert f["base_bytes"] == 0 and not f["base_measured"]


def test_the_planning_process_resident_memory_is_part_of_the_figure():
    # The parsed container is held by the process that plans (1.5-4.8x its JSON bytes, not a constant):
    # it is read from the process, then the engine's measured addition and the plan's holdings go on top.
    plan = _plan(lm=("cuda:0", "float16", {}, 0, 0, 0))
    f = H.host_footprint(plan, {"lm": {}}, {"lm": {}}, 100, DT, resident_bytes=300 * MB)
    assert f["resident_bytes"] == 300 * MB and f["total_bytes"] == 400 * MB
    assert "resident 300 MB" in H.summary(f)
    assert H.process_footprint_now() > 0


def test_a_mode_names_its_engine():
    assert H.engine_of("triton_sequential") == "triton" and H.engine_of("compiled") == "compiled"


def test_a_unified_device_s_plan_is_held_on_the_host():
    """The Mac, 2026-10-03: on a unified device the plan's device bytes are host bytes, so the host
    figure a ledger reserves carries them; on a discrete card it carries nothing more.
    Injection: `device_bytes` left out of `total_bytes` -> the unified total equals the discrete one, RED."""
    plan = _plan(lm=("mps", "float16", {}, 0, 0, 0))
    discrete = H.host_footprint(plan, {"lm": {"w": 10 * MB}}, {"lm": {"s0": 10 * MB}}, None, DT, load_workers=1)
    unified = H.host_footprint(plan, {"lm": {"w": 10 * MB}}, {"lm": {"s0": 10 * MB}}, None, DT, load_workers=1,
                               device_bytes=18085 * MB)
    assert discrete["device_bytes"] == 0
    assert unified["total_bytes"] == discrete["total_bytes"] + 18085 * MB
    assert "device plan 18085 MB (unified)" in H.summary(unified)
    assert "device plan" not in H.summary(discrete)


def test_the_solver_counts_the_device_plan_only_for_a_unified_profile():
    """Injection: `unified_device_bytes` returning the plan on a discrete card, or 0 on a unified
    one -> RED."""
    from neurobrix.pytorch.prism.solver import unified_device_bytes
    plan = NS(total_memory_mb=18085.0)
    assert unified_device_bytes(plan, NS(devices=[NS(has_unified_memory=True)])) == 18085 * MB
    assert unified_device_bytes(plan, NS(devices=[NS(has_unified_memory=False)] * 4)) == 0


def test_the_solver_prices_its_plan_with_the_containers_figures_and_its_engines_base(monkeypatch):
    """Step 7.9 hands the footprint the plan, the weights index, the shards, the compiled engine's measured base and the
    stored dtypes, each at its own slot. Injection: a figure dropped or read at another slot (the stored dtypes passed
    as None, the base read for another engine) -> RED."""
    from neurobrix.pytorch.prism import layer_partition, load_ceiling, solver as SV
    s = SV.PrismSolver()
    s._mode = "compiled"
    sizes, shards, stored = {"lm": {"w": 10 * MB}}, {"lm": {"s0": 10 * MB}}, {"lm": {"bfloat16"}}
    for name, value in (("_weight_sizes_by_component", sizes), ("_stored_dtypes_by_component", stored),
                        ("_file_backed_experts", {}), ("_streamed_loads", {}), ("_output_bytes", 0),
                        ("_peak_loaded_bytes", 0), ("_host_budget_mb", 0.0)):
        monkeypatch.setattr(s, name, lambda *a, _v=value, **k: _v)
    monkeypatch.setattr(s, "_host_ram_ledger", lambda *a, **k: NS(extra_mb={}))
    monkeypatch.setattr(SV, "unified_device_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(layer_partition, "hold_on_host", lambda *a, **k: False)
    seen = []
    monkeypatch.setattr(load_ceiling, "settle", lambda plan, profile, price, *a: seen.append(price(1)))
    monkeypatch.setattr(H, "host_footprint", lambda *a, **k: (a, k))
    plan = _plan(lm=("cuda:0", "bfloat16", {}, 10 * MB, 0, 0))
    plan.strategy = "single_gpu"
    profile = NS(cpu=NS(runtime_base_mb={"compiled": 690, "triton": 226}), devices=[])
    s._price_host_footprint(plan, profile, NS(get_shard_sizes=lambda: shards), [])
    (args, kw), = seen
    assert args[0] is plan and args[1:4] == (sizes, shards, 690) and args[5] == stored, args
    assert kw["load_workers"] == 1


def test_the_figure_names_the_compiled_engine():
    """Injection: the figure labelled with another engine -> RED."""
    f = H.host_footprint(_plan(lm=("cuda:0", "float16", {}, 0, 0, 0)), {"lm": {}}, {"lm": {}}, None, DT)
    assert f["engine"] == "compiled" and "on the compiled engine" in H.summary(f)
