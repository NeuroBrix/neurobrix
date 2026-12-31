"""S2 (the supervisor, 2026-10-27 22:20 and the decision of 23:00): a machine whose GENERATED profile and architecture
vendor file state no measured facts is probed at its first launch (`autodetect.ensure_measured_facts`, through
`facts_probe`, the measuring tool's own primitives) for the device and host facts; the engine's LOADER rate is measured
by the loader itself at its first real load (`note_loader_rate`), cold then warm - until then Prism ranks without an
estimate and says so.

What each test would do if the code were wrong: a generated profile left unprobed (red); a committed profile written
(red); a fact the profile or its vendor file already states measured again (red); a loader rate kept after its warm
reading, or written for a load too small to time (red)."""
from __future__ import annotations

import json

import pytest
import yaml

from neurobrix.pytorch.prism import autodetect as A
from neurobrix.pytorch.prism import owed_facts as OF
from neurobrix.pytorch.prism import facts_probe as P
from neurobrix.pytorch.prism.kept_launch_facts import card_key

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

CALLS = []


@pytest.fixture
def hw(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    CALLS.clear()
    # the compiled engine's GEMM is torch.mm: mocked, or the probe times real GEMMs on the host's CPU for minutes
    monkeypatch.setattr(P, "matmul_tflops_for_engine", lambda t, *a, **k: CALLS.append(("mm", t)) or {"best": 10.0})
    monkeypatch.setattr(P, "copies", lambda *a, **k: CALLS.append(("copies",)) or
                        {"memory_gbps": 500.0, "h2d_gbps": 10.0, "d2h_gbps": 9.0, "h2d_pageable_gbps": 5.0})
    monkeypatch.setattr(P, "host_matmul_gflops", lambda *a, **k: CALLS.append(("hmm",)) or 300.0)
    monkeypatch.setattr(P, "host_memory_gbps", lambda *a, **k: CALLS.append(("hmem",)) or 20.0)
    # the runtime's total and own context on each card (255bc661d), read in a child on the real card: mocked like the
    # other probes, so the expected keys do not depend on whether this host has a card
    monkeypatch.setattr(P, "card_facts_in_a_child", lambda index: CALLS.append(("card", index)) or
                        {"runtime_total_mb": 16000, "runtime_context_mb": 300})
    # the launched engine's runtime base (line 3 of the ruling of 22/11/2026 17:43): its own child, not this test's
    monkeypatch.setattr(A, "_measure_runtime_base_mb", lambda engine: 800)
    return tmp_path


def _profile(hw, name, device):
    (hw / f"{name}.yml").write_text(yaml.safe_dump({"id": name, "devices": [device, dict(device)]}))


DEV = {"brand": "nvidia", "model": "Unknown-Card", "architecture": "unknownarch", "supports_dtypes": ["float16", "float32"]}


def test_a_generated_profile_without_facts_is_probed_once_and_written(hw):
    _profile(hw, "default-abc", DEV)
    # host_memory_gbps is measured at first launch (~20 ms host copy), while host_matmul_gflops stays deferred
    assert set(A.ensure_measured_facts("default-abc")) == {"measured", "runtime_card_facts", "host_memory_gbps"}
    data = yaml.safe_load((hw / "default-abc.yml").read_text())
    for d in data["devices"]:
        # each engine's own figures, under its name (`engine_facts`, qa 1877a B4): this launch's, the compiled engine's
        assert d["runtime_total_mb"] == 16000 and d["runtime_context_mb"] == {"compiled": 300}
        assert d["measured"]["matmul_tflops"] == {"compiled": {"float16": 10.0, "float32": 10.0}}
        assert d["measured"]["h2d_gbps"] == {"compiled": 10.0}
        assert "first launch" in d["measured"]["source"] and "weight_load_gbps" not in d["measured"]
        assert "vmm_chunk_bytes" not in d["measured"]          # the Triton engine's fact: a compiled launch reads none
    assert data["host_measured"]["host_memory_gbps"] == {"compiled": 20.0}
    assert "host_matmul_gflops" not in data["host_measured"]
    assert any(c[0] == "hmem" for c in CALLS) and not any(c[0] == "hmm" for c in CALLS)
    CALLS.clear()
    # owed_facts.measure_host_facts measures only the deferred host_matmul_gflops (never re-measures host_memory_gbps)
    assert OF.measure_host_facts("default-abc") == ["host_matmul_gflops"]
    assert any(c[0] == "hmm" for c in CALLS) and not any(c[0] == "hmem" for c in CALLS)
    host_after = yaml.safe_load((hw / "default-abc.yml").read_text())["host_measured"]
    assert host_after["host_memory_gbps"] == {"compiled": 20.0}
    assert host_after["host_matmul_gflops"] == {"compiled": 300}
    CALLS.clear()
    assert A.ensure_measured_facts("default-abc") == {} and CALLS == []


def test_a_committed_profile_is_never_written(hw, tmp_path):
    _profile(hw, "c4140-something", DEV)
    before = (hw / "c4140-something.yml").read_text()
    assert A.ensure_measured_facts("c4140-something") == {}
    assert not A.note_loader_rate("c4140-something", "triton", "bfloat16", "device", 1 << 30, 1.0, "m:c")
    assert (hw / "c4140-something.yml").read_text() == before and CALLS == []


def test_what_the_vendor_file_states_is_not_probed_again(hw):
    """A V100 (volta.yml states the device facts): its device facts are not probed again (the host's, which volta.yml
    does not state, wait for a host-held plan's pricing since the ruling of 22/11/2026 17:43, line 5)."""
    _profile(hw, "default-v100", {"brand": "nvidia", "model": "Tesla V100-SXM2-16GB", "architecture": "volta",
                                  "compute_capability": "7.0", "supports_dtypes": ["float16", "float32"]})
    # the runtime's own context on the card and host_memory_gbps are the machine's, which volta.yml does not state
    assert set(A.ensure_measured_facts("default-v100")) == {"runtime_card_facts", "host_memory_gbps"}
    assert not any(c[0] in ("mm", "copies") for c in CALLS), CALLS


def test_the_loader_measures_itself_cold_then_warm_then_stops(hw):
    _profile(hw, "default-abc", DEV)
    A.ensure_measured_facts("default-abc")
    assert not A.note_loader_rate("default-abc", "triton", "bfloat16", "device", 1 << 20, 0.01, "m:c"), "too small"
    assert A.note_loader_rate("default-abc", "triton", "bfloat16", "device", 2 * 10 ** 9, 2.0, "m:c")
    assert A.note_loader_rate("default-abc", "triton", "bfloat16", "device", 4 * 10 ** 9, 2.0, "m:c")
    assert not A.note_loader_rate("default-abc", "triton", "bfloat16", "device", 4 * 10 ** 9, 1.0, "m:c")
    d = yaml.safe_load((hw / "default-abc.yml").read_text())["devices"][1]["measured"]
    assert d["weight_load_gbps"]["triton"]["BF16"]["device"] == {"cold": 1.0, "warm": 2.0}
    assert d["matmul_tflops"]["compiled"]["float16"] == 10.0, "the probe's facts kept beside the loader's"


def test_the_engine_measures_its_per_token_reload_once_on_a_generated_profile(hw):
    """The supervisor 2026-11-02 06:40 (B): the per-token reload rate a layer_streaming plan pays is a profile fact the
    engine measures itself at a real reload (`note_reload_rate`), per engine and stored dtype, written once into a
    GENERATED profile's host_measured; a committed profile is never written, a reload too small to time is not kept.
    What this test would do if the code were wrong: a second measure overwriting the first, a committed profile written,
    or the rate filed under another key than the estimator reads (time_estimate.reload_bps) - RED."""
    from neurobrix.pytorch.prism import time_estimate as T
    _profile(hw, "default-abc", DEV)
    A.ensure_measured_facts("default-abc")
    assert not A.note_reload_rate("default-abc", "compiled", "bfloat16", 1 << 20, 0.01, "m:c"), "too small"
    assert A.note_reload_rate("default-abc", "compiled", "bfloat16", 2 * 10 ** 9, 2.0, "m:c")
    assert not A.note_reload_rate("default-abc", "compiled", "bfloat16", 8 * 10 ** 9, 2.0, "m:c"), "written once"
    assert A.note_reload_rate("default-abc", "triton", "bfloat16", 3 * 10 ** 9, 2.0, "m:c")
    from neurobrix.core.config import engine_facts as EF
    host = yaml.safe_load((hw / "default-abc.yml").read_text())["host_measured"]
    assert host["weight_reload_gbps"] == {"compiled": {"BF16": 1.0}, "triton": {"BF16": 1.5}}
    resolved = EF.of_engine(host, EF.HOST_KEYED, "compiled", "default-abc: host_measured")
    assert abs(T.reload_bps(T.host_facts(resolved), "compiled", "bfloat16") - 1e9) < 1
    _profile(hw, "c4140-something", DEV)
    assert not A.note_reload_rate("c4140-something", "compiled", "bfloat16", 2 * 10 ** 9, 2.0, "m:c")


@pytest.mark.branch_side("pytorch")     # it chooses the compiled engine itself
def test_an_unsteady_reload_is_kept_at_its_low_draw_until_a_steady_one(hw, monkeypatch):
    """The supervisor 2026-11-02 09:50: a profile fact a neighbour can disturb is no fact - so three runs that disagree
    were never written, and every later launch on a busy machine probed again (the catalogue's kept homes, 2026-11-19:
    TinyLlama owed BF16 three launches in a row). The orchestrator's ruling (2026-11-19): the planner needs the figure
    before the run, so the measure is KEPT with its spread and date and priced at its low draw; the first steady three
    replace it; an unsteady one never replaces a kept figure. What this test would do if the code were wrong: nothing
    kept after an unsteady three (red: the probe owed again), the high or median draw priced (red), a steady measure
    not replacing it (red), a second unsteady measure moving it (red)."""
    from neurobrix.pytorch.strategies import layer_streaming as LS
    from neurobrix import branch_door
    branch_door.choose("compiled")                      # this process runs the PyTorch branch, whose Prism is A
    _profile(hw, "default-abc", DEV)
    A.ensure_measured_facts("default-abc")
    monkeypatch.setattr(A, "ACTIVE_HARDWARE_ID", "default-abc")
    monkeypatch.setattr(A, "stored_major", lambda *a: "bfloat16")
    monkeypatch.setattr(LS, "_RELOAD_DRAWS", {})
    ex = type("E", (), {"mode": "compiled"})()

    def host():
        return yaml.safe_load((hw / "default-abc.yml").read_text()).get("host_measured") or {}

    def written():
        return (host().get("weight_reload_gbps") or {}).get("compiled", {}).get("BF16")

    for b, s in ((10 ** 9, 1.0), (10 ** 9, 2.0), (10 ** 9, 1.0)):       # 1, 0.5, 1 GB/s: not steady
        LS._note_reload(ex, "/x", "lm", b, s)
    assert written() == 0.5, written()
    spread = host()["weight_reload_spread"]["compiled"]["BF16"]
    assert spread["low"] == 0.5 and spread["high"] == 1.0 and spread["measured"]
    LS._note_reload(ex, "/x", "lm", 10 ** 9, 4.0)                        # 0.5, 1, 0.25: unsteady again, kept as is
    assert written() == 0.5
    for b, s in ((10 ** 9, 1.0), (10 ** 9, 1.02), (10 ** 9, 0.99)):      # steady around 1 GB/s: replaces it
        LS._note_reload(ex, "/x", "lm", b, s)
    assert written() is not None and abs(written() - 0.98) < 0.03, written()
    assert "weight_reload_spread" not in host()
    # the launch's check finds it kept: no reload probe owed for this engine and stored dtype
    assert A.STORED_DTYPES["bfloat16"] in host()["weight_reload_gbps"]["compiled"]


def _decide(reload_gbps):
    """The faster of two plans for one generating component, as Prism ranks them (`time_estimate.plan_seconds`): it
    streamed (a quarter of it reloaded at the second use, at `reload_gbps`) or loaded on demand by each of the three
    phases that use it (lazy: 4 GB cold, then twice warm)."""
    from neurobrix.pytorch.prism import time_estimate as T
    from neurobrix.pytorch.prism.work import Work
    gb = 10 ** 9
    dev = T.DeviceFacts(matmul_flops={"float16": 100e12}, memory_bps=800 * gb, h2d_bps=10 * gb,
                        load_rates={"compiled": {"BF16": {"device": {"cold": 1.0, "warm": 2.0}}}})
    host = T.HostFacts(matmul_flops=1e12, memory_bps=10 * gb, reload_gbps={"compiled": {"BF16": reload_gbps}})
    works, uses = {"lm": Work(flops=10 ** 9, weight_bytes=4 * gb)}, {"lm": 2}
    kw = dict(engine="compiled", stored={"lm": "bfloat16"}, held={"lm": 0.75}, phases={"lm": 3})
    plans = {s: T.plan_seconds(s, {"lm": "cuda:0"}, works, uses, {"cuda:0": dev}, host, {"lm": "float16"}, **kw)
             for s in ("layer_streaming", "lazy_sequential")}
    return min(plans, key=plans.get)


def test_a_plan_from_the_kept_figure_holds_across_its_spread():
    """The ruling's proof: plans made from the low draw and from the high draw take the same decision, or differ - and
    then the kept figure (the low draw, by rule) takes the safe one, never a streamed plan only the fast draw ranks
    first. Two spreads: one where both draws stream, one where only the high draw would."""
    assert _decide(4.0) == _decide(6.0) == "layer_streaming"            # same decision across the spread
    low, high = 0.2, 6.0
    assert _decide(high) == "layer_streaming" and _decide(low) == "lazy_sequential"
    kept = min(low, high)                                              # what note_reload_rate(spread=) writes
    assert _decide(kept) == _decide(low) == "lazy_sequential"          # the safe one: no reload promised at the fast draw


def test_a_profile_s_host_facts_lie_over_its_vendor_s_key_by_key():
    """The Dell's 1.12 rule (2026-11-03 22:54): the vendor's host_measured (the architecture's) under the profile's (this
    machine's, measured by the engine), key by key into its tables. What this would do if the profile's block replaced the
    vendor's (the rule before): the vendor's host_slab_gbps and its triton reload rate lost - RED."""
    from neurobrix.pytorch.prism.loader import _over
    vendor = {"host_slab_gbps": 3.0, "host_matmul_gflops": 100, "weight_reload_gbps": {"triton": {"BF16": 2.1}}}
    prof = {"host_matmul_gflops": 300, "weight_reload_gbps": {"compiled": {"BF16": 1.0}, "triton": {"F32": 0.5}}}
    assert _over(vendor, prof) == {"host_slab_gbps": 3.0, "host_matmul_gflops": 300,
                                   "weight_reload_gbps": {"triton": {"BF16": 2.1, "F32": 0.5}, "compiled": {"BF16": 1.0}}}
    assert _over(None, prof) == prof and _over(vendor, None) == vendor


def _container(root, name, comp, dtype, nbytes):
    c = root / name / "components" / comp
    c.mkdir(parents=True)
    (root / name / "manifest.json").write_text("{}")
    (c / "graph.json").write_text("{}")
    (c / "weights_index.json").write_text(json.dumps({"tensors": {"w": {"dtype": dtype, "size_bytes": nbytes}}}))
    with open(c / "w.safetensors", "wb") as f:
        f.truncate(nbytes)                       # sparse: the size is what the probe reads


def test_a_streamed_pricing_reloads_the_smallest_component_of_each_unstated_stored_dtype(hw, tmp_path, monkeypatch):
    """The supervisor 2026-11-03 22:50: the per-piece reload rate is measured by the engine (since the ruling of
    22/11/2026 17:43, line 4: when Prism prices a streamed candidate, not at the first launch), per
    stored dtype of the cache neither block states, on the smallest component stored so (at least the loader-rate floor)
    - before, only a streamed run measured it and Prism refused to plan one without it. What this would do if the code
    were wrong: no probe (the fact never measured), a component under the floor or not the smallest, or a stated rate
    measured again - RED."""
    from neurobrix.pytorch.prism import arena_probe as AP
    import neurobrix.core.paths as paths
    cache = tmp_path / "cache"
    floor = A.LOADER_RATE_MIN_BYTES
    _container(cache, "big", "lm", "bfloat16", 4 * floor)
    _container(cache, "small", "lm", "bfloat16", 2 * floor)
    _container(cache, "tiny", "lm", "bfloat16", floor // 2)
    _container(cache, "f32", "net", "float32", 3 * floor)
    _container(cache, "huge", "lm", "float16", 64 << 30)        # larger than the card: never reloaded whole
    monkeypatch.setattr(paths, "cache_dir", lambda: cache)
    monkeypatch.setattr(P, "gemv_gbps", lambda *a, **k: 100.0)          # the other first-launch probes: not this test's
    probed = []
    monkeypatch.setattr(AP, "child", lambda d, c, h, e: probed.append((d.rsplit("/", 1)[1], c, e)) or
                        {"container": d, "component": c, "draws": []})
    _profile(hw, "default-abc", {**DEV, "memory_mb": 16384})
    A.ensure_measured_facts("default-abc", "compiled")
    # line 4 of the ruling of 22/11/2026 17:43: the first launch owes no reload; Prism asks for it when it prices a
    # streamed candidate (`owed_facts.measure_owed` -> `measure_reload_rates`)
    assert probed == [], "reloaded at the first launch, before any streamed candidate was priced"
    OF.measure_reload_rates("default-abc", "compiled")
    assert sorted(probed) == [("f32", "net", "compiled"), ("small", "lm", "compiled")], probed
    data = yaml.safe_load((hw / "default-abc.yml").read_text())
    data.setdefault("host_measured", {})["weight_reload_gbps"] = {"compiled": {"BF16": 2.0, "F32": 1.0}}
    # kept under this driver and library (an unkeyed rate is of an older launch and measured again: drop_stale)
    data["host_measured"]["weight_reload_under"] = card_key()
    (hw / "default-abc.yml").write_text(yaml.safe_dump(data))
    probed.clear()
    OF.measure_reload_rates("default-abc", "compiled")
    assert probed == [], "a stated rate is not measured again"


def test_the_reload_counts_an_nbxtensor_s_bytes():
    """Flex.1-alpha triton, 2026-11-04: `_weights_bytes` took `nbytes` first, a METHOD on Tensor (ATen's API), and died
    on int(method) at the first streamed reload. What this would do if the order came back: TypeError - RED."""
    from neurobrix.triton.strategies import layer_streaming as LS
    from nbxtensor import Tensor
    w = Tensor.__new__(Tensor)
    w._nbytes = 4 * 8 * 4
    ex = type("E", (), {"_weights": {"w": w, "none": None}})()
    assert LS._weights_bytes(ex) == 4 * 8 * 4


def test_the_reload_counts_a_zero_size_nbxtensor_as_zero():
    """Sana's text encoder holds zero-size constants (shape (0,), `_nbytes` 0): `_nbytes or nbytes` fell through to the
    METHOD and 0.6.3's first launch from PyPI died on int(method) in the arena probe's reload (2026-11-09). Red if a
    count of 0 is read as absent."""
    from neurobrix.triton.strategies import layer_streaming as LS
    from nbxtensor import Tensor
    w = Tensor.__new__(Tensor)
    w._nbytes = 4 * 8 * 4
    c = Tensor.__new__(Tensor)
    c._nbytes = 0
    ex = type("E", (), {"_weights": {"w": w, "c": c,
                                     "_arenas": {0: object()}}})()       # the arenas the weights are views of: not counted
    assert LS._weights_bytes(ex) == 4 * 8 * 4


def test_a_probe_in_a_child_reads_the_facts_measured_before_it(hw, monkeypatch, tmp_path):
    """A child probe (the reload rate, the arena factor) reads the profile from disk, and the engine it starts refuses by
    name a fact the profile lacks: on a clean machine (the stable's install test, 2026-11-05) the first child's Triton
    pool refused the vmm_chunk_bytes measured in the parent and not yet written. Red if a child is started before the
    in-process facts are on disk (the compiled ones: the GEMM, the copies)."""
    from neurobrix.pytorch.prism import arena_probe as AP
    from neurobrix.core import paths
    cache = tmp_path / "cache"
    comp = cache / "M" / "components" / "c"
    comp.mkdir(parents=True)
    (comp / "w.safetensors").write_bytes(b"\0" * (A.LOADER_RATE_MIN_BYTES + 1))
    monkeypatch.setattr(paths, "cache_dir", lambda: cache)
    monkeypatch.setattr(A, "stored_major", lambda root, name: next(iter(A.STORED_DTYPES)))
    monkeypatch.setattr(P, "gemv_gbps", lambda *a, **k: 100.0)
    seen = []

    def child(root, component, hardware_id, engine):
        seen.append(yaml.safe_load((hw / f"{hardware_id}.yml").read_text())["devices"][0].get("measured", {}))
        return {"container": "M", "component": "c", "draws": [(1, 1.0)]}
    monkeypatch.setattr(AP, "child", child)
    _profile(hw, "default-abc", {**DEV, "memory_mb": 16384})
    A.ensure_measured_facts("default-abc", "compiled")
    OF.measure_reload_rates("default-abc", "compiled")        # asked by Prism when it prices a streamed candidate
    assert seen and all(m.get("matmul_tflops") and m.get("h2d_gbps") == {"compiled": 10.0} for m in seen), seen


def test_cpu_only_generated_profile_measures_host_memory_gbps_at_first_launch(hw):
    """A CPU-only generated profile (devices: []) still measures host_memory_gbps at first launch."""
    (hw / "default-cpu.yml").write_text(yaml.safe_dump({"id": "default-cpu", "devices": []}))
    added = A.ensure_measured_facts("default-cpu")
    assert added == {"host_memory_gbps": 20.0}
    data = yaml.safe_load((hw / "default-cpu.yml").read_text())
    assert data["host_measured"]["host_memory_gbps"] == {"compiled": 20.0}
    assert "host_matmul_gflops" not in data["host_measured"]
    assert A.ensure_measured_facts("default-cpu") == {}


def test_triton_first_launch_measures_host_memory_gbps_and_defers_host_matmul(tmp_path, monkeypatch):
    """Triton twin measures host_memory_gbps via nbxtensor.device.host_measure() at first launch while keeping
    host_matmul_gflops deferred to owed_facts.measure_host_facts."""
    from neurobrix.triton.prism import autodetect as TA
    from neurobrix.triton.prism import owed_facts as TOF
    from neurobrix.triton.prism import facts_probe as TP
    from nbxtensor import device as _nbx_device

    monkeypatch.setattr(TA, "HARDWARE_DIR", tmp_path)
    triton_calls = []

    class _FakeHostMeasure:
        def host_memory_gbps(self, nbytes):
            triton_calls.append(("hmem", nbytes))
            return 35.5

        def host_matmul_gflops(self, n):
            triton_calls.append(("hmm", n))
            return 410.0

    monkeypatch.setattr(_nbx_device, "host_measure", lambda: _FakeHostMeasure())
    (tmp_path / "default-cpu-t.yml").write_text(yaml.safe_dump({"id": "default-cpu-t", "devices": []}))
    added = TA.ensure_measured_facts("default-cpu-t")
    assert added == {"host_memory_gbps": 35.5}
    assert [c[0] for c in triton_calls] == ["hmem"]
    data = yaml.safe_load((tmp_path / "default-cpu-t.yml").read_text())
    assert data["host_measured"]["host_memory_gbps"] == {"triton": 35.5}
    assert "host_matmul_gflops" not in data["host_measured"]

    triton_calls.clear()
    assert TOF.measure_host_facts("default-cpu-t") == ["host_matmul_gflops"]
    assert [c[0] for c in triton_calls] == ["hmm"]
    data2 = yaml.safe_load((tmp_path / "default-cpu-t.yml").read_text())
    assert data2["host_measured"]["host_memory_gbps"] == {"triton": 35.5}
    assert data2["host_measured"]["host_matmul_gflops"] == {"triton": 410}
    assert TA.ensure_measured_facts("default-cpu-t") == {}


def test_pytorch_time_estimate_measured_wins_over_declared_and_missing_refuses():
    """PyTorch twin precedence: measured memory_gbps / host_memory_gbps always wins over declared datasheet/platform
    values; declared values are used when measured lacks the key; missing both raises MissingFact."""
    from neurobrix.pytorch.prism import time_estimate as T
    from neurobrix.pytorch.prism import loader as L

    df = T.device_facts({"matmul_tflops": {"float16": 50.0}, "memory_gbps": 779.0, "h2d_gbps": 8.0},
                        "cuda:0", declared_memory_gbps=900.0)
    assert df.memory_bps == pytest.approx(779e9)
    df_decl = T.device_facts({"matmul_tflops": {"float16": 50.0}, "h2d_gbps": 8.0},
                             "cuda:0", declared_memory_gbps=900.0)
    assert df_decl.memory_bps == pytest.approx(900e9)
    with pytest.raises(T.MissingFact, match="memory_gbps"):
        T.device_facts({"matmul_tflops": {"float16": 50.0}, "h2d_gbps": 8.0}, "cuda:0")

    assert T.host_facts({"host_memory_gbps": 11.0}, declared_memory_gbps=140.8).memory_bps == pytest.approx(11e9)
    assert T.host_facts(None, declared_memory_gbps=140.8).memory_bps == pytest.approx(140.8e9)
    with pytest.raises(T.MissingFact, match="host_measured"):
        T.host_facts(None)

    h100 = L.load_profile("h100-80g")
    assert h100.devices[0].memory_bandwidth_gbps == 3350.0
    assert h100.host_memory_bandwidth_gbps == 307.2
