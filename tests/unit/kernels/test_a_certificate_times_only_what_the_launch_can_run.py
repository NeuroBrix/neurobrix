"""A certificate compares what the launch can run, and nothing else.

Where the library's launch rule gives a product to the matrix unit, the configurations of the kernel the unit replaces
never run it. The certifier ran and timed them all the same: 17 of the 19 candidates of an fp16 product on a V100. Now it
proves one of them (the directory's format asks a `config`, and the same key at a launch the rule leaves to that kernel
runs it) and times the unit's declared tiles. The rule is the launch's own (`H.unit_runs`, `launch_keys.key_has_a_choice`),
never written again here. A key that leaves nothing to choose is not certified, and the tables the engine ships hold none.

If the code were wrong: a replaced configuration timed again is seen in `timed`; the wrong candidates, in the entry; the
pass certifying a key no launch forms, in the kept list; a time read from the kernel that does not run, in the price."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.triton.kernels import autotune_certify as AC
from tests.unit.kernels._vendor_file import bind_vendor_file

KEY = (128, 64, 64, True, False, "fp16", "fp16", "fp16")
WIDE, NARROW = {"block_m": 128}, {"block_m": 64}
TOLERANCE = 1e-2


class _Launch:
    """The harness's launch, its deviations and times given: what was run and what was timed are what is judged."""
    deviation = {"a": 1.0, "b": 1e-3, "c": 1e-3}
    ms = {"a": 9.0, "b": 5.0, "c": 4.0}
    ran, timed = [], []

    def __init__(self, *a):
        pass

    def sweep(self, configs, oracle, tolerance):
        self.ran.extend(configs)
        dev = self.deviation
        return ([(c, dev[c], 1.0) for c in configs if dev[c] <= tolerance],
                [{"config": c, "deviation": dev[c]} for c in configs if dev[c] > tolerance], [])

    def sweep_units(self, runs, oracle, tolerance, bench, excluded, unrun):
        return [(tile, 1e-4, bench(run)) for tile, run in runs]

    def time(self, cfg, bench):
        self.timed.append(cfg)
        return self.ms[cfg]

    def final(self, cfg):
        self.ran.append(f"final {cfg}")


@pytest.fixture
def certify(monkeypatch):
    tuner = SimpleNamespace(arg_names=["out"], cache={}, run=None, nargs=None)
    monkeypatch.setattr(_Launch, "ran", [])
    monkeypatch.setattr(_Launch, "timed", [])
    monkeypatch.setattr(AC._tuning, "autotune_cache", lambda: SimpleNamespace(key_of=lambda *a: KEY))
    monkeypatch.setattr(AC, "synthesize", lambda *a, **k: (lambda contract_half: tuner.run(None), lambda: None, "out"))
    for name, value in (("launch_oracle", lambda *a: SimpleNamespace(describe="given")), ("LaunchUnderTest", _Launch),
                        ("candidate_configs", lambda *a: ["a", "b", "c"]), ("config_dict", lambda c: c),
                        ("stored_config", lambda c: c)):
        monkeypatch.setattr(AC.H, name, value)
    monkeypatch.setattr(AC.C, "output_dtype", lambda *a: "fp16")
    monkeypatch.setattr(AC.C, "certifying", lambda _on: None)
    monkeypatch.setattr(AC, "_regime", lambda: ("clock", None))
    monkeypatch.setattr(AC, "_backend", dict)
    monkeypatch.setattr(AC, "_machine", dict)

    def of(runs, bench=lambda run: run(), **k):
        monkeypatch.setattr(AC.H, "unit_runs", lambda *a: runs)
        return AC.certify_key("matmul", tuner, KEY, TOLERANCE, np.random.default_rng(0), bench=bench, **k)
    return of


def test_a_launch_the_rule_gives_to_the_unit_times_the_unit_s_tiles_alone(certify):
    entry = certify([(WIDE, lambda: 3.0), (NARROW, lambda: 2.0)])
    assert _Launch.timed == [], "a configuration of the kernel the unit replaces was timed"
    assert _Launch.ran == ["a", "b", "final b"], "stopped at the first one proven right"
    assert entry["config"] == "b" and [e["config"] for e in entry["excluded"]] == ["a"]
    assert entry["unit"] == {"tile": NARROW, "deviation": 1e-4, "best_ms": 2.0}
    proof = entry["proof"]
    assert (proof["best_ms"], proof["second_ms"], proof["benched"]) == (2.0, 3.0, 2)
    assert [t["ms"] for t in proof["unit_measured"]["tiles"]] == [2.0, 3.0] and entry["timings"] == []


def test_a_launch_the_rule_leaves_to_the_kernel_times_its_configurations(certify):
    entry = certify([])
    assert _Launch.timed == ["b", "c"] and _Launch.ran == ["a", "b", "c", "final c"]
    assert entry["config"] == "c" and entry["proof"]["best_ms"] == 4.0
    assert "unit" not in entry and "unit_measured" not in entry["proof"]
    assert entry["proof"]["timer"] == AC.H.timer() and "setting_timer" not in entry["proof"]


def test_a_proof_says_which_of_its_times_are_brief(certify, monkeypatch):
    monkeypatch.setattr(_Launch, "deviation", dict.fromkeys("abc", 1e-3))
    proof = lambda entry: (entry["proof"]["benched"], entry["proof"]["benched_at_length"])               # noqa: E731
    entry = certify([], bench=AC._bench_long)
    assert proof(entry) == (3, 2)
    assert [(t["config"], t.get("brief")) for t in entry["timings"]] == [("c", None), ("b", None), ("a", True)]
    assert proof(certify([])) == (3, 3), "a bench of the caller's times each one its own way"
    monkeypatch.setattr(AC, "_regime", lambda: ("witness", {"witness": {}}))
    monkeypatch.setattr(AC, "witnessed_bench", lambda rows, *a: ([(c, d, _Launch.ms[c]) for c, d, _s in rows], {}))
    entry = certify([], bench=AC._bench_long)
    assert proof(entry) == (3, 3) and not any("brief" in t for t in entry["timings"])


@pytest.mark.parametrize("proof, chose", [
    ({}, None), ({"timer": "t2"}, "t2"), ({"timer": "t2", "setting_timer": None}, None), ({"timer": "t3", "setting_timer": "t2"}, "t2")])
def test_a_proof_made_again_keeps_the_name_of_the_timer_that_chose_its_setting(proof, chose):
    assert AC.setting_timer({"proof": proof}) == chose


def test_a_proof_made_again_times_the_shipped_tile_alone(certify):
    entry = certify([(WIDE, lambda: 3.0), (NARROW, lambda: 2.0)], only_config="c", keep_unit=WIDE)
    assert _Launch.timed == [] and _Launch.ran == ["c", "final c"]
    assert entry["proof"]["timer"] == AC.H.timer() and entry["proof"]["setting_timer"] is None, "its choice is the old timer's"
    assert entry["unit"]["tile"] == WIDE and len(entry["proof"]["unit_measured"]["tiles"]) == 1


def test_no_proven_tile_or_no_proven_configuration_is_refused(certify, monkeypatch):
    monkeypatch.setattr(_Launch, "sweep_units", lambda *a: [])
    with pytest.raises(RuntimeError, match="rule gives this launch to the matrix unit"):
        certify([(WIDE, lambda: 3.0)])
    monkeypatch.setattr(_Launch, "deviation", dict.fromkeys("abc", 1.0))
    with pytest.raises(RuntimeError, match="every config diverges"):
        certify([(WIDE, lambda: 3.0)])


def test_a_key_that_leaves_nothing_to_choose_is_left_out_and_counted():
    single = (128, 64, 64, True, False, "fp32", "fp16", "fp32")
    said, summary = [], {}
    with bind_vendor_file("7.0"):
        kept = AC.keys_a_launch_forms({"matmul": [KEY, single], "rmsnorm": [(1, 2)]}, summary, said.append)
    assert kept == {"matmul": [KEY], "rmsnorm": [(1, 2)]} and summary == {"without_choice": 1} and len(said) == 1


def test_the_shipped_tables_hold_no_proof_nothing_reads():
    from nbxtensor.ops import autotune_certified as C, launch_keys as LK
    volta = Path(AC.__file__).resolve().parents[2] / "config" / "autotune" / "nvidia" / "volta"
    dead = []
    with bind_vendor_file("7.0"):
        for path in sorted(volta.glob("*.json")):
            doc = json.loads(path.read_text())
            if doc.get("kernel") in (LK.MATMUL, LK.ADDMM):
                dead += [k for k in doc["entries"] if not LK.key_has_a_choice(doc["kernel"], C.parse_key(k))]
    assert dead == []


def test_a_price_reads_the_time_of_what_runs(monkeypatch):
    from neurobrix.triton.prism import prefill_chunk as PC
    entries = {"unit": {"proof": {"best_ms": 5.0}, "unit": {"best_ms": 2.0}}, "kernel": {"proof": {"best_ms": 5.0}}}
    library = SimpleNamespace(running_generator=lambda: None,
                              served_certification=lambda v, p, kernel, d, key, gb, generator: entries.get(key))
    monkeypatch.setattr("nbxtensor.tuning.certified", lambda: library)
    served = PC.certified_times("nvidia", "volta", 16)
    assert [served("matmul", "fp16", k) for k in ("unit", "kernel", "none")] == [2.0, 5.0, None]
