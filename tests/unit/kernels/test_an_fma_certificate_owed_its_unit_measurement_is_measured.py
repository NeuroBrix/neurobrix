"""An `mm` / `addmm` certificate made before the matrix unit was a candidate (1.8) is owed the unit's measurement, and
a pass that fills what is missing measures it beside the stored configuration - never a re-sweep, never skipped.

Until 1.8 a GEMM the unit could take had no key and ran on the unit by threshold; 1.8 gave it back its FMA key, whose
certificate chooses the route. The store still held FMA certificates of those keys from before the unit route (never
discarded, as the owner orders), with no unit measurement: `--only-missing` counted them served, and the runtime would
have served the FMA kernel where the unit ran 2-3x faster (2026-11-04: ~880 keys a class, reached by 41 models).

What these tests would do if the code were wrong: the owed entry skipped as covered - `certify_key` never called (red
at the first loop case); re-swept instead of measured beside its configuration - called without `only_config` (red
at the same case); an entry that holds its unit measurement, or a key below the unit's smallest tile, drawn again
(red at the counts)."""
from __future__ import annotations

import types

import pytest

from neurobrix.triton.kernels import autotune_certify as AC
from tests.unit.prism._pinned_machine import V100_16GB, profile
from tests.unit.kernels._vendor_file import bind_vendor_file

MM = "matmul"
ABOVE = (1024, 3072, 3072, False, False, "fp16", "fp16", "fp16")      # rows the unit's smallest tile fills
BELOW = (16, 3072, 3072, False, False, "fp16", "fp16", "fp16")        # rows below it: the FMA kernel's only
CONFIG = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}


@pytest.fixture
def rule(monkeypatch):
    """The unit's rule as these keys meet it, so the loop's cells need no card; the rule itself has its own test."""
    monkeypatch.setattr(AC, "unit_owed", lambda qual, key, held: held is not None and qual == MM and key == ABOVE
                        and "unit_measured" not in held["proof"])


def _entry(measured: bool, memory_mb: int = 16384):
    proof = {"date": "2026-10-01T00:00:00+00:00", "best_ms": 1.0,
             "backend": {"triton": "3.8.0", "name": "cuda"},       # the generator `_loop` runs: a covered key names it
             "machine": {"device": {"memory_mb": memory_mb}}}
    if measured:
        proof["unit_measured"] = {"tiles": [], "fma_best_ms": 1.0, "chosen": "fma"}
    return {"config": CONFIG, "proof": proof, "excluded": []}


@pytest.mark.needs_gpu_runtime
def test_only_an_unmeasured_gemm_the_unit_can_take_is_owed():
    with bind_vendor_file("7.0", profile(V100_16GB)):
        assert AC.unit_owed(MM, ABOVE, _entry(False))
        assert not AC.unit_owed(MM, ABOVE, _entry(True))
        assert not AC.unit_owed(MM, BELOW, _entry(False))
        assert not AC.unit_owed("baddbmm", ABOVE, _entry(False))
        assert not AC.unit_owed(MM, ABOVE, None)


def _loop(monkeypatch, tmp_path, entries, keys, calls, ledger=None, shipped_root=None):
    monkeypatch.setattr(AC.C, "output_dtype", lambda tuner, key: "fp16")
    monkeypatch.setattr(AC.C, "file_for", lambda v, p, q, d, root=None: tmp_path / f"{q.rsplit('.', 1)[-1]}.{d}.json")
    monkeypatch.setattr(AC.C, "entry_covers", lambda e, k, *a, **kw: k in e)
    monkeypatch.setattr(AC.C, "entry_for_memory_gb", lambda e, cls: e)
    monkeypatch.setattr(AC, "_file_entries", lambda per, d, path: entries)
    monkeypatch.setattr(AC, "_tolerance", lambda *a: 1e-4)
    monkeypatch.setattr(AC, "_num_stages_space", lambda *a: [3])
    monkeypatch.setattr(AC, "_release_between_keys", lambda: None)
    monkeypatch.setattr(AC, "_backend", lambda: {"triton": "3.8.0", "name": "cuda"})

    def certify_key(qual, tuner, key, tol, rng, only_config=None, **k):
        calls.append((key, only_config))
        raise RuntimeError("stop here")       # the loop's call is what is judged

    monkeypatch.setattr(AC, "certify_key", certify_key)
    summary = {"certified": 0, "skipped": 0, "failed": 0, "unreachable": 0, "excluded_configs": 0,
               "kernels": {}, "started": 0.0}
    dev = {"memory_mb": 16384, "name": "card", "ordinal": 0, "visible_devices": "0"}
    return AC._certify_loop({MM: keys}, {MM: object()}, "nvidia", "volta", tmp_path, None, True, False, False,
                            dev, 16, None, None, None, summary, lambda _m: None, types.SimpleNamespace(add=None, owe=lambda *a: None), None,
                            ledger=ledger, shipped_root=shipped_root)


def test_a_pass_that_fills_what_is_missing_measures_the_owed_unit_beside_the_stored_configuration(
        rule, monkeypatch, tmp_path):
    calls = []
    entries = {AC.C.key_repr(ABOVE): _entry(False), AC.C.key_repr(BELOW): _entry(False)}
    _loop(monkeypatch, tmp_path, entries, [ABOVE, BELOW], calls)
    assert calls == [(ABOVE, CONFIG)], calls


def test_a_measured_entry_is_not_drawn_again(rule, monkeypatch, tmp_path):
    calls = []
    _loop(monkeypatch, tmp_path, {AC.C.key_repr(ABOVE): _entry(True)}, [ABOVE], calls)
    assert calls == []


@pytest.mark.parametrize("shipped", [False, True], ids=["in the draft", "in the shipped tables"])
def test_a_pass_that_only_re_proves_what_is_stored_times_no_tile_of_the_unit(rule, monkeypatch, tmp_path, shipped):
    """`--reprove-only`: a key already proven under the running generator, its unit still unmeasured, is left as it is;
    timing the unit's tiles and keeping the fastest would be a choice that pass promises never to make."""
    entries, calls, noted = {AC.C.key_repr(ABOVE): _entry(False)}, [], []
    ledger = types.SimpleNamespace(note=lambda *a: noted.append(a))
    if shipped:
        monkeypatch.setattr(AC, "_shipped_entries", lambda per, dtype, path: entries)
    summary = _loop(monkeypatch, tmp_path, {} if shipped else entries, [ABOVE], calls, ledger,
                    tmp_path / "shipped" if shipped else None)
    assert calls == [] and noted == [] and summary["failed"] == 0
    assert summary.get("covered_by_shipped", 0) == int(shipped)


def test_the_clock_question_reaches_the_shipped_tables_and_the_draft(monkeypatch):
    """`--reprove-unclocked` is asked of both stores: a proof without a clock covers its key in neither."""
    asked = []
    monkeypatch.setattr(AC, "_backend", lambda: {"triton": "3.8.0", "name": "cuda"})
    monkeypatch.setattr(AC.C, "coverage_asked",
                        lambda entries, key, cls, only, clock, generator, running: asked.append((entries, clock)) or False)
    shipped, draft = {"shipped": 1}, {"draft": 1}
    for clock in (True, False):
        asked.clear()
        assert AC._coverage(MM, ABOVE, "k", draft, shipped, 16, True, clock, False, True, {}) == (False, None)
        assert asked == [(shipped, clock), (draft, clock)]


@pytest.mark.parametrize("memory_mb", [16384, 32768])
def test_a_pass_not_asked_for_what_is_missing_owes_nothing(rule, monkeypatch, memory_mb):
    """And one asked for it owes the unit beside the configuration kept, whichever memory of the profile proved it."""
    monkeypatch.setattr(AC, "_backend", lambda: {"triton": "3.8.0", "name": "cuda"})
    monkeypatch.setattr(AC.C, "coverage_asked", lambda *a: True)
    held = _entry(False, memory_mb)
    assert AC._coverage(MM, ABOVE, "k", {"k": held}, None, 16, False, False, False, True, {}) == (True, None)
    covered, owed = AC._coverage(MM, ABOVE, "k", {"k": held}, None, 16, True, False, False, True, {})
    assert not covered and owed["config"] == CONFIG
    shipped = {"k": held}
    assert not AC._covered_by_shipped(shipped, MM, ABOVE, "k", 16, False, False, True)
    assert AC._covered_by_shipped(shipped, MM, ABOVE, "k", 16, False, False, False)


def test_the_summary_counts_the_units_it_measured(monkeypatch):
    monkeypatch.setattr(AC, "certify_key", lambda qual, tuner, key, tol, rng, only_config=None, **k: {"kept": only_config})
    summary = {}
    for count in (1, 2):
        entry = AC._prove(MM, None, ABOVE, 1e-4, None, {}, summary, None, "fp16", _entry(False), None, None, False, False, 16)
        assert entry == {"kept": CONFIG} and summary == {"unit_owed": count}
    AC._prove(MM, None, ABOVE, 1e-4, None, {}, summary, None, "fp16", None, None, None, False, False, 16)
    assert summary == {"unit_owed": 2}
