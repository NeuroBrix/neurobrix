"""qa 1877a B4: both Prisms write the same generated profile, and a fact each engine measures on its own runtime is
kept under that engine (`neurobrix.core.config.engine_facts`), as `gemv_gbps` and `cpu.runtime_base_mb` are: the
runtime's context on each card (`runtime_context_mb`), the device's GEMM and copies (`matmul_tflops`, `memory_gbps`,
`h2d_gbps`, `d2h_gbps`, `h2d_pageable_gbps`) and the host's GEMM and copy (`host_matmul_gflops`, `host_memory_gbps`).

What each test does if the code is wrong:
1. a compiled launch on a profile a Triton launch measured keeps the Triton figures for itself (red at f272302e0:
   one field, written when absent, the first engine's figure read by both), or replaces them;
2. a Prism reads the other engine's figure, or a committed profile's figure that names no engine (red: refused
   by name);
3. a generated profile's figure written before the keys is kept as some engine's (red: dropped, measured again);
4. the host's GEMM and copy of one engine stand for the other's (red);
5. a committed profile or vendor file states a keyed fact for one engine only, or two different figures (its plans
   would change: each figure stands for both engines, as before).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from neurobrix.core.config import engine_facts as E

pytestmark = [pytest.mark.usefixtures("branch_side"), pytest.mark.branch_side("pytorch")]   # reads vendor files on a chosen side (tests/conftest.py)

CONFIG = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "config"
CARD = {"brand": "nvidia", "model": "Card-16", "architecture": "unknownarch", "supports_dtypes": ["float16"],
        "memory_mb": 16384, "index": 0, "runtime_total_mb": 16151}
TRITON_FACTS = {"matmul_tflops": {"triton": {"float16": 40.0}}, "memory_gbps": {"triton": 780.0},
                "h2d_gbps": {"triton": 8.0}, "d2h_gbps": {"triton": 3.5}, "h2d_pageable_gbps": {"triton": 4.5},
                "gemv_gbps": {"triton": {"float16": 700.0}}}


def _profile(tmp_path, **over):
    data = {"id": "default-one",
            "cpu": {"model": "x86", "cores": 8, "threads": 16, "ram_mb": 65536, "architecture": "x86_64"},
            "devices": [dict(CARD, runtime_context_mb={"triton": 312}, measured=dict(TRITON_FACTS))],
            "host_measured": {"host_matmul_gflops": {"triton": 700}, "host_memory_gbps": {"triton": 11}}}
    data.update(over)
    (tmp_path / "default-one.yml").write_text(yaml.safe_dump(data))
    return tmp_path / "default-one.yml"


def _stub_compiled_measures(monkeypatch, P):
    monkeypatch.setattr(P, "card_facts_readers", lambda devices: (None, lambda i: {"runtime_total_mb": 16151,
                                                                                    "runtime_context_mb": 330}))
    monkeypatch.setattr(P, "matmul_tflops_for_engine", lambda t, *a, **k: {"best": 30.0})
    monkeypatch.setattr(P, "copies", lambda *a, **k: {"memory_gbps": 700.0, "h2d_gbps": 9.0, "d2h_gbps": 4.0,
                                                      "h2d_pageable_gbps": 5.0})
    monkeypatch.setattr(P, "gemv_gbps", lambda *a, **k: 650.0)
    monkeypatch.setattr(P, "measure_compiled_memory", lambda *a, **k: {})


def test_a_compiled_launch_measures_its_own_beside_the_triton_figures(tmp_path, monkeypatch):
    from neurobrix.pytorch.prism import autodetect as A, facts_probe as P, other_card_models as O
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(O, "shipped_or_sibling_base", lambda *a, **k: 800)
    _stub_compiled_measures(monkeypatch, P)
    path = _profile(tmp_path)
    added = A.ensure_measured_facts("default-one", "compiled")
    assert added["measured"] == ["d2h_gbps", "h2d_gbps", "h2d_pageable_gbps", "matmul_tflops", "memory_gbps"], added
    assert added["runtime_card_facts"] == [0], added
    device = yaml.safe_load(path.read_text())["devices"][0]
    assert device["runtime_context_mb"] == {"triton": 312, "compiled": 330}
    m = device["measured"]
    assert m["memory_gbps"] == {"triton": 780.0, "compiled": 700.0}
    assert m["matmul_tflops"] == {"triton": {"float16": 40.0}, "compiled": {"float16": 30.0}}
    assert m["h2d_pageable_gbps"] == {"triton": 4.5, "compiled": 5.0}
    # measured once: the next compiled launch owes nothing of these
    assert "measured" not in A.ensure_measured_facts("default-one", "compiled")


@pytest.mark.parametrize("side, engine, ctx, gbps, host", [("pytorch", "compiled", 330, 700.0, 300),
                                                            ("triton", "triton", 312, 780.0, 700)])
def test_each_prism_reads_its_own_engine_s_figures(tmp_path, monkeypatch, side, engine, ctx, gbps, host):
    import importlib
    loader = importlib.import_module(f"neurobrix.{side}.prism.loader")
    monkeypatch.setattr(loader, "GENERATED_DIR", tmp_path)
    measured = {k: dict(v, compiled=v["triton"]) for k, v in TRITON_FACTS.items()}
    measured["memory_gbps"] = {"triton": 780.0, "compiled": 700.0}
    _profile(tmp_path, devices=[dict(CARD, runtime_context_mb={"triton": 312, "compiled": 330}, measured=measured)],
             host_measured={"host_matmul_gflops": {"triton": 700, "compiled": 300}, "host_memory_gbps": {"triton": 11}})
    profile = loader.load_profile("default-one")
    dev = profile.devices[0]
    assert (dev.runtime_context_mb, dev.measured["memory_gbps"]) == (ctx, gbps)
    assert dev.measured["gemv_gbps"] == {"triton": {"float16": 700.0}, "compiled": {"float16": 700.0}}  # keyed below
    assert profile.host_measured["host_matmul_gflops"] == host
    assert ("host_memory_gbps" in profile.host_measured) is (engine == "triton")      # the compiled engine has none


@pytest.mark.parametrize("side", ["pytorch", "triton"])
def test_a_figure_that_names_no_engine_is_refused_by_name(tmp_path, monkeypatch, side):
    """In a committed profile: a generated one's is dropped at its read (test_a_generated_profile_from_before_the_
    engine_keys_is_read_without_a_launch)."""
    import importlib
    loader = importlib.import_module(f"neurobrix.{side}.prism.loader")
    monkeypatch.setattr(loader, "HARDWARE_DIR", tmp_path)
    _profile(tmp_path, devices=[dict(CARD, runtime_context_mb=306, measured=dict(TRITON_FACTS))]).rename(
        tmp_path / "card-one.yml")
    with pytest.raises(ValueError, match=r"`runtime_context_mb: 306` names no engine"):
        loader.load_profile("card-one")


def test_a_generated_figure_written_before_the_keys_is_no_engine_s():
    from neurobrix.pytorch.prism import kept_launch_facts as K
    from neurobrix.triton.prism import kept_launch_facts as TK
    for drop in (K.drop_stale, TK.drop_stale):
        data = {"devices": [dict(CARD, runtime_context_mb=306,
                                 measured={"memory_gbps": 789, "matmul_tflops": {"float16": 42.3},
                                           "h2d_gbps": {"triton": 8.0}})],
                "host_measured": {"host_matmul_gflops": 761, "host_memory_gbps": {"compiled": 11}}}
        dropped = drop(data)
        assert dropped == ["card 0: runtime_context_mb kept with no engine",
                           "card 0: matmul_tflops kept with no engine", "card 0: memory_gbps kept with no engine",
                           "host: host_matmul_gflops kept with no engine"]
        assert "runtime_context_mb" not in data["devices"][0]
        assert data["devices"][0]["measured"] == {"h2d_gbps": {"triton": 8.0}}
        assert data["host_measured"] == {"host_memory_gbps": {"compiled": 11}}


def test_the_host_facts_of_one_engine_do_not_stand_for_the_other(tmp_path, monkeypatch):
    from neurobrix.pytorch.prism import autodetect as A, facts_probe as P, owed_facts as OF
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(P, "host_matmul_gflops", lambda n: 300.0)
    monkeypatch.setattr(P, "host_memory_gbps", lambda nbytes: 20.0)
    path = _profile(tmp_path)
    assert OF.measure_host_facts("default-one") == ["host_matmul_gflops", "host_memory_gbps"]
    host = yaml.safe_load(path.read_text())["host_measured"]
    assert host["host_matmul_gflops"] == {"triton": 700, "compiled": 300}
    assert host["host_memory_gbps"] == {"triton": 11, "compiled": 20}
    assert OF.measure_host_facts("default-one") == []                  # measured once


def test_a_sibling_profile_gives_each_engine_s_figures_per_engine():
    took = []
    mine = dict(CARD, runtime_context_mb={"compiled": 330}, measured={"memory_gbps": {"compiled": 700.0}})
    donor = dict(CARD, runtime_context_mb={"triton": 312, "compiled": 1}, measured=dict(TRITON_FACTS))
    E.take_card_facts(mine, 0, [("default-two.yml", donor)], took)
    assert mine["runtime_context_mb"] == {"compiled": 330, "triton": 312}
    assert mine["measured"]["memory_gbps"] == {"compiled": 700.0, "triton": 780.0}
    data = {"host_measured": {"host_matmul_gflops": {"compiled": 300}}}
    sibling = {"host_measured": {"host_matmul_gflops": {"triton": 700, "compiled": 1}}}
    E.take_host_facts(data, "default-two.yml", sibling, took)
    assert data["host_measured"]["host_matmul_gflops"] == {"compiled": 300, "triton": 700}
    assert "card 0: runtime_context_mb.triton from default-two.yml" in took
    assert "host: host_matmul_gflops.triton from default-two.yml" in took


def _keyed_in(block):
    for key in set(E.CARD_KEYED) | set(E.DEVICE_KEYED) | set(E.HOST_KEYED):
        if isinstance(block, dict) and key in block:
            yield key, block[key]
    for v in (block.values() if isinstance(block, dict) else block if isinstance(block, list) else ()):
        if isinstance(v, (dict, list)):
            yield from _keyed_in(v)


def test_committed_profiles_state_each_keyed_fact_for_both_engines_alike():
    files = sorted((CONFIG / "hardware").glob("*.yml")) + sorted((CONFIG / "vendors").rglob("*.yml"))
    seen = 0
    for f in files:
        for key, value in _keyed_in(yaml.safe_load(f.read_text(encoding="utf-8"))):
            if value is None:
                continue
            seen += 1
            assert isinstance(value, dict) and set(value) == set(E.ENGINES), (f.name, key, value)
            assert value["compiled"] == value["triton"], (f.name, key, value)
    assert seen > 50
