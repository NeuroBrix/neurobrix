"""On Windows the CPU's instruction sets are what the processor confirms, never what its name suggests.

The detector read the list from the CPU's name: every Ryzen / EPYC got AVX2 only (a Zen 4 has AVX-512) and a 12th-14th gen
Core or a Core Ultra got AVX-512 (it has none). Injection: restore the name heuristic in `_detect_cpu_windows` -> the
first two tests go red. Also the slow-plan label of layer streaming and the unread `io` keys of system.yml.
"""
import ctypes
import subprocess
import types

import pytest
import yaml

from neurobrix.pytorch.prism import autodetect as pt_autodetect, slow_plan as pt_slow
from neurobrix.triton.prism import autodetect as tr_autodetect, slow_plan as tr_slow

TWINS = [pytest.param(pt_autodetect, id="pytorch"), pytest.param(tr_autodetect, id="triton")]
PF = {"avx": 39, "avx2": 40, "avx512f": 41}


def _windows(monkeypatch, ad, name, present, machine="AMD64"):
    """A Windows whose kernel32 confirms the PF_ constants in `present` and whose CPU is called `name`."""
    asked = []

    def is_present(pf):
        asked.append(pf)
        return pf in present

    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(
        kernel32=types.SimpleNamespace(IsProcessorFeaturePresent=is_present)), raising=False)
    monkeypatch.setattr(ad.platform, "machine", lambda: machine)

    def run(cmd, **kw):
        out = f"Node,Name,NumberOfCores,NumberOfLogicalProcessors\nPC,{name},8,16\n" if cmd[0] == "wmic" else "32768000"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(ad.subprocess, "run", run)
    return asked


@pytest.mark.parametrize("ad", TWINS)
def test_a_zen4_ryzen_is_reported_with_the_avx512_windows_confirms(monkeypatch, ad):
    _windows(monkeypatch, ad, "AMD Ryzen 9 7900X", {39, 40, 41})
    cpu = ad._detect_cpu_windows()
    assert cpu["features"] == ["avx", "avx2", "avx512f"] and cpu["features_source"] == "processor"


@pytest.mark.parametrize("ad", TWINS)
def test_a_13th_gen_core_is_not_reported_with_the_avx512_windows_refuses(monkeypatch, ad):
    _windows(monkeypatch, ad, "Intel(R) Core(TM) i9-13900K", {39, 40})
    assert ad._detect_cpu_windows()["features"] == ["avx", "avx2"]


@pytest.mark.parametrize("ad", TWINS)
def test_a_windows_that_confirms_nothing_reports_nothing(monkeypatch, ad):
    _windows(monkeypatch, ad, "Intel Xeon w9 5th gen Sapphire Rapids", set())
    assert ad._detect_cpu_windows()["features"] == []


@pytest.mark.parametrize("ad", TWINS)
def test_only_the_documented_constants_are_asked(monkeypatch, ad):
    asked = _windows(monkeypatch, ad, "x", set())
    ad._detect_cpu_windows()
    assert sorted(set(asked)) == [39, 40, 41]
    asked = _windows(monkeypatch, ad, "Snapdragon X", set(), machine="ARM64")
    ad._detect_cpu_windows()
    assert set(asked) == {19}


@pytest.mark.parametrize("ad", TWINS)
def test_a_windows_profile_of_the_name_guess_is_read_again_once(tmp_path, monkeypatch, ad):
    monkeypatch.setattr(ad, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(ad.platform, "system", lambda: "Windows")
    _windows(monkeypatch, ad, "AMD Ryzen 9 7900X", {39, 40, 41})
    monkeypatch.setattr(ad, "_hybrid_cores", lambda os_name: {})
    path = tmp_path / "default-abcd1234.yml"
    path.write_text(yaml.safe_dump({"cpu": {"model": "AMD Ryzen 9 7900X", "features": ["avx2"], "performance_cores": 8}}))
    ad._complete_measured_fields(path)
    cpu = yaml.safe_load(path.read_text())["cpu"]
    assert cpu["features"] == ["avx", "avx2", "avx512f"] and cpu["features_source"] == "processor"
    monkeypatch.setattr(ad.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read twice")))
    before = path.read_text()
    ad._complete_measured_fields(path)
    assert path.read_text() == before


@pytest.mark.parametrize("ad", TWINS)
def test_a_linux_profile_is_not_given_a_windows_source(tmp_path, monkeypatch, ad):
    monkeypatch.setattr(ad.platform, "system", lambda: "Linux")
    path = tmp_path / "p.yml"
    path.write_text(yaml.safe_dump({"cpu": {"features": ["avx2"], "performance_cores": 8}}))
    before = path.read_text()
    ad._complete_measured_fields(path)
    assert path.read_text() == before


@pytest.mark.parametrize("slow", [pytest.param(pt_slow, id="pytorch"), pytest.param(tr_slow, id="triton")])
def test_layer_streaming_says_the_weights_come_from_disk(slow):
    assert "disk" in slow.STRATEGY_LABELS["layer_streaming"]
    assert "RAM" not in slow.STRATEGY_LABELS["layer_streaming"]


def test_system_yml_holds_no_io_key_nothing_reads():
    import re
    from pathlib import Path
    import neurobrix
    root = Path(neurobrix.__file__).parent
    io = yaml.safe_load((root / "config" / "system.yml").read_text())["io"]
    code = "\n".join(p.read_text(errors="ignore") for p in root.rglob("*.py"))
    unread = [k for k in io if not re.search(rf"\b{k}\b", code)]
    assert unread == []
