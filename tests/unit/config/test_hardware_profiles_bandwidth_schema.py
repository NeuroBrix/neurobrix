"""Schema and Prism reader tests for hardware profile VRAM and host RAM bandwidths (#1657).

Runnable without Torch (nbx_notorch): validates all 26 static hardware profiles in
src/neurobrix/config/hardware/*.yml and verifies Triton Prism loader/time_estimate
precedence (measured always wins over declared; missing both raises MissingFact).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from neurobrix.core.config import engine_facts
from neurobrix.triton.prism import loader as triton_loader
from neurobrix.triton.prism import time_estimate as triton_te

HARDWARE_DIR = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "config" / "hardware"
MEASURED_HOST_PROFILES = {"v100-16g.yml", "v100-32g.yml", "c4140-4xv100-custom-nvlink.yml"}


def _profile_files():
    return sorted(HARDWARE_DIR.glob("*.yml"))


def test_all_26_hardware_profiles_present():
    files = _profile_files()
    assert len(files) == 26, f"expected 26 hardware profiles, found {len(files)}"


@pytest.mark.parametrize("path", _profile_files(), ids=lambda p: p.name)
def test_hardware_profile_declares_sourced_bandwidths(path: Path):
    raw = path.read_text(encoding="utf-8")
    assert "\u2014" not in raw, f"{path.name} contains forbidden U+2014"
    data = yaml.safe_load(raw)
    lines = raw.splitlines()

    devices = data.get("devices") or []
    if devices:
        bw_lines = [i for i, ln in enumerate(lines) if re.match(r"^\s+memory_bandwidth_gbps:\s*[0-9]", ln)]
        assert len(bw_lines) == len(devices), (
            f"{path.name}: expected {len(devices)} memory_bandwidth_gbps entries, found {len(bw_lines)}"
        )
        for d in devices:
            bw = d.get("memory_bandwidth_gbps")
            assert isinstance(bw, (int, float)) and bw > 0, f"{path.name}: device {d.get('index')} invalid bandwidth {bw}"
        for idx in bw_lines:
            prev = lines[idx - 1] if idx > 0 else ""
            curr = lines[idx]
            has_source_comment = ("#" in curr and ("http" in curr or "datasheet" in curr.lower())) or (
                prev.lstrip().startswith("#") and ("http" in prev or "datasheet" in prev.lower() or "specs" in prev.lower())
            )
            assert has_source_comment, f"{path.name}:{idx + 1}: memory_bandwidth_gbps lacks datasheet source comment"

    # Host memory bandwidth: either preserved real host_measured.host_memory_gbps OR sourced host_memory_bandwidth_gbps
    host_measured = data.get("host_measured") or {}
    if path.name in MEASURED_HOST_PROFILES:
        hm = host_measured.get("host_memory_gbps")
        assert isinstance(hm, dict) and hm.get("compiled") == 11 and hm.get("triton") == 11, (
            f"{path.name}: real measured host_measured.host_memory_gbps must not be overwritten ({hm})"
        )
        assert host_measured.get("host_matmul_gflops"), f"{path.name}: host_matmul_gflops lost"
    else:
        hbw = data.get("host_memory_bandwidth_gbps")
        assert isinstance(hbw, (int, float)) and hbw > 0, f"{path.name}: missing host_memory_bandwidth_gbps"
        hbw_lines = [i for i, ln in enumerate(lines) if re.match(r"^host_memory_bandwidth_gbps:\s*[0-9]", ln)]
        assert len(hbw_lines) == 1
        prev = lines[hbw_lines[0] - 1] if hbw_lines[0] > 0 else ""
        assert prev.lstrip().startswith("#") and ("DDR" in prev or "JEDEC" in prev or "http" in prev), (
            f"{path.name}: host_memory_bandwidth_gbps lacks platform reference source comment"
        )


def test_triton_loader_reads_declared_bandwidths_on_static_and_measured_profiles():
    h100 = triton_loader.load_profile("h100-80g")
    assert h100.devices[0].memory_bandwidth_gbps == 3350.0
    assert h100.host_memory_bandwidth_gbps == 307.2
    hf = triton_te.host_facts(h100.host_measured, declared_memory_gbps=h100.host_memory_bandwidth_gbps)
    assert hf.memory_bps == pytest.approx(307.2e9)
    assert hf.matmul_flops is None

    v100 = triton_loader.load_profile("v100-32g")
    assert v100.devices[0].memory_bandwidth_gbps == 900.0
    # Measured facts ALWAYS win over declared datasheet bandwidth
    df = triton_te.device_facts(v100.devices[0].measured, "cuda:0",
                                declared_memory_gbps=v100.devices[0].memory_bandwidth_gbps)
    assert df.memory_bps == pytest.approx(779e9)
    hf_v100 = triton_te.host_facts(v100.host_measured, declared_memory_gbps=v100.host_memory_bandwidth_gbps)
    assert hf_v100.memory_bps == pytest.approx(11e9)

    cpu = triton_loader.load_profile("cpu-only-x86")
    assert cpu.devices == []
    assert cpu.host_memory_bandwidth_gbps == 140.8


def test_time_estimate_measured_wins_and_missing_both_refuses():
    # Measured memory_gbps wins over declared_memory_gbps
    df = triton_te.device_facts(
        {"matmul_tflops": {"float16": 50.0}, "memory_gbps": 779.0, "h2d_gbps": 8.0},
        "cuda:0",
        declared_memory_gbps=900.0,
    )
    assert df.memory_bps == pytest.approx(779e9)

    # Declared memory_gbps used when measured lacks memory_gbps
    df_decl = triton_te.device_facts(
        {"matmul_tflops": {"float16": 50.0}, "h2d_gbps": 8.0},
        "cuda:0",
        declared_memory_gbps=900.0,
    )
    assert df_decl.memory_bps == pytest.approx(900e9)

    # Neither measured nor declared -> explicit MissingFact naming memory_gbps
    with pytest.raises(triton_te.MissingFact, match="memory_gbps"):
        triton_te.device_facts({"matmul_tflops": {"float16": 50.0}, "h2d_gbps": 8.0}, "cuda:0")

    # Host: measured host_memory_gbps wins over declared
    hf = triton_te.host_facts({"host_memory_gbps": 11.0}, declared_memory_gbps=140.8)
    assert hf.memory_bps == pytest.approx(11e9)

    # Host: declared used when host_measured lacks host_memory_gbps or is None
    assert triton_te.host_facts({"host_matmul_gflops": 500.0}, declared_memory_gbps=89.6).memory_bps == pytest.approx(89.6e9)
    assert triton_te.host_facts(None, declared_memory_gbps=89.6).memory_bps == pytest.approx(89.6e9)

    # Host: neither measured nor declared -> explicit MissingFact
    with pytest.raises(triton_te.MissingFact, match="host_measured"):
        triton_te.host_facts(None)


def test_engine_facts_decouples_host_memory_from_host_matmul():
    data = {}
    assert engine_facts.host_memory_owed(None, data.get("host_measured"), "triton")
    assert engine_facts.host_facts_owed(None, data.get("host_measured"), "triton")

    assert engine_facts.put_host_memory(data, "triton", 42.5, "first launch") == ["host_memory_gbps"]
    assert not engine_facts.host_memory_owed(None, data.get("host_measured"), "triton")
    assert engine_facts.host_facts_owed(None, data.get("host_measured"), "triton")

    # Lazy matmul write keeps host_memory_gbps untouched
    assert engine_facts.put_host_facts(data, "triton", 700, None, "lazy matmul") == ["host_matmul_gflops"]
    assert data["host_measured"]["host_memory_gbps"] == {"triton": 42.5}
    assert data["host_measured"]["host_matmul_gflops"] == {"triton": 700}
    assert not engine_facts.host_facts_owed(None, data.get("host_measured"), "triton")
