"""Behavioral tests for Windows cp1252 vs UTF-8 encoding fixes (issue #131)."""
from __future__ import annotations

import builtins
import importlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from types import SimpleNamespace

import pytest
import yaml

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

REPO = Path(__file__).resolve().parents[3]


def _subproc_env_cp1252() -> dict:
    env = dict(os.environ)
    env.pop("PYTHONUTF8", None)
    env["PYTHONIOENCODING"] = "cp1252"
    src_dir = str(REPO / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    return env


def test_cli_console_utf8_under_cp1252_subprocess():
    """Printing non-cp1252 characters fails under cp1252 without _utf8_streams, and succeeds with it."""
    sample = "deepseek-moe \u2014 € é ā 端 ★"
    without = subprocess.run(
        [sys.executable, "-c", f"print({sample!r})"],
        env=_subproc_env_cp1252(),
        capture_output=True,
    )
    assert without.returncode != 0
    assert b"UnicodeEncodeError" in without.stderr

    with_entry = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from neurobrix.cli import _utf8_streams; "
                "_utf8_streams(sys.stdout, sys.stderr); "
                f"print({sample!r}, flush=True); "
                f"print({sample!r}, file=sys.stderr, flush=True)"
            ),
        ],
        env=_subproc_env_cp1252(),
        capture_output=True,
    )
    assert with_entry.returncode == 0, with_entry.stderr.decode("utf-8", errors="replace")
    assert sample.encode("utf-8") in with_entry.stdout
    assert sample.encode("utf-8") in with_entry.stderr

    # Also invoke neurobrix.cli.main() directly under PYTHONIOENCODING=cp1252
    main_run = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import neurobrix.cli as c; "
                f"c.CALLED['info'] = ('info', 'cmd_info'); "
                "import neurobrix.cli.commands.info as ci; "
                f"ci.cmd_info = lambda _a: (print({sample!r}), 0)[1]; "
                "sys.argv = ['neurobrix', 'info', '--json']; "
                "c.main()"
            ),
        ],
        env=_subproc_env_cp1252(),
        capture_output=True,
    )
    assert main_run.returncode == 0, main_run.stderr.decode("utf-8", errors="replace")
    assert sample.encode("utf-8") in main_run.stdout


def test_utf8_streams_reconfigures_and_handles_non_reconfigurable(monkeypatch):
    from neurobrix.cli import _utf8_streams

    raw_out = io.BytesIO()
    raw_err = io.BytesIO()
    out = io.TextIOWrapper(raw_out, encoding="cp1252")
    err = io.TextIOWrapper(raw_err, encoding="cp1252")

    class _BrokenStream:
        encoding = "cp1252"

        def reconfigure(self, **_kw):
            raise ValueError("not reconfigurable")

    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    _utf8_streams(sys.stdout, sys.stderr)
    out.write("\u2014 € 端")
    err.write("★")
    out.flush()
    err.flush()
    assert raw_out.getvalue() == "\u2014 € 端".encode("utf-8")
    assert raw_err.getvalue() == "★".encode("utf-8")

    # Non-reconfigurable stream must not raise
    monkeypatch.setattr(sys, "stdout", _BrokenStream())
    monkeypatch.setattr(sys, "stderr", _BrokenStream())
    _utf8_streams(sys.stdout, sys.stderr)


def test_tokenizer_config_with_0x81_reads_under_cp1252_default(tmp_path, monkeypatch):
    """tokenizer_config.json with UTF-8 byte 0x81 ('ā' = 0xc4 0x81) succeeds even if default open() uses cp1252."""
    from neurobrix.core.runtime.loader import NBXRuntimeLoader

    tok_cfg = tmp_path / "tokenizer_config.json"
    payload = {"tokenizer_class": "LlamaTokenizer", "model_max_length": 2048, "note": "café ā \u2014 😀 端"}
    raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    assert b"\x81" in raw_bytes, "expected UTF-8 byte 0x81 in test payload"
    tok_cfg.write_bytes(raw_bytes)

    real_open = builtins.open

    def _cp1252_default_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _cp1252_default_open)
    loaded = NBXRuntimeLoader()._load_json_from_cache(tok_cfg)
    assert loaded == payload


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_corrupt_cp1252_generated_profile_is_logged_and_remeasured(branch, tmp_path, monkeypatch, caplog):
    """A generated default-*.yml written in cp1252 (byte 0xe1) logs one clear line and re-measures as UTF-8."""
    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")
    loader = importlib.import_module(f"neurobrix.{branch}.prism.loader")
    intel_refusal = importlib.import_module(f"neurobrix.{branch}.prism.intel_refusal")

    hw_dir = tmp_path / "hardware"
    hw_dir.mkdir()
    monkeypatch.setattr(autodetect, "HARDWARE_DIR", hw_dir)
    monkeypatch.setattr(autodetect, "DEFAULT_PROFILE_PATH", hw_dir / "default.yml")
    monkeypatch.setattr(loader, "HARDWARE_DIR", tmp_path / "pkg_hw")
    monkeypatch.setattr(loader, "GENERATED_DIR", hw_dir)
    monkeypatch.setattr(autodetect, "_visible_set_tag", lambda: "abcd1234")
    if branch == "triton":                    # the PyTorch side drops no Intel refusal record (its twin has no stale)
        monkeypatch.setattr(intel_refusal, "stale", lambda: False)
    monkeypatch.setattr(autodetect, "_describes_the_whole_machine", lambda _data: False)

    detect_calls = []

    def _fake_detect():
        detect_calls.append(1)
        return {
            "id": "auto-test",
            "cpu": {"model": "x86", "cores": 8, "runtime_base_mb": {"triton": 100}},
            "devices": [{"index": 0, "model": "RTX4070", "memory_mb": 12288, "architecture": "ada"}],
        }

    monkeypatch.setattr(autodetect, "detect_hardware", _fake_detect)

    gen_path = hw_dir / "default-abcd1234.yml"
    cp1252_text = (
        "id: auto-old\n"
        "cpu:\n"
        "  model: x86\n"
        "  cores: 8\n"
        "devices:\n"
        "  - model: RTX4070\n"
        "    measured:\n"
        "      source: 'measured 2026-12-04 22:13:12 Hora estándar romance at the first launch'\n"
    )
    gen_path.write_bytes(cp1252_text.encode("cp1252"))
    assert b"\xe1" in gen_path.read_bytes()

    with caplog.at_level("WARNING"):
        hw_id = autodetect.get_or_create_default_profile()

    assert hw_id == "default-abcd1234"
    assert len(detect_calls) == 1
    assert any("default-abcd1234.yml" in r.getMessage() and "UTF-8" in r.getMessage() for r in caplog.records)
    raw = gen_path.read_bytes()
    assert b"\xe1" not in raw
    parsed = yaml.safe_load(raw.decode("utf-8"))
    assert parsed["id"] == "auto-test"

    # Direct _complete_measured_fields call also recovers cleanly
    caplog.clear()
    gen_path.write_bytes(cp1252_text.encode("cp1252"))
    with caplog.at_level("WARNING"):
        autodetect._complete_measured_fields(gen_path)
    assert len(detect_calls) == 2
    assert any("default-abcd1234.yml" in r.getMessage() and "UTF-8" in r.getMessage() for r in caplog.records)
    assert yaml.safe_load(gen_path.read_bytes().decode("utf-8"))["id"] == "auto-test"

    # User-authored named profile must NEVER be silently overwritten; refuse loudly with UnicodeDecodeError
    named_path = (tmp_path / "pkg_hw") / "custom-user.yml"
    named_path.parent.mkdir(parents=True, exist_ok=True)
    named_path.write_bytes(cp1252_text.encode("cp1252"))
    with pytest.raises(UnicodeDecodeError):
        loader.load_profile("custom-user")


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_measured_profile_timestamps_are_iso8601_utc(branch, tmp_path, monkeypatch):
    """ensure_measured_facts writes ISO-8601 UTC Z timestamps without localized %Z names."""
    autodetect = importlib.import_module(f"neurobrix.{branch}.prism.autodetect")
    facts_probe = importlib.import_module(f"neurobrix.{branch}.prism.facts_probe")
    kept = importlib.import_module(f"neurobrix.{branch}.prism.kept_launch_facts")
    other = importlib.import_module(f"neurobrix.{branch}.prism.other_card_models")
    loader = importlib.import_module(f"neurobrix.{branch}.prism.loader")
    from neurobrix.core.config import engine_facts

    hw_dir = tmp_path / "hardware"
    hw_dir.mkdir()
    monkeypatch.setattr(autodetect, "HARDWARE_DIR", hw_dir)
    monkeypatch.setattr(autodetect, "DEFAULT_PROFILE_PATH", hw_dir / "default.yml")
    monkeypatch.setattr(loader, "vendor_block", lambda *_a, **_kw: {})
    monkeypatch.setattr(other, "from_siblings", lambda *_a, **_kw: {})
    monkeypatch.setattr(other, "shipped_or_sibling_base", lambda *_a, **_kw: 256)
    monkeypatch.setattr(other, "measured_of_others", lambda *_a, **_kw: {})
    monkeypatch.setattr(other, "place", lambda devices, first, _others: [d.__setitem__("measured", dict(first)) for d in devices])
    monkeypatch.setattr(facts_probe, "card_facts_readers", lambda _d: (lambda _i: {}, lambda _i: {}))
    monkeypatch.setattr(engine_facts, "complete_runtime_card_facts", lambda *_a, **_kw: {})
    monkeypatch.setattr(facts_probe, "matmul_tflops_for_engine", lambda *_a, **_kw: {"best": 10.0})
    if branch == "triton":                      # the Triton engine's copies are the library's measure
        import nbxtensor.device as _nbx_device
        monkeypatch.setattr(_nbx_device, "device_measure", lambda: SimpleNamespace(copies=lambda *_a, **_kw: {"h2d_gbps": 12.0}))
    else:
        monkeypatch.setattr(facts_probe, "copies", lambda *_a, **_kw: {"h2d_gbps": 12.0})
    monkeypatch.setattr(facts_probe, "gemv_gbps", lambda *_a, **_kw: 100.0)
    if branch == "triton":                      # the expandable pool's chunk: the Triton Prism's fact only
        monkeypatch.setattr(kept, "chunk_owed", lambda *_a, **_kw: False)
        monkeypatch.setattr(kept, "sweep_chunks", lambda *_a, **_kw: {})
        mdr = pytest.importorskip(
            "nbxtensor.ops.moe_device_residency",
            reason="the Triton branch needs nbxtensor.ops.moe_device_residency (with triton), not installed here",
        )
        monkeypatch.setattr(mdr, "measure_miss_copy", lambda *_a, **_kw: {"gbps": 10.0})

    profile_path = hw_dir / "default-abcd1234.yml"
    profile_path.write_text(
        yaml.safe_dump({
            "id": "auto-test",
            "cpu": {"model": "x86", "cores": 8},
            "devices": [{"index": 0, "model": "RTX4070", "memory_mb": 12288, "supports_dtypes": ["float16"]}],
        }),
        encoding="utf-8",
    )

    autodetect.ensure_measured_facts("default-abcd1234", engine="triton")
    saved = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    source = saved["devices"][0]["measured"]["source"]
    assert re.search(r"measured \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z at the first launch", source), source
