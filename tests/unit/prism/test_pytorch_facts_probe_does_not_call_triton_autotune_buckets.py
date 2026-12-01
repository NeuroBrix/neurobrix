"""End-to-end regression: ensure_measured_facts for compiled/sequential must never call Triton matmul_tflops."""
from __future__ import annotations

import pytest
import yaml


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_ensure_measured_facts_for_pytorch_modes_never_calls_triton_matmul(tmp_path, monkeypatch, mode):
    from nbxtensor.backend import device_measure
    from neurobrix.pytorch.prism import autodetect, facts_probe as P, host_footprint

    # Generated profile for an architecture with NO autotune.buckets in its vendor block
    hw_id = f"default-ada-no-buckets-{mode}"
    prof_path = tmp_path / f"{hw_id}.yml"
    prof_path.write_text(
        yaml.safe_dump(
            {
                "hardware_id": hw_id,
                "cpu": {"runtime_base_mb": {"compiled": 512}},
                "devices": [
                    {
                        "id": 0,
                        "name": "NVIDIA GeForce RTX 4070",
                        "vendor": "nvidia",
                        "architecture": "ada",
                        "compute_capability": "8.9",
                        "supports_dtypes": ["float32"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def _boom(*args, **kwargs):
        raise AssertionError("Triton matmul_tflops must not be called for PyTorch engine!")

    monkeypatch.setattr(device_measure, "matmul_tflops", _boom)
    monkeypatch.setattr(P, "matmul_tflops", _boom)
    monkeypatch.setattr(autodetect, "generated_profile", lambda hid: prof_path if hid == hw_id else None)
    monkeypatch.setattr(autodetect.other_card_models, "from_siblings", lambda path, data, devices: {})
    monkeypatch.setattr(P, "card_facts_readers", lambda devices: ({}, {}))
    monkeypatch.setattr(P, "complete_runtime_card_facts", lambda devices, now: {})
    monkeypatch.setattr(autodetect.kept, "chunk_owed", lambda dev, first, idx: False)
    monkeypatch.setattr(autodetect.kept, "sweep_chunks", lambda devices, first, measured_of, q, replay: {})
    monkeypatch.setattr(P, "copies", lambda copy_bytes, copy_reps: {"h2d_gbps": 12.0, "d2h_gbps": 12.0})
    monkeypatch.setattr(P, "gemv_gbps", lambda t, eng, k, n, reps: 100.0)
    monkeypatch.setattr(
        autodetect,
        "FIRST_LAUNCH",
        {
            **autodetect.FIRST_LAUNCH,
            "gemm_sizes": (512,),
            "gemm_warmup": 1,
            "gemm_rep": 1,
        },
    )
    # Stub vendor_block so no autotune.buckets or pre-measured facts are present
    monkeypatch.setattr("neurobrix.pytorch.prism.loader.vendor_block", lambda dev, key: {})

    engine = host_footprint.engine_of(mode)
    assert engine == "compiled"
    added = autodetect.ensure_measured_facts(hw_id, engine=engine)
    assert "measured" in added
    saved = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
    assert saved["devices"][0]["measured"]["matmul_tflops"]["float32"] > 0.0


def test_matmul_tflops_for_engine_routes_triton_mode_to_nbxtensor(monkeypatch):
    from neurobrix.pytorch.prism import facts_probe as P, host_footprint

    called = {}

    def _fake_triton_matmul(dtype, sizes, warmup, rep):
        called["args"] = (dtype, tuple(sizes), warmup, rep)
        return {"best": 42.0}

    monkeypatch.setattr(P, "matmul_tflops", _fake_triton_matmul)
    res = P.matmul_tflops_for_engine("float16", (64,), 1, 1, engine=host_footprint.engine_of("triton"))
    assert res["best"] == 42.0
    assert called["args"] == ("float16", (64,), 1, 1)
