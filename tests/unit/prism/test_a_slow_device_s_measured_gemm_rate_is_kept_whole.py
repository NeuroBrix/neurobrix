"""A measured GEMM rate is recorded whole: a device slower than 0.05 TFLOP/s was written as 0.0 (rounded to one
decimal), a rate the time estimate cannot divide by, and the facts-probe test went red whenever the host was loaded."""
from __future__ import annotations

import yaml


def test_a_slow_device_s_measured_gemm_rate_is_kept_whole(tmp_path, monkeypatch):
    from nbxtensor.backend import device_measure
    from neurobrix.pytorch.prism import autodetect, facts_probe as P, host_footprint

    # Generated profile for an architecture with NO autotune.buckets in its vendor block
    hw_id = "default-ada-slow-gemm"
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
    # a device slower than 0.05 TFLOP/s (a loaded CPU, a small integrated GPU): its rate is real and not zero
    monkeypatch.setattr(P, "matmul_tflops_for_engine", lambda t, sizes, warmup, rep, engine=None: {"best": 0.03})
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

    engine = host_footprint.engine_of("compiled")
    assert engine == "compiled"
    added = autodetect.ensure_measured_facts(hw_id, engine=engine)
    assert "measured" in added
    saved = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
    assert saved["devices"][0]["measured"]["matmul_tflops"]["float32"] == 0.03

