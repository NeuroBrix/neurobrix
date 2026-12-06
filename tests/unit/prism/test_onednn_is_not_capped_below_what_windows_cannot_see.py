"""oneDNN's ISA cap (`cpu_config.apply_dnnl_isa`, DNNL_MAX_CPU_ISA) is never drawn from a ceiling of the features
source rather than of the CPU.

Windows' features source (`autodetect.WINDOWS_FEATURES_SOURCE`: IsProcessorFeaturePresent) has no constant above
AVX-512F: a Zen 4 or a Sapphire Rapids profile lists avx512f and never avx512_bf16, VNNI or AMX, so the cap read
AVX512_CORE and held oneDNN below the CPU. Now, when the source cannot see any set above the best one it reports, the
cap is left unset and oneDNN probes CPUID itself. A set the source WOULD have seen keeps its cap (AVX2 on a Windows CPU
without avx512f); Linux and macOS profiles (no source) are capped exactly as before. Both twins.

Red before: the Windows avx512f profile set DNNL_MAX_CPU_ISA=AVX512_CORE, and the profile's features_source was not
read into CPUConfig at all."""
from __future__ import annotations

import importlib

import pytest


@pytest.fixture(params=["pytorch", "triton"])
def C(request):
    return importlib.import_module(f"neurobrix.{request.param}.prism.cpu_config")


def _cpu(C, features, source=None):
    d = {"model": "cpu", "cores": 12, "threads": 24, "ram_mb": 65536, "architecture": "AMD64", "features": features}
    if source is not None:
        d["features_source"] = source
    return C.CPUConfig.from_yaml_dict(d)


def test_the_profile_s_features_source_is_read(C):
    assert _cpu(C, ["avx2"], "processor").features_source == "processor"
    assert _cpu(C, ["avx2"]).features_source is None


def test_windows_with_avx512f_leaves_onednn_to_probe_the_cpu(C, monkeypatch):
    monkeypatch.delenv("DNNL_MAX_CPU_ISA", raising=False)
    C.apply_dnnl_isa(_cpu(C, ["avx", "avx2", "avx512f"], "processor"))
    import os
    assert "DNNL_MAX_CPU_ISA" not in os.environ


def test_windows_without_avx512f_keeps_its_avx2_cap(C, monkeypatch):
    monkeypatch.delenv("DNNL_MAX_CPU_ISA", raising=False)
    C.apply_dnnl_isa(_cpu(C, ["avx", "avx2"], "processor"))
    import os
    assert os.environ["DNNL_MAX_CPU_ISA"] == "AVX2"        # avx512f is a set Windows sees: absent means absent


@pytest.mark.parametrize("features,cap", [(["avx2", "avx512f"], "AVX512_CORE"),
                                          (["avx2", "avx512f", "avx512_bf16"], "AVX512_CORE_BF16"),
                                          (["avx2"], "AVX2")])
def test_a_source_that_sees_every_set_is_capped_as_before(C, monkeypatch, features, cap):
    monkeypatch.delenv("DNNL_MAX_CPU_ISA", raising=False)
    C.apply_dnnl_isa(_cpu(C, features))
    import os
    assert os.environ["DNNL_MAX_CPU_ISA"] == cap


def test_a_user_s_own_cap_is_never_overridden(C, monkeypatch):
    monkeypatch.setenv("DNNL_MAX_CPU_ISA", "AVX2")
    C.apply_dnnl_isa(_cpu(C, ["avx512f"], "processor"))
    import os
    assert os.environ["DNNL_MAX_CPU_ISA"] == "AVX2"
