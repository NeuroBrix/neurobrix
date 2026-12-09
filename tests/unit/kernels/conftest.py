"""Fixtures shared by the kernels cells."""
from ._rig import a_free_rig, rig_reason  # noqa: F401

import pytest


@pytest.fixture
def without_matrix_unit():
    from nbxtensor import tuning
    with tuning.without_matrix_unit():
        yield


@pytest.fixture
def one_store_route(monkeypatch):
    from nbxtensor.ops import launch_keys as LK
    original = LK.matmul_out_dtype
    monkeypatch.setattr(LK, "matmul_out_dtype", lambda dt, M, *a, **k: original(dt, max(int(M), 5), *a, **k))


@pytest.fixture
def host_backend_fp64(monkeypatch):
    from neurobrix.triton.prism.autodetect import load_default_profile
    import nbxtensor.backend.capabilities as _nbx_capabilities
    from neurobrix.triton.dtype import profile_triton_has_fp64
    monkeypatch.setattr(_nbx_capabilities, "_BACKEND_HAS_FP64", None)
    _nbx_capabilities.set_backend_has_fp64(profile_triton_has_fp64(load_default_profile()))


@pytest.fixture
def as_the_m4_pro():
    from nbxtensor import tuning
    from neurobrix.core.config.loader import get_vendor_config
    cfg = dict(get_vendor_config("apple", "apple_m4_pro"))
    cfg.update({"_vendor": "apple", "_profile": "apple_m4_pro", "_exact": True})
    with tuning.bind_hardware_file(cfg) as bound:
        yield bound
