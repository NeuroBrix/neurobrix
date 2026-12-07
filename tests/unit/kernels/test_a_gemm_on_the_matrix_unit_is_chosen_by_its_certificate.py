"""A GEMM the matrix unit can take runs on the unit or on its FMA kernel as its CERTIFICATE says, never by a threshold.

The list of what remains (2026-11-03, 1.8): `mm` and `addmm` took the m8n8k4 unit whenever the operands had a
representation and M filled the smallest tile (`launch_keys.matrix_unit_operands`), at the first profile tile that
fit — a launch with no key, so the certification never compared the unit with the FMA kernel. Now the FMA launch
keeps its key on the unit too, the certifier times the unit's tiles beside the FMA configurations against the same
oracle (`autotune_certify._unit_runs`), and the entry names the unit's tile only when it was measured faster
(`autotune_certified.unit_choice`, `linalg_wrappers._gemm_route`). A batched product keeps its unit route (its dtypes
differ between the two routes) and its no-key rule.

Since the matrix-family rule (library 863bf47, 2026-11-22) WHICH unit runs is the rule's, never the certificate's: a GEMM
the profile's unit takes and whose rows fill its tile runs on the unit with every certificate and with none (a
confirmation run included); the certificate picks only among the unit's declared tiles, and an entry that names the
FMA kernel for such a launch is refused by name and the rule's tile runs (`autotune_certified.ruled_unit_tile`). The
gate no longer asks a unit tile to beat the FMA kernel; it still asks it to carry its tile and to re-read within the
tolerance.

What these tests would do if the code were wrong: the unit's early return left in `mm_launches` — the census keys
nothing for M >= 64 (red at the first test); the route taken from the certificate instead of the rule — an entry
naming the FMA kernel obeyed, or not refused by name, or a confirmation run sent to the FMA kernel (red at the route
tests); a unit choice without its tile, or whose deviation exceeds the tolerance, accepted by the directory's gate
(red at the validation tests). The device test certifies one fp16 key and reads the choice back.
"""
from __future__ import annotations

import pytest


from tests.unit.prism._pinned_machine import V100_16GB, profile
from tests.unit.kernels._vendor_file import bind_vendor_file


@pytest.fixture
def volta(monkeypatch):
    from nbxtensor.ops import _configs as CF
    bind_vendor_file(monkeypatch, "7.0", profile(V100_16GB))
    yield CF.active_vendor_profile()


@pytest.mark.needs_gpu_runtime
def test_the_fma_key_exists_where_the_unit_can_take_the_gemm(volta):
    from nbxtensor.ops import launch_keys as LK
    from nbxtensor.dtype.nbx_dtype import NBXDtype as D
    assert LK.matrix_unit_takes(D.float16, D.float16, 128)
    assert LK.mm_launches(128, 256, 256, D.float16, D.float16, native_bf16=False)
    assert LK.addmm_launches(128, 256, 256, D.float16, D.float16, D.float16, native_bf16=False)
    assert LK.mm_launches(256, 512, 512, D.float32, D.float32, native_bf16=False)      # the split representation too
    assert LK.bmm_launches(128, 256, 256, D.float16, D.float16, native_bf16=False) == []


@pytest.mark.needs_gpu_runtime
def test_every_row_of_a_unit_keyed_bucket_forms_its_key(volta):
    from nbxtensor.ops import launch_keys as LK
    from nbxtensor.dtype.nbx_dtype import NBXDtype as D
    mb = LK.bucket_of("M", 100)
    m = LK.gemm_row_representative(mb, D.float16, D.float16, unit_keyed=True)
    assert m == mb and LK.mm_launches(m, 64, 64, D.float16, D.float16, native_bf16=False)[0][1][0] == mb
    assert LK.gemm_row_representative(mb, D.float16, D.float16) is None      # a batched GEMM's bucket: the unit's


_UNIT = {"block_m": 128, "block_n": 64, "block_k": 32, "warps_m": 4, "warps_n": 1, "group_m": 8,
         "split_a": False, "split_b": False}


@pytest.fixture
def route(volta, monkeypatch):
    """The GEMM route under the Volta file in force (its matrix unit's `mm` rows): these cells read the unit in force,
    and before the bound file was restored they read the one the cells above leaked."""
    from nbxtensor.ops import linalg_wrappers as LW
    from nbxtensor.ops import autotune_certified as C
    from nbxtensor.ops import launch_observer as LO
    monkeypatch.delenv("NBX_AUTOTUNE_CERTIFIED_ONLY", raising=False)
    C.certifying(False)
    monkeypatch.setattr(LO, "launch_observer", lambda: type("O", (), {"active": staticmethod(lambda: False)})())
    return LW, C, monkeypatch


def test_the_certificate_s_unit_tile_is_served(route):
    LW, C, mp = route
    tile = {f: v for f, v in _UNIT.items() if not f.startswith("split")} | {"block_m": 64, "warps_m": 2, "warps_n": 2}
    mp.setattr(C, "unit_choice", lambda t, a, k: ("unit", dict(tile)))
    got = LW._gemm_route(object(), (), {}, dict(_UNIT))
    assert got == {**tile, "split_a": False, "split_b": False}


def test_a_certificate_naming_the_fma_kernel_is_refused_by_name_and_the_rules_unit_runs(route):
    LW, C, mp = route
    from nbxtensor.ops import autotune_cache as atc
    mp.setattr(atc, "key_of", lambda t, a, k: (128, 256, 256))
    mp.setattr(C, "unit_choice", lambda t, a, k: ("fma", None))
    C.reset_refused_unit_entries()
    try:
        assert LW._gemm_route(object(), (), {}, dict(_UNIT)) == _UNIT     # the rule's tile, not the FMA kernel
        refused = C.refused_unit_entries()
        assert len(refused) == 1 and "names the FMA kernel" in next(iter(refused.values())), refused
    finally:
        C.reset_refused_unit_entries()


def test_no_certificate_takes_the_declared_unit_in_a_confirmation_run_too(route):
    LW, C, mp = route
    mp.setattr(C, "unit_choice", lambda t, a, k: None)
    assert LW._gemm_route(object(), (), {}, dict(_UNIT)) == _UNIT
    mp.setenv("NBX_AUTOTUNE_CERTIFIED_ONLY", "1")
    assert LW._gemm_route(object(), (), {}, dict(_UNIT)) == _UNIT       # the rule decides the unit, not the run's mode


def test_the_certifier_s_sweep_takes_the_fma_kernel(route):
    LW, C, mp = route
    mp.setattr(C, "unit_choice", lambda t, a, k: ("unit", dict(_UNIT)))
    C.certifying(True)
    try:
        assert LW._gemm_route(object(), (), {}, dict(_UNIT)) is None
    finally:
        C.certifying(False)


def _doc(unit):
    entry = {"config": {"kwargs": {"BLOCK_M": 64}, "num_warps": 4, "num_stages": 2},
             "proof": {"date": "2026-11-03T20:00:00+00:00", "deviation": 1e-4, "tolerance": 2e-2,
                       "shape": [128, 256, 256, True, False, "fp16", "fp16", "fp32"], "engine_version": "t",
                       "backend": {"triton": "3.8.0", "name": "cuda"}, "machine": {}, "oracle": "fp64", "built": {}},
             "unit": unit}
    return entry


def test_a_unit_choice_is_held_to_its_tile_and_its_tolerance_not_to_the_fma_timing():
    from nbxtensor.ops import autotune_certified as C
    tile = {f: v for f, v in _UNIT.items() if not f.startswith("split")}
    probs = []
    C._validate_certification("e", _doc({"tile": tile, "deviation": 5e-2, "best_ms": 0.3, "fma_best_ms": 0.4}),
                              "nbx-autotune-certified/2", None, [128, 256, 256, True, False, "fp16", "fp16", "fp32"],
                              "fp32", probs)
    assert any("matrix unit's deviation" in p and "exceeds the tolerance" in p for p in probs), probs
    probs = []
    C._validate_certification("e", _doc({"tile": tile, "deviation": 1e-4, "best_ms": 0.5, "fma_best_ms": 0.4}),
                              "nbx-autotune-certified/2", None, [128, 256, 256, True, False, "fp16", "fp16", "fp32"],
                              "fp32", probs)
    assert not [p for p in probs if "unit" in p], probs                  # slower than the FMA kernel: the rule's unit
    probs = []
    C._validate_certification("e", _doc({"tile": {"block_m": 64}, "deviation": 1e-4, "best_ms": 0.3, "fma_best_ms": 0.4}),
                              "nbx-autotune-certified/2", None, [128, 256, 256, True, False, "fp16", "fp16", "fp32"],
                              "fp32", probs)
    assert any("without its tile" in p for p in probs), probs
    probs = []
    C._validate_certification("e", _doc({"tile": tile, "deviation": 1e-4, "best_ms": 0.3, "fma_best_ms": 0.4}),
                              "nbx-autotune-certified/2", None, [128, 256, 256, True, False, "fp16", "fp16", "fp32"],
                              "fp32", probs)
    assert not [p for p in probs if "unit" in p], probs


def _card():
    from nbxtensor.memory.allocator import DeviceAllocator
    return DeviceAllocator.device_count() > 0


@pytest.mark.skipif(not _card(), reason="needs a device to run the kernels")
def test_a_unit_gemm_key_is_certified_with_both_routes_measured(monkeypatch):
    import numpy as np
    from nbxtensor.ops import launch_keys as LK
    from nbxtensor.ops import autotune_certified as C
    from nbxtensor.ops import wrappers as W
    from nbxtensor.ops import _configs as CF
    from nbxtensor.ops.matmul import matmul_kernel
    from neurobrix.triton.kernels import autotune_certify as A
    from nbxtensor.dtype.nbx_dtype import NBXDtype as D
    # the card's own profile, as the CLI binds it — for this test only: left bound, it changed the allocator tests
    # that follow in the directory (their pool read the card's profile, 16 red, 2026-11-04)
    monkeypatch.setattr(W, "_NBX_HW_PROFILE", W._NBX_HW_PROFILE)
    monkeypatch.setattr(W, "_NBX_HAS_NATIVE_BF16", W._NBX_HAS_NATIVE_BF16)
    monkeypatch.setattr(CF, "_ACTIVE_PROFILE", {})      # resolved again for the card bound here
    A._bind_hardware_profile()
    if not LK.matrix_unit_takes(D.float16, D.float16, 128):
        pytest.skip("this card's profile declares no matrix unit")
    (_q, key), = LK.mm_launches(128, 256, 256, D.float16, D.float16, native_bf16=False)
    qual = "nbxtensor.ops.matmul.matmul_kernel"
    cert = A.certify_key(qual, matmul_kernel, key, 2e-2, np.random.default_rng(0))
    measured = cert["proof"]["unit_measured"]
    assert measured["tiles"] and measured["fma_best_ms"] == cert["proof"]["best_ms"]
    best_unit = min(t["ms"] for t in measured["tiles"])
    if best_unit < measured["fma_best_ms"]:
        assert cert["unit"]["best_ms"] == best_unit and set(C._UNIT_TILE_FIELDS) <= set(cert["unit"]["tile"])
    else:
        assert "unit" not in cert


def test_the_certificate_is_read_once_per_key_and_class(monkeypatch):
    """A GEMM asks its route at every launch; the directory is read once per (kernel, key, memory class) — read at every
    launch it cost 0.1 ms a GEMM on the host and slowed a non-replayed diffusion model (Sana 1600M, 2026-11-04: 9.1 s
    against 7.5 s). Red if every call reads the directory again, or if `reset` keeps a stale answer."""
    from nbxtensor.ops import autotune_certified as C
    from nbxtensor.ops import autotune_cache as atc
    reads = []
    tuner = object()
    monkeypatch.setattr(C, "_UNIT_QUALS", {id(tuner): "nbxtensor.ops.matmul.matmul_kernel"})
    monkeypatch.setattr(atc, "key_of", lambda t, a, k: (128, 256, 256))
    monkeypatch.setattr(C, "executing_memory_gb", lambda args=None, device_idx=None: 16)
    monkeypatch.setattr(C, "lookup", lambda q, t, k, memory_gb=None: (reads.append(k), {"unit": None})[1])
    C.reset()
    assert C.unit_choice(tuner, (), {}) == ("fma", None)
    assert C.unit_choice(tuner, (), {}) == ("fma", None)
    assert len(reads) == 1, reads
    C.reset()
    C.unit_choice(tuner, (), {})
    assert len(reads) == 2, reads
