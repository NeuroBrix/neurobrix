"""The certifier holds a kernel to the tolerance the LIBRARY reads from the profile (`autotune_certified.tolerance_for`),
the one its directory gate judges the written proof by, and refuses to certify where the profile states none."""
import pytest

from nbxtensor.ops import autotune_certified as C

from neurobrix.triton.kernels import autotune_certify as Z


def test_the_certifier_asks_the_librarys_door_for_the_profile_and_the_dtype_it_certifies(monkeypatch):
    asked = []
    monkeypatch.setattr(C, "tolerance_for", lambda *a: asked.append(a) or 0.125)
    assert Z._tolerance("nvidia", "volta", "fp16") == 0.125
    assert asked == [("nvidia", "volta", "fp16")]


def test_a_tolerance_of_zero_is_a_declared_one(monkeypatch):
    monkeypatch.setattr(C, "tolerance_for", lambda *a: 0.0)
    assert Z._tolerance("nvidia", "volta", "fp32") == 0.0


@pytest.mark.parametrize("vendor, profile", [("nvidia", "volta"), ("apple", "apple_m4_pro")])
@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
def test_a_shipped_profile_s_tolerance_is_the_one_the_directory_gate_reads(vendor, profile, dtype):
    tolerance = Z._tolerance(vendor, profile, dtype)
    assert tolerance > 0 and tolerance == C.tolerance_for(vendor, profile, dtype)


@pytest.mark.parametrize("vendor, profile, dtype", [
    ("nvidia", "volta", "a_dtype_no_profile_states"),
    ("nvidia", "a_profile_no_file_describes", "fp32"),
])
def test_no_declared_tolerance_is_refused_naming_the_profile_and_the_dtype(vendor, profile, dtype):
    assert C.tolerance_for(vendor, profile, dtype) is None
    with pytest.raises(RuntimeError, match=f"{vendor}/{profile} declares no `autotune_screen_rtol` for {dtype}"):
        Z._tolerance(vendor, profile, dtype)
