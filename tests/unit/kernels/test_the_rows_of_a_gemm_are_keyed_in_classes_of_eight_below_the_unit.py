"""The Volta profile keys a GEMM's row count M in classes of eight below the matrix unit's 64-row tile (decision
2026-10-19 02:32): a 31-token prompt is keyed 32, a 5-token one 8, 64 stays 64; above, by eighths of an octave to 8 192
rows and quarters beyond (2026-12-23, `gemm_rows`). Every other dimension keeps the measured ladder (exact below 64). What
this test would do if the code were wrong: a ladder missing from the profile, or one that still keys rows exactly, fails
the first assertions; a class top that is not one of `default` (whose proofs stay valid) fails the last."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.needs_gpu_runtime

from tests.unit.prism._pinned_machine import V100_16GB, profile
from tests.unit.kernels._vendor_file import bind_vendor_file


@pytest.fixture
def bound_profile():
    """The Volta vendor file in force: the ladders are DATA on it."""
    with bind_vendor_file("7.0", profile(V100_16GB)) as prof:
        yield prof


def test_m_is_keyed_in_classes_of_eight_below_the_unit_and_by_fractions_of_an_octave_above(bound_profile):
    from nbxtensor import tuning
    bucket_of = tuning.autotune_bucket().bucket_of
    assert [bucket_of("gemm_rows", m) for m in (5, 8, 9, 31, 32, 57, 64)] == [8, 8, 16, 32, 32, 64, 64]
    assert bucket_of("gemm_rows", 65) == 80 and bucket_of("gemm_rows", 257) == 288 and bucket_of("gemm_rows", 1025) == 1152
    assert bucket_of("N", 31) == 31 and bucket_of("K", 57) == 57        # the other dimensions: the measured ladder
    for m in range(65, 3000, 7):
        top = bucket_of("gemm_rows", m)
        assert m <= top == bucket_of("N", top), m                      # above the unit every class top is one of default's
