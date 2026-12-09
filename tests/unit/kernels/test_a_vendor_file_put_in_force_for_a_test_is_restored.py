"""A vendor file a test puts in force (_vendor_file.bind_vendor_file) is gone when the test ends: the description
in force and the wrappers' hardware profile are what they were before."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.needs_gpu_runtime

from tests.unit.kernels._vendor_file import bind_vendor_file
from tests.unit.prism._pinned_machine import V100_16GB, profile


def test_the_volta_file_bound_for_a_scope_is_not_in_force_after_it():
    """Bind Volta inside a scope and find the process's state as it was."""
    from nbxtensor import tuning
    from nbxtensor.dtype import policy as P

    before = (dict(tuning.hardware_file()), P.compute().hardware_profile, P.compute().native_bf16)
    with bind_vendor_file("7.0", profile(V100_16GB)) as bound:
        assert bound.get("matrix_unit"), "the Volta file declares its matrix unit (the premise of this test)"
    after = (dict(tuning.hardware_file()), P.compute().hardware_profile, P.compute().native_bf16)
    assert after[0] == before[0], "the Volta description is still in force after the scope"
    assert after[1:] == before[1:], "the wrappers' hardware profile was not restored"
