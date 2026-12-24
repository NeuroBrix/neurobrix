"""A tools cell that binds a compile target leaves the process as it found it: the cell after it reads the host's own
target and matrix unit, not the bound profile's (a V100's unit takes an fp16 convolution with no key). The two cells are
ordered: pytest runs a file's cells in definition order."""
import pytest

pytest.importorskip("nbxtensor")

from nbxtensor import tuning  # noqa: E402
from nbxtensor.backend import launcher  # noqa: E402

from neurobrix.triton import census  # noqa: E402

_BEFORE = []


def test_a_bound_v100_declares_its_matrix_unit():
    _BEFORE.append((launcher._TARGET, tuning.matrix_unit()))
    census._bind_target("c4140-4xv100-16GB-nvlink", None)
    assert launcher.target().arch == 70 and tuning.matrix_unit()


def test_the_next_cell_reads_the_host_s_own_target_and_unit():
    target, unit = _BEFORE[0]
    assert launcher._TARGET is target and tuning.matrix_unit() == unit
