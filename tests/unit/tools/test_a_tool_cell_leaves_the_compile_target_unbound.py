"""A tools cell that binds a compile target leaves the process as it found it: the cell after it reads the host's own
target and matrix unit, not the bound profile's (a V100's unit takes an fp16 convolution with no key). The two cells are
ordered: pytest runs a file's cells in definition order."""
import pytest

pytest.importorskip("nbxtensor")

from nbxtensor import tuning  # noqa: E402
from nbxtensor.backend import launcher  # noqa: E402

from neurobrix.triton import census  # noqa: E402

_BEFORE = []


def _probe_target():
    try:
        return ("target", launcher.target())
    except Exception as exc:
        return ("unbound", type(exc))


def test_a_bound_v100_declares_its_matrix_unit():
    before = (_probe_target(), tuning.matrix_unit())
    census._bind_target("c4140-4xv100-16GB-nvlink", None)
    bound = launcher.target()
    _BEFORE.append((before, bound))
    assert bound.arch == 70 and tuning.matrix_unit()


def test_the_next_cell_reads_the_host_s_own_target_and_unit():
    (before_target, unit), bound = _BEFORE[0]
    after_target = _probe_target()
    assert after_target[0] == before_target[0] and tuning.matrix_unit() == unit
    if before_target[0] == "target":
        assert after_target[1] == before_target[1] and after_target[1] is not bound
