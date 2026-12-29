"""The state a run keeps for the next one (its invariant ops' results) is of a run that ended: one that fails releases it,
one that ends keeps it."""
from types import SimpleNamespace

import pytest

from neurobrix.triton.sequence import TritonSequence


@pytest.mark.parametrize("cards", ["one", "several"])
@pytest.mark.parametrize("fails", [False, True])
def test_the_kept_state_follows_the_run(cards, fails):
    log = []

    def run(*_):
        if fails:
            raise MemoryError("the card is full")
    seq = TritonSequence.__new__(TritonSequence)
    seq._is_multi_device, seq._run_skip, seq._arena = cards == "several", None, object()
    seq.device_idx = None
    seq._run_single_device = seq._run_multi_device = run
    kept = SimpleNamespace(end=lambda arena: log.append("kept"), release=lambda: log.append("released"))
    if fails:
        with pytest.raises(MemoryError):
            seq._run_op_by_op(False, None, kept)
    else:
        seq._run_op_by_op(False, None, kept)
    assert log == (["released"] if fails else ["kept"])
