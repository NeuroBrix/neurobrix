"""The host tier's bookkeeping (`core/runtime/host_held.py`): which streamed pieces a component holds in host RAM and
which of them page-locked, each read from the container once, and a refused page-locking that leaves the piece in
pageable memory with the same bytes — never an error, said once.

Standard library only: no torch, no nbxtensor tensor, no device. The Windows job (`.github/workflows/
windows-host-tier.yml`) runs this file alone, with neither torch nor a card: the module it judges must import
nothing CUDA-only, and the first test says so by name. What each test would do if the code were wrong: a piece the
plan does not hold handed a host copy (red), a second container read of a held piece (red), a page-locking refusal
raised or lost (red), a pinned share past the cap (red), a release that keeps the bytes (red)."""
from __future__ import annotations

import gc
import logging
import subprocess
import sys

import pytest

from neurobrix.core.runtime import host_held as H

ENTRY = {"pieces": [1, 3, 4], "bytes": 300, "pinned": [3, 4], "pinned_bytes": 200}


@pytest.fixture(autouse=True)
def _no_tier_left_by_another_test():
    """The pinned-memory cap is the process's: a tier an earlier test left uncollected would count against it."""
    gc.collect()
    yield


class _Answer:
    """A pin's named answer, as both engines give it (`HostPin`, `PinnedHostBlock`): `pinned`, else its `reason`."""

    def __init__(self, pinned, reason=""):
        self.pinned, self.reason = pinned, reason


def _lock(host):
    return _Answer(True)


def _held(tier):
    return sum(p.nbytes for p in tier.pieces.values())


def _deliver(piece, reads, pin, payload=b"\x01\x02\x03\x04"):
    """An engine's loader as the tier expects it: the container read at the first load only."""
    if piece.host is None:
        reads.append(piece.index)
        piece.keep(bytearray(payload), len(payload), pin)
    return bytes(piece.host)


def test_the_module_imports_nothing_cuda_only():
    code = ("import sys; import neurobrix.core.runtime.host_held; "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'triton', 'cupy', 'pycuda')); "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"the host tier's bookkeeping imports {out}"


def test_the_plan_s_pieces_are_held_and_the_pinned_ones_meant_page_locked():
    tier = H.HostHeldPieces("lm", ENTRY)
    assert tier.pieces.get(0) is None and tier.pieces.get(2) is None          # the disk serves them
    assert [i for i in sorted(tier.pieces) if not tier.pieces.get(i).meant_pinned] == [1]
    assert [i for i in sorted(tier.pieces) if tier.pieces.get(i).meant_pinned] == [3, 4]


def test_each_held_piece_is_read_once_over_two_runs():
    tier, reads = H.HostHeldPieces("lm", ENTRY), []
    for _ in range(2):
        for i in (1, 3, 4):
            assert _deliver(tier.pieces.get(i), reads, pin=_lock) == b"\x01\x02\x03\x04"
    assert reads == [1, 3, 4] and [p.reads for p in tier.pieces.values()] == [1, 1, 1]
    assert _held(tier) == 12 and tier.pinned_bytes() == 8


def test_a_refused_answer_keeps_the_pinned_share_pageable_same_bytes(caplog):
    """The driver's refusal is the pin's named answer (`pinned` False, its `reason`): pageable, said once, never
    raised."""
    tier, reads, asked = H.HostHeldPieces("lm", ENTRY), [], []

    def refuse(host):
        asked.append(bytes(host))
        return _Answer(False, "cudaHostRegister of 4 host bytes refused (2)")
    with caplog.at_level(logging.INFO, logger=H.__name__):
        for i in (1, 3, 4):
            assert _deliver(tier.pieces.get(i), reads, pin=refuse) == b"\x01\x02\x03\x04"
    assert len(asked) == 2 and tier.pinned_bytes() == 0 and _held(tier) == 12
    assert all(p.lock is None for p in tier.pieces.values())
    said = [r.getMessage() for r in caplog.records if "page-locking a held piece was refused" in r.getMessage()]
    assert len(said) == 1 and "refused (2)" in said[0]


def test_a_pin_with_nothing_to_lock_is_pageable():
    tier = H.HostHeldPieces("lm", ENTRY)
    _deliver(tier.pieces.get(3), [], pin=lambda host: None)
    assert not tier.pieces.get(3).pinned and tier.pieces.get(3).lock is None


def test_a_device_without_page_locking_holds_pageable():
    tier = H.HostHeldPieces("lm", ENTRY)
    _deliver(tier.pieces.get(3), [], pin=None)
    assert not tier.pieces.get(3).pinned and tier.pieces.get(3).nbytes == 4


def test_the_cap_bounds_the_page_locked_share():
    tier = H.HostHeldPieces("lm", ENTRY, cap_bytes=6)
    for i in (3, 4):
        _deliver(tier.pieces.get(i), [], pin=_lock)
    assert [tier.pieces.get(i).pinned for i in (3, 4)] == [True, False]       # the second would pass 6 bytes
    assert tier.pinned_bytes() == 4 and _held(tier) == 8


def test_a_release_gives_the_bytes_back_and_the_next_run_reads_again():
    tier, reads = H.HostHeldPieces("lm", ENTRY), []
    for i in (1, 3):
        _deliver(tier.pieces.get(i), reads, pin=_lock)
    tier.release()
    assert _held(tier) == 0 and tier.pinned_bytes() == 0
    assert all(p.host is None and p.lock is None for p in tier.pieces.values())
    _deliver(tier.pieces.get(1), reads, pin=None)
    assert reads == [1, 3, 1]


def test_the_cap_is_the_process_s_summed_across_components(caplog):
    """The cap was checked per component (its own page-locked bytes) while it is the process's."""
    lm, vision = H.HostHeldPieces("lm", ENTRY, cap_bytes=6), H.HostHeldPieces("vision", ENTRY, cap_bytes=6)
    _deliver(lm.pieces.get(3), [], pin=_lock)
    with caplog.at_level(logging.INFO, logger=H.__name__):
        _deliver(vision.pieces.get(3), [], pin=_lock)          # 4 + 4 > 6: another component's 4 count
    assert lm.pieces.get(3).pinned and not vision.pieces.get(3).pinned and H.pinned_in_process() == 4
    said = [r.getMessage() for r in caplog.records if "page-locking a held piece was refused" in r.getMessage()]
    assert len(said) == 1 and "every component's" in said[0] and "process's pinned-memory cap" in said[0]
    lm.release()                                                         # given back: the room is the next one's
    assert H.pinned_in_process() == 0
    _deliver(vision.pieces.get(4), [], pin=_lock)
    assert vision.pieces.get(4).pinned and H.pinned_in_process() == 4


def test_a_component_dropped_without_its_release_leaves_the_count_when_collected():
    lm = H.HostHeldPieces("lm", ENTRY, cap_bytes=6)
    _deliver(lm.pieces.get(3), [], pin=_lock)
    assert H.pinned_in_process() == 4
    del lm
    gc.collect()
    assert H.pinned_in_process() == 0


def test_no_environment_switch_refuses_page_locking(monkeypatch):
    """Shipped code holds no test-only path (owner rule 03/12): a proof refuses page-locking by handing a refusing pin,
    never through a switch the process reads. The former `NBX_FORCE_PIN_REFUSAL=1` changes nothing."""
    monkeypatch.setenv("NBX_FORCE_PIN_REFUSAL", "1")
    tier = H.HostHeldPieces("lm", ENTRY)
    _deliver(tier.pieces.get(3), [], pin=_lock)
    assert tier.pieces.get(3).pinned
    assert not hasattr(H, "os") and not hasattr(H, "FORCE_PIN_REFUSAL")


def test_a_tier_dropped_without_its_release_gives_its_page_locks_back_at_once():
    """A piece holds its tier weakly: the tier's last reference gone, its pieces and their locks go at once, with no
    garbage-collection pass (a cycle piece <-> tier kept the page-locking until one)."""
    given_back = []

    class _Lock(_Answer):
        def __del__(self):
            given_back.append(True)
    gc.disable()
    try:
        tier = H.HostHeldPieces("lm", ENTRY)
        _deliver(tier.pieces.get(3), [], pin=lambda host: _Lock(True))
        del tier
        assert given_back == [True] and H.pinned_in_process() == 0
    finally:
        gc.enable()
