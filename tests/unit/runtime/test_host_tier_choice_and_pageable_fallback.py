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
    assert tier.piece(0) is None and tier.piece(2) is None          # the disk serves them
    assert [i for i in sorted(tier.pieces) if not tier.piece(i).meant_pinned] == [1]
    assert [i for i in sorted(tier.pieces) if tier.piece(i).meant_pinned] == [3, 4]


def test_each_held_piece_is_read_once_over_two_runs(monkeypatch):
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)
    tier, reads = H.HostHeldPieces("lm", ENTRY), []
    for _ in range(2):
        for i in (1, 3, 4):
            assert _deliver(tier.piece(i), reads, pin=lambda host: "lock") == b"\x01\x02\x03\x04"
    assert reads == [1, 3, 4] and tier.reads() == 3
    assert tier.held_bytes() == 12 and tier.pinned_bytes() == 8


def test_a_forced_refusal_keeps_the_pinned_share_pageable_same_bytes(monkeypatch, caplog):
    monkeypatch.setenv(H.FORCE_PIN_REFUSAL, "1")
    tier, reads, pinned = H.HostHeldPieces("lm", ENTRY), [], []
    with caplog.at_level(logging.INFO, logger=H.__name__):
        for i in (1, 3, 4):
            assert _deliver(tier.piece(i), reads, pin=lambda host: pinned.append(host)) == b"\x01\x02\x03\x04"
    assert pinned == [] and tier.pinned_bytes() == 0 and tier.held_bytes() == 12
    said = [r for r in caplog.records if "page-locking a held piece was refused" in r.getMessage()]
    assert len(said) == 1 and H.FORCE_PIN_REFUSAL in said[0].getMessage()


def test_a_driver_refusal_is_not_an_error(monkeypatch, caplog):
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)

    def refuse(host):
        raise RuntimeError("cudaHostRegister failed (error 2)")
    tier = H.HostHeldPieces("lm", ENTRY)
    with caplog.at_level(logging.INFO, logger=H.__name__):
        for i in (3, 4):
            assert _deliver(tier.piece(i), [], pin=refuse) == b"\x01\x02\x03\x04"
    assert tier.pinned_bytes() == 0
    assert sum("cudaHostRegister failed" in r.getMessage() for r in caplog.records) == 1


def test_an_engine_that_cannot_page_lock_holds_pageable(monkeypatch):
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)
    tier = H.HostHeldPieces("lm", ENTRY)
    _deliver(tier.piece(3), [], pin=None)
    assert not tier.piece(3).pinned and tier.piece(3).nbytes == 4


def test_the_cap_bounds_the_page_locked_share(monkeypatch):
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)
    tier = H.HostHeldPieces("lm", ENTRY, cap_bytes=6)
    for i in (3, 4):
        _deliver(tier.piece(i), [], pin=lambda host: "lock")
    assert [tier.piece(i).pinned for i in (3, 4)] == [True, False]       # the second would pass 6 bytes
    assert tier.pinned_bytes() == 4 and tier.held_bytes() == 8


def test_a_release_gives_the_bytes_back_and_the_next_run_reads_again(monkeypatch):
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)
    tier, reads = H.HostHeldPieces("lm", ENTRY), []
    for i in (1, 3):
        _deliver(tier.piece(i), reads, pin=lambda host: "lock")
    tier.release()
    assert tier.held_bytes() == 0 and tier.pinned_bytes() == 0
    assert all(p.host is None and p.lock is None for p in tier.pieces.values())
    _deliver(tier.piece(1), reads, pin=None)
    assert reads == [1, 3, 1]


@pytest.mark.parametrize("value,forced", [("1", True), ("0", False), ("", False)])
def test_the_switch_is_read_in_one_place(monkeypatch, value, forced):
    monkeypatch.setenv(H.FORCE_PIN_REFUSAL, value)
    assert H.pin_refusal_forced() is forced


def test_the_cap_is_the_process_s_summed_across_components(monkeypatch, caplog):
    """The cap was checked per component (its own page-locked bytes) while it is the process's."""
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)
    lm, vision = H.HostHeldPieces("lm", ENTRY, cap_bytes=6), H.HostHeldPieces("vision", ENTRY, cap_bytes=6)
    _deliver(lm.piece(3), [], pin=lambda host: "lock")
    with caplog.at_level(logging.INFO, logger=H.__name__):
        _deliver(vision.piece(3), [], pin=lambda host: "lock")          # 4 + 4 > 6: another component's 4 count
    assert lm.piece(3).pinned and not vision.piece(3).pinned and H.pinned_in_process() == 4
    said = [r.getMessage() for r in caplog.records if "page-locking a held piece was refused" in r.getMessage()]
    assert len(said) == 1 and "every component's" in said[0] and "process's pinned-memory cap" in said[0]
    lm.release()                                                         # given back: the room is the next one's
    assert H.pinned_in_process() == 0
    _deliver(vision.piece(4), [], pin=lambda host: "lock")
    assert vision.piece(4).pinned and H.pinned_in_process() == 4


def test_a_component_dropped_without_its_release_leaves_the_count_when_collected(monkeypatch):
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)
    lm = H.HostHeldPieces("lm", ENTRY, cap_bytes=6)
    _deliver(lm.piece(3), [], pin=lambda host: "lock")
    assert H.pinned_in_process() == 4
    del lm
    gc.collect()
    assert H.pinned_in_process() == 0


def test_an_os_error_from_the_page_locking_call_is_a_refusal_not_an_error(monkeypatch, caplog):
    """The PyTorch engine's page-locking goes through ctypes, which raises OSError (a missing library,
    a refused call): it stays pageable with one log line, never raised."""
    monkeypatch.delenv(H.FORCE_PIN_REFUSAL, raising=False)

    def refuse(host):
        raise OSError("libcudart.so: cannot open shared object file")
    tier = H.HostHeldPieces("lm", ENTRY)
    with caplog.at_level(logging.INFO, logger=H.__name__):
        for i in (3, 4):
            assert _deliver(tier.piece(i), [], pin=refuse) == b"\x01\x02\x03\x04"
    assert tier.pinned_bytes() == 0 and tier.held_bytes() == 8
    assert sum("cannot open shared object file" in r.getMessage() for r in caplog.records) == 1
