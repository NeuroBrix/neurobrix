"""The compiled loader keeps at most `io.pinned_uploads_in_flight` non-blocking uploads outstanding.

A pinned block goes back to PyTorch's host cache only once its copy is done, and that cache never gives
memory back: unbounded, deepseek-moe layer_streaming grew RssShmem 1.0 -> 3.7 GB over one run
(2026-10-10). The loader streams a card's tensors through a ring of that many pinned slots
(`core/io/direct_safetensors._Ring`): every chunk's copies are recorded by an event, and a slot is
handed out again only once its event has completed. Driven on the CPU through the loader's own staged
path (the events counted by a stand-in for `_record`). Injection: drop the wait in `_Ring.take` -> the
first test goes red (outstanding reaches every chunk of the shard).
"""
import pytest
import torch
from safetensors.torch import load_file, save_file

from neurobrix.core import workspace
from neurobrix.pytorch.core.io import direct_safetensors as ds
from neurobrix.pytorch.core.io import weight_loader as wl


class _Events:
    """Counts the uploads recorded and not yet waited on."""

    def __init__(self):
        self.outstanding = self.most = self.waits = self.records = 0
        ledger = self

        class _Event:
            def synchronize(self):
                ledger.outstanding -= 1
                ledger.waits += 1

        def record(cuda):
            ledger.records += 1
            ledger.outstanding += 1
            ledger.most = max(ledger.most, ledger.outstanding)
            return _Event()

        self.record = record


@pytest.fixture
def events(monkeypatch):
    e = _Events()
    monkeypatch.setattr(ds, "_record", e.record)
    monkeypatch.setattr(ds, "direct_read_bound", lambda largest, chunk=None: 4096)     # one slot = one page
    return e


def test_no_more_uploads_are_outstanding_than_configured(events, tmp_path):
    n = 7                                   # more chunks than any depth worth configuring
    path = tmp_path / "s.safetensors"
    save_file({f"w{i}": torch.full((32, 32), float(i)) for i in range(n)}, str(path))   # 4 KiB each
    loader = wl.WeightLoader.__new__(wl.WeightLoader)
    out = loader._load_with_pinned_dma(str(path), "cpu", None, True)       # is_cuda: the staged path
    ref = load_file(str(path))
    assert sorted(out) == sorted(ref) and all(torch.equal(out[k], ref[k]) for k in ref)
    assert events.records >= n
    assert events.most == wl.PINNED_IN_FLIGHT, (events.most, wl.PINNED_IN_FLIGHT)
    assert events.waits == events.records - wl.PINNED_IN_FLIGHT


def test_a_missing_depth_is_refused_by_name(monkeypatch, tmp_path):
    y = tmp_path / "system.yml"
    y.write_text("io:\n  num_workers: 8\n")
    monkeypatch.setattr(workspace, "SYSTEM_YML", y)
    with pytest.raises(RuntimeError, match="pinned_uploads_in_flight"):
        workspace.pinned_uploads_in_flight()


def test_a_missing_read_size_is_refused_by_name(monkeypatch, tmp_path):
    y = tmp_path / "system.yml"
    y.write_text("io:\n  num_workers: 8\n")
    monkeypatch.setattr(workspace, "SYSTEM_YML", y)
    with pytest.raises(RuntimeError, match="direct_read_chunk_bytes"):
        workspace.direct_read_chunk_bytes()
