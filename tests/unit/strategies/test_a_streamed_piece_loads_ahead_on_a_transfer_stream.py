"""A streamed component whose plan holds several pieces at once (`layer_stream_prefetch`) loads the pieces ahead of the
one computing on a transfer stream (`layer_streaming._PieceWindow`): pieces load in piece order, the compute waits only
for the copies of the piece it runs, a piece takes the place of a released one only after that one's compute has
finished, and the window never holds more pieces than the plan priced. Where the device has no second stream (the CPU,
Apple silicon) or the plan holds one piece, each piece loads when its turn comes: the run is the one it was. No card:
the transfer stream is a recording stand-in."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from neurobrix.pytorch.strategies import layer_streaming as LS
from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy


class Transfer:
    """The transfer stream's contract, recorded: `load` runs the load and answers its ready event, `computed` the
    compute stream's done event, `compute_waits` the compute stream ordered after an event."""

    def __init__(self, log):
        self.log, self.n = log, 0
        self.lock = threading.Lock()

    def load(self, fn, after):
        piece = fn()
        with self.lock:
            self.log.append(("loaded", piece, after))
        return ("ready", piece)

    def computed(self):
        with self.lock:
            self.n += 1
            self.log.append(("computed", self.n))
            return ("done", self.n)

    def compute_waits(self, ready):
        with self.lock:
            self.log.append(("waits", ready[1]))


def _window(count, depth, transfer, needs=lambda i: True, log=None, fail_load=None):
    log = [] if log is None else log
    held, high = set(), [0]

    def load(i):
        if i == fail_load:
            raise RuntimeError(f"piece {i} could not load")
        held.add(i)
        high[0] = max(high[0], len(held))
        log.append(("load", i))
        return i

    def free(i):
        held.discard(i)
        log.append(("free", i))

    return LS._PieceWindow(load, free, needs, count, depth, transfer), log, held, high


def _run(window, count, log, raise_at=None):
    with window as w:
        for i in range(count):
            w.acquire(i)
            log.append(("run", i))
            try:
                if i == raise_at:
                    raise RuntimeError("the piece's run failed")
            finally:
                w.release(i)


@pytest.mark.parametrize("depth", [2, 3])
def test_pieces_load_ahead_in_order_and_the_window_holds_depth_pieces(depth):
    log = []
    win, log, held, high = _window(6, depth, Transfer(log), log=log)
    _run(win, 6, log)
    assert [e[1] for e in log if e[0] == "load"] == list(range(6))
    assert high[0] == depth, high
    assert not held, "every streamed piece is released by the end of the run"


def test_the_compute_waits_for_its_own_piece_s_copies_only():
    log = []
    win, log, _, _ = _window(4, 2, Transfer(log), log=log)
    _run(win, 4, log)
    for i in range(4):
        waits, run = log.index(("waits", i)), log.index(("run", i))
        assert waits < run, log
        assert not any(e == ("waits", j) for e in log[waits + 1:run] for j in range(4)), log


def test_a_piece_takes_a_released_place_only_after_its_compute_has_finished():
    log = []
    win, log, _, _ = _window(5, 2, Transfer(log), log=log)
    _run(win, 5, log)
    loaded = {e[1]: e[2] for e in log if e[0] == "loaded"}
    assert loaded[0] is None and loaded[1] is None          # the first window: nothing to wait for
    for j in range(2, 5):
        done = loaded[j]                                    # the done event of the piece whose place it took
        assert done[0] == "done"
        i = j - 2
        assert log.index(("computed", done[1])) < log.index(("free", i)) < log.index(("load", j)), log


def test_a_held_piece_already_loaded_takes_no_place_and_is_never_loaded():
    log = []
    win, log, _, high = _window(4, 2, Transfer(log), needs=lambda i: i != 1, log=log)
    _run(win, 4, log)
    assert [e[1] for e in log if e[0] == "load"] == [0, 2, 3]
    assert ("waits", 1) not in log
    assert high[0] <= 2


def test_a_failed_run_releases_what_was_loaded_ahead():
    log = []
    win, log, held, _ = _window(6, 3, Transfer(log), log=log)
    with pytest.raises(RuntimeError, match="run failed"):
        _run(win, 6, log, raise_at=1)
    assert not held, f"loaded ahead and never run, still held: {held}"


def test_a_failed_load_raises_at_its_piece_and_leaves_nothing_loaded():
    log = []
    win, log, held, _ = _window(4, 2, Transfer(log), log=log, fail_load=2)
    with pytest.raises(RuntimeError, match="piece 2 could not load"):
        _run(win, 4, log)
    assert not held


@pytest.mark.parametrize("depth,transfer", [(1, "stream"), (3, None)])
def test_without_a_window_each_piece_loads_when_its_turn_comes(depth, transfer):
    log = []
    win, log, _, high = _window(3, depth, Transfer(log) if transfer else None, log=log)
    _run(win, 3, log)
    assert log == [("load", 0), ("run", 0), ("free", 0), ("load", 1), ("run", 1), ("free", 1),
                   ("load", 2), ("run", 2), ("free", 2)], log
    assert high[0] == 1


@pytest.mark.parametrize("device", ["cpu", "mps", None])
def test_a_device_with_no_second_stream_has_no_transfer_stream(device):
    assert LS._TransferStream.on(device) is None


# -- through the strategy's run ------------------------------------------------------------------------------------

class Piece:
    def __init__(self, i, calls):
        self._dag = {"ops": {f"op{i}": {"output_tensor_ids": [f"t{i}"]}}, "segment_input_names": [f"t{i - 1}"],
                     "segment_index": i, "tensors": {}}
        self.i, self.calls, self.device = i, calls, "cpu"
        self._weights_loaded = False

    def load_weights(self, *_):
        self.calls.append(("load", self.i))
        self._weights_loaded = True

    def unload_weights(self):
        self.calls.append(("unload", self.i))
        self._weights_loaded = False

    def release_run_tensors(self):
        self.calls.append(("release", self.i))

    def protect_tensor_id(self, tid):
        pass

    def run(self, feed, *a, **k):
        self.calls.append(("run", self.i))
        return {f"t{self.i}": feed[f"t{self.i - 1}"] + 1}

    def tensors_of_last_run(self, tids):
        return {}


def _strategy(depth):
    ctx = SimpleNamespace(get_device=lambda _c: "cpu", layer_resident={}, layer_swapped=frozenset(), layer_segments={}, component_executors={},
                          topology={}, layer_prefetch={"lm": depth} if depth > 1 else {})
    s = LayerStreamingStrategy.__new__(LayerStreamingStrategy)
    s.context = ctx
    s._produced, s._last_read, s._host_tiers, s.failed_pieces = {}, {}, {}, {}
    s._nbx_path = lambda name: "/nowhere"
    return s


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_the_streamed_run_answers_the_same_at_every_depth(depth, monkeypatch):
    log = []
    monkeypatch.setattr(LS, "_reset_segment_peak", lambda seg: None)
    # the pieces sit on the host here: the stand-in is the stream a card would give them
    monkeypatch.setattr(LS._TransferStream, "on", classmethod(lambda cls, device: Transfer(log)))
    calls = []
    pieces = [Piece(i, calls) for i in range(1, 6)]
    base = SimpleNamespace(_dag={"output_tensor_ids": ["t5"], "tensors": {}}, _persistent_tensor_ids=())
    s = _strategy(depth)
    assert s._run_pieces("lm", base, pieces, {"t0": 10}) == {"t5": 15}
    assert [c for c in calls if c[0] == "run"] == [("run", i) for i in range(1, 6)]
    assert [c for c in calls if c[0] == "load"] == [("load", i) for i in range(1, 6)]
    assert not any(p._weights_loaded for p in pieces)
    loaded = 0
    for c in calls:
        loaded += {"load": 1, "unload": -1}.get(c[0], 0)
        assert loaded <= depth, calls
    assert bool(log) == (depth > 1)          # the transfer stream is used only for a window deeper than one piece
