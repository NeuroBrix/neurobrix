"""A streamed piece Prism holds in host RAM between its component's runs (`layer_stream_host_held`) is read from the
container once: `layer_streaming` hands it its host copy (`load_weights(host_held=)`) at every load, and the copy is
read at the first. A piece the card holds (`layer_stream_resident`) loads once and is never re-read; any other piece
is read at every run, as before. Releasing the component gives the host bytes back. Both twins, no card: the pieces
are stand-ins that count their container reads, as `GraphExecutor.load_weights` reads (`pinned_block.held_weights` contract:
the container at the first load of a held piece, its host copy after).

Before: the plan named the held pieces and every run still read all of them from the container."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest


@pytest.fixture(params=["pytorch", "triton"])
def LS(request):
    return importlib.import_module(f"neurobrix.{request.param}.strategies.layer_streaming").LayerStreamingStrategy


class Piece:
    """A segment executor that counts what it reads from the container."""

    def __init__(self, i, reads):
        self._dag = {"ops": {f"op{i}": {"output_tensor_ids": [f"t{i}"]}}, "segment_input_names": [f"t{i - 1}"],
                     "segment_index": i, "tensors": {}}
        self.i, self.reads, self.held = i, reads, []
        self._weights_loaded = False

    def load_weights(self, nbx_path, component, host_held=None):
        self.held.append(host_held)
        if host_held is None:
            self.reads[self.i] = self.reads.get(self.i, 0) + 1          # the container, every load
        elif host_held.host is None:
            self.reads[self.i] = self.reads.get(self.i, 0) + 1          # the container, the first load only
            host_held.keep({"w": bytes(16)}, 16, lambda host: SimpleNamespace(pinned=True, reason=""))
        self._weights_loaded = True

    def unload_weights(self):
        self._weights_loaded = False

    def release_run_tensors(self):
        pass

    def protect_tensor_id(self, tid):
        pass

    def run(self, feed, *a, **k):
        return {f"t{self.i}": feed[f"t{self.i - 1}"] + 1}

    def tensors_of_last_run(self, tids):
        return {}


def _strategy(LS, card_held, host_held):
    ctx = SimpleNamespace(get_device=lambda _c: "cpu", layer_resident={"lm": frozenset(card_held)}, layer_swapped=frozenset(), layer_segments={},
                          layer_host_held={"lm": host_held}, cpu_ram_mb=64 * 1024, component_executors={}, topology={})
    s = LS.__new__(LS)
    s.context = ctx
    s._produced, s._last_read, s._host_tiers, s.failed_pieces = {}, {}, {}, {}
    s._nbx_path = lambda name: "/nowhere"
    return s


def _held(tier):
    return sum(p.nbytes for p in tier.pieces.values())


def _run(s, pieces, n):
    base = SimpleNamespace(_dag={"output_tensor_ids": [f"t{len(pieces)}"], "tensors": {}}, _persistent_tensor_ids=())
    for step in range(n):
        assert s._run_pieces("lm", base, pieces, {"t0": step}) == {f"t{len(pieces)}": step + len(pieces)}


def test_over_two_runs_a_held_piece_is_read_once_a_streamed_one_twice_a_card_held_one_once(LS):
    reads = {}
    # pieces 0..3: 0 on the card, 1 and 2 in host RAM (2 page-locked), 3 from the container
    s = _strategy(LS, {0}, {"pieces": [1, 2], "bytes": 32, "pinned": [2], "pinned_bytes": 16})
    pieces = [Piece(i + 1, reads) for i in range(4)]
    _run(s, pieces, 2)
    assert reads == {1: 1, 2: 1, 3: 1, 4: 2}, reads
    assert [h is not None for h in pieces[1].held] == [True, True]       # its host copy, at every load
    assert pieces[3].held == [None, None] and pieces[0].held == [None]
    tier = s._host_tier("lm")
    assert _held(tier) == 32 and tier.pinned_bytes() == 16


def test_releasing_the_component_frees_its_host_bytes(LS):
    reads = {}
    s = _strategy(LS, set(), {"pieces": [0, 1], "bytes": 32, "pinned": [0], "pinned_bytes": 16})
    pieces = [Piece(i + 1, reads) for i in range(2)]
    s._segment_executors, s._installed_pieces = {"lm": pieces}, {}
    _run(s, pieces, 2)
    assert _held(s._host_tier("lm")) == 32
    s.uninstall_for_executor("lm", None)
    assert _held(s._host_tier("lm")) == 0 and s._host_tier("lm").pinned_bytes() == 0
    _run(s, pieces, 1)                                                    # loaded again: read again, once
    assert reads == {1: 2, 2: 2}, reads


def test_a_plan_without_host_held_pieces_reads_as_before(LS):
    reads = {}
    s = _strategy(LS, set(), {})
    s.context.layer_host_held = {}
    pieces = [Piece(i + 1, reads) for i in range(2)]
    _run(s, pieces, 2)
    assert reads == {1: 2, 2: 2} and all(h is None for p in pieces for h in p.held)
