"""A piece of a streamed component that stops on an error is said by its run (`LayerStreamingStrategy.failed_pieces`):
the stretch it ran, named as Prism names it, and the weights that were on the card. What the card held at a refusal less
those weights is what the piece ran; the component's whole weights, most of them never loaded, said nothing of it. A slice
of a stretch leaves the card before the next one is fed.

No card: pieces that record what they are asked, run by the Triton strategy."""
from __future__ import annotations

import gc
from types import SimpleNamespace
import weakref

import pytest

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from neurobrix.triton.strategies import chunked_piece, layer_streaming as LS

COMP = "decoder"
CHUNK = {"first_op": "op1", "last_op": "op1", "symbol": "s1", "unit": 2, "slice": 65, "count": 4, "passes": 1,
         "peak_bytes": 7, "host_reads": True}


class _Refused(RuntimeError):
    pass


class _Weight:
    def __init__(self, n):
        self.n = n

    def nbytes(self):
        return self.n


class _Piece:
    """A piece of one op, its weights `n` bytes while loaded; `fails` is what its run raises."""
    device = "cpu"

    def __init__(self, index, reads, makes, n, fails=None, order=True, chunk=None):
        self._dag = {"segment_index": index, "segment_input_names": [reads], "output_tensor_ids": [makes],
                     "ops": {f"op{index}": {"output_tensor_ids": [makes]}}}
        if order:
            self._dag["execution_order"] = [f"op{index}"]
        if chunk:
            self._chunk = chunk
        self.makes, self.n, self.fails, self.freed, self._weights, self._weights_loaded = makes, n, fails, 0, {}, False

    def load_weights(self, *a, **k):
        self._weights, self._weights_loaded = {"w": _Weight(self.n)}, True

    def unload_weights(self):
        self._weights, self._weights_loaded = {}, False

    def release_run_tensors(self):
        self.freed += 1

    def tensors_of_last_run(self, tids):
        return {}

    def run(self, feed, *a, **k):
        if self.fails:
            raise self.fails
        return {self.makes: object()}


@pytest.fixture
def strategy(monkeypatch):
    monkeypatch.setattr(LS, "_segment_memory_line", lambda ex: "")
    monkeypatch.setattr(LS, "_reset_segment_peak", lambda ex: None)

    class _S(LS.LayerStreamingStrategy):
        def _nbx_path(self, name):
            return "<no container>"

        def _load_piece(self, name, i, seg_exec, nbx_path):
            seg_exec.load_weights()

    def make(held=()):
        ctx = SimpleNamespace(get_device=lambda _c: "cpu", component_executors={}, layer_segments={}, layer_graphs={}, layer_moe={}, layer_chunks={},
                              layer_swapped=frozenset(), layer_resident={COMP: frozenset(held)})
        return _S(ctx, "layer_streaming")
    return make


def _base(n=3):
    return SimpleNamespace(_dag={"tensors": {}, "output_tensor_ids": ["z"]}, _persistent_tensor_ids=set(),
                           _weights={"b": _Weight(n)})


def _pieces(**second):
    return [_Piece(0, "x", "y", 100), _Piece(1, "y", "z", 1000, **second)]


def _stop(strategy, pieces, base=None):
    with pytest.raises(_Refused):
        strategy._run_pieces(COMP, base or _base(), pieces, {"x": object()})
    return strategy.failed_pieces[COMP]


def test_a_piece_run_whole_is_named_by_its_first_and_last_op(strategy):
    s = strategy()
    pieces = _pieces(fails=_Refused())
    pieces[1]._dag["execution_order"] = ["op1", "op1b"]
    # piece 0 had left the card: the base's 3 bytes and the failed piece's 1000 were there
    assert _stop(s, pieces) == {"first_op": "op1", "last_op": "op1b", "weight_bytes": 1003}
    assert not pieces[1]._weights_loaded and pieces[1].freed == 0      # evicted, as after a run


def test_a_piece_run_in_slices_is_named_by_its_slice(strategy):
    assert _stop(strategy(), _pieces(fails=_Refused(), chunk=CHUNK)) == {
        "first_op": "op1", "last_op": "op1", "symbol": "s1", "unit": 2, "slice": 65, "host_reads": True,
        "weight_bytes": 1003}


def test_the_held_pieces_weights_were_on_the_card_too(strategy):
    pieces = _pieces(fails=_Refused())
    assert _stop(strategy(held=(0, 1)), pieces)["weight_bytes"] == 1103
    assert pieces[1]._weights_loaded and pieces[1].freed == 1          # a held piece keeps its weights, not its run


def test_a_graph_that_names_no_order_does_not_hide_the_refusal(strategy):
    assert _stop(strategy(), _pieces(fails=_Refused(), order=False)) == {"weight_bytes": 1003}


def test_the_next_run_says_nothing_of_the_last_one(strategy):
    s, pieces = strategy(), _pieces(fails=_Refused())
    _stop(s, pieces)
    pieces[1].fails = None
    assert list(s._run_pieces(COMP, _base(), pieces, {"x": object()})) == ["z"]
    assert s.failed_pieces == {}


def test_a_slice_leaves_the_card_before_the_next_one_is_fed(monkeypatch):
    alive = []

    class _Val:
        dtype = "fp16"
        shape = (1, 2)

        def new_empty(self, shape):
            return object()

    def slice_(v, *a):
        gc.collect()
        assert not [r for r in alive if r() is not None], "a slice before this one is still held"
        out = _Val()
        alive.append(weakref.ref(out))
        return out

    monkeypatch.setattr(chunked_piece, "to_device", lambda v, d: v)
    monkeypatch.setattr(chunked_piece, "_axis_slices", SimpleNamespace(
        take_slice=slice_, whole_shape=lambda *a: (1, 6), put_slice=lambda *a: None))

    def run(feed):
        out = _Val()
        alive.append(weakref.ref(out))
        return {"o": out}

    lay = SimpleNamespace(axis=1)
    piece = object.__new__(chunked_piece.ChunkedPiece)
    piece._chunk = {}
    piece._plan = SimpleNamespace(margin=0, cyclic=False, layouts={"i": lay, "o": lay}, contractions=())
    piece._tid = lambda n: n
    done = {}
    piece._run_pass(SimpleNamespace(chunked=True, targets=["o"]), SimpleNamespace(run=run, _dag={}, device="cpu"),
                    ["i"], lambda n: object(), [(0, 2, 0, 2), (2, 2, 2, 2), (4, 2, 4, 2)], done, 6,
                    {"i": 1, "o": 1}, {"i"}, (), {})
    assert len(alive) == 6 and set(done) == {"o"}


@pytest.mark.parametrize("kept", ["the fed slice", "the partial"])
def test_the_last_slice_has_left_the_card_when_a_sum_is_stored(monkeypatch, kept):
    """A summed output is stored once, after the last slice: a copy in the op's own dtype beside the accumulator, and
    nothing of the slice beside them."""
    alive, stored = {"the fed slice": [], "the partial": []}, []

    class _Val:
        dtype = "float32"

    def tracked(what):
        out = _Val()
        alive[what].append(weakref.ref(out))
        return out

    def store(total, dtype):
        gc.collect()
        stored.append([r() is not None for r in alive[kept]])
        return total

    monkeypatch.setattr(chunked_piece, "to_device", lambda v, d: v)
    monkeypatch.setattr(chunked_piece, "_axis_slices", SimpleNamespace(
        take_slice=lambda *a: tracked("the fed slice"), accumulate=lambda *a: object(), store=store))
    piece = object.__new__(chunked_piece.ChunkedPiece)
    piece._chunk = {}
    piece._plan = SimpleNamespace(margin=0, cyclic=False, layouts={"i": SimpleNamespace(axis=1)}, contractions=("o",))
    piece._tid = lambda n: n
    piece._sums = {"o": (chunked_piece.parse_dtype("float32"), chunked_piece.parse_dtype("float16"))}
    piece._run_pass(SimpleNamespace(chunked=True, targets=["o"]),
                    SimpleNamespace(run=lambda feed: {"o": tracked("the partial")}, _dag={}, device="cpu"),
                    ["i"], lambda n: object(), [(0, 2, 0, 2), (2, 2, 2, 2)], {}, 4, {"i": 1, "o": 1}, {"i"}, (), {})
    assert stored == [[False, False]]
