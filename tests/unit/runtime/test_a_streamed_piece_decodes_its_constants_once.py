"""A streamed piece's graph constants are decoded once, at its first load, and placed from that host form at every later
load - both engines' constant loaders (`graph_executor_triton._load_constant_triton`, `graph_executor_torch.load_constant`), no card.

A streamed piece loads at every run of its component (every token of a streamed language model): before, each load
base64-decoded, unpacked and dtype-converted the same constants again. Its decoded form now stays with the piece
(`GraphExecutor.decoded_constants`) until the plan's host tier is given back (the strategies' `release_host_tier`),
after which the next load decodes again. An executor that is not a piece decodes at each load, as before.

The decode is counted at its first step (`base64.b64decode`, which both loaders call); the Triton placement is a
stand-in for `Tensor.from_numpy` (no card) capturing what it is handed.

What each test would do if the code were wrong: a decode per load (red), placed bytes or dtype differing between the
first load and a later one, or from a fresh decode (red), a release that leaves the decoded form (red), a host placement
handed the kept host form itself (red)."""
from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.runtime.graph_executor import GraphExecutor  # noqa: E402

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

COMP = "lm"
N_PASSES = 4


def _b64(t) -> str:
    buf = io.BytesIO()
    torch.save(t, buf)
    return base64.b64encode(buf.getvalue()).decode()


_VALUES = torch.linspace(-3.0, 3.0, 24, dtype=torch.float32).reshape(4, 6) * 1.37
CONSTS = {"rope.cos": _VALUES.to(torch.bfloat16), "rope.inv_freq": _VALUES[0].clone()}


def _dag() -> dict:
    return {"tensors": {f"const::{n}": {"constant": True, "constant_data": _b64(t), "weight_name": n,
                                         "shape": list(t.shape), "dtype": str(t.dtype)}
                        for n, t in CONSTS.items()}}


class _Engine:
    """The PyTorch dtype engine's two constant answers, as a host without fp64 narrowing gives them."""
    def storage_dtype(self, dt):
        return dt

    def convert_constant(self, t):
        return t.to(torch.float32)


def _executor(mode: str, piece: bool = True) -> GraphExecutor:
    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype, ex.vendor, ex.arch = mode, "float16" if mode == "triton" else "float32", "nvidia", "volta"
    ex.device = "cuda:0" if mode == "triton" else "cpu"
    ex._dag, ex._weights, ex._dtype_engine = _dag(), {}, _Engine()
    if piece:
        ex._component_from = SimpleNamespace()       # what `_piece_executor` sets on every streamed piece
    return ex


@pytest.fixture
def decodes(monkeypatch):
    """Every base64 decode the constant loaders make, counted."""
    calls = []
    real = base64.b64decode

    def counted(data, *a, **k):
        calls.append(1)
        return real(data, *a, **k)
    monkeypatch.setattr(base64, "b64decode", counted)
    return calls


class _Placed(SimpleNamespace):
    """A constant as the Triton placement stand-in holds it: its bytes, the numpy dtype they came as, the dtype its
    bits are (`nbx_dtype`, which the branch's dtype engine reads) and its device. `to` converts on the card in the
    engine; here it records the dtype asked, the arithmetic is not what these tests check."""
    def to(self, dtype):
        from nbxtensor.dtype import itemsize
        return _Placed(data=self.data, np_dtype=itemsize.canonical_name(dtype), bits=dtype, device=self.device,
                       nbx_dtype=dtype)


@pytest.fixture
def placed(monkeypatch):
    """The Triton placement, a stand-in: what it is handed, copied as `from_numpy` copies it to the card."""
    from nbxtensor.dtype.nbx_dtype import parse_dtype
    from nbxtensor import Tensor
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(
        lambda arr, dtype=None, device=None: _Placed(
            data=np.ascontiguousarray(arr).tobytes(), np_dtype=str(arr.dtype), bits=dtype, device=device,
            nbx_dtype=parse_dtype(dtype if dtype is not None else str(arr.dtype)))))


def _form(ex: GraphExecutor) -> dict:
    """What each constant was placed as: bytes and dtype, either engine."""
    out = {}
    for n, w in ex._weights.items():
        if ex.mode == "triton":
            out[n] = (w.data, w.np_dtype, w.bits, w.device)
        else:
            out[n] = (w.contiguous().view(torch.uint8).numpy().tobytes(), str(w.dtype), w.device.type)
    return out


def _release(ex: GraphExecutor, mode: str) -> None:
    """The plan's host tier given back through the engine's own strategy (`release_host_tier`)."""
    if mode == "triton":
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy
    else:
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    st = LayerStreamingStrategy.__new__(LayerStreamingStrategy)
    st._host_tiers, st._segment_executors, st._installed_pieces = {}, {}, {COMP: [ex]}
    st.release_host_tier(COMP)


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_piece_decodes_its_constants_once_over_n_passes(mode, decodes, placed):
    ex = _executor(mode)
    for _ in range(N_PASSES):
        ex._weights = {}
        ex._load_constants_from_graph()
    assert len(decodes) == len(CONSTS)          # once per constant, not once per pass
    assert set(ex._weights) == set(CONSTS)


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_the_placed_constants_are_byte_equal_pass_after_pass_and_to_a_fresh_decode(mode, decodes, placed):
    ex = _executor(mode)
    ex._load_constants_from_graph()
    first = _form(ex)
    ex._weights = {}
    ex._load_constants_from_graph()
    assert _form(ex) == first
    fresh = _executor(mode, piece=False)        # today's path: decoded at the call
    fresh._load_constants_from_graph()
    assert _form(fresh) == first


def test_a_host_placement_never_hands_out_the_kept_host_form(decodes):
    ex = _executor("compiled")
    ex._load_constants_from_graph()
    kept = {id(v) for v in ex.decoded_constants.values()}
    assert not kept & {id(w) for w in ex._weights.values()}


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_the_release_of_the_host_tier_gives_thedecoded_constants_back(mode, decodes, placed):
    ex = _executor(mode)
    ex._load_constants_from_graph()
    ex._load_constants_from_graph()
    assert len(decodes) == len(CONSTS)
    _release(ex, mode)
    assert ex.decoded_constants is None
    ex._load_constants_from_graph()
    assert len(decodes) == 2 * len(CONSTS)      # the next pass decodes again


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_an_executor_that_is_not_a_piece_keeps_nothing(mode, decodes, placed):
    ex = _executor(mode, piece=False)
    ex._load_constants_from_graph()
    ex._load_constants_from_graph()
    assert len(decodes) == 2 * len(CONSTS)
    assert ex.decoded_constants is None


def test_a_change_of_compute_dtype_decodes_again(decodes, placed):
    ex = _executor("triton")
    ex._load_constants_from_graph()
    ex.dtype = "float32"
    ex._load_constants_from_graph()
    assert len(decodes) == 2 * len(CONSTS)
    assert ex._weights["rope.cos"].np_dtype == "float32"


# ───────────────────── a stretch run in slices (`ChunkedPiece`) ─────────────────────

def _chunked(mode: str):
    """A sliced stretch as the strategy makes it (`_slice_stretches`): its holder, a piece, and its passes, pieces
    over a graph of the same constants borrowing from the holder (`_piece_executor(..., lender=holder)`)."""
    branch = "triton" if mode == "triton" else "pytorch"
    import importlib
    ChunkedPiece = importlib.import_module(f"neurobrix.{branch}.strategies.chunked_piece").ChunkedPiece
    holder = _executor(mode)
    passes = []
    for _ in range(N_PASSES):
        ex = _executor(mode)
        ex._borrow_from = holder
        passes.append(ex)
    piece = ChunkedPiece.__new__(ChunkedPiece)
    piece._holder, piece._passes = holder, passes
    return piece, [holder, *passes]


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_sliced_stretch_decodes_once_and_keeps_one_copy_for_its_passes(mode, decodes, placed):
    """Every pass of a sliced stretch loads at every run of it, over the same constants as its holder: they are the
    holder's to keep, one decoded copy for the stretch, not one per pass."""
    piece, executors = _chunked(mode)
    for _ in range(2):
        for ex in executors:
            ex._weights = {}
            ex._load_constants_from_graph()
    assert len(decodes) == len(CONSTS)
    assert [ex.decoded_constants is None for ex in executors[1:]] == [True] * N_PASSES
    assert len(piece.decoded_constants) == len(CONSTS)
    fresh = _executor(mode, piece=False)
    fresh._load_constants_from_graph()
    assert all(_form(ex) == _form(fresh) for ex in executors)


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_the_release_of_the_host_tier_reaches_every_executor_of_a_sliced_stretch(mode, decodes, placed):
    piece, executors = _chunked(mode)
    for ex in executors:
        ex._load_constants_from_graph()
    if mode == "triton":
        from neurobrix.triton.strategies.layer_streaming import LayerStreamingStrategy
    else:
        from neurobrix.pytorch.strategies.layer_streaming import LayerStreamingStrategy
    st = LayerStreamingStrategy.__new__(LayerStreamingStrategy)
    st._host_tiers, st._segment_executors, st._installed_pieces = {}, {COMP: [piece]}, {}
    st.release_host_tier(COMP)
    assert [ex.decoded_constants for ex in executors] == [None] * len(executors)
    assert piece.decoded_constants is None
    n = len(decodes)
    executors[1]._load_constants_from_graph()
    assert len(decodes) == n + len(CONSTS)      # the next load decodes again
