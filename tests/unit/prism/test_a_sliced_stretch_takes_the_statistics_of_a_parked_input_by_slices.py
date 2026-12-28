"""A sliced stretch that STARTS with a group norm over its axis reads that norm's input for the statistics too. Left on
the host (`sliced_reads`: read in slices only), the input is read there slice by slice on the pass's device, each row
once: never whole on the card (the plan priced its slices), never computed on the processor. Open-Sora-v2's decoder on
16 GB (2026-12-28): the Triton branch refused the host's 1 x 256 x 129 x 192 x 256 input; PyTorch's took its
statistics on the processor. An input already on the card keeps the one whole pass."""
from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from neurobrix import branch_door
from tests._no_device import triton_device
from tests.unit.strategies.test_layer_streaming_preserves_compiled_sequence import (
    _build_executor, _chunked_norm_and_contraction_dag)

ROWS, SLICE, NORM_OP, ADD_OP = 10, 4, "aten.native_group_norm::0", "aten.add::0"      # slices of 4, 4 and 2 rows
CHUNK = {"symbol": "s0", "slice": SLICE, "unit": 1, "first_op": NORM_OP, "last_op": ADD_OP, "passes": 1}


def _dag():
    """group norm (2 groups of 2 channels, over rows and columns) then an addition, both sliced over the rows s0."""
    dag = _chunked_norm_and_contraction_dag("float32")
    del dag["ops"]["aten.sum::0"], dag["tensors"]["t::summed"]
    dag["execution_order"] = [NORM_OP, ADD_OP]
    dag["output_tensor_ids"] = ["t::added"]
    dag["tensors"]["t::added"]["is_output"] = True
    return dag


def _values():
    """An input whose rows drift, so that a slice's statistics are far from the whole's; and the weights."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 4, ROWS, 2)) * 2 + np.arange(ROWS)[None, None, :, None]
    return x.astype(np.float32), {"gn.weight": rng.standard_normal(4).astype(np.float32),
                                  "gn.bias": rng.standard_normal(4).astype(np.float32),
                                  "w": rng.standard_normal((1, 4, 1, 2)).astype(np.float32)}


def _expected(x, w):
    g = x.astype(np.float64).reshape(1, 2, -1)
    mean, var = g.mean(-1, keepdims=True), g.var(-1, keepdims=True)
    normed = ((g - mean) / np.sqrt(var + 1e-5)).reshape(x.shape)
    ch = (1, 4, 1, 1)
    return normed * w["gn.weight"].reshape(ch) + w["gn.bias"].reshape(ch) + w["w"]


def _modules(branch):
    if branch == "triton":
        from neurobrix.triton.strategies import chunked_piece as cp, tiled_norm as tn
    else:
        pytest.importorskip("torch")
        from neurobrix.pytorch.strategies import chunked_piece as cp, tiled_norm as tn
    return cp, tn


def _host(branch, a):
    if branch == "triton":
        from nbxtensor import Tensor
        return Tensor.from_numpy(np.ascontiguousarray(a), device="cpu")
    import torch
    return torch.from_numpy(np.ascontiguousarray(a))


def _on_host(branch, t):
    return (t.device.kind if branch == "triton" else t.device.type) == "cpu"


def _piece(cp, branch, weights, device):
    dag = _dag()
    mode = "triton" if branch == "triton" else "compiled"
    holder = _build_executor(dag, mode=mode, device=device, dtype="float32")

    def give(ex):
        def load(nbx_path, component, **kwargs):
            ex._weights = {k: (_host(branch, v).to_device(device) if branch == "triton" else _host(branch, v).to(device))
                           for k, v in weights.items()}
            ex._weights_loaded, ex._weights_bound = True, False
        ex.load_weights = load

    def make(sub_dag, lender):
        ex = _build_executor(sub_dag, mode=mode, device=device, dtype="float32")
        ex._contract_from = lender
        give(ex)
        return ex

    give(holder)
    piece = cp.ChunkedPiece(dag, holder, CHUNK, make)
    piece.load_weights("/no/container.nbx", "demo_chunked")
    return piece


def _has_card(branch):
    if branch == "triton":
        return triton_device()
    import torch
    return torch.cuda.is_available()


@pytest.mark.parametrize("parked", [True, False])
@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_the_stretch_is_the_whole_op_and_nothing_whole_crosses(branch, parked, monkeypatch, request):
    cp, _ = _modules(branch)
    if not _has_card(branch):
        pytest.skip("a stretch in slices needs a device")
    if branch == "triton":
        request.getfixturevalue("declared_profile")       # the hot loop reads its queue in the declared vendor file
    else:
        branch_door.choose("compiled")
    x, w = _values()
    whole, brought = [], []
    norm_statistics, to_device = cp.norm_statistics, cp.to_device
    monkeypatch.setattr(cp, "norm_statistics",
                        lambda v, *a: whole.append(_on_host(branch, v)) or norm_statistics(v, *a))
    monkeypatch.setattr(cp, "to_device", lambda v, d: brought.append(tuple(v.shape)) or to_device(v, d))
    piece = _piece(cp, branch, w, "cuda:0")
    fed = _host(branch, x)
    if not parked:
        fed = fed.to_device("cuda:0") if branch == "triton" else fed.to("cuda:0")
    out = piece.run({"x": fed})["t::added"]
    got = out.numpy() if branch == "triton" else out.cpu().numpy()
    np.testing.assert_allclose(got, _expected(x, w), atol=2e-5, rtol=2e-5)
    assert whole == ([] if parked else [False])                          # the whole pass: only of a card's input
    assert all(s[2] <= SLICE for s in brought if len(s) == 4), brought    # never the ten rows at once


# -- the decision, on any host ---------------------------------------------------------------------------------------

def _decide(branch, monkeypatch, device, x):
    """`_whole_norm_statistics` alone, its pass on `device`; what it asked for: ("whole", value) or ("slices", list)."""
    cp, _ = _modules(branch)
    asked = []
    monkeypatch.setattr(cp, "to_device", lambda v, d: (d, v))
    take = lambda v, axis, total, inner, start, length: (axis, total, inner, start, length)
    monkeypatch.setattr(*((cp._axis_slices, "take_slice") if branch == "triton" else (cp, "take_slice")), take)
    monkeypatch.setattr(cp, "norm_statistics", lambda v, g, e: asked.append(("whole", v, g, e)) or "stats")
    monkeypatch.setattr(cp, "norm_statistics_of_slices",
                        lambda s, g, e: asked.append(("slices", list(s), g, e)) or "stats")
    plan = SimpleNamespace(norms={NORM_OP: "input::x"}, layouts={"input::x": SimpleNamespace(axis=2)},
                           passes=[SimpleNamespace(ops=["other"]), SimpleNamespace(ops=[NORM_OP])])
    piece = SimpleNamespace(_plan=plan, _tid=lambda n: "input::" + n, _axis=SimpleNamespace(ops=_dag()["ops"]),
                            _passes=[SimpleNamespace(device="cpu"), SimpleNamespace(device=device)])
    assert cp.ChunkedPiece._whole_norm_statistics(piece, {"x": x}, ROWS, 3, {"input::x": 1}) == {NORM_OP: "stats"}
    return asked


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_a_parked_input_is_read_slice_by_slice_each_row_once(branch, monkeypatch):
    asked = _decide(branch, monkeypatch, "cuda:0", _host(branch, _values()[0]))
    assert asked == [("slices", [("cuda:0", (2, ROWS, 1, 0, 4)), ("cuda:0", (2, ROWS, 1, 4, 4)),
                                 ("cuda:0", (2, ROWS, 1, 8, 2))], 2, 1e-5)]


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_an_input_where_its_pass_runs_keeps_the_whole_pass(branch, monkeypatch):
    x = _host(branch, _values()[0])
    (kind, value, *_), = _decide(branch, monkeypatch, "cpu", x)
    assert kind == "whole" and value is x


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_an_input_already_on_the_card_keeps_the_whole_pass(branch, monkeypatch):
    if branch == "triton":
        x = SimpleNamespace(device=SimpleNamespace(kind="cuda"), to_device=None)
    else:
        x = pytest.importorskip("torch").empty((1, 4, ROWS, 2), device="meta")       # any device but the host
    (kind, value, *_), = _decide(branch, monkeypatch, "cuda:0", x)
    assert kind == "whole" and value is x


# -- the arithmetic ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cuts", [(4, 4, 2), (1, 9), (10,)])
@pytest.mark.parametrize("eps", [1e-6, 0.5])
def test_the_slices_statistics_are_the_whole_s_in_torch(cuts, eps):
    torch = pytest.importorskip("torch")
    _, tn = _modules("pytorch")
    torch.manual_seed(0)
    x = torch.randn(3, 8, ROWS, 5) * 3 + torch.arange(ROWS)[None, None, :, None]
    mean, rstd = tn.norm_statistics(x, 4, eps)
    got_mean, got_rstd = tn.norm_statistics_of_slices(iter(x.split(list(cuts), dim=2)), 4, eps)
    assert got_mean.shape == got_rstd.shape == (3, 4) and got_rstd.dtype == torch.float32
    torch.testing.assert_close(got_mean, mean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_rstd, rstd, atol=0, rtol=1e-5)


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_one_slice_is_held_at_a_time(branch, monkeypatch):
    _, tn = _modules(branch)

    class Slice:
        def __init__(self, t):
            self.t = t

        def __getattr__(self, name):
            return getattr(self.t, name)

        def __getitem__(self, i):
            return self.t[i]

    if branch == "triton":
        import nbxtensor.nn.functional as F
        monkeypatch.setattr(tn, "_is_nbx", lambda v: True)
        monkeypatch.setattr(F, "group_norm_partial_sums", lambda v, g: ("s", "ss", 20))
        monkeypatch.setattr(F, "group_norm_from_sums", lambda s, ss, n, eps: (s, ss, n, eps))
    alive, seen = [], []

    def slices():
        for _ in range(3):
            gc.collect()
            seen.append(sum(r() is not None for r in alive))
            v = Slice(_host(branch, np.ones((1, 4, 5, 2), np.float32)))
            alive.append(weakref.ref(v))
            hand = [v]
            del v
            yield hand.pop()

    got = tn.norm_statistics_of_slices(slices(), 2, 1e-5)
    assert seen == [0, 0, 0]
    if branch == "triton":
        assert got == (["s"] * 3, ["ss"] * 3, 60, 1e-5)
